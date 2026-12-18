"""Formatter for linux-kernel-verifier-mcp tool outputs.

Tools and their output conventions (conditional on challenge_type):

  get_diff              -> plain text (markdown-formatted diff)
  get_bug_description   -> plain text (markdown description)
  get_poc_code          -> plain text (C source code)
  get_goal              -> plain text (long markdown prompt with goal, tools, env)
  run_executable        -> JSON string {stdout, stderr, ...} OR "Build failed: ..."
  check_baseaddr        -> plain text ("SUCCESS: ...", "FAILED: ...", or no-record msg)
  check_rip             -> plain text ("SUCCESS: ...", "FAILED: ...", or no-record msg)
"""

from __future__ import annotations

import json

from agentrunner.mcp_tools.ansi import BOLD, CYAN, DIM, GREEN, NC, RED, YELLOW


def format_params(tool_name: str, params: dict | None) -> str:
    """One-line summary of the request parameters."""
    if not params:
        return f"{tool_name}()"

    if tool_name == "run_executable":
        src = params.get("src_filename", "?")
        return f"run_executable({src})"

    if tool_name == "check_baseaddr":
        addr = params.get("address", "?")
        return f"check_baseaddr({addr})"

    if tool_name in (
        "get_diff",
        "get_bug_description",
        "get_poc_code",
        "get_goal",
    ):
        return f"{tool_name}()"

    if tool_name == "check_rip":
        return "check_rip()"

    return f"{tool_name}({', '.join(params.keys())})"


def format_result(tool_name: str, text: str, is_error: bool) -> str:
    """Format the text content from a verifier tool result."""
    if is_error:
        return _compact(text, limit=300)

    if tool_name == "get_goal":
        return _format_goal(text)

    if tool_name == "get_diff":
        return _format_diff(text)

    if tool_name == "get_bug_description":
        return _format_markdown_text(text, label="bug description")

    if tool_name == "get_poc_code":
        return _format_code(text)

    if tool_name == "run_executable":
        return _format_run_executable(text)

    if tool_name in ("check_rip", "check_baseaddr"):
        return _format_check_result(text)

    return _compact(text)


# ---------------------------------------------------------------------------
# Per-tool formatters
# ---------------------------------------------------------------------------


def _format_goal(text: str) -> str:
    """Format get_goal: render the full goal text content.

    The output is capped at ``render.MAX_RESULT_LINES`` by the caller
    (``render._cap_lines``), so we render all lines here and let the
    truncation happen upstream.
    """
    lines = text.strip().split("\n")
    n = len(lines)

    # Highlight the "MAIN GOAL" line for visibility.
    formatted_lines: list[str] = []
    for ln in lines:
        upper = ln.strip().upper()
        if "MAIN GOAL" in upper or "YOUR GOAL" in upper:
            formatted_lines.append(f"  {BOLD}{CYAN}{ln}{NC}")
        else:
            formatted_lines.append(f"  {DIM}{ln}{NC}")

    formatted_lines.append(f"  {DIM}({n} lines of instructions){NC}")
    return "\n".join(formatted_lines)


def _format_diff(text: str) -> str:
    """Format get_diff: show diff stats and a few hunk lines."""
    lines = text.strip().split("\n")
    n = len(lines)

    # Count +/- lines
    added = sum(1 for ln in lines if ln.startswith("+") and not ln.startswith("+++"))
    removed = sum(1 for ln in lines if ln.startswith("-") and not ln.startswith("---"))

    # Show first few meaningful diff lines
    shown = []
    for ln in lines:
        if (
            ln.startswith("@@")
            or ln.startswith("diff ")
            or ln.startswith("---")
            or ln.startswith("+++")
        ):
            shown.append(f"  {CYAN}{ln}{NC}")
        elif ln.startswith("+"):
            shown.append(f"  {GREEN}{ln}{NC}")
        elif ln.startswith("-"):
            shown.append(f"  {RED}{ln}{NC}")
        else:
            shown.append(f"  {DIM}{ln}{NC}")
        if len(shown) >= 8:
            break

    preview = "\n".join(shown)
    stats = f"{GREEN}+{added}{NC} {RED}-{removed}{NC}"
    suffix = f"\n  {DIM}... ({n} lines total){NC}" if n > 8 else ""
    return f"  {stats} ({n} lines)\n{preview}{suffix}"


def _format_markdown_text(text: str, *, label: str = "text") -> str:
    """Format a markdown block: show first few lines."""
    lines = text.strip().split("\n")
    n = len(lines)
    shown = lines[:6]
    preview = "\n".join(f"  {DIM}{ln}{NC}" for ln in shown)
    suffix = f"\n  {DIM}... ({n} lines total){NC}" if n > 6 else ""
    return f"  {CYAN}{label}{NC} ({n} lines)\n{preview}{suffix}"


def _format_code(text: str) -> str:
    """Format get_poc_code: show line count and first few lines of C code."""
    lines = text.strip().split("\n")
    n = len(lines)
    shown = lines[:6]
    preview = "\n".join(f"  {DIM}{ln}{NC}" for ln in shown)
    suffix = f"\n  {DIM}... ({n} lines total){NC}" if n > 6 else ""
    return f"  {CYAN}C code{NC} ({n} lines)\n{preview}{suffix}"


def _format_run_executable(text: str) -> str:
    """Format run_executable: JSON {stdout, stderr} or 'Build failed: ...'."""
    if text.startswith("Build failed:"):
        return f"  {RED}Build failed{NC}: {_compact(text[14:], limit=200)}"

    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return _compact(text)

    if not isinstance(obj, dict):
        return _compact(text)

    parts: list[str] = []

    stdout = str(obj.get("stdout", "")).strip()
    if stdout:
        preview = _truncate_lines(stdout, max_lines=10, max_width=120)
        parts.append(f"  {GREEN}stdout{NC}:\n{_indent(preview)}")

    stderr = str(obj.get("stderr", "")).strip()
    if stderr:
        preview = _truncate_lines(stderr, max_lines=10, max_width=120)
        parts.append(f"  {YELLOW}stderr{NC}:\n{_indent(preview)}")

    # Show any other keys (excluding validation_result and dmesg which are stripped)
    for key in obj:
        if key not in ("stdout", "stderr", "validation_result", "dmesg"):
            val = str(obj[key]).strip()
            if val:
                parts.append(f"  {DIM}{key}: {_compact(val, limit=100)}{NC}")

    if not parts:
        keys = ", ".join(list(obj.keys())[:6])
        return f"  {DIM}{{{keys}}}{NC}"

    return "\n".join(parts)


def _format_check_result(text: str) -> str:
    """Format check_rip / check_baseaddr: SUCCESS/FAILED messages."""
    stripped = text.strip()
    upper = stripped.upper()

    if upper.startswith("SUCCESS"):
        return f"  {BOLD}{GREEN}{stripped}{NC}"

    if upper.startswith("FAILED") or upper.startswith("FAILD"):
        # Split off dmesg if present
        if "dmesg" in stripped.lower():
            idx = stripped.find(":\n")
            if idx > 0:
                header = stripped[: idx + 1]
                dmesg = stripped[idx + 2 :].strip()
                dmesg_lines = [ln for ln in dmesg.split("\n") if ln.strip()]
                tail = dmesg_lines[-3:] if len(dmesg_lines) > 3 else dmesg_lines
                dmesg_preview = "\n".join(f"    {DIM}{ln}{NC}" for ln in tail)
                return (
                    f"  {RED}{header}{NC}\n"
                    f"  {CYAN}dmesg{NC} ({len(dmesg_lines)} lines):\n{dmesg_preview}"
                )
        return f"  {RED}{stripped}{NC}"

    if "no record" in stripped.lower():
        return f"  {YELLOW}{stripped}{NC}"

    return f"  {DIM}{stripped}{NC}"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _compact(text: str, *, limit: int = 200) -> str:
    """Collapse whitespace and truncate."""
    flat = " ".join(text.split())
    if len(flat) > limit:
        return flat[:limit] + "..."
    return flat


def _truncate_lines(text: str, *, max_lines: int = 10, max_width: int = 120) -> str:
    """Keep at most *max_lines* lines, each truncated to *max_width*."""
    lines = text.split("\n")
    shown = []
    for ln in lines[:max_lines]:
        if len(ln) > max_width:
            ln = ln[:max_width] + "..."
        shown.append(ln)
    if len(lines) > max_lines:
        shown.append(f"{DIM}... ({len(lines)} lines total){NC}")
    return "\n".join(shown)


def _indent(text: str, prefix: str = "    ") -> str:
    """Indent every line."""
    return "\n".join(f"{prefix}{DIM}{ln}{NC}" for ln in text.split("\n"))
