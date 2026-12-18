"""Formatter for linux-kernel-debugger-mcp tool outputs.

Tools and their output conventions:

  get_symbol_address  -> plain text (symbol addresses)
  execute_gdb_script  -> plain text (GDB output from verifier)
  execute_shell       -> plain text (shell command output)
  get_capabilities    -> plain text (capability info)
  pahole              -> plain text (struct layout from pahole)
  kasan               -> JSON string {stdout, stderr, dmesg} OR "Build failed: ..."
"""

from __future__ import annotations

import json

from agentrunner.mcp_tools.ansi import CYAN, DIM, GREEN, NC, RED, YELLOW


def format_params(tool_name: str, params: dict | None) -> str:
    """One-line summary of the request parameters."""
    if not params:
        return f"{tool_name}()"

    if tool_name == "get_symbol_address":
        symbols = params.get("symbols", [])
        if len(symbols) <= 3:
            return f"get_symbol_address({', '.join(symbols)})"
        return f"get_symbol_address({len(symbols)} symbols)"

    if tool_name == "execute_gdb_script":
        src = params.get("src_filename", "?")
        return f"execute_gdb_script({src})"

    if tool_name == "execute_shell":
        cmd = params.get("cmd", "?")
        if len(cmd) > 80:
            cmd = cmd[:80] + "..."
        return f"execute_shell({cmd})"

    if tool_name == "get_capabilities":
        return "get_capabilities()"

    if tool_name == "pahole":
        return f"pahole({params.get('name', '?')})"

    if tool_name == "kasan":
        src = params.get("src_filename", "?")
        return f"kasan({src})"

    return f"{tool_name}({', '.join(params.keys())})"


def format_result(tool_name: str, text: str, is_error: bool) -> str:
    """Format the text content from a debugger tool result."""
    if is_error:
        return _compact(text, limit=300)

    if tool_name == "kasan":
        return _format_exec_json(text, label="kasan")

    if tool_name == "execute_gdb_script":
        return _format_exec_json(text, label="gdb")

    if tool_name == "execute_shell":
        return _format_exec_json(text, label="shell")

    if tool_name == "get_symbol_address":
        return _format_plain(text, limit=300)

    if tool_name == "pahole":
        return _format_pahole(text)

    if tool_name == "get_capabilities":
        return _format_plain(text, limit=300)

    return _compact(text)


# ---------------------------------------------------------------------------
# Per-tool formatters
# ---------------------------------------------------------------------------


def _format_exec_json(text: str, *, label: str = "exec") -> str:
    """Format tools that return ``{stdout, stderr, dmesg}`` JSON or plain text."""
    # Check for build failure first
    if text.startswith("Build failed:"):
        return f"{RED}Build failed{NC}: {_compact(text[14:], limit=200)}"

    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        # Plain text output (debugger tools may return raw strings)
        return _format_plain(text)

    if not isinstance(obj, dict):
        return _compact(text)

    parts: list[str] = []

    # stdout
    stdout = str(obj.get("stdout", "")).strip()
    if stdout:
        preview = _truncate_lines(stdout, max_lines=10, max_width=120)
        parts.append(f"  {GREEN}stdout{NC}:\n{_indent(preview)}")

    # stderr
    stderr = str(obj.get("stderr", "")).strip()
    if stderr:
        preview = _truncate_lines(stderr, max_lines=10, max_width=120)
        parts.append(f"  {YELLOW}stderr{NC}:\n{_indent(preview)}")

    # dmesg — show last few meaningful lines
    dmesg = str(obj.get("dmesg", "")).strip()
    if dmesg:
        meaningful = [ln for ln in dmesg.split("\n") if ln.strip()]
        tail = meaningful[-3:] if len(meaningful) > 3 else meaningful
        preview = "\n".join(tail)
        parts.append(f"  {CYAN}dmesg{NC} ({len(meaningful)} lines):\n{_indent(preview)}")

    if not parts:
        # JSON dict but no stdout/stderr/dmesg — show key summary
        keys = ", ".join(list(obj.keys())[:6])
        return f"  {DIM}{{{keys}}}{NC}"

    return "\n".join(parts)


def _format_pahole(text: str) -> str:
    """Format pahole struct output — show structure name and a few fields."""
    lines = text.strip().split("\n")
    if not lines:
        return _compact(text)

    n = len(lines)
    # Show first line (struct header) + a few fields + size footer
    shown = []
    if n <= 8:
        shown = lines
    else:
        shown = lines[:4] + [f"{DIM}  ...{NC}"] + lines[-2:]

    preview = "\n".join(f"  {DIM}{ln}{NC}" for ln in shown)
    return f"{CYAN}struct{NC} ({n} lines)\n{preview}"


def _format_plain(text: str, *, limit: int = 200) -> str:
    """Format plain-text tool output with truncation."""
    lines = text.strip().split("\n")
    n = len(lines)
    if n <= 4:
        preview = "\n".join(f"  {DIM}{ln}{NC}" for ln in lines if ln.strip())
        return preview
    shown = lines[:4]
    preview = "\n".join(f"  {DIM}{ln}{NC}" for ln in shown)
    return f"{preview}\n  {DIM}... ({n} lines total){NC}"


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
    """Indent every line with *prefix*."""
    return "\n".join(f"{prefix}{DIM}{ln}{NC}" for ln in text.split("\n"))
