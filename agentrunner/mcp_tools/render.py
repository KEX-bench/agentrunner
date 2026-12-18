"""Unified rendering entry-points for MCP tool calls and results.

This module dispatches to per-server formatters based on the server name.
It is the single source of truth for how tool calls appear in the TUI,
used by both the MCP proxy callback path and the codex stderr parser.
"""

from __future__ import annotations

import json
from typing import Any

from agentrunner.mcp_tools import fmt_debugger, fmt_filesystem, fmt_verifier
from agentrunner.mcp_tools.ansi import (
    BG_BLUE,
    BG_GREEN,
    BG_RED,
    BOLD,
    DIM,
    NC,
    RED,
    WHITE,
    short_server,
)

# Map short server labels to their formatter modules.
_FORMATTERS: dict[str, Any] = {
    "filesystem": fmt_filesystem,
    "debugger": fmt_debugger,
    "verifier": fmt_verifier,
}


def _get_formatter(server: str, tool_name: str | None = None) -> Any | None:
    """Resolve a formatter module from a server name (full or short)."""
    short = short_server(server)
    return _FORMATTERS.get(short)


# ---------------------------------------------------------------------------
# Tool call request tag
# ---------------------------------------------------------------------------


def format_tool_call(
    server: str,
    tool_name: str,
    call_no: int,
    params: dict | None = None,
) -> str:
    """Return ANSI-coloured lines for a tool call request.

    Format::

        [green server] [blue tool_name] (#N)
        > server.tool_name(param_summary)
    """
    short = short_server(server)
    tag = (
        f"{BG_GREEN}{WHITE}{BOLD} {short} {NC}"
        f" {BG_BLUE}{WHITE}{BOLD} {tool_name} {NC}"
        f" {DIM}(#{call_no}){NC}"
    )

    # Build the ``> server.tool(params)`` detail line.
    fmt = _get_formatter(server, tool_name)
    if fmt and params:
        param_str = fmt.format_params(tool_name, params)
    elif not params:
        param_str = f"{tool_name}()"
    else:
        param_str = f"{tool_name}({', '.join(params.keys())})"

    detail = f"  {DIM}> {short}.{param_str}{NC}"
    return f"{tag}\n{detail}"


def format_tool_params(server: str, tool_name: str, params: dict | None) -> str:
    """Return a one-line parameter summary (no server/tool tag)."""
    fmt = _get_formatter(server, tool_name)
    if fmt:
        return fmt.format_params(tool_name, params)
    if not params:
        return f"{tool_name}()"
    return f"{tool_name}({', '.join(params.keys())})"


# ---------------------------------------------------------------------------
# Tool result formatting (from MCP JSON-RPC response body)
# ---------------------------------------------------------------------------


# Maximum output lines rendered for a single tool result.
MAX_RESULT_LINES = 20


def format_tool_result(
    server: str,
    tool_name: str,
    resp_body: bytes,
) -> str | None:
    """Parse an MCP JSON-RPC response and return formatted result output.

    Extracts ``result.content[*].text`` from the response body, then routes
    the text through the appropriate per-server formatter.

    The server badge is **not** included because the caller already rendered
    a ``format_tool_call`` line with the server/tool name directly above.
    Output is capped at ``MAX_RESULT_LINES``.

    Returns ``None`` if the response cannot be parsed or contains no content.
    """
    try:
        obj = json.loads(resp_body)
    except (json.JSONDecodeError, ValueError):
        return None

    if not isinstance(obj, dict):
        return None

    result = obj.get("result", {})
    if not isinstance(result, dict):
        return None

    content = result.get("content", [])
    if not content or not isinstance(content, list):
        return None

    # Collect all text blocks
    raw_texts: list[str] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            raw_texts.append(block.get("text", ""))

    if not raw_texts:
        return None

    full_text = "\n".join(raw_texts)
    is_error = bool(result.get("isError", False))

    if is_error:
        formatted = format_mcp_text(server, tool_name, full_text, is_error=True)
        return _cap_lines(f"  {BG_RED}{WHITE}{BOLD} error {NC}\n{formatted}")

    formatted = format_mcp_text(server, tool_name, full_text, is_error=False)
    return _cap_lines(f"  {DIM}<{NC}\n{formatted}")


# ---------------------------------------------------------------------------
# Text formatting (shared by proxy and codex stderr paths)
# ---------------------------------------------------------------------------


def format_mcp_text(
    server: str,
    tool_name: str,
    text: str,
    *,
    is_error: bool = False,
) -> str:
    """Format the raw ``text`` field from an MCP ``content[].text`` block.

    This is the core formatting function used by both:
    - The proxy callback (via ``format_tool_result``)
    - The codex stderr parser (which extracts text from raw JSON lines)
    """
    if is_error:
        return f"  {RED}{_compact_fallback(text, limit=300)}{NC}"

    fmt = _get_formatter(server, tool_name)
    if fmt:
        return fmt.format_result(tool_name, text, is_error)

    return f"  {DIM}{_compact_fallback(text)}{NC}"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _cap_lines(text: str) -> str:
    """Truncate *text* to ``MAX_RESULT_LINES``, appending a skip indicator."""
    lines = text.split("\n")
    if len(lines) <= MAX_RESULT_LINES:
        return text
    skipped = len(lines) - MAX_RESULT_LINES
    return "\n".join(lines[:MAX_RESULT_LINES]) + f"\n  {DIM}... ({skipped} lines skipped){NC}"


def _compact_fallback(text: str, *, limit: int = 200) -> str:
    """Collapse whitespace and truncate — last-resort formatter."""
    flat = " ".join(text.split())
    if len(flat) > limit:
        return flat[:limit] + "..."
    return flat
