"""MCP tool output formatting for the three Linux-kernel MCP servers.

This package provides structured formatters for tool-call request rendering
and tool-result output formatting.  Each MCP server has a dedicated formatter
module that understands the server's tool schemas and return-value conventions:

  - **filesystem** (port 10000): ``read_file``, ``grep_files``, ``list_directory``, etc.
  - **debugger**   (port 9999):  ``execute_gdb_script``, ``execute_shell``, ``kasan``, etc.
  - **verifier**   (port 8888):  ``get_goal``, ``run_executable``, ``check_rip``, etc.

Public API
----------
- ``format_tool_call(server, tool_name, call_no, params)`` — coloured request tag
- ``format_tool_result(server, tool_name, resp_body)``     — parsed result display
- ``format_mcp_text(server, tool_name, raw_text)``         — format the ``text``
  field from a ``content[].text`` block (used by both proxy and codex stderr paths)
"""

from agentrunner.mcp_tools.render import (
    format_mcp_text,
    format_tool_call,
    format_tool_params,
    format_tool_result,
)

__all__ = [
    "format_tool_call",
    "format_tool_params",
    "format_tool_result",
    "format_mcp_text",
]
