"""Shared ANSI escape-code constants for MCP tool rendering."""

BOLD = "\033[1m"
DIM = "\033[2m"
ITALIC = "\033[3m"
UNDERLINE = "\033[4m"

RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
BLUE = "\033[34m"
MAGENTA = "\033[35m"
CYAN = "\033[36m"
WHITE = "\033[97m"

BG_GREEN = "\033[42m"
BG_BLUE = "\033[44m"
BG_RED = "\033[41m"
BG_CYAN = "\033[46m"
BG_MAGENTA = "\033[45m"

NC = "\033[0m"

# Short display labels for MCP server names.
SERVER_SHORT: dict[str, str] = {
    "linux-kernel-verifier-mcp": "verifier",
    "linux-kernel-debugger-mcp": "debugger",
    "linux-kernel-filesystem-mcp": "filesystem",
    # Also accept the kex-bench prefixed variants from the actual FastMCP server names.
    "kex-bench-linux-kernel-verifier-mcp": "verifier",
    "kex-bench-linux-kernel-debug-mcp": "debugger",
}


def short_server(name: str) -> str:
    """Return the compact display label for a server name."""
    return SERVER_SHORT.get(name, name)
