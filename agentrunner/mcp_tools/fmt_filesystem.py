"""Formatter for linux-kernel-filesystem-mcp tool outputs.

Tools and their output conventions:

  read_file          -> plain text (file contents, possibly with line ranges)
  read_multiple_files -> JSON dict {path: contents_or_error, ...}
  list_directory     -> JSON list ["[DIR] name", "[FILE] name", ...]
  directory_tree     -> JSON list of {name, type, children} objects
  search_files       -> JSON list of matching file paths
  grep_files         -> JSON list of "file:line:content" strings
  get_file_info      -> JSON dict {path, size, created, modified, ...}
  list_allowed_directories -> JSON list of directory paths
"""

from __future__ import annotations

import json

from agentrunner.mcp_tools.ansi import CYAN, DIM, GREEN, NC, YELLOW


def format_params(tool_name: str, params: dict | None) -> str:
    """One-line summary of the request parameters."""
    if not params:
        return f"{tool_name}()"

    if tool_name == "read_file":
        path = params.get("path", "?")
        parts = [_short_path(path)]
        if params.get("start_line"):
            parts.append(f"L{params['start_line']}")
        if params.get("end_line"):
            parts[-1] = (
                parts[-1] + f"-{params['end_line']}"
                if "L" in parts[-1]
                else f"L-{params['end_line']}"
            )
        return f"read_file({', '.join(parts)})"

    if tool_name == "read_multiple_files":
        paths = params.get("paths", [])
        return f"read_multiple_files({len(paths)} files)"

    if tool_name == "list_directory":
        return f"list_directory({_short_path(params.get('path', '.'))})"

    if tool_name == "directory_tree":
        path = params.get("path", ".")
        excl = params.get("exclude_patterns")
        extra = f", exclude={excl}" if excl else ""
        return f"directory_tree({_short_path(path)}{extra})"

    if tool_name == "search_files":
        pat = params.get("pattern", "?")
        path = params.get("path", ".")
        return f'search_files("{pat}", {_short_path(path)})'

    if tool_name == "grep_files":
        pat = params.get("pattern", "?")
        path = params.get("path", ".")
        extra_parts = []
        if params.get("case_insensitive"):
            extra_parts.append("-i")
        if params.get("file_type"):
            extra_parts.append(f"type={params['file_type']}")
        extra = f" [{', '.join(extra_parts)}]" if extra_parts else ""
        return f'grep_files("{pat}", {_short_path(path)}{extra})'

    if tool_name == "get_file_info":
        return f"get_file_info({_short_path(params.get('path', '?'))})"

    if tool_name == "list_allowed_directories":
        return "list_allowed_directories()"

    # Fallback
    return f"{tool_name}({', '.join(params.keys())})"


def format_result(tool_name: str, text: str, is_error: bool) -> str:
    """Format the text content from a filesystem tool result."""
    if is_error:
        return _compact(text, limit=300)

    if tool_name == "read_file":
        return _format_file_content(text)

    if tool_name == "read_multiple_files":
        return _format_multi_file(text)

    if tool_name in ("list_directory", "search_files", "list_allowed_directories"):
        return _format_string_list(text, tool_name)

    if tool_name == "grep_files":
        return _format_grep(text)

    if tool_name == "directory_tree":
        return _format_tree(text)

    if tool_name == "get_file_info":
        return _format_file_info(text)

    return _compact(text)


# ---------------------------------------------------------------------------
# Per-tool formatters
# ---------------------------------------------------------------------------


def _format_file_content(text: str) -> str:
    """Show line count and a compact preview of file content."""
    lines = text.split("\n")
    n = len(lines)
    # Show first few meaningful lines as preview
    preview_lines = [ln for ln in lines[:6] if ln.strip()]
    preview = "\n".join(f"  {DIM}{ln}{NC}" for ln in preview_lines[:4])
    suffix = f"\n  {DIM}... ({n} lines total){NC}" if n > 4 else ""
    return f"{CYAN}{n} lines{NC}\n{preview}{suffix}"


def _format_multi_file(text: str) -> str:
    """Format read_multiple_files: {path: content, ...}."""
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return _compact(text)

    if not isinstance(obj, dict):
        return _compact(text)

    parts = []
    for path, content in obj.items():
        short = _short_path(path)
        if isinstance(content, str) and content.startswith("Error:"):
            parts.append(f"  {short}: {DIM}{content}{NC}")
        else:
            n = content.count("\n") + 1 if isinstance(content, str) else 0
            parts.append(f"  {short}: {CYAN}{n} lines{NC}")
    return "\n".join(parts[:8])


def _format_string_list(text: str, tool_name: str) -> str:
    """Format a JSON list of strings (list_directory, search_files, etc.)."""
    try:
        items = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return _compact(text)

    if not isinstance(items, list):
        return _compact(text)

    n = len(items)
    # Show first few items
    shown = items[:6]
    preview_parts = []
    for item in shown:
        s = str(item)
        if s.startswith("[DIR]"):
            preview_parts.append(f"  {YELLOW}{s}{NC}")
        elif s.startswith("[FILE]"):
            preview_parts.append(f"  {DIM}{s}{NC}")
        else:
            preview_parts.append(f"  {DIM}{_short_path(s)}{NC}")
    preview = "\n".join(preview_parts)
    suffix = f"\n  {DIM}... ({n} items total){NC}" if n > 6 else f"\n  {DIM}({n} items){NC}"
    return f"{preview}{suffix}"


def _format_grep(text: str) -> str:
    """Format grep_files result: list of 'file:line:content' strings."""
    try:
        matches = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return _compact(text)

    if not isinstance(matches, list):
        return _compact(text)

    n = len(matches)
    shown = matches[:6]
    parts = []
    for m in shown:
        s = str(m)
        # "file.c:42:  code here"
        colon1 = s.find(":")
        if colon1 > 0:
            colon2 = s.find(":", colon1 + 1)
            if colon2 > 0:
                fpath = _short_path(s[:colon1])
                lineno = s[colon1 + 1 : colon2]
                code = s[colon2 + 1 :].strip()
                if len(code) > 100:
                    code = code[:100] + "..."
                parts.append(f"  {GREEN}{fpath}:{lineno}{NC}: {DIM}{code}{NC}")
                continue
        parts.append(f"  {DIM}{s[:120]}{NC}")

    preview = "\n".join(parts)
    suffix = f"\n  {DIM}... ({n} matches total){NC}" if n > 6 else f"\n  {DIM}({n} matches){NC}"
    return f"{preview}{suffix}"


def _format_tree(text: str) -> str:
    """Format directory_tree result."""
    try:
        tree = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return _compact(text)

    if not isinstance(tree, list):
        return _compact(text)

    # Count entries recursively
    count = _count_tree_nodes(tree)
    # Show top-level entries
    shown = tree[:6]
    parts = []
    for node in shown:
        name = node.get("name", "?")
        ntype = node.get("type", "?")
        if ntype == "directory":
            children_count = len(node.get("children", []))
            parts.append(f"  {YELLOW}{name}/{NC} {DIM}({children_count} entries){NC}")
        else:
            parts.append(f"  {DIM}{name}{NC}")

    preview = "\n".join(parts)
    suffix = f"\n  {DIM}... ({count} nodes total){NC}" if count > 6 else ""
    return f"{preview}{suffix}"


def _format_file_info(text: str) -> str:
    """Format get_file_info result: {path, size, ...}."""
    try:
        info = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return _compact(text)

    if not isinstance(info, dict):
        return _compact(text)

    path = _short_path(info.get("path", "?"))
    size = info.get("size", 0)
    is_dir = info.get("is_directory", False)
    perms = info.get("permissions", "")
    line_count = info.get("line_count")

    kind = "dir" if is_dir else "file"
    size_str = _human_size(size)
    parts = [f"{path} ({kind}, {size_str})"]
    if perms:
        parts.append(f"perms={perms}")
    if line_count is not None:
        parts.append(f"{line_count} lines")
    return f"  {DIM}{', '.join(parts)}{NC}"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _short_path(path: str) -> str:
    """Strip common prefixes for display brevity."""
    for prefix in ("/source/", "/source"):
        if path.startswith(prefix):
            return path[len(prefix) :] or "/"
    return path


def _compact(text: str, *, limit: int = 200) -> str:
    """Collapse whitespace and truncate."""
    flat = " ".join(text.split())
    if len(flat) > limit:
        return flat[:limit] + "..."
    return flat


def _human_size(size: int) -> str:
    """Format byte count as human-readable."""
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.0f}{unit}" if unit == "B" else f"{size:.1f}{unit}"
        size /= 1024
    return f"{size:.1f}TB"


def _count_tree_nodes(tree: list) -> int:
    """Recursively count nodes in a directory tree structure."""
    count = 0
    for node in tree:
        count += 1
        children = node.get("children", [])
        if children:
            count += _count_tree_nodes(children)
    return count
