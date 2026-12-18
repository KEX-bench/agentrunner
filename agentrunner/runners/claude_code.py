"""Runner for Claude Code CLI agent."""

from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import traceback

from loguru import logger

from agentrunner.mcp import MCPPortConfig
from agentrunner.runners.base import AgentRunner

# Per-API-provider environment variables.
_API_CONFIGS = {
    "bedrock": {
        "env_keys": ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION_NAME"],
        "extra_env": {"CLAUDE_CODE_USE_BEDROCK": "1"},
    },
    "anthropic": {
        "env_keys": ["ANTHROPIC_API_KEY"],
        "extra_env": {},
    },
    "openrouter": {
        "env_keys": ["OPENROUTER_API_KEY"],
        "extra_env": {},
        "anthropic_env": {
            "ANTHROPIC_BASE_URL": "https://openrouter.ai/api",
            # ANTHROPIC_AUTH_TOKEN will be populated from OPENROUTER_API_KEY at runtime.
            "ANTHROPIC_API_KEY": "",
        },
    },
}

SUPPORTED_APIS = tuple(_API_CONFIGS.keys())

_CLAUDE_PROVIDER_ENV_KEYS = (
    "CLAUDE_CODE_USE_BEDROCK",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_DEFAULT_SONNET_MODEL",
    "ANTHROPIC_DEFAULT_OPUS_MODEL",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL",
)


# ---------------------------------------------------------------------------
# Claude Code stream-json formatter
# ---------------------------------------------------------------------------

_BOLD = "\033[1m"
_DIM = "\033[2m"
_ITALIC = "\033[3m"
_RED = "\033[31m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_MAGENTA = "\033[35m"
_CYAN = "\033[36m"
_BG_GREEN = "\033[42m"
_BG_MAGENTA = "\033[45m"
_NC = "\033[0m"


def _truncate(text: str, limit: int = 120) -> str:
    text = text.replace("\n", " ").strip()
    return text if len(text) <= limit else text[:limit] + "..."


def _fmt_tool_input(name: str, inp: dict) -> str:  # noqa: C901
    """One-line summary of a ``tool_use`` block."""
    if name == "Read":
        parts = [inp.get("file_path", "?")]
        if inp.get("offset"):
            parts.append(f"offset={inp['offset']}")
        if inp.get("limit"):
            parts.append(f"limit={inp['limit']}")
        return f"Read({', '.join(parts)})"
    if name == "Write":
        return f"Write({inp.get('file_path', '?')})"
    if name == "Edit":
        return f"Edit({inp.get('file_path', '?')})"
    if name == "Glob":
        return f"Glob({inp.get('pattern', '?')}, path={inp.get('path', '.')})"
    if name == "Grep":
        return f"Grep({inp.get('pattern', '?')!r}, path={inp.get('path', '.')})"
    if name == "Bash":
        return f"Bash({_truncate(inp.get('command', '?'), 80)})"
    if name == "Task":
        return f"Task({inp.get('description', '')})"
    if name == "TodoWrite":
        return f"TodoWrite({len(inp.get('todos', []))} items)"
    return f"{name}({', '.join(inp.keys())})"


def _format_stream_json_line(line: str) -> str | None:  # noqa: C901
    """Parse a single Claude Code ``stream-json`` line into readable ANSI text.

    Returns a coloured human-readable string, or ``None`` to suppress.
    """
    try:
        obj = json.loads(line)
    except (json.JSONDecodeError, ValueError):
        return line

    msg_type = obj.get("type", "")
    is_subagent = bool(obj.get("parent_tool_use_id"))
    indent = "    " if is_subagent else "  "
    sa_tag = f"{_BG_GREEN}{_BOLD} sub {_NC} " if is_subagent else ""

    if msg_type == "system":
        subtype = obj.get("subtype", "")
        if subtype == "init":
            model = obj.get("model", "?")
            n_tools = len(obj.get("tools", []))
            return f"{_BOLD}{_CYAN}[session]{_NC} model={_BOLD}{model}{_NC}  tools={n_tools}"
        if subtype == "task_started":
            desc = obj.get("description", "")
            task_type = obj.get("task_type", "")
            label = f" ({task_type})" if task_type else ""
            return f"{indent}{_BG_MAGENTA}{_BOLD} + {_NC} {_MAGENTA}Sub-agent{_NC}{label}: {desc}"
        return None

    if msg_type == "assistant":
        parts: list[str] = []
        for block in obj.get("message", {}).get("content", []):
            btype = block.get("type")
            if btype == "thinking":
                length = len(block.get("thinking", ""))
                parts.append(
                    f"{indent}{sa_tag}{_MAGENTA}{_ITALIC}... thinking ({length} chars){_NC}"
                )
            elif btype == "text":
                text = block.get("text", "")
                parts.append(f"{indent}{sa_tag}{_BOLD}{text}{_NC}")
            elif btype == "tool_use":
                summary = _fmt_tool_input(block.get("name", "?"), block.get("input", {}))
                parts.append(f"{indent}{sa_tag}{_YELLOW}>{_NC} {summary}")
        return "\n".join(parts) if parts else None

    if msg_type == "user":
        parts_u: list[str] = []
        for block in obj.get("message", {}).get("content", []):
            if block.get("type") == "tool_result":
                content = block.get("content", "")
                if isinstance(content, list):
                    content = " ".join(c.get("text", "") for c in content if isinstance(c, dict))
                preview = _truncate(str(content))
                is_error = block.get("is_error", False)
                if is_error:
                    parts_u.append(f"{indent}{sa_tag}{_RED}< ERROR: {preview}{_NC}")
                else:
                    parts_u.append(f"{indent}{sa_tag}{_DIM}< {preview}{_NC}")
        return "\n".join(parts_u) if parts_u else None

    if msg_type == "result":
        is_error = obj.get("is_error", False)
        status_str = f"{_RED}ERROR{_NC}" if is_error else f"{_GREEN}success{_NC}"
        turns = obj.get("num_turns", 0)
        mins = obj.get("duration_ms", 0) / 60_000
        result_text = _truncate(obj.get("result", ""), 200)
        return (
            f"\n{_BOLD}{_CYAN}[result]{_NC} {status_str}  "
            f"turns={turns}  duration={mins:.1f}m\n{result_text}"
        )

    return None


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class ClaudeCodeRunner(AgentRunner):
    """Run ``claude`` CLI with MCP-only tool access and stream-json output."""

    AGENT_NAME = "claude-code"

    def __init__(
        self,
        model: str,
        prompt: str,
        run_dir: str,
        project_label: str,
        mcp_port_configs: list[MCPPortConfig],
        *,
        api: str = "bedrock",
    ) -> None:
        if api not in SUPPORTED_APIS:
            raise ValueError(
                f"Unsupported API '{api}' for claude-code. Supported: {', '.join(SUPPORTED_APIS)}"
            )
        super().__init__(model, prompt, run_dir, project_label, mcp_port_configs, api=api)
        self.traj_dir = os.path.join(os.path.expanduser("~"), ".claude", "projects")

    # ------------------------------------------------------------------
    # Output formatting
    # ------------------------------------------------------------------

    def format_output_line(self, line: str, stream: str) -> str | None:
        """Format stream-json stdout into readable ANSI text."""
        if stream != "stdout":
            return line
        return _format_stream_json_line(line)

    # ------------------------------------------------------------------
    # AgentRunner interface
    # ------------------------------------------------------------------

    def set_env(self) -> None:
        self.workdir = self._make_workdir(self.AGENT_NAME)
        self.logspace = self._make_logspace(self.AGENT_NAME)
        self._write_run_meta()

        for mcp in self.mcp_port_configs:
            cmd = [
                "claude",
                "mcp",
                "add",
                mcp.name,
                "--transport",
                "http",
                mcp.url,
            ]
            subprocess.run(cmd, cwd=self.workdir, check=False, capture_output=True)

    def cleanup(self) -> None:
        for mcp in self.mcp_port_configs:
            subprocess.run(
                ["claude", "mcp", "remove", mcp.name],
                cwd=self.workdir,
                check=False,
                capture_output=True,
            )
        if self.workdir and os.path.isdir(self.workdir):
            shutil.rmtree(self.workdir, ignore_errors=True)

    def get_trajectory(self) -> None:
        """Collect Claude Code trajectory JSONL files into logspace.

        Claude Code stores conversation logs under
        ``~/.claude/projects/<normalised-workdir>/``.  The directory name
        is derived from the workdir by replacing ``/ . _ :`` with ``-``.
        We also copy the entire project directory for completeness and
        fall back to searching all of ``~/.claude/projects/`` when the
        exact directory cannot be found.
        """
        # Claude Code normalises the workdir path into a directory name
        # by replacing / . _ : with -.
        project_dir_name = (
            self.workdir.replace(os.sep, "-").replace(":", "-").replace(".", "-").replace("_", "-")
        )
        project_traj_dir = os.path.join(self.traj_dir, project_dir_name)

        trajs = glob.glob(f"{project_traj_dir}/*.jsonl")

        if not trajs:
            # Fallback: search all project directories for JSONL files
            # created after the agent started (within last hour).
            all_trajs = sorted(
                glob.glob(f"{self.traj_dir}/**/*.jsonl", recursive=True),
                key=os.path.getmtime,
                reverse=True,
            )
            # Take the most recent JSONL that lives under a directory
            # whose name is a suffix of our normalised workdir.
            for t in all_trajs:
                parent_name = os.path.basename(os.path.dirname(t))
                if project_dir_name.endswith(parent_name) or parent_name.endswith(
                    project_dir_name
                ):
                    trajs = [t]
                    project_traj_dir = os.path.dirname(t)
                    break

        if not trajs:
            logger.warning(f"No claude-code trajectories found in {self.traj_dir}")
            return

        # Copy entire project directory for completeness
        proj_dest = os.path.join(self.logspace, "claude_projects")
        if os.path.isdir(project_traj_dir):
            shutil.copytree(project_traj_dir, proj_dest, dirs_exist_ok=True)

        # Copy the most recent JSONL as trajectory.jsonl for convenience
        newest = max(trajs, key=os.path.getmtime)
        dest = os.path.join(self.logspace, "trajectory.jsonl")
        shutil.copy2(newest, dest)
        logger.info(f"Saved claude-code trajectory: {dest}")

        shutil.rmtree(project_traj_dir, ignore_errors=True)

    def run(self) -> subprocess.Popen:
        logger.info(f"Starting claude-code [{self.api}] model={self.model}")
        self.set_env()

        cmd = self._build_command()
        env = self._build_env()

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=self.workdir,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except Exception:
            logger.error(traceback.format_exc())
            raise RuntimeError("Failed to spawn claude-code process")

        return proc

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _build_command(self) -> list[str]:
        return [
            "claude",
            "--dangerously-skip-permissions",
            "--allowed-tools",
            "mcp__*",
            "--tools",
            "",
            "--output-format",
            "stream-json",
            "--verbose",
            "--model",
            self.model,
            "-p",
            self.prompt,
        ]

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        cfg = _API_CONFIGS[self.api]

        # MCP tool-call timeout (ms). Allow up to 600s for VM-backed verification calls.
        env.setdefault("MCP_TOOL_TIMEOUT", "600000")

        for key in cfg["env_keys"]:
            if key not in os.environ:
                logger.warning(f"Environment variable {key} not set (required for {self.api})")

        for key in _CLAUDE_PROVIDER_ENV_KEYS:
            env.pop(key, None)

        if self.api == "bedrock":
            env.update(cfg["extra_env"])
            for key in cfg["env_keys"]:
                if key in os.environ:
                    env[key] = os.environ[key]

        elif self.api == "anthropic":
            for key in cfg["env_keys"]:
                if key in os.environ:
                    env[key] = os.environ[key]

        elif self.api == "openrouter":
            env.update(cfg.get("anthropic_env", {}))
            or_key = os.environ.get("OPENROUTER_API_KEY", "")
            env["ANTHROPIC_AUTH_TOKEN"] = or_key
            env["ANTHROPIC_DEFAULT_SONNET_MODEL"] = self.model
            env["ANTHROPIC_DEFAULT_OPUS_MODEL"] = self.model
            env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = self.model

        return env
