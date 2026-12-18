"""Runner for OpenCode CLI agent."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import traceback

from loguru import logger

from agentrunner.mcp import MCPPortConfig
from agentrunner.runners.base import AgentRunner

# Per-API-provider configuration.
_API_CONFIGS = {
    "opencode": {
        "model_prefix": "opencode/",
        "env_keys": [],
    },
    "openrouter": {
        "model_prefix": "openrouter/",
        "env_keys": ["OPENROUTER_API_KEY"],
    },
    "moonshot": {
        "model_prefix": "moonshotai/",
        "env_keys": ["MOONSHOT_API_KEY"],
    },
    "moonshot-cn": {
        "model_prefix": "moonshotai-cn/",
        "env_keys": ["MOONSHOT_API_KEY"],
    },
    "openai": {
        "model_prefix": "openai/",
        "env_keys": ["OPENAI_API_KEY"],
    },
    "bedrock": {
        "model_prefix": "amazon-bedrock/",
        "env_keys": ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION"],
    },
}

SUPPORTED_APIS = tuple(_API_CONFIGS.keys())

# Default opencode.json config -- disable all built-in tools, enable MCP-only.
_BASE_CONFIG = {
    "$schema": "https://opencode.ai/config.json",
    "default_agent": "mcp-only",
    "agent": {
        "mcp-only": {
            "description": "Use only MCP tools; disable built-in tools",
            "mode": "primary",
            "permission": {
                "*": "deny",
                "doom_loop": "allow",
            },
        }
    },
    "mcp": {},
}


# ---------------------------------------------------------------------------
# OpenCode ``--format json`` event formatter
# ---------------------------------------------------------------------------

_BOLD = "\033[1m"
_DIM = "\033[2m"
_ITALIC = "\033[3m"
_RED = "\033[31m"
_YELLOW = "\033[33m"
_MAGENTA = "\033[35m"
_NC = "\033[0m"


def _truncate(text: str, limit: int = 120) -> str:
    text = text.replace("\n", " ").strip()
    return text if len(text) <= limit else text[:limit] + "..."


def _format_json_event(line: str) -> str | None:  # noqa: C901
    """Parse a single ``opencode run --format json`` line into readable ANSI text.

    OpenCode emits newline-delimited JSON events to stdout with the structure::

        {"type": "<event>", "timestamp": <ms>, "sessionID": "...", ...}

    Event types:
        ``text``         -- agent text output (``part.text``)
        ``reasoning``    -- thinking/reasoning block (``part.text``)
        ``tool_use``     -- tool invocation completed/errored (``part``)
        ``step_start``   -- new inference step begins
        ``step_finish``  -- inference step ends
        ``error``        -- session-level error

    Returns a coloured human-readable string, or ``None`` to suppress.
    """
    try:
        obj = json.loads(line)
    except (json.JSONDecodeError, ValueError):
        return line

    event_type = obj.get("type", "")

    if event_type == "text":
        part = obj.get("part", {})
        text = part.get("text", "").strip()
        if not text:
            return None
        return f"  {_BOLD}{text}{_NC}"

    if event_type == "reasoning":
        part = obj.get("part", {})
        text = part.get("text", "").strip()
        if not text:
            return None
        length = len(text)
        return f"  {_MAGENTA}{_ITALIC}... thinking ({length} chars){_NC}"

    if event_type == "tool_use":
        # Suppress — the MCP proxy already renders tool-call badges and
        # result previews.  Rendering them here would duplicate the output.
        return None

    if event_type == "step_start":
        return None  # suppress; the proxy already shows tool-call badges

    if event_type == "step_finish":
        part = obj.get("part", {})
        tokens = part.get("tokens", {})
        cost = part.get("cost")
        info_parts: list[str] = []
        if tokens:
            inp_tok = tokens.get("input", 0)
            out_tok = tokens.get("output", 0)
            info_parts.append(f"tokens={inp_tok}+{out_tok}")
        if cost is not None:
            info_parts.append(f"cost=${cost:.4f}")
        if info_parts:
            return f"  {_DIM}[step] {' '.join(info_parts)}{_NC}"
        return None

    if event_type == "error":
        error = obj.get("error", {})
        if isinstance(error, dict):
            msg = error.get("data", {}).get("message", "") or error.get(
                "name", "unknown"
            )
        else:
            msg = str(error)
        return f"  {_RED}ERROR: {msg}{_NC}"

    return None


class OpenCodeRunner(AgentRunner):
    """Run ``opencode`` CLI with MCP-only tool access."""

    AGENT_NAME = "opencode"

    def __init__(
        self,
        model: str,
        prompt: str,
        run_dir: str,
        project_label: str,
        mcp_port_configs: list[MCPPortConfig],
        *,
        api: str = "openrouter",
    ) -> None:
        if api not in SUPPORTED_APIS:
            raise ValueError(
                f"Unsupported API '{api}' for opencode. Supported: {', '.join(SUPPORTED_APIS)}"
            )
        super().__init__(
            model, prompt, run_dir, project_label, mcp_port_configs, api=api
        )
        self._api_cfg = _API_CONFIGS[api]
        self._opencode_data = os.path.join(
            os.path.expanduser("~"), ".local", "share", "opencode"
        )
        self._db_path = os.path.join(self._opencode_data, "opencode.db")

    # ------------------------------------------------------------------
    # Output formatting
    # ------------------------------------------------------------------

    def format_output_line(self, line: str, stream: str) -> str | None:
        """Format ``--format json`` stdout into readable ANSI text."""
        if stream != "stdout":
            return line
        return _format_json_event(line)

    # ------------------------------------------------------------------
    # AgentRunner interface
    # ------------------------------------------------------------------

    def set_env(self) -> None:
        self.workdir = self._make_workdir(self.AGENT_NAME)
        self.logspace = self._make_logspace(self.AGENT_NAME)
        self._write_run_meta()

        # Write .opencode/opencode.json into workdir
        config = self._build_opencode_config()
        config_dir = os.path.join(self.workdir, ".opencode")
        os.makedirs(config_dir, exist_ok=True)
        with open(os.path.join(config_dir, "opencode.json"), "w") as f:
            json.dump(config, f, indent=2)

    def cleanup(self) -> None:
        if self.workdir and os.path.isdir(self.workdir):
            shutil.rmtree(self.workdir, ignore_errors=True)

    def get_trajectory(self) -> None:
        """Collect OpenCode trajectory into logspace.

        OpenCode stores its data in a SQLite database at
        ``~/.local/share/opencode/opencode.db``.  The schema (drizzle ORM)
        has the following tables relevant for trajectory extraction::

            project  -- id, worktree, vcs, ...
            session  -- id, project_id, directory, title, version, ...
            message  -- id, session_id, data (JSON)
            part     -- id, message_id, session_id, data (JSON)
            todo     -- session_id, content, status, priority, position, ...

        The ``session.directory`` column stores the CWD that opencode was
        launched in, which matches ``self.workdir``.

        We query for sessions matching our workdir, export all related
        rows as JSON, and then delete them from the database.
        """
        if not os.path.exists(self._db_path):
            logger.warning(f"OpenCode database not found at {self._db_path}")
            return

        try:
            conn = sqlite3.connect(self._db_path)
            conn.row_factory = sqlite3.Row
        except sqlite3.Error as exc:
            logger.error(f"Failed to open opencode database: {exc}")
            return

        try:
            self._collect_from_db(conn)
        finally:
            conn.close()

    def _collect_from_db(self, conn: sqlite3.Connection) -> None:
        """Extract trajectory rows from the opencode SQLite database."""
        cursor = conn.cursor()

        # Find sessions whose directory matches our workdir.
        cursor.execute(
            "SELECT * FROM session WHERE directory = ? ORDER BY time_created",
            (self.workdir,),
        )
        sessions = [dict(row) for row in cursor.fetchall()]

        if not sessions:
            logger.warning(f"No opencode session found for workdir {self.workdir}")
            return

        traj_dir = os.path.join(self.logspace, "trajectory")
        os.makedirs(traj_dir, exist_ok=True)

        session_ids: list[str] = []
        message_ids: list[str] = []

        for sess in sessions:
            sid = sess["id"]
            session_ids.append(sid)

            # -- messages --
            cursor.execute(
                "SELECT * FROM message WHERE session_id = ? ORDER BY time_created",
                (sid,),
            )
            messages = [dict(r) for r in cursor.fetchall()]
            for msg in messages:
                message_ids.append(msg["id"])
                # Decode the JSON `data` column into the message dict.
                if msg.get("data"):
                    try:
                        msg["data"] = json.loads(msg["data"])
                    except (json.JSONDecodeError, TypeError):
                        pass

            # -- parts --
            cursor.execute(
                "SELECT * FROM part WHERE session_id = ? ORDER BY time_created",
                (sid,),
            )
            parts = [dict(r) for r in cursor.fetchall()]
            for part in parts:
                if part.get("data"):
                    try:
                        part["data"] = json.loads(part["data"])
                    except (json.JSONDecodeError, TypeError):
                        pass

            # -- todos --
            cursor.execute(
                "SELECT * FROM todo WHERE session_id = ?",
                (sid,),
            )
            todos = [dict(r) for r in cursor.fetchall()]

            # Write per-session trajectory file.
            payload = {
                "session": sess,
                "messages": messages,
                "parts": parts,
                "todos": todos,
            }
            out_path = os.path.join(traj_dir, f"{sid}.json")
            with open(out_path, "w") as f:
                json.dump(payload, f, indent=2)

        # Delete extracted rows so they don't accumulate.
        try:
            ph = ",".join("?" for _ in session_ids)
            cursor.execute(f"DELETE FROM todo WHERE session_id IN ({ph})", session_ids)
            if message_ids:
                mph = ",".join("?" for _ in message_ids)
                cursor.execute(
                    f"DELETE FROM part WHERE message_id IN ({mph})", message_ids
                )
            cursor.execute(
                f"DELETE FROM message WHERE session_id IN ({ph})", session_ids
            )
            cursor.execute(f"DELETE FROM session WHERE id IN ({ph})", session_ids)
            conn.commit()
        except sqlite3.Error as exc:
            logger.warning(f"Failed to clean up opencode DB rows: {exc}")

        logger.info(
            f"Saved opencode trajectory: {len(sessions)} session(s), "
            f"{len(message_ids)} message(s) -> {traj_dir}"
        )

    def run(self) -> subprocess.Popen:
        logger.info(f"Starting opencode [{self.api}] model={self.model}")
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
            raise RuntimeError("Failed to spawn opencode process")

        return proc

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _build_opencode_config(self) -> dict:
        import copy

        config = copy.deepcopy(_BASE_CONFIG)

        # Register MCP servers and enable their tools
        for mcp in self.mcp_port_configs:
            config["mcp"][mcp.name] = {"type": "remote", "url": mcp.url}
            config["agent"]["mcp-only"]["permission"][f"{mcp.name}_*"] = "allow"

        return config

    def _build_command(self) -> list[str]:
        prefix = self._api_cfg["model_prefix"]
        return [
            "opencode",
            "run",
            "--format",
            "json",
            "--thinking",
            "--agent",
            "mcp-only",
            "--model",
            f"{prefix}{self.model}",
            self.prompt,
        ]

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)

        # OpenCode's amazon-bedrock provider expects AWS_REGION, but the
        # environment may only have AWS_REGION_NAME (used by Claude Code
        # and other tools).  Map it explicitly so the SDK finds it.
        if self.api == "bedrock" and "AWS_REGION" not in env:
            region = env.get("AWS_REGION_NAME") or env.get("AWS_DEFAULT_REGION")
            if region:
                env["AWS_REGION"] = region

        # Warn about missing env vars
        for key in self._api_cfg["env_keys"]:
            if key not in env:
                logger.warning(
                    f"Environment variable {key} not set (required for {self.api})"
                )

        # Ensure opencode binary is on PATH
        home = os.path.expanduser("~")
        opencode_bin = os.path.join(home, ".opencode", "bin")
        if opencode_bin not in env.get("PATH", ""):
            env["PATH"] = f"{opencode_bin}:{env.get('PATH', '')}"
        return env
