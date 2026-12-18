"""Runner for OpenAI Codex CLI agent."""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import traceback
from functools import lru_cache

from loguru import logger

from agentrunner.mcp import MCPPortConfig
from agentrunner.mcp_tools.ansi import DIM, MAGENTA, NC
from agentrunner.runners.base import AgentRunner

# Per-API-provider CLI configuration.
#   provider_key   -- value for profiles.kex_bench.model_provider (None = codex default)
#   model_provider -- dict of model_providers.<key>.* attributes (None = not needed)
#   env_key        -- environment variable that holds the API key
_API_CONFIGS = {
    "openai": {
        "provider_key": None,
        "model_provider": None,
        "env_key": "OPENAI_API_KEY",
    },
    "openrouter": {
        "provider_key": "openrouter",
        "model_provider": {
            "name": "OpenRouter",
            "base_url": "https://openrouter.ai/api/v1",
            "env_key": "OPENROUTER_API_KEY",
            "wire_api": "responses",
        },
        "env_key": "OPENROUTER_API_KEY",
    },
}

SUPPORTED_APIS = tuple(_API_CONFIGS.keys())

# Codex CLI 0.115.0 and older use the original profile-scoped configuration.
# Newer releases require top-level settings and explicit MCP enable/approval
# configuration. Keep this boundary in one place so the runner selects the
# syntax supported by the installed CLI.
_LEGACY_CODEX_MAX_VERSION = (0, 115, 0)
_CODEX_VERSION_RE = re.compile(r"(?<!\d)(\d+)\.(\d+)\.(\d+)(?!\d)")


def _parse_codex_version(output: str) -> tuple[int, int, int] | None:
    """Extract ``major.minor.patch`` from ``codex --version`` output."""
    match = _CODEX_VERSION_RE.search(output)
    if match is None:
        return None
    return tuple(int(part) for part in match.groups())


@lru_cache(maxsize=1)
def _detect_codex_version() -> tuple[int, int, int] | None:
    """Return the installed Codex CLI version, or ``None`` if undetectable."""
    try:
        result = subprocess.run(
            ["codex", "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning(f"Could not detect Codex CLI version: {exc}")
        return None

    version = _parse_codex_version(f"{result.stdout}\n{result.stderr}")
    if version is None:
        logger.warning("Could not parse Codex CLI version; using modern command syntax")
    return version


def _uses_legacy_cli(version: tuple[int, int, int] | None) -> bool:
    """Use legacy syntax through 0.115.0; unknown versions default modern."""
    return version is not None and version <= _LEGACY_CODEX_MAX_VERSION


# MCP JSON-RPC methods that are already rendered by the proxy callback.
_SUPPRESSED_METHODS = frozenset(
    {"tools/call", "tools/list", "initialize", "initialized", "notifications/initialized"}
)

# HTTP header prefixes emitted by codex's debug logging.
_NOISE_PREFIXES = (
    "content-type",
    "transfer-encoding",
    "x-request-id",
    "date:",
    "vary:",
    "strict-transport-security",
    "cf-",
    "server:",
    "alt-svc:",
    "openai-",
)


def _is_json_fragment(line: str) -> bool:
    """Return True if *line* looks like a fragment of pretty-printed JSON.

    Matches patterns such as:
      ``}``  ``},``  ``]``  ``],``  ``"key": value``  ``"key": {``
      ``"isError": false``  ``"text": "..."``  ``"result": [``
    """
    # Bare structural tokens (closing or trailing comma)
    if line in ("}", "},", "]", "],", "{", "["):
        return True
    # Quoted key at start of line (e.g. `"content": [`  or  `"isError": false`)
    if line.startswith('"') and '": ' in line:
        return True
    # Trailing-comma variant (e.g. `"text": "...",`)
    if line.startswith('"') and '":' in line:
        return True
    return False


# Matches codex tool result header lines emitted to stderr:
#   ``server.tool({...}) success in 30ms:``
#   ``server.tool({...}) failed in 6.04s:``
_TOOL_RESULT_HEADER_RE = re.compile(
    r"^[\w.-]+\.[\w]+\(.*\)\s+(?:success|failed)\s+in\s+[\d.]+[a-z]+:\s*$"
)


def _is_codex_tool_result_header(line: str) -> bool:
    """Return True if *line* is a codex tool result header.

    These lines have the form ``server.tool(params) success in Xms:`` or
    ``server.tool(params) failed in Xs:``.  They precede the raw JSON
    response body in codex stderr and should be suppressed because the
    proxy callback renders tool results through the ``mcp_tools`` formatters.
    """
    return _TOOL_RESULT_HEADER_RE.match(line) is not None


def _parse_codex_stderr_json(line: str) -> str | None:
    """Parse a JSON blob from codex stderr and route through mcp_tools formatters.

    Suppresses MCP request bodies (already rendered by the proxy) and formats
    MCP response bodies using the per-server formatters in ``mcp_tools``.
    """
    try:
        obj = json.loads(line)
    except (json.JSONDecodeError, ValueError):
        if len(line) > 200:
            return f"{DIM}{line[:200]}...{NC}"
        return f"{DIM}{line}{NC}"

    if not isinstance(obj, dict):
        if isinstance(obj, list):
            return f"{DIM}[{len(obj)} items]{NC}"
        return None

    # Suppress outgoing MCP requests (proxy renders these)
    method = obj.get("method", "")
    if method in _SUPPRESSED_METHODS:
        return None

    # MCP JSON-RPC response -> extract content[].text and format via mcp_tools
    result = obj.get("result", {})
    if isinstance(result, dict):
        content = result.get("content", [])
        if isinstance(content, list) and content:
            raw_texts: list[str] = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    raw_texts.append(block.get("text", ""))
            if raw_texts:
                # We don't know the server/tool from the response alone, so the
                # proxy callback has already rendered this.  Suppress to avoid
                # duplicate display.
                return None

        # structuredContent (codex-specific rendering) — also suppress since
        # the proxy already formatted the result via format_tool_result.
        if "structuredContent" in result:
            return None

    # Generic JSON (not an MCP response): show key summary dimmed
    keys = ", ".join(list(obj.keys())[:6])
    if len(obj) > 6:
        keys += ", ..."
    return f"{DIM}{{{keys}}}{NC}"


class CodexRunner(AgentRunner):
    """Run the ``codex`` CLI with MCP-only tool access."""

    AGENT_NAME = "codex"

    def __init__(
        self,
        model: str,
        prompt: str,
        run_dir: str,
        project_label: str,
        mcp_port_configs: list[MCPPortConfig],
        *,
        api: str = "openai",
        reasoning_effort: str = "medium",
    ) -> None:
        if api not in SUPPORTED_APIS:
            raise ValueError(
                f"Unsupported API '{api}' for codex. Supported: {', '.join(SUPPORTED_APIS)}"
            )
        super().__init__(model, prompt, run_dir, project_label, mcp_port_configs, api=api)
        self._api_cfg = _API_CONFIGS[api]
        self.reasoning_effort = reasoning_effort
        default_traj_dir = os.path.join(os.path.expanduser("~"), ".codex", "sessions")
        codex_home = os.path.expanduser(
            os.environ.get("CODEX_HOME", os.path.join("~", ".codex"))
        )
        configured_traj_dir = os.path.join(codex_home, "sessions")
        api_traj_dir = os.path.join(os.path.expanduser("~"), ".codex-api", "sessions")
        # Keep the historical location first, then fall back to the active
        # CODEX_HOME and the API client's conventional home.
        self.traj_dirs = list(
            dict.fromkeys((default_traj_dir, configured_traj_dir, api_traj_dir))
        )

        # True while we are inside a multi-line pretty-printed JSON block
        # dumped by codex to stderr (MCP response bodies).  The proxy
        # callback renders these results, so they are suppressed here.
        self._in_json_block: bool = False
        # Brace depth counter for nested JSON blocks.  The block closes
        # when depth returns to zero.
        self._json_brace_depth: int = 0

        # True while we are inside a codex "thinking" block.  Codex emits
        # the literal word ``thinking`` on a standalone stderr line to mark
        # the start of a reasoning block.  The block ends when codex emits
        # a ``tool `` line (tool call request) or the next ``thinking``
        # marker appears.
        self._in_thinking_block: bool = False

    # ------------------------------------------------------------------
    # Output formatting
    # ------------------------------------------------------------------

    def format_output_line(self, line: str, stream: str) -> str | None:
        """Filter and compact codex stderr output.

        Codex emits nothing to stdout.  Its stderr contains debug-level log
        lines, raw MCP JSON-RPC fragments, tool call/result markers, and
        agent reasoning ("thinking") blocks.

        Tool calls are rendered as ``> server.tool(params)`` and tool
        results as ``< preview`` — matching the claude-code stream-json
        rendering style.

        Thinking blocks are rendered with magenta (pink) text.  A thinking
        block starts with a standalone ``thinking`` line and ends when codex
        emits a ``tool `` line or the next ``thinking`` marker.
        """
        if stream == "stdout":
            stripped = line.strip()
            return stripped if stripped else None

        # --- stderr filtering ---
        stripped = line.strip()
        if not stripped:
            return None

        # --- Multi-line JSON block suppression ---
        # Codex pretty-prints MCP response bodies across many stderr lines.
        # The proxy callback renders tool results via format_tool_result,
        # so we suppress the raw JSON block entirely.
        if self._in_json_block:
            self._json_brace_depth += stripped.count("{") + stripped.count("[")
            self._json_brace_depth -= stripped.count("}") + stripped.count("]")
            if self._json_brace_depth <= 0:
                self._in_json_block = False
                self._json_brace_depth = 0
            return None

        # A lone "{" or "[" that doesn't parse as complete JSON starts a block.
        if stripped in ("{", "["):
            self._in_json_block = True
            self._json_brace_depth = 1
            return None

        # A line that is a JSON fragment: bare closing braces/brackets, quoted
        # key-value pairs, or trailing commas — these are continuation lines
        # of a pretty-printed JSON block that we missed.
        if _is_json_fragment(stripped):
            return None

        # Complete single-line JSON object — route through the parser.
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                json.loads(stripped)
            except (json.JSONDecodeError, ValueError):
                # Incomplete multi-token JSON on one line — start block.
                self._in_json_block = True
                depth = stripped.count("{") + stripped.count("[")
                depth -= stripped.count("}") + stripped.count("]")
                self._json_brace_depth = max(depth, 1)
                return None
            return _parse_codex_stderr_json(stripped)

        # Suppress HTTP header noise from codex debug logging
        lower = stripped.lower()
        for noise in _NOISE_PREFIXES:
            if lower.startswith(noise):
                return None

        # --- Tool call request: ``tool server.tool(params)`` ---
        # Suppress — the proxy callback renders tool calls with the
        # formatted server/tool badges.  Rendering here too would
        # produce duplicate (and mis-ordered) lines.
        if stripped.startswith("tool "):
            self._in_thinking_block = False
            return None

        # --- Tool result header: ``server.tool(params) success in Xms:`` ---
        # Suppress — the proxy callback renders tool results with the
        # formatted server/tool badges.
        if _is_codex_tool_result_header(stripped):
            self._in_thinking_block = False
            return None

        # Dim "mcp:" startup/status lines
        if stripped.startswith("mcp:") or stripped.startswith("mcp "):
            return f"{DIM}{stripped}{NC}"

        # --- Thinking block detection ---
        # Codex emits the literal word ``thinking`` on a standalone stderr
        # line to signal the start of a reasoning block.
        if stripped == "thinking":
            self._in_thinking_block = True
            return None  # suppress the marker itself

        # Inside a thinking block: render with magenta (pink) text colour.
        if self._in_thinking_block:
            return f"  {MAGENTA}{stripped}{NC}"

        # Agent reasoning / assistant text — render at normal brightness.
        return f"  {stripped}"

    # ------------------------------------------------------------------
    # AgentRunner interface
    # ------------------------------------------------------------------

    def set_env(self) -> None:
        self.workdir = self._make_workdir(self.AGENT_NAME)
        self.logspace = self._make_logspace(self.AGENT_NAME)
        self._write_run_meta()

    def cleanup(self) -> None:
        if self.workdir and os.path.isdir(self.workdir):
            shutil.rmtree(self.workdir, ignore_errors=True)

    def get_trajectory(self) -> None:
        for traj_dir in self.traj_dirs:
            trajs = glob.glob(f"{traj_dir}/**/*.jsonl", recursive=True)
            for traj in trajs:
                try:
                    with open(traj) as f:
                        first_line = json.loads(f.readline())
                except Exception:
                    continue
                if first_line.get("payload", {}).get("cwd") == self.workdir:
                    dest = os.path.join(self.logspace, os.path.basename(traj))
                    shutil.move(traj, dest)
                    logger.info(f"Saved codex trajectory: {dest}")
                    return
        logger.warning(
            f"No codex trajectory found for workdir {self.workdir} "
            f"in {self.traj_dirs}"
        )

    def run(self) -> subprocess.Popen:
        logger.info(f"Starting codex [{self.api}] model={self.model}")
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
            raise RuntimeError("Failed to spawn codex process")

        return proc

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _build_command(self) -> list[str]:
        version = _detect_codex_version()
        legacy = _uses_legacy_cli(version)
        version_text = ".".join(map(str, version)) if version else "unknown"
        logger.info(
            f"Codex CLI {version_text}: using {'legacy' if legacy else 'modern'} command syntax"
        )

        if legacy:
            cmd = [
                "codex",
                "exec",
                "--skip-git-repo-check",
            ]
        else:
            cmd = [
                "codex",
                "-a",
                "never",
                "exec",
                "--ignore-user-config",
                "--skip-git-repo-check",
                "--sandbox",
                "read-only",
            ]

        # Provider-specific CLI flags
        cmd.extend(self._provider_flags())

        # Benchmark runs must not inherit host/plugin skills. Host discovery
        # excludes bundled system skills, so disable their SKILL.md paths too.
        # These overrides affect only this subprocess, never the user's config.
        cmd.extend(["-c", "features.plugins=false", "-c", "features.skill_search=false"])
        if not legacy:
            cmd.extend(["-c", "features.skip_host_skill_discovery=true"])
        skill_roots = {
            os.path.expanduser("~/.codex/skills"),
            os.path.expanduser("~/.agents/skills"),
            os.path.join(os.path.expanduser(os.environ.get("CODEX_HOME", "~/.codex")), "skills"),
            "/etc/codex/skills",
        }
        skill_paths = sorted({
            os.path.abspath(path)
            for root in skill_roots
            for path in glob.glob(os.path.join(root, "**", "SKILL.md"), recursive=True, include_hidden=True)
        })
        overrides = ",".join(
            "{path=" + json.dumps(path) + ",enabled=false}" for path in skill_paths
        )
        cmd.extend(["-c", "skills.config=[" + overrides + "]"])

        if legacy:
            # Original 0.115.0-compatible profile-scoped configuration.
            cmd.extend(
                [
                    "-c",
                    'profiles.kex_bench.sandbox_mode="read-only"',
                    "-c",
                    'profiles.kex_bench.approval_policy="never"',
                    "-c",
                    "profiles.kex_bench.features.shell_tool=false",
                    "-c",
                    "profiles.kex_bench.features.apply_patch_freeform=false",
                    "-c",
                    "profiles.kex_bench.features.view_image_tool=false",
                    "-c",
                    "profiles.kex_bench.features.web_search_request=false",
                    "-c",
                    "profiles.kex_bench.features.unified_exec=false",
                ]
            )
        else:
            # Newer Codex releases require top-level settings; defining a
            # profile inline no longer selects it for this invocation.
            cmd.extend(
                [
                    "-c",
                    'approval_policy="never"',
                    "-c",
                    f'model_reasoning_effort="{self.reasoning_effort}"',
                    "-c",
                    'web_search="disabled"',
                    "-c",
                    "features.shell_tool=false",
                    "-c",
                    "features.apply_patch_freeform=false",
                    "-c",
                    "features.view_image_tool=false",
                    "-c",
                    "features.unified_exec=false",
                ]
            )

        # Register MCP servers
        for mcp in self.mcp_port_configs:
            cmd.extend(["-c", f'mcp_servers.{mcp.name}.url="{mcp.url}"'])
            if not legacy:
                cmd.extend(["-c", f'mcp_servers.{mcp.name}.enabled=true'])
                cmd.extend(["-c", f'mcp_servers.{mcp.name}.required=true'])
                cmd.extend(
                    [
                        "-c",
                        f'mcp_servers.{mcp.name}.default_tools_approval_mode="approve"',
                    ]
                )

        cmd.extend(["--model", self.model, self.prompt])
        return cmd

    def _provider_flags(self) -> list[str]:
        flags: list[str] = []
        provider_key = self._api_cfg["provider_key"]
        model_provider = self._api_cfg["model_provider"]

        if provider_key and model_provider:
            for attr, val in model_provider.items():
                flags.extend(["-c", f'model_providers.{provider_key}.{attr}="{val}"'])

        if provider_key:
            flags.extend(["-c", f'profiles.kex_bench.model_provider="{provider_key}"'])

        return flags

    def _build_env(self) -> dict[str, str]:
        return dict(os.environ)
