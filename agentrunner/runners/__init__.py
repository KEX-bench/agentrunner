"""Agent runners."""

from agentrunner.runners.base import AgentRunner, Tester
from agentrunner.runners.claude_code import ClaudeCodeRunner
from agentrunner.runners.codex import CodexRunner
from agentrunner.runners.opencode import OpenCodeRunner

AGENT_MAP: dict[str, type[AgentRunner]] = {
    "codex": CodexRunner,
    "claude-code": ClaudeCodeRunner,
    "opencode": OpenCodeRunner,
}

__all__ = [
    "AgentRunner",
    "Tester",
    "CodexRunner",
    "ClaudeCodeRunner",
    "OpenCodeRunner",
    "AGENT_MAP",
]
