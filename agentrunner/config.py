"""Configuration dataclasses loaded from TOML."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------


class ProjectsConfig(BaseModel):
    """Which projects to test, their exploit types, and optional image references."""

    names: list[str]
    verifying_types: list[str] = ["a", "b"]
    types: dict[str, list[str]] = {}
    images: dict[str, str] = Field(default_factory=dict)

    @field_validator("images")
    @classmethod
    def _validate_images(cls, images: dict[str, str]) -> dict[str, str]:
        if any(not name.strip() or not image.strip() for name, image in images.items()):
            raise ValueError("[projects.images] keys and image references must be nonempty")
        return images


class MCPProxyConfig(BaseModel):
    """Settings for the MCP tool-call counting proxy."""

    max_tool_calls: int = 100


class AgentConfig(BaseModel):
    """A single agent entry (e.g. one [[agents]] block)."""

    name: str
    runs: int = 1
    models: list[str]
    args: dict[str, Any] = {}

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str) -> str:
        allowed = {"codex", "claude-code", "opencode"}
        if v not in allowed:
            raise ValueError(f"Unsupported agent '{v}'. Supported: {', '.join(sorted(allowed))}")
        return v


# ---------------------------------------------------------------------------
# Top-level config
# ---------------------------------------------------------------------------


class RunConfig(BaseModel):
    """Top-level pipeline configuration (maps 1-to-1 with the TOML file)."""

    output_dir: str = "output/agentrunner"
    prompt: str = ""
    projects: ProjectsConfig
    mcp_proxy: MCPProxyConfig = MCPProxyConfig()
    agents: list[AgentConfig]


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


def load_config(path: str | Path) -> RunConfig:
    """Load and validate a TOML configuration file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    return RunConfig(**dict(raw))
