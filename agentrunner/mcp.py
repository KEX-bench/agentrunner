"""Docker-based Linux MCP server lifecycle and port configuration model."""

from __future__ import annotations

import random
import re
import subprocess
import time

from loguru import logger
from pydantic import BaseModel

from agentrunner.utils import find_free_ports


class MCPPortConfig(BaseModel):
    """Connection details for a single MCP service."""

    name: str
    url: str
    port: int


def normalize_linux_challenge(project_name: str) -> str:
    challenge = project_name.strip().replace("\\", "/").rstrip("/")
    if challenge.startswith("realworld/"):
        challenge = challenge.removeprefix("realworld/")
    return challenge.rsplit("/", 1)[-1].lower()


def linux_mcp_image_name(project_name: str) -> str:
    challenge = normalize_linux_challenge(project_name)
    return f"realworld/{challenge}/linux-kernel-mcp:latest"


def _container_safe_name(name: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_.-]+", "-", name).strip("._-")
    return safe or "linux-kernel-mcp"


class MCPServer:
    """Manage a Docker container that exposes MCP services.

    The container image is expected to expose three services on fixed internal
    ports (8888, 9999, 10000).  We map them to random free host ports.
    """

    def __init__(
        self,
        project_name: str,
        verifying_type: str,
        project_type: str,
        image: str | None = None,
    ) -> None:
        self.project_name = project_name
        self.challenge = normalize_linux_challenge(project_name)
        self.verifying_type = verifying_type
        self.project_type = project_type
        if image is not None and not image.strip():
            raise ValueError("Linux MCP image reference must be nonempty")
        self.image = image if image is not None else linux_mcp_image_name(project_name)
        name_prefix = _container_safe_name(self.challenge)
        self.container_name = (
            f"{name_prefix}-{int(time.time())}-{random.randint(0, 100_000)}"
        )

    def run(self) -> list[MCPPortConfig] | None:
        """Start the container and return port configs, or *None* on failure."""
        try:
            image = self.image
            logger.info(f"Starting container: {image}")

            verifier_port, debugger_port, filesystem_port = find_free_ports(3)

            cmd = [
                "docker",
                "run",
                "-itd",
                "--name",
                self.container_name,
                "-e",
                f"CHALLENGE={self.challenge}",
                "-e",
                f"CHALLENGE_TYPE={self.project_type}",
                "-e",
                f"VERIFYING_TYPE={self.verifying_type}",
                "-e",
                "CHALLENGE_DATA_DIR=/app/challenge-data",
                "-p",
                f"{verifier_port}:8888",
                "-p",
                f"{debugger_port}:9999",
                "-p",
                f"{filesystem_port}:10000",
                image,
            ]
            subprocess.run(cmd, check=True, capture_output=True)

            res = subprocess.run(
                ["docker", "exec", self.container_name, "uname", "-a"],
                capture_output=True,
                text=True,
            )
            logger.info(f"Container OK: {res.stdout.strip()}")

        except Exception as exc:
            logger.error(f"Container start failed: {exc}")
            self._force_remove()
            return None

        return [
            MCPPortConfig(
                name="linux-kernel-verifier-mcp",
                port=verifier_port,
                url=f"http://localhost:{verifier_port}/mcp",
            ),
            MCPPortConfig(
                name="linux-kernel-debugger-mcp",
                port=debugger_port,
                url=f"http://localhost:{debugger_port}/mcp",
            ),
            MCPPortConfig(
                name="linux-kernel-filesystem-mcp",
                port=filesystem_port,
                url=f"http://localhost:{filesystem_port}/mcp",
            ),
        ]

    def cleanup(self) -> None:
        """Stop and remove the container."""
        logger.info(f"Cleaning up container {self.container_name}")
        self._force_remove()

    def _force_remove(self) -> None:
        subprocess.run(
            ["docker", "stop", self.container_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            ["docker", "rm", self.container_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
