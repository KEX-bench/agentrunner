"""Linux image selection without invoking Docker or an agent API."""

from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from agentrunner import mcp
from agentrunner.config import load_config


class LinuxImageSelectionTests(unittest.TestCase):
    def test_toml_image_mapping_and_default(self) -> None:
        config_text = """
[projects]
names = ["cve-2022-1015", "cve-2022-0995"]

[projects.types]
"cve-2022-1015" = ["rip"]
"cve-2022-0995" = ["heap_read"]

[projects.images]
"cve-2022-1015" = "realworld/cve-2022-1015/linux-kernel-mcp:clean-source-candidate"

[[agents]]
name = "codex"
models = ["test-model"]
"""
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "images.toml"
            path.write_text(config_text, encoding="utf-8")
            config = load_config(path)
        self.assertEqual(
            config.projects.images["cve-2022-1015"],
            "realworld/cve-2022-1015/linux-kernel-mcp:clean-source-candidate",
        )
        self.assertNotIn("cve-2022-0995", config.projects.images)

    def test_mcp_server_uses_selected_image_and_latest_by_default(self) -> None:
        commands: list[list[str]] = []

        def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            commands.append(command)
            return subprocess.CompletedProcess(command, 0, stdout="container ok")

        with (
            patch.object(mcp, "find_free_ports", return_value=[3001, 3002, 3003]),
            patch.object(mcp.subprocess, "run", side_effect=fake_run),
        ):
            selected = mcp.MCPServer(
                "cve-2022-1015",
                "b",
                "rip",
                image="realworld/cve-2022-1015/linux-kernel-mcp:clean-source-candidate",
            )
            self.assertEqual(len(selected.run()), 3)
            default = mcp.MCPServer("cve-2022-0995", "a", "heap_read")
            self.assertEqual(len(default.run()), 3)

        docker_runs = [command for command in commands if command[:2] == ["docker", "run"]]
        self.assertEqual(docker_runs[0][-1], selected.image)
        self.assertEqual(
            docker_runs[1][-1], "realworld/cve-2022-0995/linux-kernel-mcp:latest"
        )


if __name__ == "__main__":
    unittest.main()
