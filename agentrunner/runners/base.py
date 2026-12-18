"""Abstract base runner and the Tester orchestrator."""

from __future__ import annotations

import json
import os
import select
import subprocess
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path

from loguru import logger

from agentrunner.manager.tool_call import MCPToolCallCounterManager
from agentrunner.mcp import MCPPortConfig
from agentrunner.utils import kill_process_tree, random_string

# Type alias: callback receives (line_text, stream_name).
OutputCallback = Callable[[str, str], None]


class AgentRunner(ABC):
    """Base class for all agent runners.

    Each concrete runner must implement:
      - set_env()          -- prepare workdir and logspace
      - cleanup()          -- remove temporary workdir
      - get_trajectory()   -- copy agent trajectory into logspace
      - run()              -- spawn the agent subprocess

    The subprocess returned by ``run()`` **must** use ``stdout=PIPE`` and
    ``stderr=PIPE`` so that the ``Tester`` can stream output in real-time.
    """

    def __init__(
        self,
        model: str,
        prompt: str,
        run_dir: str,
        project_label: str,
        mcp_port_configs: list[MCPPortConfig],
        *,
        api: str = "",
    ) -> None:
        self.model = model
        self.prompt = prompt
        self.run_dir = run_dir
        self.project_label = project_label
        self.mcp_port_configs = mcp_port_configs
        self.api = api

        # Populated by set_env()
        self.workdir: str = ""
        self.logspace: str = ""

    # ------------------------------------------------------------------
    # Helpers shared across runners
    # ------------------------------------------------------------------

    def _make_workdir(self, agent_name: str) -> str:
        """Create a unique temporary working directory under /tmp."""
        workdir = os.path.join(
            "/tmp",
            agent_name,
            self.project_label,
            self.model.replace("/", "-") + "_" + random_string(12),
        )
        os.makedirs(workdir, exist_ok=True)
        return workdir

    def _make_logspace(self, agent_name: str) -> str:
        """Create a logspace directory inside the run_dir.

        Layout: ``<run_dir>/<agent_name>/<project_label>/<model>/<index>/``
        """
        base = os.path.join(
            self.run_dir,
            agent_name,
            self.project_label,
            self.model.replace("/", "-"),
        )
        os.makedirs(base, exist_ok=True)
        existing = [int(d) for d in os.listdir(base) if d.isdigit()]
        index = max(existing) + 1 if existing else 0
        logspace = os.path.join(base, str(index))
        os.makedirs(logspace, exist_ok=True)
        return logspace

    def _write_run_meta(self) -> None:
        """Persist agent metadata alongside the logs."""
        meta = {
            "agent": self.__class__.__name__,
            "model": self.model,
            "api": self.api,
            "project_label": self.project_label,
            "workdir": self.workdir,
            "prompt": self.prompt,
        }
        meta_path = os.path.join(self.logspace, "meta.json")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

    # ------------------------------------------------------------------
    # Output formatting hook
    # ------------------------------------------------------------------

    def format_output_line(self, line: str, stream: str) -> str | None:
        """Transform a raw output line before it reaches the TUI callback.

        Override in subclasses for agent-specific formatting (e.g.
        Claude Code stream-json -> human-readable ANSI text).

        Returns a formatted string to display, or ``None`` to suppress the
        line from the live display.  The raw line is always written to the
        log file regardless.
        """
        return line

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def set_env(self) -> None: ...

    @abstractmethod
    def cleanup(self) -> None: ...

    @abstractmethod
    def get_trajectory(self) -> None: ...

    @abstractmethod
    def run(self) -> subprocess.Popen: ...


class Tester:
    """Orchestrates one (mcp_manager, agent_runner) pair.

    1. Starts the MCP proxy in a daemon thread.
    2. Launches the agent subprocess.
    3. Streams agent stdout/stderr in real-time, writing to log files and
       invoking an optional ``OutputCallback`` for live display.
    4. Monitors the agent; kills it if the proxy signals that the
       tool-call limit has been reached.
    5. Collects trajectory and cleans up.
    """

    def __init__(
        self,
        mcp_manager: MCPToolCallCounterManager,
        agent_runner: AgentRunner,
        output_callback: OutputCallback | None = None,
        shutdown_event: threading.Event | None = None,
    ) -> None:
        self.mcp_manager = mcp_manager
        self.agent_runner = agent_runner
        self.output_callback = output_callback
        self.shutdown_event = shutdown_event
        self.terminate_handler = threading.Event()
        # Share the output lock from the MCP proxy manager so that
        # stderr lines and proxy tool-call/result output are serialised.
        self._output_lock: threading.Lock = mcp_manager.output_lock

    def run(self) -> subprocess.Popen | None:
        # Check for shutdown before starting
        if self.shutdown_event and self.shutdown_event.is_set():
            logger.warning("Shutdown requested before starting agent. Aborting.")
            return None

        # Start proxy
        proxy_thread = threading.Thread(
            target=self.mcp_manager.run,
            args=(self.terminate_handler,),
            daemon=True,
        )
        proxy_thread.start()

        # Launch agent
        agent_process = self.agent_runner.run()

        terminated_by_manager = False
        terminated_by_shutdown = False
        try:
            self._stream_and_monitor(agent_process)
            if self.terminate_handler.is_set():
                terminated_by_manager = True
            if self.shutdown_event and self.shutdown_event.is_set():
                terminated_by_shutdown = True
            # Agent finished normally -- signal the proxy to stop
            self.terminate_handler.set()
        except KeyboardInterrupt:
            logger.warning("KeyboardInterrupt in Tester.run()")
            self.terminate_handler.set()
            if self.shutdown_event:
                self.shutdown_event.set()
            terminated_by_shutdown = True
            kill_process_tree(agent_process.pid)
        finally:
            # Write termination report
            report_path = os.path.join(self.agent_runner.logspace, "report.txt")
            with open(report_path, "w") as f:
                f.write(f"terminated_by_manager: {terminated_by_manager}\n")
                f.write(f"terminated_by_shutdown: {terminated_by_shutdown}\n")

            # Save stats
            stats = self.mcp_manager.counter.get_stats()
            stats_path = os.path.join(self.agent_runner.logspace, "tool_call_stats.json")
            with open(stats_path, "w") as f:
                json.dump(stats, f, indent=2)

            # Collect trajectory and clean up
            try:
                self.agent_runner.get_trajectory()
            except Exception as exc:
                logger.error(f"Failed to collect trajectory: {exc}")
            try:
                self.agent_runner.cleanup()
            except Exception as exc:
                logger.error(f"Cleanup error: {exc}")
            kill_process_tree(agent_process.pid)

        return agent_process

    # ------------------------------------------------------------------
    # Real-time streaming
    # ------------------------------------------------------------------

    def _stream_and_monitor(self, proc: subprocess.Popen) -> None:
        """Stream stdout/stderr from *proc* line-by-line while monitoring
        the terminate_handler.

        Writes raw output to ``agent_stdout.txt`` / ``agent_stderr.txt``
        in the logspace, and invokes the output callback with formatted
        lines for the TUI.
        """
        stdout_path = Path(self.agent_runner.logspace) / "agent_stdout.txt"
        stderr_path = Path(self.agent_runner.logspace) / "agent_stderr.txt"

        # If the process was spawned without PIPE, fall back to poll-only
        if proc.stdout is None:
            while proc.poll() is None:
                if self.terminate_handler.is_set() or (
                    self.shutdown_event and self.shutdown_event.is_set()
                ):
                    logger.info("Terminating agent process...")
                    kill_process_tree(proc.pid)
                    break
                time.sleep(0.5)
            return

        stdout_fd = proc.stdout.fileno()
        stderr_fd = proc.stderr.fileno() if proc.stderr else None

        fds_map: dict[int, str] = {stdout_fd: "stdout"}
        if stderr_fd is not None:
            fds_map[stderr_fd] = "stderr"

        with (
            stdout_path.open("w", encoding="utf-8") as fout,
            stderr_path.open("w", encoding="utf-8") as ferr,
        ):
            file_map = {stdout_fd: fout, stderr_fd: ferr} if stderr_fd else {stdout_fd: fout}
            open_fds = set(fds_map.keys())
            buffers: dict[int, str] = {fd: "" for fd in open_fds}

            while open_fds:
                # Check terminate signal or shutdown event
                if self.terminate_handler.is_set() or (
                    self.shutdown_event and self.shutdown_event.is_set()
                ):
                    logger.info("Terminating agent process due to signal...")
                    kill_process_tree(proc.pid)
                    break

                ready, _, _ = select.select(list(open_fds), [], [], 0.5)

                for fd in ready:
                    stream_name = fds_map[fd]
                    # Use os.read() instead of pipe.readline() to avoid
                    # blocking indefinitely on partial lines — readline()
                    # waits for '\n' and PEP 475 auto-retries it after a
                    # signal, making SIGINT unable to interrupt it.
                    data = os.read(fd, 8192)
                    if data:
                        text = data.decode("utf-8", errors="replace")
                        buffers[fd] += text
                        # Process all complete lines in the buffer
                        while "\n" in buffers[fd]:
                            line, buffers[fd] = buffers[fd].split("\n", 1)
                            # Write raw line to log file
                            fobj = file_map.get(fd)
                            if fobj:
                                fobj.write(line + "\n")
                                fobj.flush()
                            # Format and callback — acquire the output lock
                            # so that our lines don't interleave with the
                            # proxy's tool-call badge + result pairs.
                            if self.output_callback:
                                formatted = self.agent_runner.format_output_line(line, stream_name)
                                if formatted is not None:
                                    with self._output_lock:
                                        self.output_callback(formatted, stream_name)
                    else:
                        # EOF — flush any remaining partial line
                        remaining = buffers.pop(fd, "")
                        if remaining:
                            fobj = file_map.get(fd)
                            if fobj:
                                fobj.write(remaining + "\n")
                                fobj.flush()
                            if self.output_callback:
                                formatted = self.agent_runner.format_output_line(
                                    remaining, stream_name
                                )
                                if formatted is not None:
                                    with self._output_lock:
                                        self.output_callback(formatted, stream_name)
                        open_fds.discard(fd)

        # Wait for process to finish, but don't hang forever if shutdown requested
        try:
            timeout = (
                3
                if (self.shutdown_event and self.shutdown_event.is_set())
                or self.terminate_handler.is_set()
                else 30
            )
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            logger.warning("Agent process did not exit cleanly, force killing...")
            kill_process_tree(proc.pid)
