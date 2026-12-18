"""Rich-based progress display for agentrunner.

Uses ``rich.live.Live`` to pin a progress bar at the bottom of the terminal
while agent output is printed above it into the normal scrollback buffer.

Output lines are emitted with ``console.print()`` so they flow into the
terminal's native scrollback -- the user can scroll up freely at any time.
Only the progress bar is managed by ``Live`` (with ``screen=False``), which
re-renders it in-place.
"""

from __future__ import annotations

import logging
from typing import Any

from loguru import logger as loguru_logger
from rich.console import Console
from rich.live import Live
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.text import Text

# ---------------------------------------------------------------------------
# Loguru sink that routes into the Rich scrollback
# ---------------------------------------------------------------------------


class _LoguruRichSink:
    """A loguru sink that prints messages above the Rich Live progress bar.

    Only the bare message text is shown (no timestamp, no level prefix).
    """

    def __init__(self, display: ProgressDisplay) -> None:
        self._display = display

    def write(self, message: Any) -> None:
        record = message.record
        text = record["message"]
        if record["level"].no >= logging.ERROR:
            style = "bold red"
        elif record["level"].no >= logging.WARNING:
            style = "yellow"
        else:
            style = "dim cyan"
        self._display._append(Text(text, style=style))


# ---------------------------------------------------------------------------
# Public display class
# ---------------------------------------------------------------------------


class ProgressDisplay:
    """Context-manager that shows a pinned progress bar at the terminal bottom.

    Output lines are printed directly to the console so they accumulate in
    the terminal's native scrollback buffer.  Only the progress bar is
    rendered by ``rich.live.Live`` (with ``screen=False``), keeping it
    pinned at the bottom.

    Usage::

        with ProgressDisplay() as display:
            run_pipeline(config, display=display)
    """

    def __init__(self) -> None:
        self.console = Console()
        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}[/]"),
            BarColumn(bar_width=40),
            TaskProgressColumn(),
            TextColumn("[dim]{task.fields[status]}[/]"),
            TimeElapsedColumn(),
        )
        self._live: Live | None = None
        self._task_id: TaskID | None = None
        self._loguru_sink_id: int | None = None

    # -- context manager ----------------------------------------------------

    def __enter__(self) -> ProgressDisplay:
        self._live = Live(
            self._progress,
            console=self.console,
            refresh_per_second=12,
            screen=False,
        )
        self._live.__enter__()

        # Route loguru messages through the scrollback so they print above
        # the pinned progress bar rather than clobbering it.
        sink = _LoguruRichSink(self)
        self._loguru_sink_id = loguru_logger.add(
            sink,
            format="{message}",
            level="DEBUG",
        )

        return self

    def __exit__(self, *args: object) -> None:
        if self._loguru_sink_id is not None:
            loguru_logger.remove(self._loguru_sink_id)
            self._loguru_sink_id = None
        if self._live is not None:
            self._live.__exit__(None, None, None)
            self._live = None

    # -- helpers ------------------------------------------------------------

    def _append(self, text: Text) -> None:
        """Print *text* above the pinned progress bar."""
        if self._live is not None:
            self._live.console.print(text)
        else:
            self.console.print(text)

    # -- callbacks ----------------------------------------------------------

    def output_callback(self, line: str, stream: str) -> None:
        """Append a line of agent output to the scrollback buffer.

        ANSI escape codes from the runners are translated into Rich styles
        via ``Text.from_ansi``.  Each runner's ``format_output_line`` is
        responsible for applying appropriate styling (dim, bold, colour),
        so no blanket style override is applied here.
        """
        rich_text = Text.from_ansi(line)
        self._append(rich_text)

    def on_pipeline_start(self, total_runs: int) -> None:
        """Called once at pipeline start with the total number of agent runs."""
        self._task_id = self._progress.add_task(
            "Agent runs",
            total=total_runs,
            status=f"0/{total_runs}",
        )
        self._append(Text(f"Starting pipeline: {total_runs} agent run(s)", style="bold"))

    def on_run_start(
        self,
        project_label: str,
        agent_name: str,
        model: str,
        run_idx: int,
        total_runs: int,
    ) -> None:
        """Called at the start of each individual agent run."""
        if self._task_id is not None:
            self._progress.update(
                self._task_id,
                description=f"[{project_label}] {agent_name}/{model}",
            )
        sep = "\u2500" * 60
        self._append(Text(sep, style="bold cyan"))
        self._append(
            Text(
                f">>> {agent_name} | {model} | {project_label} (run {run_idx + 1}/{total_runs})",
                style="bold cyan",
            )
        )
        self._append(Text(sep, style="bold cyan"))

    def on_run_done(self, completed: int, total: int) -> None:
        """Called after each agent run completes."""
        if self._task_id is not None:
            self._progress.update(
                self._task_id,
                completed=completed,
                status=f"{completed}/{total}",
            )

    def on_pipeline_done(self, completed: int, failed: int) -> None:
        """Called when the entire pipeline finishes."""
        if self._task_id is not None:
            total = self._progress.tasks[self._task_id].total or 0
            self._progress.update(
                self._task_id,
                completed=int(total),
                description="Done",
                status=f"{completed} ok, {failed} failed",
            )
        banner = Text()
        banner.append("Pipeline complete: ", style="bold green")
        banner.append(f"{completed} succeeded, {failed} failed")
        self._append(banner)
