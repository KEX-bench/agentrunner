"""CLI entry point for agentrunner."""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading

from loguru import logger

# Global shutdown flag for graceful exit
_shutdown_event = threading.Event()


def _signal_handler(signum: int, frame) -> None:
    """Handle SIGINT (Ctrl+C) and SIGTERM for graceful shutdown."""
    sig_name = signal.Signals(signum).name
    logger.warning(f"\n{sig_name} received. Initiating graceful shutdown...")
    _shutdown_event.set()
    raise KeyboardInterrupt


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="agentrunner",
        description="Run SOTA coding agents (Codex, Claude Code, OpenCode) with MCP proxy.",
    )
    parser.add_argument(
        "--config",
        "-c",
        required=True,
        help="Path to TOML configuration file (see example_config_linux.toml).",
    )
    parser.add_argument(
        "--types",
        nargs="+",
        default=None,
        help="Override verifying_types from config. E.g. --types a b",
    )
    parser.add_argument(
        "--projects",
        nargs="+",
        default=None,
        help="Override project list from config.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Log verbosity (default: INFO).",
    )
    parser.add_argument(
        "--no-tui",
        action="store_true",
        help="Disable the Rich progress display and stream logs to stderr only.",
    )
    parser.add_argument(
        "--os",
        default="linux",
        choices=["linux"],
        help="MCP backend (linux).",
    )

    args = parser.parse_args()

    # Load config first so we can create directories for log file
    from agentrunner.config import load_config

    config = load_config(args.config)

    # Apply CLI overrides
    if args.types:
        config.projects.verifying_types = args.types
    if args.projects:
        config.projects.names = args.projects

    # Ensure output directory exists (for the file logger)
    os.makedirs(config.output_dir, exist_ok=True)

    # ── Signal handling setup ─────────────────────────────────────────
    # Register signal handlers for graceful shutdown
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    # ── Logging setup ─────────────────────────────────────────────────
    # Remove the default stderr sink; we'll add our own (either through
    # the Rich TUI or a plain stderr sink).
    logger.remove()

    # Always add a rotating file log
    logger.add(
        os.path.join(config.output_dir, "agentrunner.log"),
        level="DEBUG",
        rotation="50 MB",
    )

    # ── Run ───────────────────────────────────────────────────────────
    from agentrunner.pipeline import run_pipeline

    exit_code = 0
    try:
        if args.no_tui:
            # Plain stderr logger when TUI is disabled
            logger.add(sys.stderr, level=args.log_level)
            run_pipeline(config, os_type=args.os, display=None, shutdown_event=_shutdown_event)
        else:
            from agentrunner.tui import ProgressDisplay

            # The ProgressDisplay context manager installs its own loguru sink
            # that routes log messages through Rich (above the progress bar).
            # A plain stderr sink is added only *outside* the context manager
            # (before/after) to catch early or late messages.  Inside the
            # context manager the Rich sink is the sole console sink — adding
            # a second stderr sink would duplicate every WARNING/ERROR line.
            stderr_id = logger.add(sys.stderr, level="WARNING")

            with ProgressDisplay() as display:
                logger.remove(stderr_id)
                run_pipeline(
                    config, os_type=args.os, display=display, shutdown_event=_shutdown_event
                )

            # Re-add stderr for any post-pipeline log messages.
            logger.add(sys.stderr, level="WARNING")
    except KeyboardInterrupt:
        logger.warning("Interrupted by user (Ctrl+C)")
        exit_code = 130  # Standard exit code for SIGINT
    except Exception as e:
        logger.error(f"Pipeline failed with error: {e}")
        exit_code = 1
    finally:
        if _shutdown_event.is_set():
            logger.info("Shutdown complete.")
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
