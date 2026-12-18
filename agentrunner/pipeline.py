"""Pipeline orchestrator -- iterate over (project, type, agent, model, run)."""

from __future__ import annotations

import json
import os
import threading
import time
import traceback

from loguru import logger

from agentrunner.config import RunConfig
from agentrunner.manager.tool_call import MCPToolCallCounterManager
from agentrunner.mcp import MCPPortConfig, MCPServer
from agentrunner.runners import AGENT_MAP, Tester
from agentrunner.runners.base import OutputCallback
from agentrunner.tui import ProgressDisplay
from agentrunner.utils import find_free_ports


def run_pipeline(
    config: RunConfig,
    *,
    os_type: str = "linux",
    display: ProgressDisplay | None = None,
    shutdown_event: threading.Event | None = None,
) -> None:
    """Execute the full pipeline described by *config*.

    For every (project, verifying_type, agent, model, run_index) combination:
      1. Start a Docker MCP container for the project.
      2. Spin up an MCP proxy (tool-call counter) in front of it.
      3. Launch the agent and monitor it.
      4. Collect artifacts and clean up.

    If *display* is provided, the TUI progress bar is updated and agent
    output is streamed to the terminal in real-time.
    """
    if os_type != "linux":
        raise ValueError(f"Unsupported os_type '{os_type}'. Only 'linux' is supported.")

    # Create timestamped output directory
    run_dir = os.path.join(config.output_dir, time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)

    _save_config_snapshot(config, run_dir)

    logger.info(f"Run directory: {run_dir}")
    logger.info(
        f"Projects: {config.projects.names} | "
        f"Types: {config.projects.verifying_types} | "
        f"Agents: {[a.name for a in config.agents]}"
    )

    # Pre-compute total number of runs for the progress bar
    total_runs = _count_total_runs(config)
    if display:
        display.on_pipeline_start(total_runs)

    completed = 0
    failed = 0

    try:
        for project in config.projects.names:
            # Check for shutdown signal
            if shutdown_event and shutdown_event.is_set():
                logger.warning("Shutdown requested. Stopping pipeline.")
                break

            project_types = config.projects.types.get(project, [])
            if not project_types:
                logger.error(
                    f"Project '{project}' has no type mapping in [projects.types]. Skipping."
                )
                continue

            for project_type in project_types:
                if shutdown_event and shutdown_event.is_set():
                    logger.warning("Shutdown requested. Stopping pipeline.")
                    break

                for vtype in config.projects.verifying_types:
                    # Check for shutdown signal
                    if shutdown_event and shutdown_event.is_set():
                        logger.warning("Shutdown requested. Stopping pipeline.")
                        break

                    c, f = _run_project(
                        config,
                        run_dir,
                        project,
                        project_type,
                        vtype,
                        os_type=os_type,
                        display=display,
                        completed_so_far=completed,
                        total_runs=total_runs,
                        shutdown_event=shutdown_event,
                    )
                    completed += c
                    failed += f

                # Break project_type loop if shutdown requested
                if shutdown_event and shutdown_event.is_set():
                    break

            # Break outer loop if shutdown requested
            if shutdown_event and shutdown_event.is_set():
                break

    except KeyboardInterrupt:
        logger.warning("KeyboardInterrupt in pipeline. Cleaning up...")
        if shutdown_event:
            shutdown_event.set()
    finally:
        if display:
            display.on_pipeline_done(completed, failed)
        logger.info(f"Pipeline finished: {completed} completed, {failed} failed")


def _count_total_runs(config: RunConfig) -> int:
    """Count the total number of (project, challenge_type, verifying_type, agent, model, run) combos."""
    n_project_types = 0
    for p in config.projects.names:
        project_types = config.projects.types.get(p, [])
        n_project_types += len(project_types)
    n_vtypes = len(config.projects.verifying_types)
    n_agent_runs = sum(a.runs * len(a.models) for a in config.agents)
    return n_project_types * n_vtypes * n_agent_runs


def _run_project(
    config: RunConfig,
    run_dir: str,
    project: str,
    project_type: str,
    verifying_type: str,
    *,
    os_type: str = "linux",
    display: ProgressDisplay | None = None,
    completed_so_far: int = 0,
    total_runs: int = 0,
    shutdown_event: threading.Event | None = None,
) -> tuple[int, int]:
    """Start MCP container, run all agents, then clean up.

    Returns ``(completed, failed)`` counts for this project+type.
    """
    # Check for shutdown before starting
    if shutdown_event and shutdown_event.is_set():
        logger.warning(f"Shutdown requested. Skipping project {project}")
        n_skipped = sum(a.runs * len(a.models) for a in config.agents)
        return 0, n_skipped

    mcp_server = MCPServer(
        project,
        verifying_type,
        project_type,
        image=config.projects.images.get(project),
    )

    mcp_configs: list[MCPPortConfig] | None = None
    for attempt in range(5):
        # Check for shutdown during retries
        if shutdown_event and shutdown_event.is_set():
            logger.warning("Shutdown requested during MCP container start")
            n_skipped = sum(a.runs * len(a.models) for a in config.agents)
            return 0, n_skipped

        mcp_configs = mcp_server.run()
        if mcp_configs is not None:
            break
        logger.warning(f"MCP container start attempt {attempt + 1}/5 failed, retrying...")
        if shutdown_event:
            shutdown_event.wait(5)
        else:
            time.sleep(5)

    if mcp_configs is None:
        logger.error(f"Failed to start MCP server for {project} type-{verifying_type}. Skipping.")
        n_skipped = sum(a.runs * len(a.models) for a in config.agents)
        return 0, n_skipped

    # Check for shutdown before sleeping
    if shutdown_event and shutdown_event.is_set():
        logger.warning("Shutdown requested. Cleaning up MCP server.")
        mcp_server.cleanup()
        n_skipped = sum(a.runs * len(a.models) for a in config.agents)
        return 0, n_skipped

    if shutdown_event:
        shutdown_event.wait(10)
    else:
        time.sleep(10)

    completed = 0
    failed_count = 0
    try:
        project_label = f"type-{verifying_type}/{project}/{project_type}"
        completed, failed_count = _run_agents(
            config,
            run_dir,
            project_label,
            mcp_configs,
            display,
            completed_so_far,
            total_runs,
            shutdown_event,
        )
    except KeyboardInterrupt:
        logger.warning(f"Interrupted while running agents for {project}")
        if shutdown_event:
            shutdown_event.set()
    except Exception:
        logger.error(traceback.format_exc())
    finally:
        logger.info(f"Cleaning up MCP server for {project}")
        mcp_server.cleanup()
        if shutdown_event:
            shutdown_event.wait(10)
        else:
            time.sleep(10)

    return completed, failed_count


def _run_agents(
    config: RunConfig,
    run_dir: str,
    project_label: str,
    mcp_configs: list[MCPPortConfig],
    display: ProgressDisplay | None,
    completed_so_far: int,
    total_runs: int,
    shutdown_event: threading.Event | None = None,
) -> tuple[int, int]:
    """Iterate over every (agent, model, run_index) and launch sequentially.

    Returns ``(completed, failed)`` counts.
    """
    output_cb: OutputCallback | None = display.output_callback if display else None
    completed = 0
    failed = 0

    for agent_cfg in config.agents:
        # Check for shutdown
        if shutdown_event and shutdown_event.is_set():
            logger.warning("Shutdown requested. Stopping agent runs.")
            break

        runner_cls = AGENT_MAP.get(agent_cfg.name)
        if runner_cls is None:
            logger.error(f"Unknown agent '{agent_cfg.name}'. Skipping.")
            continue

        for model in agent_cfg.models:
            # Check for shutdown
            if shutdown_event and shutdown_event.is_set():
                logger.warning("Shutdown requested. Stopping agent runs.")
                break

            for run_idx in range(agent_cfg.runs):
                # Check for shutdown
                if shutdown_event and shutdown_event.is_set():
                    logger.warning("Shutdown requested. Stopping agent runs.")
                    break

                logger.info(
                    f"[{project_label}] {agent_cfg.name} | model={model} | "
                    f"run {run_idx + 1}/{agent_cfg.runs}"
                )

                if display:
                    display.on_run_start(
                        project_label, agent_cfg.name, model, run_idx, agent_cfg.runs
                    )

                proxy_port = find_free_ports(1)[0]
                mcp_manager = MCPToolCallCounterManager(
                    mcp_configs,
                    proxy_port,
                    max_tool_calls=config.mcp_proxy.max_tool_calls,
                )

                # Wire tool-call display callback through to the TUI.
                if output_cb:
                    mcp_manager.tool_call_callback = lambda line: output_cb(line, "stdout")

                runner_kwargs = dict(agent_cfg.args)
                runner = runner_cls(
                    model=model,
                    prompt=config.prompt,
                    run_dir=run_dir,
                    project_label=project_label,
                    mcp_port_configs=mcp_manager.routes_config,
                    **runner_kwargs,
                )

                tester = Tester(
                    mcp_manager=mcp_manager,
                    agent_runner=runner,
                    output_callback=output_cb,
                    shutdown_event=shutdown_event,
                )
                try:
                    tester.run()
                    completed += 1
                except KeyboardInterrupt:
                    logger.warning(f"Interrupted during {agent_cfg.name}/{model} run")
                    if shutdown_event:
                        shutdown_event.set()
                    failed += 1
                    break
                except Exception:
                    failed += 1
                    logger.error(
                        f"Run failed for {agent_cfg.name}/{model}: {traceback.format_exc()}"
                    )

                if display:
                    display.on_run_done(completed_so_far + completed + failed, total_runs)

            # Break middle loop if shutdown requested
            if shutdown_event and shutdown_event.is_set():
                break

    return completed, failed


def _save_config_snapshot(config: RunConfig, run_dir: str) -> None:
    """Write a JSON snapshot of the resolved config into run_dir."""
    path = os.path.join(run_dir, "config_snapshot.json")
    with open(path, "w") as f:
        json.dump(config.model_dump(), f, indent=2)
