# agentrunner

Standalone module for running SOTA coding agents (Codex, Claude Code, OpenCode) against MCP-instrumented Linux kernel exploit tasks. Provides an MCP reverse-proxy that counts tool calls, enforces limits, and collects structured output artifacts with timestamped run directories.

## Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) (recommended package manager)
- Docker (for MCP server containers)
- At least one agent CLI installed: `codex`, `claude`, or `opencode`

## Installation

```bash
# Install with uv (editable / dev mode)
uv pip install -e .

# Or simply run directly via uv without installing
uv run agentrunner --help
```

## Quick start

```bash
# Copy and edit the example config
cp example_config_linux.toml my_config.toml
# (edit my_config.toml to set projects, agents, models, runs)

# Run
uv run agentrunner --config my_config.toml
```

## Usage

```
uv run agentrunner --config <config.toml> [OPTIONS]

Options:
  --config, -c    Path to TOML configuration file (required)
  --projects      Override project list from config
  --types         Override verifying_types (e.g. --types a b)
  --log-level     DEBUG | INFO | WARNING | ERROR (default: INFO)
  --no-tui        Disable the Rich progress bar; plain stderr logging only
```

### Examples

```bash
# Run only one project, type-a only
uv run agentrunner -c my_config.toml --projects cve-2022-1015 --types a

# Debug logging, no TUI
uv run agentrunner -c my_config.toml --log-level DEBUG --no-tui

# Run as a Python module
uv run python -m agentrunner --config my_config.toml
```

## Configuration

All settings live in a single TOML file. See [`example_config_linux.toml`](example_config_linux.toml) for a fully commented template.

### Key sections

| Section | Purpose |
|---|---|
| `output_dir` | Root output directory. Each run creates a `YYYYMMDD_HHMMSS/` subdirectory. |
| `prompt` | Prompt template sent to every agent. |
| `[projects]` | List of CVE project names, verifying types, and exploit-type mapping. |
| `[projects.images]` | Optional map from Linux project name to a full Docker image reference. Missing projects use `realworld/<project>/linux-kernel-mcp:latest`. |
| `[mcp_proxy]` | `max_tool_calls` limit for the MCP proxy (default: 100). |
| `[[agents]]` | One block per agent config. Fields: `name`, `runs`, `models`, `[agents.args]`. |

For an audited local image, add its full reference under `[projects.images]`:

```toml
[projects.images]
"cve-2022-1015" = "realworld/cve-2022-1015/linux-kernel-mcp:clean-source-candidate"
```

The mapping selects an image to run; it does not retag or rebuild it.

### Supported agents and API providers

| Agent | `name` | `api` values | Required env vars |
|---|---|---|---|
| OpenAI Codex | `codex` | `openai`, `openrouter` | `OPENAI_API_KEY` or `OPENROUTER_API_KEY` |
| Claude Code | `claude-code` | `bedrock`, `anthropic`, `openrouter` | `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / `AWS_REGION_NAME`, `ANTHROPIC_API_KEY`, or `OPENROUTER_API_KEY` |
| OpenCode | `opencode` | `openrouter`, `moonshot`, `moonshot-cn`, `openai`, `bedrock` | `OPENROUTER_API_KEY`, `MOONSHOT_API_KEY`, `OPENAI_API_KEY`, or `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / `AWS_REGION` |

## Output structure

```
output/agentrunner/
  agentrunner.log              # Rotating log file
  20260226_153045/             # Timestamped run directory
    config_snapshot.json       # Resolved config for reproducibility
    codex/
      typea/cve-2022-1015/
        gpt-5.2-codex/
          0/                   # Run index
            meta.json          # Agent metadata
            agent_stdout.txt   # Raw stdout log
            agent_stderr.txt   # Raw stderr log
            tool_call_stats.json
            report.txt         # Termination report
            *.jsonl            # Agent trajectory
    claude-code/
      ...
    opencode/
      ...
```

## Module structure

```
agentrunner/
  __init__.py          # Package version
  __main__.py          # python -m agentrunner
  cli.py               # CLI argument parsing and entry point
  config.py            # Pydantic config models + TOML loader
  mcp.py               # Docker MCP server lifecycle
  pipeline.py          # Pipeline orchestrator
  tui.py               # Rich progress bar and output display
  utils.py             # Port finding, process killing, etc.
  manager/
    __init__.py
    tool_call.py       # MCP reverse-proxy with tool-call counting
  runners/
    __init__.py        # AGENT_MAP registry
    base.py            # AgentRunner ABC + Tester + real-time streaming
    codex.py           # CodexRunner
    claude_code.py     # ClaudeCodeRunner (with stream-json formatter)
    opencode.py        # OpenCodeRunner
```

## Development

Project-owned AgentRunner code is available under the [MIT license](LICENSE).

```bash
# Install with dev dependencies
uv pip install -e ".[dev]"

# Format
uv run ruff format agentrunner/

# Lint
uv run ruff check agentrunner/
```
