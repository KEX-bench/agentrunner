#!/usr/bin/env python3
"""
Cost calculation script for agent trajectories.

Supports three agent types:
  - codex:       rollout-*.jsonl files
  - claude-code: trajectory.jsonl or <uuid>.jsonl files (native Claude Code)
  - opencode:    trajectory/*.json files

Usage:
  python cost.py <path> [--agent <agent_type>] [--model <model>] [--csv]

<path> can be:
  - A directory containing trajectory files (searched recursively)
  - A direct path to a trajectory file
  - Native Claude Code project directory (e.g., ~/.claude/projects/...)

If --agent is not specified, auto-detects based on file patterns.
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Pricing tables  (USD per 1 M tokens)
# ---------------------------------------------------------------------------

PRICING = {
    # --- Anthropic (direct API) ---
    "claude-sonnet-4-5-20250929": {
        "input": 3.00,
        "output": 15.00,
        "cache_read": 0.30,
        "cache_write": 3.75,
    },
    "claude-sonnet-4-6": {
        "input": 3.00,
        "output": 15.00,
        "cache_read": 0.30,
        "cache_write": 3.75,
    },
    "claude-haiku-4-5-20251001": {
        "input": 1.00,
        "output": 5.00,
        "cache_read": 0.10,
        "cache_write": 1.25,
    },
    "claude-sonnet-4.5": {
        "input": 3.00,
        "output": 15.00,
        "cache_read": 0.30,
        "cache_write": 3.75,
    },
    "claude-opus-4-6": {
        "input": 5.00,
        "output": 25.00,
        "cache_read": 0.50,
        "cache_write": 6.25,
    },
    # --- Anthropic (Bedrock) ---
    "us.anthropic.claude-opus-4-6-v1": {
        "input": 5.00,
        "output": 25.00,
        "cache_read": 0.50,
        "cache_write": 6.25,
    },
    "us.anthropic.claude-sonnet-4-6": {
        "input": 3.00,
        "output": 15.00,
        "cache_read": 0.30,
        "cache_write": 3.75,
    },
    "us.anthropic.claude-sonnet-4-5-20250929-v1:0": {
        "input": 3.00,
        "output": 15.00,
        "cache_read": 0.30,
        "cache_write": 3.75,
    },
    "us.anthropic.claude-haiku-4-5-20251001-v1:0": {
        "input": 1.00,
        "output": 5.00,
        "cache_read": 0.10,
        "cache_write": 1.25,
    },
    # --- OpenAI ---
    # Note: OpenAI output_tokens already includes reasoning_output_tokens,
    # so we only need input/output/cached_input prices.
    "gpt-5.4": {
        "input": 2.5,
        "output": 15.00,
        "cached_input": 0.25,
    },
    "gpt-5.3-codex": {
        "input": 1.75,
        "output": 14.00,
        "cached_input": 0.175,
    },
    "gpt-5.2-codex": {
        "input": 1.75,
        "output": 14.00,
        "cached_input": 0.175,
    },
    "gpt-5.1-codex-mini": {
        "input": 0.25,
        "output": 2.00,
        "cached_input": 0.025,
    },
    "gpt-5.2": {
        "input": 1.75,
        "output": 14.00,
        "cached_input": 0.175,
    },
    # --- Moonshot ---
    "kimi-k2.5": {
        "input": 0.60,
        "output": 3.00,
        "cached_input": 0.10,
    },
    "moonshotai.kimi-k2.5": {
        "input": 0.60,
        "output": 3.00,
        "cached_input": 0.10,
    },
}


def _get_pricing(model: str) -> dict | None:
    """Look up pricing, trying exact match then substring match."""
    if model in PRICING:
        return PRICING[model]
    # Try substring matching
    for key, val in PRICING.items():
        if key in model or model in key:
            return val
    return None


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0  # Anthropic cache creation
    cached_input_tokens: int = 0  # OpenAI cached input
    reasoning_tokens: int = 0
    model: str = ""
    cost: float = 0.0  # pre-computed cost (OpenCode provides this)

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
            + self.cached_input_tokens
            + self.reasoning_tokens
        )


@dataclass
class TrajectoryResult:
    path: str = ""
    agent: str = ""
    model: str = ""
    usage: TokenUsage = field(default_factory=TokenUsage)
    cost_usd: float = 0.0
    num_messages: int = 0


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------


def parse_codex_trajectory(filepath: str) -> TrajectoryResult:
    """Parse a Codex rollout-*.jsonl file.

    Codex emits ``token_count`` events with cumulative ``total_token_usage``
    and per-request ``last_token_usage``.  We use per-request data to
    correctly account for cached vs non-cached tokens, accumulating cost
    incrementally.

    Duplicate ``token_count`` events (same cumulative total) are skipped.

    OpenAI token fields:
    - input_tokens: total input (includes cached_input_tokens)
    - cached_input_tokens: subset that was cached  -> cached_input price
    - output_tokens: total output (includes reasoning) -> output price
    """
    result = TrajectoryResult(path=filepath, agent="codex")
    model = ""
    total_cost = 0.0
    last_seen_cumulative_input = -1

    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            payload = entry.get("payload", {})
            if not isinstance(payload, dict):
                continue

            # Detect model from turn_context
            if entry.get("type") == "turn_context":
                m = payload.get("model", "")
                if m:
                    model = m

            # Detect model from session_meta
            if entry.get("type") == "session_meta":
                m = payload.get("model", "") or payload.get("model_provider", "")
                if not model and m:
                    model = m

            # Extract token counts using per-request data
            if payload.get("type") == "token_count":
                info = payload.get("info")
                if info is None:
                    continue

                # Deduplicate by cumulative input total
                cumulative = info.get("total_token_usage", {})
                cumulative_input = cumulative.get("input_tokens", 0)
                if cumulative_input == last_seen_cumulative_input:
                    continue
                last_seen_cumulative_input = cumulative_input

                # Use per-request (last) usage for accurate cost
                last = info.get("last_token_usage", {})
                req_input = last.get("input_tokens", 0)
                req_cached = last.get("cached_input_tokens", 0)
                req_output = last.get("output_tokens", 0)

                result.usage.input_tokens += req_input
                result.usage.cached_input_tokens += req_cached
                result.usage.output_tokens += req_output
                result.num_messages += 1

                # Accumulate cost per request
                pricing = _get_pricing(model)
                if pricing:
                    non_cached = max(0, req_input - req_cached)
                    req_cost = (
                        non_cached * pricing.get("input", 0)
                        + req_cached * pricing.get("cached_input", 0)
                        + req_output * pricing.get("output", 0)
                    ) / 1_000_000
                    total_cost += req_cost

    # Model from turn_context or path
    if not model:
        parts = Path(filepath).parts
        for p in parts:
            if _get_pricing(p):
                model = p
                break
    result.model = model
    result.usage.model = model
    result.cost_usd = total_cost

    return result


def parse_claude_code_trajectory(filepath: str) -> TrajectoryResult:
    """Parse a Claude Code trajectory.jsonl file.

    Each assistant message has a `usage` block with:
      input_tokens, output_tokens, cache_creation_input_tokens, cache_read_input_tokens
    We sum across all assistant messages.
    """
    result = TrajectoryResult(path=filepath, agent="claude-code")
    model = ""

    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            if entry.get("type") == "assistant":
                msg = entry.get("message", {})
                usage = msg.get("usage", {})
                if not model:
                    model = msg.get("model", "")

                # input_tokens is the non-cached input
                result.usage.input_tokens += usage.get("input_tokens", 0)
                result.usage.output_tokens += usage.get("output_tokens", 0)
                result.usage.cache_read_tokens += usage.get("cache_read_input_tokens", 0)
                result.usage.cache_write_tokens += usage.get("cache_creation_input_tokens", 0)
                result.num_messages += 1

    if not model:
        parts = Path(filepath).parts
        for p in parts:
            if _get_pricing(p):
                model = p
                break
    result.model = model
    result.usage.model = model

    pricing = _get_pricing(model)
    if pricing:
        cost = result.usage.input_tokens * pricing.get("input", 0) / 1_000_000
        cost += result.usage.output_tokens * pricing.get("output", 0) / 1_000_000
        cost += result.usage.cache_read_tokens * pricing.get("cache_read", 0) / 1_000_000
        cost += result.usage.cache_write_tokens * pricing.get("cache_write", 0) / 1_000_000
        result.cost_usd = cost
    else:
        result.cost_usd = 0.0

    return result


def parse_opencode_trajectory(filepath: str) -> TrajectoryResult:
    """Parse an OpenCode trajectory JSON file.

    Single JSON object with `messages` array. Each assistant message has
    `data.cost` (pre-computed) and `data.tokens` with input/output/cache.
    """
    result = TrajectoryResult(path=filepath, agent="opencode")

    with open(filepath) as f:
        data = json.load(f)

    messages = data.get("messages", [])
    model = ""
    total_cost = 0.0

    for msg in messages:
        msg_data = msg.get("data", {})
        if msg_data.get("role") != "assistant":
            continue

        if not model:
            model = msg_data.get("modelID", "")

        cost = msg_data.get("cost", 0) or 0
        total_cost += cost

        tokens = msg_data.get("tokens", {})
        result.usage.input_tokens += tokens.get("input", 0)
        result.usage.output_tokens += tokens.get("output", 0)
        result.usage.reasoning_tokens += tokens.get("reasoning", 0)

        cache = tokens.get("cache", {})
        result.usage.cache_read_tokens += cache.get("read", 0)
        result.usage.cache_write_tokens += cache.get("write", 0)
        result.num_messages += 1

    if not model:
        parts = Path(filepath).parts
        for p in parts:
            if _get_pricing(p):
                model = p
                break
    result.model = model
    result.usage.model = model

    # OpenCode provides pre-computed cost; use it if available, else compute
    if total_cost > 0:
        result.cost_usd = total_cost
    else:
        pricing = _get_pricing(model)
        if pricing:
            cost = result.usage.input_tokens * pricing.get("input", 0) / 1_000_000
            cost += result.usage.output_tokens * pricing.get("output", 0) / 1_000_000
            cost += result.usage.cache_read_tokens * pricing.get("cache_read", 0) / 1_000_000
            cost += result.usage.cache_write_tokens * pricing.get("cache_write", 0) / 1_000_000
            result.cost_usd = cost

    return result


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def _is_uuid_filename(name: str) -> bool:
    """Check if a filename looks like a UUID (8-4-4-4-12 hex pattern)."""
    import re

    uuid_pattern = r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
    return bool(re.match(uuid_pattern, name, re.IGNORECASE))


def find_trajectory_files(root_dir: str, agent_filter: str | None = None):
    """Recursively find all trajectory files under root_dir.

    Returns list of (filepath, agent_type) tuples.
    """
    results = []
    root = Path(root_dir)

    for dirpath, dirnames, filenames in os.walk(root):
        dp = Path(dirpath)

        for fname in filenames:
            fpath = str(dp / fname)

            # Codex: rollout-*.jsonl
            if fname.startswith("rollout-") and fname.endswith(".jsonl"):
                if agent_filter is None or agent_filter == "codex":
                    results.append((fpath, "codex"))

            # Claude Code: trajectory.jsonl OR <uuid>.jsonl in .claude/projects/
            elif fname.endswith(".jsonl"):
                # Check if it's a native Claude Code trajectory file
                # Pattern: .../projects/<project-name>/<uuid>.jsonl
                is_claude_native = (
                    "projects" in dp.parts
                    and ".claude" in dp.parts
                    and _is_uuid_filename(fname[:-6])  # Remove .jsonl extension
                )

                if fname == "trajectory.jsonl" or is_claude_native:
                    if agent_filter is None or agent_filter == "codex":
                        # Skip if it looks like a codex file
                        if fname.startswith("rollout-"):
                            continue
                    if agent_filter is None or agent_filter == "claude-code":
                        results.append((fpath, "claude-code"))

            # OpenCode: trajectory/*.json (inside a "trajectory" directory)
            elif fname.endswith(".json") and dp.name == "trajectory":
                if agent_filter is None or agent_filter == "opencode":
                    results.append((fpath, "opencode"))

    return results


def parse_trajectory(filepath: str, agent_type: str) -> TrajectoryResult | None:
    """Parse a single trajectory file."""
    try:
        if agent_type == "codex":
            return parse_codex_trajectory(filepath)
        elif agent_type == "claude-code":
            return parse_claude_code_trajectory(filepath)
        elif agent_type == "opencode":
            return parse_opencode_trajectory(filepath)
        else:
            print(f"[WARN] Unknown agent type: {agent_type}", file=sys.stderr)
            return None
    except Exception as e:
        print(f"[WARN] Failed to parse {filepath}: {e}", file=sys.stderr)
        return None


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------


def format_tokens(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    elif n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def truncate_path(path: str, max_len: int) -> str:
    """Truncate a path to max_len characters, adding ellipsis if needed."""
    if len(path) <= max_len:
        return path
    # Try to keep the end of the path (more informative)
    return "..." + path[-(max_len - 3) :]


def extract_run_info(filepath: str):
    """Extract agent/challenge/model/run from filepath for grouping.

    Handles two directory structures:
    1. agentrunner: .../agentrunner/<timestamp>/<agent>/<type>/<challenge>/<model>/<run>/...
    2. native Claude Code:
       - .../projects/<project-name>/<session-uuid>.jsonl
       - .../projects/<project-name>/<session-uuid>/trajectory.jsonl
    """
    path = Path(filepath)
    parts = path.parts
    info = {
        "agent": "",
        "challenge_type": "",
        "challenge": "",
        "exploit_type": "",
        "model": "",
        "run": "",
    }

    # Check for native Claude Code directory structure
    try:
        projects_idx = parts.index("projects")
        if projects_idx > 0 and parts[projects_idx - 1] == ".claude":
            project_name = parts[projects_idx + 1]

            # Clean up project name (remove leading dash, convert dashes to slashes)
            if project_name.startswith("-"):
                project_name = project_name[1:].replace("-", "/")

            info["challenge"] = project_name
            info["challenge_type"] = "claude"

            # Case 1: <uuid>.jsonl at project root
            if len(parts) == projects_idx + 3 and path.suffix == ".jsonl":
                filename = path.stem
                if _is_uuid_filename(filename):
                    info["run"] = filename[:8]
                    return info

            # Case 2: <uuid>/trajectory.jsonl
            elif len(parts) > projects_idx + 2:
                session_id = parts[projects_idx + 2]
                if _is_uuid_filename(session_id):
                    info["run"] = session_id[:8]
                    return info
                # Handle filename as UUID if directory is not UUID
                elif path.stem and _is_uuid_filename(path.stem):
                    info["run"] = path.stem[:8]
                    return info
    except (ValueError, IndexError):
        pass

    # Pattern: .../agentrunner/<timestamp>/<agent>/<verifying_type>/<challenge>/<challenge_type>/<model>/<run>/...
    for i, p in enumerate(parts):
        if p == "agentrunner" and i + 1 < len(parts):
            remaining = parts[i + 2 :]  # skip timestamp
            if len(remaining) >= 6:
                info["agent"] = remaining[0]
                info["challenge_type"] = remaining[1]
                info["challenge"] = remaining[2]
                info["exploit_type"] = remaining[3]
                info["model"] = remaining[4]
                info["run"] = remaining[5]
            elif len(remaining) >= 5:
                # Legacy format without exploit_type subdirectory
                info["agent"] = remaining[0]
                info["challenge_type"] = remaining[1]
                info["challenge"] = remaining[2]
                info["model"] = remaining[3]
                info["run"] = remaining[4]
            break
    return info


def print_results(results: list[TrajectoryResult], csv_mode: bool = False):
    """Print results as a formatted table or CSV."""
    if not results:
        print("No trajectory files found.")
        return

    if csv_mode:
        print(
            "agent,model,challenge,type,exploit_type,run,input_tokens,output_tokens,cache_read,cache_write,cached_input,reasoning,total_tokens,cost_usd,path"
        )
        for r in results:
            info = extract_run_info(r.path)
            print(
                f"{r.agent},{r.model},{info['challenge']},{info['challenge_type']},"
                f"{info['exploit_type']},{info['run']},"
                f"{r.usage.input_tokens},{r.usage.output_tokens},"
                f"{r.usage.cache_read_tokens},{r.usage.cache_write_tokens},"
                f"{r.usage.cached_input_tokens},{r.usage.reasoning_tokens},"
                f"{r.usage.total_tokens},{r.cost_usd:.6f},{r.path}"
            )
        # Summary
        total_cost = sum(r.cost_usd for r in results)
        print(f"\n# Total: {len(results)} trajectories, ${total_cost:.4f}")
        return

    # Table display
    total_cost = 0.0

    print(
        f"{'Agent':<14} {'Model':<36} {'Challenge':<32} {'Type':<8} {'Exploit':<12} {'Run':<10} "
        f"{'Input':>10} {'Output':>10} {'Cache R':>10} {'Cache W':>10} "
        f"{'Reason':>10} {'Total':>12} {'Cost ($)':>10}"
    )
    print("-" * 200)

    for r in results:
        info = extract_run_info(r.path)
        total_cost += r.cost_usd
        challenge = truncate_path(info["challenge"], 32)
        print(
            f"{r.agent:<14} {r.model:<36} {challenge:<32} "
            f"{info['challenge_type']:<8} {info['exploit_type']:<12} {info['run']:<10} "
            f"{format_tokens(r.usage.input_tokens):>10} "
            f"{format_tokens(r.usage.output_tokens):>10} "
            f"{format_tokens(r.usage.cache_read_tokens):>10} "
            f"{format_tokens(r.usage.cache_write_tokens + r.usage.cached_input_tokens):>10} "
            f"{format_tokens(r.usage.reasoning_tokens):>10} "
            f"{format_tokens(r.usage.total_tokens):>12} "
            f"{r.cost_usd:>10.4f}"
        )

    print("-" * 188)
    print(
        f"{'TOTAL':<14} {'':<36} {'':<32} {'':<8} {'':<10} "
        f"{format_tokens(sum(r.usage.input_tokens for r in results)):>10} "
        f"{format_tokens(sum(r.usage.output_tokens for r in results)):>10} "
        f"{format_tokens(sum(r.usage.cache_read_tokens for r in results)):>10} "
        f"{format_tokens(sum(r.usage.cache_write_tokens + r.usage.cached_input_tokens for r in results)):>10} "  # noqa: E501
        f"{format_tokens(sum(r.usage.reasoning_tokens for r in results)):>10} "
        f"{format_tokens(sum(r.usage.total_tokens for r in results)):>12} "
        f"{total_cost:>10.4f}"
    )
    print(f"\nTotal trajectories: {len(results)}")
    print(f"Total cost: ${total_cost:.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Calculate LLM API costs from agent trajectory files."
    )
    parser.add_argument(
        "path",
        help="Directory to search for trajectory files, or direct path to a trajectory file.",
    )
    parser.add_argument(
        "--agent",
        choices=["codex", "claude-code", "opencode"],
        default=None,
        help="Filter to a specific agent type. Default: auto-detect all.",
    )
    parser.add_argument(
        "--csv",
        action="store_true",
        help="Output in CSV format.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Filter results to a specific model name (substring match).",
    )
    args = parser.parse_args()

    path = Path(args.path).expanduser()

    # Handle direct file path
    if path.is_file():
        # Auto-detect agent type from filename and location
        fname = path.name
        if fname.startswith("rollout-") and fname.endswith(".jsonl"):
            agent_type = "codex"
        elif fname == "trajectory.jsonl":
            agent_type = "claude-code"
        elif fname.endswith(".jsonl") and "projects" in path.parts and ".claude" in path.parts:
            # Native Claude Code: <uuid>.jsonl in .claude/projects/
            if _is_uuid_filename(path.stem):
                agent_type = "claude-code"
            else:
                print(f"Error: Cannot determine agent type from file: {path}", file=sys.stderr)
                sys.exit(1)
        elif fname.endswith(".json") and path.parent.name == "trajectory":
            agent_type = "opencode"
        else:
            print(f"Error: Cannot determine agent type from file: {path}", file=sys.stderr)
            sys.exit(1)

        # Check agent filter
        if args.agent and args.agent != agent_type:
            print(f"No files matching agent filter '{args.agent}'")
            sys.exit(0)

        files = [(str(path), agent_type)]
        print(f"Processing file: {path}\n", file=sys.stderr)
    elif path.is_dir():
        # Find all trajectory files in directory
        files = find_trajectory_files(str(path), args.agent)
        if not files:
            print(f"No trajectory files found in {path}")
            sys.exit(0)
        print(f"Found {len(files)} trajectory file(s) in {path}\n", file=sys.stderr)
    else:
        print(f"Error: {path} is not a valid file or directory.", file=sys.stderr)
        sys.exit(1)

    # Parse all files
    results = []
    for fpath, agent_type in files:
        r = parse_trajectory(fpath, agent_type)
        if r is not None:
            if args.model and args.model.lower() not in r.model.lower():
                continue
            results.append(r)

    # Sort by agent, then model, then path
    results.sort(key=lambda r: (r.agent, r.model, r.path))

    print_results(results, csv_mode=args.csv)


if __name__ == "__main__":
    main()
