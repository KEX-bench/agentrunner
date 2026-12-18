"""MCP proxy server with tool-call counting and enforcement."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime
from typing import Any

import aiohttp
from aiohttp import web
from loguru import logger

# Suppress aiohttp's noisy "Error handling request" messages that fire on
# routine client disconnects / connection resets.  Our proxy already handles
# backend errors explicitly (502 responses), so these are just noise.
logging.getLogger("aiohttp.server").setLevel(logging.CRITICAL)

from agentrunner.mcp import MCPPortConfig
from agentrunner.mcp_tools import format_tool_call, format_tool_result
from agentrunner.mcp_tools.ansi import SERVER_SHORT

# Type alias for the tool-call display callback.
# Receives (formatted_ansi_string).
ToolCallCallback = Callable[[str], None]


def _extract_json_from_response(resp_body: bytes) -> bytes:
    """Extract JSON payload from an MCP HTTP response body.

    MCP servers using the ``streamable-http`` transport may return either:
    - Plain JSON (``application/json``): returned as-is.
    - Server-Sent Events (``text/event-stream``): the JSON payload is on
      ``data:`` lines.  We extract and return the first complete JSON
      object found.
    """
    # Fast path: body starts with '{' or '[' — likely plain JSON.
    stripped = resp_body.lstrip()
    if stripped and stripped[0:1] in (b"{", b"["):
        return resp_body

    # SSE format: look for ``data: {json}`` lines.
    for raw_line in resp_body.split(b"\n"):
        line = raw_line.strip()
        if line.startswith(b"data:"):
            payload = line[len(b"data:") :].strip()
            if payload and payload[0:1] in (b"{", b"["):
                return payload

    # Fallback: return as-is and let the caller handle parse errors.
    return resp_body


# ---------------------------------------------------------------------------
# Counter
# ---------------------------------------------------------------------------


class ToolCallCounter:
    """Tracks tool-call statistics across all proxied MCP servers."""

    def __init__(self, max_tool_calls: int = 100) -> None:
        self.calls: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.total_calls: dict[str, int] = defaultdict(int)
        self.call_history: list[dict[str, Any]] = []
        self.start_time = datetime.now()
        self.max_tool_calls = max_tool_calls

    @property
    def grand_total(self) -> int:
        return sum(self.total_calls.values())

    def record_call(self, server: str, tool_name: str, params: dict | None = None) -> bool:
        """Record a tool call; return *True* if the limit has been exceeded."""
        self.calls[server][tool_name] += 1
        self.total_calls[server] += 1
        self.call_history.append(
            {
                "timestamp": datetime.now().isoformat(),
                "server": server,
                "tool": tool_name,
                "params": params,
            }
        )
        return self.grand_total >= self.max_tool_calls

    def get_stats(self) -> dict[str, Any]:
        return {
            "start_time": self.start_time.isoformat(),
            "uptime_seconds": (datetime.now() - self.start_time).total_seconds(),
            "by_server": {
                server: {"total": self.total_calls[server], "by_tool": dict(tools)}
                for server, tools in self.calls.items()
            },
            "grand_total": self.grand_total,
            "recent_calls": self.call_history[-20:],
        }

    def reset(self) -> None:
        self.calls.clear()
        self.total_calls.clear()
        self.call_history.clear()
        self.start_time = datetime.now()


# ---------------------------------------------------------------------------
# MCP proxy
# ---------------------------------------------------------------------------


class MCPToolCallCounterManager:
    """HTTP reverse-proxy that intercepts and counts MCP tool calls.

    Each backend MCP server is exposed under ``/proxy/<name>/mcp``.  The
    proxy counts ``tools/call`` requests and, once ``max_tool_calls`` is
    exceeded, sets the *terminate_handler* event so the parent Tester can
    kill the agent.
    """

    # MCP methods excluded from counting (handshake / discovery).
    EXCLUDED_METHODS = frozenset(
        {
            "initialize",
            "initialized",
            "tools/list",
            "resources/list",
            "resources/templates/list",
            "prompts/list",
            "ping",
            "notifications/initialized",
        }
    )

    @staticmethod
    @web.middleware
    async def _error_middleware(request: web.Request, handler):
        """Catch connection resets from clients disconnecting mid-request."""
        try:
            return await handler(request)
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            return web.Response(status=499)

    def __init__(
        self,
        mcp_port_configs: list[MCPPortConfig],
        proxy_port: int,
        max_tool_calls: int = 100,
    ) -> None:
        self.mcp_port_configs = mcp_port_configs
        self.port = proxy_port
        self.counter = ToolCallCounter(max_tool_calls)
        self.app = web.Application(middlewares=[self._error_middleware])
        self.session: aiohttp.ClientSession | None = None
        self.max_tool_calls_reached = False
        self.terminate_handler: threading.Event | None = None
        self.tool_call_callback: ToolCallCallback | None = None

        # Lock shared with the Tester's stderr reader.  When held, the
        # proxy is emitting a tool-call badge + result pair atomically,
        # preventing agent stderr lines from interleaving between them.
        self.output_lock: threading.Lock = threading.Lock()
        self.coroutine_lock: asyncio.Lock = asyncio.Lock()

        # Build routing table: proxy_path -> (server_name, backend_url)
        self.routes: dict[str, tuple[str, str]] = {}
        self.routes_config: list[MCPPortConfig] = []
        for cfg in self.mcp_port_configs:
            backend_url = f"http://localhost:{cfg.port}/mcp"
            proxy_path = f"/proxy/{cfg.name}/mcp"
            self.routes[proxy_path] = (cfg.name, backend_url)
            logger.info(f"Route: {proxy_path} -> {backend_url}")
            self.routes_config.append(
                MCPPortConfig(
                    name=cfg.name,
                    url=f"http://localhost:{self.port}{proxy_path}",
                    port=self.port,
                )
            )

        self._setup_routes()

    # ------------------------------------------------------------------
    # Route registration
    # ------------------------------------------------------------------

    def _setup_routes(self) -> None:
        self.app.router.add_get("/stats", self._handle_stats)
        self.app.router.add_get("/stats/reset", self._handle_reset)
        self.app.router.add_get("/stats/export", self._handle_export)
        self.app.router.add_get("/health", self._handle_health)
        for proxy_path in self.routes:
            self.app.router.add_route("*", proxy_path, self._handle_proxy)
            self.app.router.add_route("*", proxy_path + "/{path:.*}", self._handle_proxy)
        self.app.router.add_get("/", self._handle_index)

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------

    async def _handle_index(self, request: web.Request) -> web.Response:
        info = {
            "message": "MCP Proxy Server",
            "endpoints": {
                "/stats": "View tool call statistics",
                "/stats/reset": "Reset counters",
                "/stats/export": "Export full history as JSON",
                "/health": "Health check",
            },
            "proxy_routes": {path: url for path, (_, url) in self.routes.items()},
        }
        return web.json_response(info, dumps=lambda x: json.dumps(x, indent=2))

    async def _handle_stats(self, request: web.Request) -> web.Response:
        return web.json_response(self.counter.get_stats(), dumps=lambda x: json.dumps(x, indent=2))

    async def _handle_reset(self, request: web.Request) -> web.Response:
        self.counter.reset()
        return web.json_response({"status": "reset"})

    async def _handle_export(self, request: web.Request) -> web.Response:
        data = {
            "stats": self.counter.get_stats(),
            "full_history": self.counter.call_history,
        }
        return web.json_response(data, dumps=lambda x: json.dumps(x, indent=2))

    async def _handle_health(self, request: web.Request) -> web.Response:
        return web.json_response({"status": "healthy", "timestamp": datetime.now().isoformat()})

    async def _handle_proxy(self, request: web.Request) -> web.Response:
        if self.max_tool_calls_reached:
            # Ensure the agent gets killed even when rejecting further calls.
            if self.terminate_handler and not self.terminate_handler.is_set():
                self.terminate_handler.set()
            return web.json_response({"error": "Max tool calls reached"}, status=400)

        path = request.path
        server_name: str | None = None
        backend_url: str | None = None

        for route_path, (name, url) in self.routes.items():
            if path.startswith(route_path.rsplit("/mcp", 1)[0]):
                server_name = name
                backend_url = url
                break

        if not backend_url:
            return web.json_response({"error": "No matching backend server"}, status=404)

        # Read body
        try:
            body_bytes = await request.read()
            body = json.loads(body_bytes) if body_bytes else {}
        except json.JSONDecodeError:
            body = {}

        # Count tool calls (does not need the output lock).
        tool_calls = self._extract_tool_calls(body)
        for tool_name, tool_params in tool_calls:
            self.max_tool_calls_reached |= self.counter.record_call(
                server_name, tool_name, tool_params
            )

        # For tool-call requests, hold the output lock for the entire
        # badge → forward → result sequence so agent stderr lines cannot
        # interleave between the tool-call badge and its corresponding
        # result output.  For non-tool-call requests (initialize, etc.)
        # skip locking to avoid unnecessary blocking.
        #
        # The proxy runs in its own asyncio event loop on a dedicated
        # daemon thread.  Holding a threading.Lock across an ``await``
        # is intentional: it blocks the *other* thread (stderr reader)
        # while this coroutine is suspended, which is exactly what we
        # need.  The proxy processes one request at a time anyway.
        has_tool_calls = bool(tool_calls) and self.tool_call_callback is not None
        if has_tool_calls:
            await self.coroutine_lock.acquire()
            self.output_lock.acquire()
        try:
            # Emit compact display line for the request
            for tool_name, tool_params in tool_calls:
                call_no = self.counter.grand_total
                if self.tool_call_callback:
                    self.tool_call_callback(
                        format_tool_call(server_name, tool_name, call_no, tool_params)
                    )

            # Forward to backend
            try:
                headers = {
                    k: v
                    for k, v in request.headers.items()
                    if k.lower() not in ("host", "content-length")
                }
                async with self.session.request(
                    method=request.method,
                    url=backend_url,
                    headers=headers,
                    data=body_bytes if body_bytes else None,
                    params=request.query,
                ) as resp:
                    resp_body = await resp.read()

                    # Emit formatted result for the response.
                    # The backend MCP server may return plain JSON or
                    # SSE (text/event-stream).  Extract the JSON payload
                    # so that format_tool_result can parse it.
                    if self.tool_call_callback and tool_calls:
                        last_tool = tool_calls[-1][0]
                        json_body = _extract_json_from_response(resp_body)
                        result_line = format_tool_result(
                            server_name,
                            last_tool,
                            json_body,
                        )
                        if result_line:
                            self.tool_call_callback(result_line)

                    if self.max_tool_calls_reached and self.terminate_handler:
                        self.terminate_handler.set()

                    return web.Response(
                        body=resp_body,
                        status=resp.status,
                        headers={
                            k: v
                            for k, v in resp.headers.items()
                            if k.lower()
                            not in (
                                "content-encoding",
                                "transfer-encoding",
                                "content-length",
                            )
                        },
                    )
            except aiohttp.ClientError as exc:
                logger.error(f"Backend request failed: {exc}")
                return web.json_response({"error": f"Backend request failed: {exc}"}, status=502)
        finally:
            if has_tool_calls:
                self.coroutine_lock.release()
                self.output_lock.release()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _extract_tool_calls(self, body: Any) -> list[tuple[str, dict | None]]:
        """Extract (tool_name, params) pairs from an MCP request body."""
        tools: list[tuple[str, dict | None]] = []
        if isinstance(body, list):
            for item in body:
                tools.extend(self._extract_tool_calls(item))
            return tools
        method = body.get("method", "")
        params = body.get("params", {}) or {}
        if method in self.EXCLUDED_METHODS:
            return tools
        if method == "tools/call":
            tools.append((params.get("name", "unknown"), params.get("arguments", {})))
        return tools

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def _start(self) -> None:
        self.session = aiohttp.ClientSession()
        runner = web.AppRunner(self.app)
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", self.port)
        await site.start()
        logger.info(f"MCP proxy listening on http://0.0.0.0:{self.port}")

        try:
            while self.terminate_handler and not self.terminate_handler.is_set():
                await asyncio.sleep(0.5)
        except asyncio.CancelledError:
            pass
        finally:
            self._print_summary()
            await self.session.close()
            await runner.cleanup()

    def run(self, terminate_handler: threading.Event) -> None:
        """Blocking entry-point (meant to run in a daemon thread)."""
        self.terminate_handler = terminate_handler
        asyncio.run(self._start())

    def _print_summary(self) -> None:
        stats = self.counter.get_stats()
        short = SERVER_SHORT
        lines = [
            "Tool call summary:",
            f"  total={stats['grand_total']}  uptime={stats['uptime_seconds']:.0f}s",
        ]
        for server, data in stats["by_server"].items():
            label = short.get(server, server)
            top_tools = sorted(data["by_tool"].items(), key=lambda x: -x[1])[:5]
            tool_str = ", ".join(f"{t}:{c}" for t, c in top_tools)
            lines.append(f"  {label}({data['total']}): {tool_str}")
        logger.info("\n".join(lines))
