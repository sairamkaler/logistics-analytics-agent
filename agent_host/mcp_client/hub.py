"""Connects to every configured server and routes tool calls by qualified name (server.tool)."""
from __future__ import annotations

import asyncio
from typing import Any

from ..settings import HostSettings
from .config import load_server_specs
from .connection import ServerConnection
from .models import CallResult, ServerSpec, ServerStatus, ToolInfo
from .server_startup import build_combined_error, connect_all_at_once, create_connection, log_failures, sort_results


class McpHub:
    """Owns one connection per configured MCP server and routes tool calls to them.

    Use as an async context manager: entering connects, leaving closes.

    Args:
        specs: Servers to connect to.
        settings: Host settings (retries, backoff, degraded mode).

    Attributes:
        connections: Open connections by server name; only working servers after connect().
        status: Availability of every configured server.
        failures: Startup error message for each unavailable server.
    """

    def __init__(self, specs: list[ServerSpec], settings: HostSettings) -> None:
        self._specs = specs
        self._settings = settings
        self.connections: dict[str, ServerConnection] = {}
        self.status: dict[str, ServerStatus] = {}
        self.failures: dict[str, str] = {}

    @classmethod
    def from_settings(cls, settings: HostSettings) -> "McpHub":
        """Build a hub from the servers file named in the settings."""
        return cls(load_server_specs(settings.servers_file), settings)

    async def __aenter__(self) -> "McpHub":
        await self.connect()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    async def connect(self) -> None:
        """Connect to every server at once.

        If any server fails, close everything and raise, unless allow_degraded is
        set: then log the failures and mark those servers unavailable.

        Raises:
            ServerStartupError: In strict mode, one combined error for all failed servers.
        """
        connections = [create_connection(spec, self._settings) for spec in self._specs]
        self.connections = {conn.spec.name: conn for conn in connections}

        try:
            results = await connect_all_at_once(connections)
            working, failed = sort_results(connections, results)
            if failed:
                if not self._settings.allow_degraded:
                    raise build_combined_error(list(failed.values()))
                log_failures(list(failed.values()))
        except BaseException:
            await self.aclose()
            raise

        self.connections = working
        self.status = {name: ServerStatus.AVAILABLE for name in working}
        self.status.update({name: ServerStatus.UNAVAILABLE for name in failed})
        self.failures = {name: str(error) for name, error in failed.items()}

    def tools(self) -> list[ToolInfo]:
        """Return the tools of every connected server."""
        return [t for c in self.connections.values() for t in c.tools.values()]

    def hints(self) -> dict[str, str]:
        """Return the non-empty hint of each connected server, by server name."""
        return {s.name: s.hint for s in self._specs if s.name in self.connections and s.hint}

    async def call(self, server: str, tool: str, arguments: dict[str, Any] | None = None) -> CallResult:
        """Call one tool on one server.

        Never raises: every failure (unknown or unavailable server, unknown tool,
        transport error, tool error) comes back as a CallResult with ok=False.

        Args:
            server: Server name.
            tool: Tool name on that server.
            arguments: Tool arguments; None means no arguments.

        Returns:
            The call result.
        """
        arguments = arguments or {}
        conn = self.connections.get(server)
        if conn is None:
            if server in self.status:
                error = f"server '{server}' is unavailable: {self.failures.get(server, '')}"
            else:
                error = f"unknown server '{server}'"
            return self._failed(server, tool, arguments, error)
        if tool not in conn.tools:
            return self._failed(server, tool, arguments, f"server '{server}' has no tool '{tool}'")
        return await conn.call_tool(tool, arguments)

    @staticmethod
    def _failed(server: str, tool: str, arguments: dict[str, Any], error: str) -> CallResult:
        """Build a failed CallResult for a call that never reached a server."""
        return CallResult(server=server, tool=tool, arguments=arguments, ok=False, latency_ms=0.0, error=error)

    async def ping(self) -> dict[str, str | None]:
        """Check every server live.

        Returns:
            Server name -> None if it answered, else the reason it failed. Servers
            that were unavailable at startup report their startup error.
        """
        names = list(self.connections)
        results = await asyncio.gather(*(self.connections[n].ping() for n in names))
        return {**{n: self.failures.get(n, "unavailable") for n, s in self.status.items() if n not in self.connections},
                **dict(zip(names, results))}

    async def aclose(self) -> None:
        """Close every open connection."""
        await asyncio.gather(*(c.aclose() for c in self.connections.values()), return_exceptions=True)
        self.connections = {}
