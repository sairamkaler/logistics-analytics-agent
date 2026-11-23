"""Startup helpers for McpHub: connect to every server and sort out the failures.

These functions handle the "connect to every server" step, so the hub
itself stays short. None of them touch the hub directly: they take
what they need as arguments and return results.

Order of use:
    1. create_connection()     -> build one connection object per server
    2. connect_all_at_once()   -> connect to all servers at the same time
    3. sort_results()          -> split into working / failed servers
    4. log_failures()          -> degraded mode: log and continue
       build_combined_error()  -> strict mode: one error to raise
"""
from __future__ import annotations

import asyncio
import logging

from ..settings import HostSettings
from .config import resolve_token
from .connection import ServerConnection
from .errors import ServerStartupError
from .models import ServerSpec

log = logging.getLogger("agent_host.mcp")


def create_connection(spec: ServerSpec, settings: HostSettings) -> ServerConnection:
    """Build a connection object for one server (does not connect yet)."""
    token = resolve_token(spec.auth_env)
    return ServerConnection(
        spec,
        token,
        max_retries=settings.max_retries,
        backoff_seconds=settings.retry_backoff_seconds,
    )


async def connect_all_at_once(connections: list[ServerConnection]) -> list:
    """Connect to all servers at the same time.

    If a server fails, its error goes into the results list instead of crashing.

    Args:
        connections: Connections to open.

    Returns:
        One entry per connection, in the same order as `connections`: None on
        success, else the exception it raised.
    """
    tasks = [conn.connect() for conn in connections]
    return await asyncio.gather(*tasks, return_exceptions=True)


def sort_results(
    connections: list[ServerConnection],
    results: list,
) -> tuple[dict[str, ServerConnection], dict[str, ServerStartupError]]:
    """Split servers into working and failed groups.

    Args:
        connections: The connections that were opened.
        results: Output of connect_all_at_once(), in the same order.

    Returns:
        A tuple (working, failed): {server_name: connection} and {server_name: error}.

    Raises:
        BaseException: Any result that is not a ServerStartupError. A real bug
            is raised immediately, never hidden.
    """
    working: dict[str, ServerConnection] = {}
    failed: dict[str, ServerStartupError] = {}

    for conn, result in zip(connections, results):
        name = conn.spec.name

        server_failed = isinstance(result, ServerStartupError)
        code_crashed = isinstance(result, BaseException) and not server_failed

        if code_crashed:
            raise result

        if server_failed:
            failed[name] = result
        else:
            working[name] = conn

    return working, failed


def log_failures(errors: list[ServerStartupError]) -> None:
    """Degraded mode: write one log line per failed server."""
    for error in errors:
        log.error(
            "server unavailable, continuing degraded",
            extra={"server": error.server, "error": str(error)},
        )


def build_combined_error(errors: list[ServerStartupError]) -> ServerStartupError:
    """Strict mode: turn several failures into one clear error.

    Args:
        errors: Startup errors, at least one.

    Returns:
        One error naming the first failed server, with every message joined and
        every missing tool collected.
    """
    messages = [str(error) for error in errors]
    full_message = "; ".join(messages)
    full_message += "  (set HOST_ALLOW_DEGRADED=true to continue without failed servers)"

    all_missing_tools = []
    for error in errors:
        all_missing_tools.extend(error.missing_tools)

    first_failed_server = errors[0].server
    return ServerStartupError(first_failed_server, full_message, missing_tools=all_missing_tools)
