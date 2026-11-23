"""One live connection to one MCP server."""
from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import AsyncExitStack
from typing import Any

import httpx
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from .errors import ServerStartupError
from .models import CallResult, ServerSpec, ToolInfo

log = logging.getLogger(__name__)


def is_retryable(exc: BaseException) -> bool:
    """Return True if `exc` is a problem that can go away on a second try.

    Retry only connection problems, timeouts and 5xx. Never tool-level errors.
    """
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code >= 500
    return isinstance(exc, (asyncio.TimeoutError, TimeoutError, httpx.TransportError, ConnectionError))


def extract_error_code(data: Any) -> str | None:
    """Return the error code found in a tool's error payload, or None.

    Servers report errors as {"error": {"error_type"|"code": ...}} (shape varies; be lenient).
    """
    if isinstance(data, dict):
        err = data.get("error", data)
        if isinstance(err, dict):
            for key in ("error_type", "code", "error_code"):
                if isinstance(err.get(key), str):
                    return err[key]
        if isinstance(err, str):
            return err
    return None


class ServerConnection:
    """Connection to one MCP server, with tool listing, timeouts and retries.

    Creating the object only stores the settings; no network connection is made
    until connect() is awaited.

    Args:
        spec: Name, url, timeout and expected tools of this server.
        token: Optional bearer token for the Authorization header.
        max_retries: Extra attempts after the first one (2 -> up to 3 attempts).
        backoff_seconds: Base wait between attempts (0.5 -> waits 0.5 s, then 1.0 s).

    Attributes:
        spec: The server spec this connection was built from.
        tools: Tools the server offered at connect time, by tool name.
    """

    def __init__(self, spec: ServerSpec, token: str | None, *, max_retries: int = 2,
                 backoff_seconds: float = 0.5) -> None:
        self.spec = spec
        self._token = token
        self._max_retries = max_retries
        self._backoff = backoff_seconds
        # Keeps the open HTTP client and MCP client, so aclose() can close both in the correct order.
        self._stack = AsyncExitStack()
        self._client: Client | None = None
        self.tools: dict[str, ToolInfo] = {}

    async def connect(self) -> None:
        """Open the connection, list the tools and check the expected tools.

        Raises:
            ServerStartupError: If the server cannot be reached within the timeout,
                or does not offer every expected tool. The connection is closed first.
        """
        headers = {"Authorization": f"Bearer {self._token}"} if self._token else {}
        try:
            async with asyncio.timeout(self.spec.timeout_seconds):
                http = await self._stack.enter_async_context(
                    httpx.AsyncClient(headers=headers, timeout=self.spec.timeout_seconds))
                self._client = await self._stack.enter_async_context(
                    Client(streamable_http_client(self.spec.url, http_client=http)))
                listed = (await self._client.list_tools()).tools
        except BaseException as exc:
            await self.aclose()
            if isinstance(exc, (KeyboardInterrupt, SystemExit, asyncio.CancelledError)):
                raise
            raise ServerStartupError(self.spec.name, f"cannot connect to {self.spec.url}: "
                                     f"{type(exc).__name__}: {exc}") from exc

        self.tools = {t.name: ToolInfo(server=self.spec.name, name=t.name,
                                       description=t.description or "",
                                       input_schema=t.input_schema or {}) for t in listed}
        missing = [t for t in self.spec.expected_tools if t not in self.tools]
        if missing:
            await self.aclose()
            raise ServerStartupError(self.spec.name, f"missing expected tools: {', '.join(missing)} "
                                     f"(server offers: {', '.join(sorted(self.tools)) or 'none'})",
                                     missing_tools=missing)
        extra = sorted(set(self.tools) - set(self.spec.expected_tools))
        log.info("server connected", extra={"server": self.spec.name, "tools": sorted(self.tools),
                                            "unexpected_tools": extra})

    async def call_tool(self, tool: str, arguments: dict[str, Any]) -> CallResult:
        """Call one tool with a timeout per attempt, retrying transient failures.

        Never raises for a failed call: tool errors and transport failures both
        come back as a CallResult with ok=False.

        Args:
            tool: Tool name on this server.
            arguments: Tool arguments.

        Returns:
            The call result, including latency and the number of attempts.
        """
        assert self._client is not None, "connection not open"
        started = time.perf_counter()
        attempts = 0
        last_exc: BaseException | None = None
        while attempts <= self._max_retries:
            attempts += 1
            try:
                async with asyncio.timeout(self.spec.timeout_seconds):
                    res = await self._client.call_tool(tool, arguments)
                return self._to_result(tool, arguments, res, started, attempts)
            except Exception as exc:
                last_exc = exc
                if not is_retryable(exc) or attempts > self._max_retries:
                    break
                log.warning("retrying tool call", extra={"server": self.spec.name, "tool": tool,
                                                         "attempt": attempts, "error": repr(exc)})
                await asyncio.sleep(self._backoff * attempts)
        result = CallResult(server=self.spec.name, tool=tool, arguments=arguments, ok=False,
                            latency_ms=round((time.perf_counter() - started) * 1000, 1), attempts=attempts,
                            error=f"{type(last_exc).__name__}: {last_exc}")
        log.warning("tool call failed", extra={"server": result.server, "tool": result.tool,
                                               "latency_ms": result.latency_ms, "attempts": result.attempts,
                                               "error": result.error})
        return result

    def _to_result(self, tool, arguments, res, started, attempts) -> CallResult:
        """Convert an MCP tool response into a CallResult and log it."""
        # One block per item (e.g. list_sources returns one per name); newline keeps them readable.
        text = "\n".join(t for c in res.content if (t := getattr(c, "text", "")))
        data = res.structured_content
        if data is None:
            try:
                data = json.loads(text)
            except ValueError:
                data = None
        is_error = bool(res.is_error)
        ended = round((time.perf_counter() - started) * 1000, 1)
        result = CallResult(server=self.spec.name, tool=tool, arguments=arguments, ok=not is_error,
                            is_error=is_error, text=text, data=data, attempts=attempts,
                            error_code=extract_error_code(data) if is_error else None,
                            latency_ms=ended)
        log.info("tool call", extra={"server": result.server, "tool": result.tool, "ok": result.ok,
                                     "latency_ms": result.latency_ms, "attempts": result.attempts,
                                     "error_code": result.error_code, "error": result.error})
        return result

    async def ping(self, timeout: float = 3.0) -> str | None:
        """Check whether the server still answers a tools/list request.

        Args:
            timeout: Seconds to wait for the answer.

        Returns:
            None if the server answers, else a short reason (at most 200 characters).
        """
        if self._client is None:
            return "not connected"
        try:
            async with asyncio.timeout(timeout):
                await self._client.list_tools()
            return None
        except Exception as exc:
            return f"{type(exc).__name__}: {exc}"[:200]

    async def aclose(self) -> None:
        """Shut down the MCP client and the HTTP client."""
        self._client = None
        try:
            await self._stack.aclose()
        except BaseException:      # closing a half-open transport must not mask the real error
            pass
