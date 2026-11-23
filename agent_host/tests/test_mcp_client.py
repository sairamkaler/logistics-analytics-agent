from __future__ import annotations

import httpx
import pytest

from agent_host.mcp_client import McpHub, ServerSpec, ServerStartupError
from agent_host.mcp_client import server_startup as startup_module
from agent_host.mcp_client.config import load_server_specs
from agent_host.mcp_client.connection import ServerConnection, extract_error_code, is_retryable
from agent_host.mcp_client.models import ToolInfo
from agent_host.settings import HostSettings, PACKAGE_DIR


def test_shipped_servers_yaml_loads():
    specs = load_server_specs(PACKAGE_DIR / "config" / "servers.yaml")
    assert {s.name for s in specs} == {"sql", "rag"}
    assert "execute_readonly_sql" in next(s for s in specs if s.name == "sql").expected_tools


def test_duplicate_server_names_rejected(tmp_path):
    f = tmp_path / "s.yaml"
    f.write_text("servers:\n  - {name: a, url: http://x}\n  - {name: a, url: http://y}\n")
    with pytest.raises(ValueError, match="Duplicate"):
        load_server_specs(f)


def test_retry_classification():
    req = httpx.Request("POST", "http://x")
    assert is_retryable(TimeoutError())
    assert is_retryable(httpx.ConnectError("no"))
    assert is_retryable(httpx.HTTPStatusError("e", request=req, response=httpx.Response(503, request=req)))
    assert not is_retryable(httpx.HTTPStatusError("e", request=req, response=httpx.Response(401, request=req)))
    assert not is_retryable(ValueError("validation"))


def test_error_code_extraction():
    assert extract_error_code({"error": {"error_type": "validation_error"}}) == "validation_error"
    assert extract_error_code({"error": {"code": "timeout"}}) == "timeout"
    assert extract_error_code(None) is None


class _Conn(ServerConnection):
    """Connection whose connect() is scripted instead of dialing a server."""
    tools_offered: dict[str, list[str]] = {}

    async def connect(self) -> None:
        offered = self.tools_offered.get(self.spec.name)
        if offered is None:
            raise ServerStartupError(self.spec.name, "cannot connect")
        self.tools = {t: ToolInfo(server=self.spec.name, name=t) for t in offered}
        missing = [t for t in self.spec.expected_tools if t not in self.tools]
        if missing:
            raise ServerStartupError(self.spec.name, f"missing expected tools: {', '.join(missing)}",
                                     missing_tools=missing)


def _hub(monkeypatch, offered, allow_degraded):
    monkeypatch.setattr(startup_module, "ServerConnection", _Conn)   # create_connection() builds connections
    _Conn.tools_offered = offered
    specs = [ServerSpec(name="sql", url="http://x", expected_tools=["a", "b"]),
             ServerSpec(name="rag", url="http://y", expected_tools=["c"])]
    return McpHub(specs, HostSettings(allow_degraded=allow_degraded))


async def test_fail_fast_names_server_and_tool(monkeypatch):
    hub = _hub(monkeypatch, {"sql": ["a"], "rag": ["c"]}, allow_degraded=False)
    with pytest.raises(ServerStartupError) as exc:
        await hub.connect()
    assert exc.value.server == "sql" and exc.value.missing_tools == ["b"]
    assert "sql" in str(exc.value) and "b" in str(exc.value)


async def test_degraded_mode_marks_server_unavailable(monkeypatch):
    hub = _hub(monkeypatch, {"rag": ["c"]}, allow_degraded=True)
    await hub.connect()
    assert hub.status["sql"].value == "unavailable" and hub.status["rag"].value == "available"
    assert [t.qualified_name for t in hub.tools()] == ["rag.c"]
    down = await hub.call("sql", "a")                 # failures come back as results, never as exceptions
    assert not down.ok and "unavailable" in down.error
    missing = await hub.call("rag", "nope")
    assert not missing.ok and "no tool 'nope'" in missing.error
    unknown = await hub.call("web", "a")
    assert not unknown.ok and "unknown server" in unknown.error


async def test_transport_failure_after_retries_returns_failed_result_instead_of_raising():
    class Unreachable:
        async def call_tool(self, tool, arguments):
            raise httpx.ConnectError("connection refused")

    conn = ServerConnection(ServerSpec(name="sql", url="http://x", timeout_seconds=1), None,
                            max_retries=1, backoff_seconds=0)
    conn._client = Unreachable()
    result = await conn.call_tool("get_metric", {"metric": "m"})
    assert not result.ok and result.attempts == 2
    assert result.error == "ConnectError: connection refused" and result.latency_ms >= 0
