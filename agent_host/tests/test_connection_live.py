"""Real client transport against in-process stub servers (HTTP + bearer auth + isError)."""
from __future__ import annotations

import pytest

from agent_host.mcp_client import McpHub, ServerSpec, ServerStartupError
from agent_host.settings import HostSettings

from .stub_servers import RunningServer, build_rag_stub, build_sql_stub

SQL_TOOLS = ["list_tables", "describe_tables", "list_metrics", "get_metric", "execute_readonly_sql"]


@pytest.fixture(scope="module")
def servers():
    sql = RunningServer(build_sql_stub(), "sql-token").start()
    rag = RunningServer(build_rag_stub(), "rag-token").start()
    yield sql, rag
    sql.stop(); rag.stop()


def _specs(servers, monkeypatch, sql_token="sql-token", sql_tools=SQL_TOOLS):
    sql, rag = servers
    monkeypatch.setenv("T_SQL", sql_token)
    monkeypatch.setenv("T_RAG", "rag-token")
    return [ServerSpec(name="sql", url=sql.url, auth_env="T_SQL", timeout_seconds=5, expected_tools=sql_tools),
            ServerSpec(name="rag", url=rag.url, auth_env="T_RAG", timeout_seconds=5,
                       expected_tools=["search_documents", "list_sources"])]


async def test_connect_list_and_call(servers, monkeypatch):
    async with McpHub(_specs(servers, monkeypatch), HostSettings()) as hub:
        assert {t.qualified_name for t in hub.tools()} >= {"sql.get_metric", "rag.search_documents"}
        ok = await hub.call("sql", "get_metric", {"metric": "freight_revenue",
                                                  "start_date": "2026-09-01", "end_date": "2026-10-01"})
        assert ok.ok and ok.data["rows"] == [[12345.0]] and ok.latency_ms > 0
        rag = await hub.call("rag", "search_documents", {"query": "refund"})
        assert rag.ok and "Damaged goods" in rag.text


async def test_tool_error_is_flagged_with_code_and_not_retried(servers, monkeypatch):
    async with McpHub(_specs(servers, monkeypatch), HostSettings()) as hub:
        bad = await hub.call("sql", "execute_readonly_sql", {"sql": "DROP TABLE x"})
        assert bad.is_error and not bad.ok and bad.error_code == "validation_error" and bad.attempts == 1


async def test_wrong_token_fails_fast_naming_server(servers, monkeypatch):
    with pytest.raises(ServerStartupError) as exc:
        await McpHub(_specs(servers, monkeypatch, sql_token="wrong"), HostSettings()).connect()
    assert exc.value.server == "sql"


async def test_missing_expected_tool_fails_fast_naming_tool(servers, monkeypatch):
    specs = _specs(servers, monkeypatch, sql_tools=SQL_TOOLS + ["export_everything"])
    with pytest.raises(ServerStartupError) as exc:
        await McpHub(specs, HostSettings()).connect()
    assert exc.value.server == "sql" and exc.value.missing_tools == ["export_everything"]


async def test_degraded_mode_continues_without_bad_server(servers, monkeypatch):
    hub = McpHub(_specs(servers, monkeypatch, sql_token="wrong"), HostSettings(allow_degraded=True))
    async with hub:
        assert hub.status["sql"].value == "unavailable" and hub.status["rag"].value == "available"
        assert (await hub.call("rag", "list_sources")).ok
