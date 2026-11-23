from __future__ import annotations

from typing import Any

import pytest

from agent_host.mcp_client import CallResult, ToolInfo
from agent_host.settings import HostSettings

TOOLS = [
    ToolInfo(server="sql", name="list_metrics", description="List metrics."),
    ToolInfo(server="sql", name="describe_tables", description="Describe tables."),
    ToolInfo(server="sql", name="get_metric", description="Compute a metric.",
             input_schema={"properties": {"metric": {"type": "string"}, "date_from": {"type": "string"}},
                           "required": ["metric"]}),
    ToolInfo(server="sql", name="execute_readonly_sql", description="Run SELECT.",
             input_schema={"properties": {"sql": {"type": "string"}}, "required": ["sql"]}),
    ToolInfo(server="rag", name="search_documents", description="Search docs.",
             input_schema={"properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
                           "required": ["query"]}),
]


class FakeHub:
    """Stands in for McpHub: records calls, returns canned results."""

    def __init__(self, fail: set[str] | None = None) -> None:
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.fail = fail or set()

    def tools(self) -> list[ToolInfo]:
        return TOOLS

    def hints(self) -> dict[str, str]:
        return {"sql": "metrics first"}

    async def call(self, server: str, tool: str, arguments: dict[str, Any] | None = None) -> CallResult:
        self.calls.append((server, tool, arguments or {}))
        if tool in self.fail:
            return CallResult(server=server, tool=tool, arguments=arguments or {}, ok=False, latency_ms=0.0,
                              error="RuntimeError: boom")
        return CallResult(server=server, tool=tool, arguments=arguments or {}, ok=True, text="{}",
                          latency_ms=1.0)


class FakeLLM:
    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    async def complete(self, system: str, user: str, *, json_schema=None) -> str:
        self.prompts.append(user)
        return self.replies.pop(0)


@pytest.fixture
def settings() -> HostSettings:
    return HostSettings(allow_degraded=False, retry_backoff_seconds=0.0)
