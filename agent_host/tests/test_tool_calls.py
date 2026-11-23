from __future__ import annotations

import pytest

from agent_host.agent.schemas import RoutingDecision
from agent_host.agent.tool_calls import render_tools, run_tools, validate_decision
from agent_host.mcp_client import ToolInfo

from .conftest import TOOLS, FakeHub


def test_render_lists_qualified_names_required_marks_and_hint():
    text = render_tools(TOOLS, {"sql": "metrics first"})
    assert "sql.get_metric(metric*: string" in text and "rag.search_documents(query*: string" in text
    assert "Guidance: metrics first" in text


def test_render_shows_the_type_of_optional_params_declared_with_anyof():
    tool = ToolInfo(server="sql", name="get_metric", description="Compute a metric.", input_schema={
        "properties": {"metric": {"type": "string"},
                       "filters": {"anyOf": [{"type": "object"}, {"type": "null"}], "default": None},
                       "as_of": {"anyOf": [{"type": "string", "format": "date"}, {"type": "null"}]}},
        "required": ["metric"]})
    assert "sql.get_metric(metric*: string, filters: object, as_of: string)" in render_tools([tool], {})


def test_validate_rejects_unknown_tool_and_missing_args():
    with pytest.raises(ValueError, match="unknown tool"):
        validate_decision(RoutingDecision(calls=[{"tool": "sql.drop", "arguments": {}}]), TOOLS)
    with pytest.raises(ValueError, match="missing required"):
        validate_decision(RoutingDecision(calls=[{"tool": "sql.get_metric", "arguments": {}}]), TOOLS)
    with pytest.raises(ValueError, match="empty"):
        validate_decision(RoutingDecision(calls=[]), TOOLS)


async def test_run_tools_returns_all_results_in_order_even_if_one_fails():
    hub = FakeHub(fail={"list_metrics"})
    calls = RoutingDecision(calls=[{"tool": "sql.list_metrics", "arguments": {}},
                                      {"tool": "rag.search_documents", "arguments": {"query": "x"}}]).calls
    results = await run_tools(hub, calls)
    assert len(results) == 2
    assert not results[0].ok and "boom" in results[0].error
    assert results[1].ok


async def test_run_tools_splits_the_qualified_name():
    hub = FakeHub()
    results = await run_tools(hub, RoutingDecision(calls=[{"tool": "rag.search_documents",
                                                           "arguments": {"query": "refund"}}]).calls)
    assert results[0].ok and hub.calls == [("rag", "search_documents", {"query": "refund"})]
