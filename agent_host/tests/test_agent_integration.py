"""Milestone 2 acceptance against the real servers and local Ollama (skipped unless all are reachable).

Run with: pytest agent_host/tests/test_agent_integration.py -v
The 60 s default request limit is tight for a local 8B model, so these use a longer one.
"""
from __future__ import annotations

import httpx
import pytest

from agent_host.agent import Agent
from agent_host.llm.provider import OpenAICompatProvider
from agent_host.mcp_client import McpHub, ServerStartupError
from agent_host.settings import HostSettings


def _up() -> bool:
    s = HostSettings()
    try:
        httpx.get(s.llm_base_url.replace("/v1", "") + "/api/tags", timeout=2).raise_for_status()
        return True
    except httpx.HTTPError:
        return False


pytestmark = pytest.mark.skipif(not _up(), reason="Ollama not reachable")


@pytest.fixture
async def agent():
    s = HostSettings(request_timeout_seconds=180)
    try:
        async with McpHub.from_settings(s) as hub:
            yield Agent(hub, OpenAICompatProvider(s), s)
    except ServerStartupError as exc:
        pytest.skip(f"MCP servers not available: {exc}")


async def test_doc_question_is_answered_with_a_document_citation(agent):
    out = await agent.ask("Who has to approve a purchase over USD 50,000?")
    assert out.citations and out.citations[0].source_type == "rag"
    assert "director" in out.answer.lower()


async def test_metric_question_chains_discovery_and_metric(agent):
    out = await agent.ask("What was freight revenue in September 2026?")
    assert any(c.provenance.startswith("metric=freight_revenue") for c in out.citations)
    assert out.limit_hit is None


async def test_unanswerable_question_says_so(agent):
    out = await agent.ask("What is the refund policy for damaged goods?")
    assert "could not find" in out.answer.lower() and not out.citations
