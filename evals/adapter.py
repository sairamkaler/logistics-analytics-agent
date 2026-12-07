"""Run the real agent on one question and return a Trace dict the scorers can check.

No agent code is changed: the agent gets a wrapper around McpHub that records every tool call
(and, for the semantic-layer ablation, hides the metric tools).
"""
from __future__ import annotations

import re
import time
from contextlib import asynccontextmanager
from typing import Any

from agent_host.agent import Agent
from agent_host.llm import make_llm
from agent_host.mcp_client import CallResult, McpHub
from agent_host.settings import HostSettings

METRIC_TOOLS = {"list_metrics", "get_metric"}
DATA_TOOLS = {"sql.get_metric", "sql.execute_readonly_sql"}
NO_METRICS_SQL_HINT = ("Structured logistics data (shipments, carriers, customers). Use describe_tables to see the "
                       "columns, then execute_readonly_sql. Tables are schema-qualified, e.g. logistics.shipments.")
_CITATION = re.compile(r"\bE(\d+)\b")
_CITATION_GROUP = re.compile(r"\[\s*(E\d+(?:\s*,\s*E\d+)*)\s*,?\s*\]")


class RecordingHub:
    """Stands in for McpHub: passes calls through and records them; optionally hides the metric tools."""

    def __init__(self, hub: McpHub, no_metrics: bool = False) -> None:
        self._hub = hub
        self._no_metrics = no_metrics
        self.calls: list[CallResult] = []

    def _hidden(self, server: str, tool: str) -> bool:
        return self._no_metrics and server == "sql" and tool in METRIC_TOOLS

    def tools(self):
        return [t for t in self._hub.tools() if not self._hidden(t.server, t.name)]

    def hints(self) -> dict[str, str]:
        hints = self._hub.hints()
        if self._no_metrics and "sql" in hints:
            hints["sql"] = NO_METRICS_SQL_HINT
        return hints

    async def call(self, server: str, tool: str, arguments: dict[str, Any] | None = None) -> CallResult:
        if self._hidden(server, tool):
            # The SQL path always asks for list_metrics first; without a catalog it writes SQL itself.
            result = CallResult(server=server, tool=tool, arguments=arguments or {}, ok=False, latency_ms=0.0,
                                error="semantic layer disabled for this eval run")
        else:
            result = await self._hub.call(server, tool, arguments)
        self.calls.append(result)
        return result

    def __getattr__(self, name: str):
        return getattr(self._hub, name)


def cited_numbers(answer: str) -> list[int]:
    """Return every n of an [En] citation in the answer, in order ([E1, E3] counts both)."""
    return [int(n) for group in _CITATION_GROUP.findall(answer) for n in _CITATION.findall(group)]


def _rows(call: CallResult) -> dict[str, Any] | None:
    """Return {columns, rows} of a successful data call, or None."""
    data = call.data if isinstance(call.data, dict) else None
    if not call.ok or data is None or f"{call.server}.{call.tool}" not in DATA_TOOLS:
        return None
    return {"columns": data.get("columns") or [], "rows": data.get("rows") or []}


def build_trace(result, calls: list[CallResult], seconds: float,
                usage: dict[str, int] | None = None) -> dict[str, Any]:
    """Turn an AgentResult and the recorded calls into the Trace dict the scorers read."""
    return {
        "plan": [{"id": s.id, "tool_domain": s.tool_domain, "sub_question": s.sub_question,
                  "depends_on": s.depends_on} for s in result.plan],
        "iterations": result.iterations,
        "tools_called": [f"{c.server}.{c.tool}" for c in calls],
        "calls": [{"tool": f"{c.server}.{c.tool}", "arguments": c.arguments, "ok": c.ok,
                   "error_code": c.error_code} for c in calls],
        "sql": [c.arguments.get("sql", "") for c in calls if c.tool == "execute_readonly_sql"],
        "results": [r for r in map(_rows, calls) if r is not None],
        "evidence": [{"source_type": e.source_type, "provenance": e.provenance, "content": e.content}
                     for e in result.evidence],
        "answer": result.answer,
        "citations": cited_numbers(result.answer),
        "clarification": result.clarification,
        "errors": result.errors,
        "limit_hit": result.limit_hit,
        "seconds": round(seconds, 1),
        **(usage or {}),                       # llm_calls, input_tokens, output_tokens for this query
    }


@asynccontextmanager
async def agent_session(no_metrics: bool = False):
    """Connect to the MCP servers once and yield `run(query) -> Trace`, used for every case."""
    settings = HostSettings()
    async with McpHub.from_settings(settings) as hub:
        recorder = RecordingHub(hub, no_metrics)
        llm = make_llm(settings)
        agent = Agent(recorder, llm, settings)

        async def run(query: str) -> dict[str, Any]:
            recorder.calls = []
            llm.usage = {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0}
            started = time.perf_counter()
            result = await agent.ask(query)
            return build_trace(result, recorder.calls, time.perf_counter() - started, dict(llm.usage))

        yield run
