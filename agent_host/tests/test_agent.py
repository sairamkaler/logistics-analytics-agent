"""Milestone 2: the LangGraph flow, with a scripted LLM and canned MCP results (no network)."""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import pytest

from agent_host.agent import Agent
from agent_host.agent import prompts
from agent_host.agent.nodes.plan import validate_plan
from agent_host.agent.schemas import PlanOutput, PlanStep
from agent_host.mcp_client import CallResult, ToolInfo
from agent_host.settings import HostSettings

from .conftest import TOOLS, FakeHub

SYSTEMS = {prompts.REWRITE_SYSTEM: "rewrite", prompts.PLAN_SYSTEM: "plan", prompts.STEP_SYSTEM: "step",
           prompts.GRADE_SYSTEM: "grade", prompts.SYNTH_SYSTEM: "synth",
           prompts.SQL_SYSTEM: "sql"}


def J(**kw: Any) -> str:
    return json.dumps(kw)


def plan_reply(*steps: dict, clarification: str | None = None) -> str:
    return J(steps=list(steps), clarification=clarification)


def step(id: str, domain: str, q: str, deps: list[str] | None = None) -> dict:
    return {"id": id, "tool_domain": domain, "sub_question": q, "depends_on": deps or [], "rationale": "r"}


def calls(*c: tuple[str, dict], more: bool = False) -> str:
    return J(calls=[{"tool": t, "arguments": a} for t, a in c], more_calls_needed=more, rationale="r")


def metric_reply(**kw: Any) -> str:
    """The SQL path's one structured decision: request the late_shipments metric for September 2026."""
    base = dict(use_metric=True, metric="late_shipments", period_quote="September 2026", start_date="2026-09-01",
                end_date="2026-10-01", reason="r")
    return J(**{**base, **kw})


GOOD = J(sufficient=True, critique="")


class ScriptedLLM:
    """Replies by node (told apart by system prompt). `step` replies are queued per sub-question text."""

    def __init__(self, plan=(), step=None, grade=(), synth=(), rewrite=(), sql=(),
                 delay: dict[str, float] | None = None):
        self.q = {"plan": list(plan), "grade": list(grade), "synth": list(synth),
                  "rewrite": list(rewrite), "sql": list(sql)}
        self.step_q = {k: list(v) for k, v in (step or {}).items()}
        self.delay = delay or {}
        self.log: list[tuple[str, str]] = []

    async def complete(self, system: str, user: str, *, json_schema=None) -> str:
        node = SYSTEMS[system]
        self.log.append((node, user))
        await asyncio.sleep(self.delay.get(node, 0))
        if node == "step":
            key = next(k for k in self.step_q if f"Sub-question: {k}" in user)
            return self.step_q[key].pop(0)
        return self.q[node].pop(0)

    def count(self, node: str) -> int:
        return sum(1 for n, _ in self.log if n == node)


class DataHub(FakeHub):
    """FakeHub with realistic tool payloads."""

    def __init__(self, payloads: dict[str, Any] | None = None, fail_once: set[str] | None = None,
                 always_error: dict[str, str] | None = None, **kw: Any) -> None:
        super().__init__(**kw)
        self.always_error = always_error or {}        # tool -> error code returned on every call
        self.payloads = payloads or {}
        self.fail_once = fail_once or set()          # tools whose first call returns an isError result
        self.live = 0
        self.max_live = 0

    def tools(self) -> list[ToolInfo]:
        return TOOLS

    async def call(self, server: str, tool: str, arguments: dict[str, Any] | None = None) -> CallResult:
        self.calls.append((server, tool, arguments or {}))
        self.live += 1
        self.max_live = max(self.max_live, self.live)
        try:
            await asyncio.sleep(0.02)
            if tool in self.fail:
                return CallResult(server=server, tool=tool, arguments=arguments or {}, ok=False, latency_ms=0.0,
                                  error="RuntimeError: boom")
            if tool in self.fail_once or tool in self.always_error:
                self.fail_once.discard(tool)
                code = self.always_error.get(tool, "INVALID_ARGUMENT")
                err = {"error": {"code": code, "message": "Cannot filter by 'month'." if code == "INVALID_ARGUMENT"
                                 else f"{code} happened"}}
                return CallResult(server=server, tool=tool, arguments=arguments or {}, ok=False, is_error=True,
                                  error_code=code, text=json.dumps(err), data=err, latency_ms=1.0,
                                  error=err["error"]["message"])
            data = self.payloads.get(f"{server}.{tool}", {})
            if isinstance(data, list):                    # a sequence: one payload per call (last one repeats)
                data = data.pop(0) if len(data) > 1 else data[0]
            return CallResult(server=server, tool=tool, arguments=arguments or {}, ok=True,
                              text=json.dumps(data), data=data, latency_ms=1.0)
        finally:
            self.live -= 1


APPROVAL = {"chunks": [{"text": "Commitments of USD 50,000 or more require director approval.",
                        "type": "text", "source_file": "POL-APPROVAL", "chunk_id": "c1", "rerank_score": 0.97}],
            "reason": None}
METRIC = {"columns": ["late_shipments"], "rows": [[97]], "row_count": 1, "truncated": False, "metric": "late_shipments",
          "unit": "shipments", "definition": "Shipments that missed their promised date.", "sql": "SELECT 1",
          "params": ["2026-09-01", "2026-10-01"]}
METRICS_LIST = {"metrics": [{"name": "late_shipments"}], "dimensions": []}


def make_agent(llm, hub=None, **overrides):
    settings = HostSettings(allow_degraded=False, retry_backoff_seconds=0.0, **overrides)
    hub = hub or DataHub({"rag.search_documents": APPROVAL, "sql.get_metric": METRIC, "sql.list_metrics": METRICS_LIST})
    return Agent(hub, llm, settings), hub


Q_DOC = "Who must approve a purchase over USD 50,000?"
Q_DATA = "How many shipments were late in September 2026?"


async def test_doc_only_answer_cites_provenance():
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "rag", Q_DOC))],
                      step={Q_DOC: [calls(("rag.search_documents", {"query": Q_DOC}))]},
                      grade=[GOOD], synth=["A director must approve it [E1]."])
    agent, hub = make_agent(llm)
    out = await agent.ask(Q_DOC)
    assert out.answer == "A director must approve it [E1]."
    assert [(c.n, c.source_type, c.provenance) for c in out.citations] == [(1, "rag", "POL-APPROVAL")]
    assert hub.calls == [("rag", "search_documents", {"query": Q_DOC})]
    assert out.clarification is None and out.limit_hit is None and out.iterations == 1


async def test_step_chains_discovery_then_metric():
    """The Milestone 1 problem: list_metrics must be seen before get_metric can be called."""
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", Q_DATA))], sql=[metric_reply()],
                      grade=[GOOD], synth=["97 shipments were late [E1]."])
    agent, hub = make_agent(llm)
    out = await agent.ask(Q_DATA)
    assert [c[1] for c in hub.calls] == ["list_metrics", "get_metric"]
    assert "late_shipments" in [u for n, u in llm.log if n == "sql"][0]      # the catalog was shown to the LLM
    assert out.evidence[0].provenance == 'metric=late_shipments params=["2026-09-01", "2026-10-01"]'
    assert len(out.evidence) == 1                      # list_metrics is scratch, not evidence
    assert out.tool_calls_used == 2


async def test_independent_steps_run_in_parallel_dependent_waits():
    q1, q2, q3 = "doc part", "data part for September 2026", "needs both"
    llm = ScriptedLLM(
        plan=[plan_reply(step("s1", "rag", q1), step("s2", "sql", q2), step("s3", "rag", q3, ["s1", "s2"]))],
        step={q1: [calls(("rag.search_documents", {"query": q1}))],
              q3: [calls(("rag.search_documents", {"query": q3}))]},
        sql=[metric_reply()], grade=[GOOD], synth=["done [E1][E2]"])
    agent, hub = make_agent(llm)
    out = await agent.ask("combined")
    assert hub.max_live == 2                              # s1 and s2 overlapped
    assert [c[2].get("query") for c in hub.calls][-1] == q3   # s3 last
    s3_prompt = next(u for n, u in llm.log if n == "step" and f"Sub-question: {q3}" in u)
    assert "POL-APPROVAL" in s3_prompt and "metric=late_shipments" in s3_prompt   # saw its dependencies' results
    assert len(out.evidence) == 2                         # s3 found the same chunk as s1: de-duplicated


async def test_dependent_step_skipped_when_dependency_found_nothing():
    q1, q2 = "first", "second"
    empty = {"chunks": [], "reason": "no_relevant_documents"}
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "rag", q1), step("s2", "rag", q2, ["s1"])), plan_reply(step("s1", "rag", q1))],
                      step={q1: [calls(("rag.search_documents", {"query": q1}))] * 2},
                      grade=[], synth=[])
    agent, hub = make_agent(llm, DataHub({"rag.search_documents": empty}), max_iterations=2)
    out = await agent.ask("q")
    assert not any(c[2].get("query") == q2 for c in hub.calls)
    assert any("step s2 skipped" in e for e in out.errors)


async def test_replans_with_critique_then_answers():
    llm = ScriptedLLM(
        plan=[plan_reply(step("s1", "rag", "policy")), plan_reply(step("s1", "sql", Q_DATA))],
        step={"policy": [calls(("rag.search_documents", {"query": "policy"}))]},
        sql=[metric_reply()],
        grade=[J(sufficient=False, critique="need the numbers from sql"), GOOD],
        synth=["97 [E2]"])
    agent, _ = make_agent(llm)
    out = await agent.ask("q")
    replan_prompt = [u for n, u in llm.log if n == "plan"][1]
    assert "need the numbers from sql" in replan_prompt and "POL-APPROVAL" in replan_prompt
    assert out.iterations == 2 and out.limit_hit is None and len(out.evidence) == 2


async def test_blank_critique_still_gives_planner_replan_context():
    llm = ScriptedLLM(
        plan=[plan_reply(step("s1", "rag", "policy")), plan_reply(step("s1", "sql", Q_DATA))],
        step={"policy": [calls(("rag.search_documents", {"query": "policy"}))]},
        sql=[metric_reply()],
        grade=[J(sufficient=False), GOOD],                  # grader omits the critique
        synth=["97 [E2]"])
    agent, _ = make_agent(llm)
    await agent.ask("q")
    first_prompt, replan_prompt = [u for n, u in llm.log if n == "plan"]
    assert replan_prompt != first_prompt
    assert "Earlier results were not enough" in replan_prompt and "POL-APPROVAL" in replan_prompt


async def test_iteration_limit_answers_from_partial_evidence_and_says_so():
    rounds = 3
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "rag", "p"))] * rounds,
                      step={"p": [calls(("rag.search_documents", {"query": "p"}))] * rounds},
                      grade=[J(sufficient=False, critique="more")] * rounds, synth=["partial [E1]"])
    fresh = [{"chunks": [{"text": f"finding {i}", "source_file": f"DOC-{i}"}], "reason": None} for i in range(3)]
    agent, _ = make_agent(llm, DataHub({"rag.search_documents": fresh}))     # new evidence each round
    out = await agent.ask("q")
    assert out.iterations == 3 and out.limit_hit == "iterations"
    assert "partial evidence" in out.answer and llm.count("plan") == 3


async def test_tool_call_limit_stops_and_is_reported():
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", Q_DATA))], sql=[metric_reply()],
                      grade=[J(sufficient=False, critique="x")], synth=["nothing solid"])
    agent, hub = make_agent(llm, max_tool_calls=1)          # list_metrics spends it, get_metric is refused
    out = await agent.ask(Q_DATA)
    assert [c[1] for c in hub.calls] == ["list_metrics"] and out.limit_hit == "tool_calls" and "tool calls" in out.answer


async def test_no_evidence_gives_honest_answer_without_asking_llm_to_write_one():
    empty = {"chunks": [], "reason": "no_relevant_documents"}
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "rag", "refund"))],
                      step={"refund": [calls(("rag.search_documents", {"query": "refund"}))]})
    agent, _ = make_agent(llm, DataHub({"rag.search_documents": empty}), max_iterations=1)
    out = await agent.ask("refund?")
    assert "could not find" in out.answer and "no relevant documents" in out.answer
    assert llm.count("synth") == 0 and llm.count("grade") == 0


async def test_clarification_interrupts_then_resumes():
    llm = ScriptedLLM(
        plan=[plan_reply(clarification="Which period?"), plan_reply(step("s1", "sql", Q_DATA))],
        sql=[metric_reply()], grade=[GOOD], synth=["97 [E1]"])
    agent, hub = make_agent(llm)
    first = await agent.ask("How are we doing?", thread_id="t1")
    assert first.clarification == "Which period?" and first.answer == "" and hub.calls == []
    second = await agent.resume("t1", "September 2026")
    assert second.clarification is None and second.answer == "97 [E1]"
    assert "September 2026" in [u for n, u in llm.log if n == "plan"][1]


@pytest.mark.parametrize("blank", ["", "   ", "\n\t", None])
async def test_resume_rejects_blank_answer_and_stays_paused(blank):
    llm = ScriptedLLM(
        plan=[plan_reply(clarification="Which period?"), plan_reply(step("s1", "sql", Q_DATA))],
        sql=[metric_reply()], grade=[GOOD], synth=["97 [E1]"])
    agent, _ = make_agent(llm)
    await agent.ask("How are we doing?", thread_id="t1")
    with pytest.raises(ValueError):
        await agent.resume("t1", blank)
    assert await agent.pending_clarification("t1") == "Which period?"
    out = await agent.resume("t1", " September 2026 ")
    assert out.answer == "97 [E1]"
    assert (await agent.thread_values("t1"))["question"] == "How are we doing? (September 2026)"


async def test_clarification_asked_at_most_once():
    llm = ScriptedLLM(plan=[plan_reply(clarification="Which?"), plan_reply(clarification="Again?"),
                            plan_reply(step("s1", "none", "x"))])
    agent, _ = make_agent(llm)
    await agent.ask("vague", thread_id="t")
    out = await agent.resume("t", "this")
    assert out.clarification is None and out.answer.startswith("I cannot answer")
    assert "do not ask for clarification again" in [u for n, u in llm.log if n == "plan"][2]


async def test_out_of_scope_question_is_declined_without_tools_or_llm_answer():
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "none", "hello"))])
    agent, hub = make_agent(llm)
    out = await agent.ask("hello")
    assert out.answer.startswith("I cannot answer this request") and out.citations == []
    assert hub.calls == [] and llm.count("synth") == 0


async def test_truncated_evidence_is_flagged_in_answer():
    cut = {**METRIC, "truncated": True}
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", Q_DATA))], sql=[metric_reply()],
                      grade=[GOOD], synth=["97 [E1]"])
    agent, _ = make_agent(llm, DataHub({"sql.get_metric": cut, "sql.list_metrics": METRICS_LIST}))
    out = await agent.ask(Q_DATA)
    assert "truncated" in out.answer and out.evidence[0].truncated


async def test_invalid_citation_numbers_are_dropped_and_groups_expanded():
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "rag", Q_DOC))],
                      step={Q_DOC: [calls(("rag.search_documents", {"query": Q_DOC}))]},
                      grade=[GOOD], synth=["Director [E1, E7] and [E9]."])
    agent, _ = make_agent(llm)
    out = await agent.ask(Q_DOC)
    assert out.answer == "Director [E1] and ." and [c.n for c in out.citations] == [1]


async def test_failing_tool_is_reported_not_raised():
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "rag", "x"))],
                      step={"x": [calls(("rag.search_documents", {"query": "x"}))] * 3})
    agent, _ = make_agent(llm, DataHub(fail={"search_documents"}), max_iterations=1)
    out = await agent.ask("x")
    assert "boom" in " ".join(out.errors) and "could not find" in out.answer


async def test_timeout_answers_from_partial_evidence():
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "rag", Q_DOC))],
                      step={Q_DOC: [calls(("rag.search_documents", {"query": Q_DOC}))]},
                      grade=[GOOD], synth=["Director [E1]."], delay={"grade": 5})
    agent, _ = make_agent(llm, request_timeout_seconds=0.5)
    out = await agent.ask(Q_DOC)
    assert out.limit_hit == "timeout" and "Director [E1]." in out.answer and "ran out of time" in out.answer


async def test_slow_synthesis_after_timeout_is_capped_by_grace():
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "rag", Q_DOC))],
                      step={Q_DOC: [calls(("rag.search_documents", {"query": Q_DOC}))]},
                      grade=[GOOD], synth=["Director [E1]."], delay={"grade": 5, "synth": 5})
    agent, _ = make_agent(llm, request_timeout_seconds=0.5, synth_grace_seconds=0.5)
    started = time.perf_counter()
    out = await agent.ask(Q_DOC)
    assert time.perf_counter() - started < 2
    assert out.limit_hit == "timeout" and out.citations == []
    assert out.answer.startswith("I found evidence but could not write the answer.") and "ran out of time" in out.answer


async def test_timeout_before_planning_says_not_found_and_is_not_declined():
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "rag", Q_DOC))], delay={"plan": 5})
    agent, hub = make_agent(llm, request_timeout_seconds=0.5)
    out = await agent.ask(Q_DOC)
    assert out.limit_hit == "timeout" and out.answer.startswith("I could not find") and "ran out of time" in out.answer
    assert hub.calls == [] and llm.count("synth") == 0


async def test_follow_up_is_rewritten_with_history():
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "none", "a")), plan_reply(step("s1", "none", "b"))],
                      rewrite=["What about October 2026?"])
    agent, _ = make_agent(llm)
    await agent.ask("late shipments in September 2026?", thread_id="t")
    await agent.ask("and October?", thread_id="t")
    assert llm.count("rewrite") == 1                      # first turn skipped the rewrite call
    assert "Question: What about October 2026?" in [u for n, u in llm.log if n == "plan"][1]


@pytest.mark.parametrize("raw, expected", [
    ('What does "OTIF"', 'What does "OTIF"'),            # a real closing quote is kept
    ('"What does OTIF mean?"', "What does OTIF mean?"),  # one wrapping pair is removed
])
async def test_rewrite_only_strips_a_wrapping_pair_of_quotes(raw, expected):
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "none", "a")), plan_reply(step("s1", "none", "b"))],
                      rewrite=[raw])
    agent, _ = make_agent(llm)
    await agent.ask("what is OTIF?", thread_id="t")
    await agent.ask("and the quoted one?", thread_id="t")
    assert f"Question: {expected}\n" in [u for n, u in llm.log if n == "plan"][1] + "\n"


def test_plan_validation():
    domains = {"sql", "rag"}
    bad = [
        (PlanOutput(steps=[]), "empty"),
        (PlanOutput(steps=[PlanStep(id="a", tool_domain="web", sub_question="q")]), "unknown tool_domain"),
        (PlanOutput(steps=[PlanStep(id="a", tool_domain="sql", sub_question="q", depends_on=["zz"])]), "unknown step"),
        (PlanOutput(steps=[PlanStep(id="a", tool_domain="sql", sub_question="q"),
                           PlanStep(id="a", tool_domain="sql", sub_question="q")]), "unique"),
        (PlanOutput(steps=[PlanStep(id="a", tool_domain="sql", sub_question="q", depends_on=["b"]),
                           PlanStep(id="b", tool_domain="sql", sub_question="q", depends_on=["a"])]), "cycle"),
    ]
    for plan, msg in bad:
        with pytest.raises(ValueError, match=msg):
            validate_plan(plan, domains, may_clarify=True)
    validate_plan(PlanOutput(steps=[], clarification="which?"), domains, may_clarify=True)
    with pytest.raises(ValueError, match="again"):
        validate_plan(PlanOutput(steps=[], clarification="which?"), domains, may_clarify=False)


async def test_failed_call_is_retried_in_the_same_step_with_the_error_message():
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", Q_DATA))], sql=[metric_reply(), metric_reply()],
                      grade=[GOOD], synth=["97 [E1]"])
    agent, hub = make_agent(llm, DataHub({"sql.get_metric": METRIC, "sql.list_metrics": METRICS_LIST},
                                         fail_once={"get_metric"}))
    out = await agent.ask(Q_DATA)
    retry_prompt = [u for n, u in llm.log if n == "sql"][1]
    assert "Cannot filter by 'month'" in retry_prompt and "FAILED" in retry_prompt
    assert [c[1] for c in hub.calls] == ["list_metrics", "get_metric", "get_metric"] and out.iterations == 1
    assert out.errors == []                              # the failure was fixed, so it is not reported as a problem


async def test_failed_call_gives_up_after_max_sql_retries():
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", Q_DATA))], sql=[metric_reply()] * 3)
    agent, hub = make_agent(llm, DataHub({"sql.list_metrics": METRICS_LIST}, always_error={"get_metric": "INVALID_ARGUMENT"}),
                            max_iterations=1, sql_max_retries=2)
    out = await agent.ask(Q_DATA)
    assert [c[1] for c in hub.calls] == ["list_metrics"] + ["get_metric"] * 3 and "could not find" in out.answer


async def test_replan_that_finds_nothing_new_stops_early():
    empty = {"chunks": [], "reason": "no_relevant_documents"}
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "rag", "refund"))] * 3,
                      step={"refund": [calls(("rag.search_documents", {"query": "refund"}))] * 3})
    agent, hub = make_agent(llm, DataHub({"rag.search_documents": empty}), max_iterations=3)
    out = await agent.ask("refund?")
    assert out.limit_hit == "no_progress" and out.iterations == 2 and len(hub.calls) == 2
    assert out.errors == ["rag: no relevant documents for 'refund'"]     # same note is not repeated
    assert answer_count(out.answer, "no relevant documents") == 1


def answer_count(text: str, needle: str) -> int:
    return text.count(needle)


async def test_step_does_not_repeat_an_identical_call():
    same = calls(("rag.search_documents", {"query": Q_DOC}), more=True)
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "rag", Q_DOC))], step={Q_DOC: [same, same]},
                      grade=[GOOD], synth=["Director [E1]."])
    agent, hub = make_agent(llm)
    out = await agent.ask(Q_DOC)
    assert len(hub.calls) == 1 and out.tool_calls_used == 1


async def test_duplicate_chunks_inside_one_batch_become_one_piece_of_evidence():
    twice = {"chunks": APPROVAL["chunks"] * 2, "reason": None}
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "rag", Q_DOC))],
                      step={Q_DOC: [calls(("rag.search_documents", {"query": Q_DOC}))]}, grade=[GOOD], synth=["Director [E1]."])
    agent, _ = make_agent(llm, DataHub({"rag.search_documents": twice}))
    out = await agent.ask(Q_DOC)
    assert len(out.evidence) == 1


class RaisingHub(DataHub):
    """DataHub whose call raises `exc` for the query "boom" (a contract break or a bug in a step)."""

    def __init__(self, exc: Exception) -> None:
        super().__init__({"rag.search_documents": APPROVAL})
        self.exc = exc

    async def call(self, server: str, tool: str, arguments: dict[str, Any] | None = None) -> CallResult:
        if (arguments or {}).get("query") == "boom":
            raise self.exc
        return await super().call(server, tool, arguments)


@pytest.mark.parametrize("exc", [RuntimeError("boom"), asyncio.TimeoutError(), KeyError("text")],
                         ids=["RuntimeError", "TimeoutError", "KeyError"])
async def test_a_crashing_step_fails_alone_and_keeps_the_other_steps_evidence(exc):
    q2 = "Second question?"
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "rag", Q_DOC), step("s2", "rag", q2))],
                      step={Q_DOC: [calls(("rag.search_documents", {"query": Q_DOC}))],
                            q2: [calls(("rag.search_documents", {"query": "boom"}))]},
                      grade=[GOOD], synth=["Director [E1]."])
    agent, _ = make_agent(llm, RaisingHub(exc))
    out = await agent.ask(Q_DOC)
    assert out.limit_hit is None and out.answer == "Director [E1]."
    assert [e.step_id for e in out.evidence] == ["s1"]
    assert out.errors == [f"step s2 failed: {type(exc).__name__}: {exc}"]
