"""Unit tests for citation cleanup in the synthesize node."""
from __future__ import annotations

import pytest

from agent_host.agent.nodes.synthesize import _clean_citations


@pytest.mark.parametrize("answer, expected", [
    ("A [E1].", "A [E1]."),                  # valid single citation kept
    ("B [E2, E3].", "B [E2][E3]."),          # grouped citation split
    ("C [E5].", "C ."),                      # out of range dropped
    ("D [E2, E9].", "D [E2]."),              # out-of-range part of a group dropped
    ("E [E0].", "E ."),                      # zero is never a valid citation
    ("F [E1,].", "F [E1]."),                 # trailing comma tolerated
    ("G [E1,\nE2].", "G [E1][E2]."),         # group split across a newline
    ("- [ ] todo", "- [ ] todo"),            # markdown checkbox is not a citation
    ("H [,]", "H [,]"),                      # no marker: left alone
    ("J [x](link)", "J [x](link)"),          # markdown link untouched
    ("In [2024] sales rose.", "In [2024] sales rose."),  # plain bracketed year is not a citation
    ("See items[3] [E1].", "See items[3] [E1]."),        # in-range plain number is not a citation
])
def test_clean_citations(answer: str, expected: str) -> None:
    assert _clean_citations(answer, evidence_count=3) == expected


def test_clean_citations_with_no_evidence_drops_every_marker() -> None:
    assert _clean_citations("Hello [E1][E2, E3] in [2026].", evidence_count=0) == "Hello  in [2026]."


# ---- synthesize node: regression tests -------------------------------------------------

from agent_host.agent.nodes.synthesize import make_synthesize_node  # noqa: E402
from agent_host.agent.schemas import Evidence, PlanStep  # noqa: E402
from agent_host.llm.provider import LLMError  # noqa: E402
from agent_host.settings import HostSettings  # noqa: E402


class _LLM:
    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply
        self.calls = 0

    async def complete(self, system: str, user: str, *, json_schema=None) -> str:
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def _state(**kw):
    return {"question": "q", "plan": [], "evidence": [], "errors": [], "limit_hit": None, **kw}


_EVIDENCE = [Evidence(source_type="rag", content="Directors approve.", provenance="POL-1")]


async def test_bracketed_numbers_in_error_text_are_kept_when_there_is_no_evidence() -> None:
    synthesize = make_synthesize_node(_LLM("unused"), HostSettings())
    out = await synthesize(_state(errors=["search failed: HTTP [503] from upstream"]))
    assert "HTTP [503] from upstream" in out["final_answer"] and out["citations"] == []


async def test_replan_with_no_tool_steps_still_answers_from_collected_evidence() -> None:
    llm = _LLM("Directors approve [E1].")
    synthesize = make_synthesize_node(llm, HostSettings())
    plan = [PlanStep(id="s1", tool_domain="none", sub_question="q")]
    out = await synthesize(_state(plan=plan, evidence=_EVIDENCE))
    assert out["final_answer"] == "Directors approve [E1]." and [c.n for c in out["citations"]] == [1]
    assert llm.calls == 1


async def test_llm_failure_does_not_leak_exception_text_to_user() -> None:
    err = LLMError("LLM call failed (http://internal-llm:11434/v1): ConnectError: refused")
    synthesize = make_synthesize_node(_LLM(err), HostSettings())
    out = await synthesize(_state(evidence=_EVIDENCE))
    assert "internal-llm" not in out["final_answer"] and "ConnectError" not in out["final_answer"]
    assert out["final_answer"].startswith("I found evidence but could not write the answer")


async def test_quoted_bracketed_number_is_not_linked_to_evidence() -> None:
    synthesize = make_synthesize_node(_LLM("The log shows items[1] failed [E1]."), HostSettings())
    out = await synthesize(_state(evidence=_EVIDENCE * 2))
    assert out["final_answer"] == "The log shows items[1] failed [E1]." and [c.n for c in out["citations"]] == [1]


async def test_llm_failure_reply_has_no_truncation_note() -> None:
    truncated = [Evidence(source_type="sql", content="rows", provenance="q1", truncated=True)]
    synthesize = make_synthesize_node(_LLM(LLMError("down")), HostSettings())
    out = await synthesize(_state(evidence=truncated))
    assert out["final_answer"] == "I found evidence but could not write the answer."
