"""Synthesize node: answer ONLY from the evidence, with inline [En] citations mapped to provenance."""
from __future__ import annotations

import logging
import re

from ...llm.provider import LLMError, OpenAICompatProvider
from ...settings import HostSettings
from ..prompts import SYNTH_SYSTEM
from ..render import render_evidence
from ..schemas import NO_TOOL, Citation
from ..state import AgentState

log = logging.getLogger(__name__)

# [E1], or a group like [E2, E3]. Plain bracketed numbers ([2024], items[3]) are never citations.
_CITATION_GROUP = re.compile(r"\[\s*(E\d+(?:\s*,\s*E\d+)*)\s*,?\s*\]")
_SINGLE_CITATION = re.compile(r"\[E(\d+)\]")

_MAX_ERRORS_SHOWN = 4
_CANNOT_ANSWER = ("I cannot answer this request. I only answer questions from the company documents "
                  "and logistics data.")
_LLM_FAILED = "I found evidence but could not write the answer."


def _limit_note(limit: str | None, settings: HostSettings) -> str:
    """Return the user-facing note for a stop limit, or "" when no limit was hit."""
    return {
        "iterations": f"I stopped after {settings.max_iterations} rounds of searching, so this is based on partial evidence.",
        "tool_calls": f"I reached the limit of {settings.max_tool_calls} tool calls, so this is based on partial evidence.",
        "no_progress": "Searching again did not turn up anything new, so I stopped.",
        "timeout": f"I ran out of time ({settings.request_timeout_seconds:g}s), so this is based on partial evidence.",
    }.get(limit or "", "")


def _bullet_list_of_recent_errors(errors: list[str]) -> str:
    """Return the most recent errors as a bulleted list."""
    return "\n".join(f"- {error}" for error in errors[-_MAX_ERRORS_SHOWN:])


def _clean_citations(answer: str, evidence_count: int) -> str:
    """Split grouped citations ([E2, E3] -> [E2][E3]) and drop markers with no matching evidence."""
    def rewrite_citation(match: re.Match[str]) -> str:
        numbers = [int(number) for number in re.findall(r"\d+", match.group(1))]
        return "".join(f"[E{number}]" for number in numbers if 1 <= number <= evidence_count)

    return _CITATION_GROUP.sub(rewrite_citation, answer).strip()


async def _draft_answer(llm: OpenAICompatProvider, state: AgentState) -> str:
    """Return the answer text before notes are added.

    The answer is a refusal, a no-evidence reply, or one written from the evidence (with its
    citations cleaned). Only the last one calls the LLM, so every answer it writes is grounded
    in tool results.
    """
    evidence = state.get("evidence", [])
    errors = state.get("errors", [])
    plan = state.get("plan", [])

    # An empty plan (a timeout before planning) is not out of scope: it falls through to "could not find".
    # A re-plan that gives up (all NO_TOOL) after earlier rounds found evidence is not out of scope either.
    out_of_scope = bool(plan) and all(step.tool_domain == NO_TOOL for step in plan) and not evidence
    if out_of_scope:
        return _CANNOT_ANSWER

    if not evidence:
        # nothing to base an answer on: do not ask the LLM
        answer = "I could not find an answer in the available sources."
        if errors:
            answer += "\n" + _bullet_list_of_recent_errors(errors)
        return answer

    prompt = f"Question: {state['question']}\n\nEvidence:\n{render_evidence(evidence)}"
    if errors:
        prompt += (
            "\n\nProblems while collecting evidence (later evidence may have resolved them):\n"
            + _bullet_list_of_recent_errors(errors)
        )
    try:
        draft = await llm.complete(SYNTH_SYSTEM, prompt)
    except LLMError:
        log.exception("synthesize: LLM call failed")   # details stay in the logs, not in the user's answer
        return _LLM_FAILED
    # Only LLM text holds citations; error text in the other replies may contain brackets like "[503]".
    return _clean_citations(draft, len(evidence))


def make_synthesize_node(llm: OpenAICompatProvider, settings: HostSettings):
    """Build the synthesize node from the answer LLM and the host limits.

    Args:
        llm: Provider used to write the answer from the evidence.
        settings: Host settings; their limits are quoted in the stop-limit note.

    Returns:
        An async LangGraph node that writes the final cited answer.
    """
    async def synthesize(state: AgentState) -> dict:
        """Write the final answer, map its [En] markers to citations, and append any notes.

        Args:
            state: Current agent state; reads `question`, `evidence`, `errors`, `plan`
                and `limit_hit`.

        Returns:
            A dict with `final_answer`, `citations` (only evidence the answer cites) and
            the assistant message to append to `messages`.
        """
        evidence = state.get("evidence", [])

        answer = await _draft_answer(llm, state)

        cited_numbers = sorted({int(number) for number in _SINGLE_CITATION.findall(answer)
                                if 1 <= int(number) <= len(evidence)})
        citations = []
        for number in cited_numbers:
            item = evidence[number - 1]
            citations.append(Citation(n=number, source_type=item.source_type, provenance=item.provenance))

        # An uncited answer may rest on any evidence; the LLM-failure reply rests on none.
        if answer == _LLM_FAILED:
            numbers_to_check = []
        else:
            numbers_to_check = cited_numbers or range(1, len(evidence) + 1)
        truncated_numbers = [number for number in numbers_to_check if evidence[number - 1].truncated]
        answer_already_mentions_truncation = "truncat" in answer.lower()
        if truncated_numbers and not answer_already_mentions_truncation:
            truncated_refs = ", ".join(f"[E{number}]" for number in truncated_numbers)
            answer += f"\n\nNote: the results for {truncated_refs} were truncated at the row limit and may be incomplete."

        limit_note = _limit_note(state.get("limit_hit"), settings)
        if limit_note:
            answer += f"\n\nNote: {limit_note}"

        return {"final_answer": answer, "citations": citations,
                "messages": [{"role": "assistant", "content": answer}]}

    return synthesize
