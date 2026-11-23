"""Grade retrieved evidence and route the agent to synthesis or back to planning.

The grade node judges whether the evidence answers the question; if not, it hands
a critique to the planner and sets any stop limit that ends the loop.
"""
from __future__ import annotations

import logging

from ...llm.provider import LLMError, OpenAICompatProvider, complete_structured
from ...settings import HostSettings
from ..prompts import GRADE_SYSTEM
from ..render import render_evidence
from ..schemas import GradeResult
from ..state import AgentState

log = logging.getLogger(__name__)


def make_grade_node(llm: OpenAICompatProvider, settings: HostSettings):
    """Build the grade node from the grader LLM and the round / tool-call limits.

    Args:
        llm: Provider used to call the grader model.
        settings: Host settings supplying `max_iterations` and `max_tool_calls`.

    Returns:
        An async LangGraph node that grades one plan -> execute round and returns
        the routing fields read by `_after_grade`.
    """

    async def grade(state: AgentState) -> dict:
        """Grade one plan -> execute round and return the routing fields for _after_grade.

        Args:
            state: Current agent state; reads `question`, `evidence`, `errors`,
                `iterations`, `limit_hit`, `last_evidence_count` and `tool_calls_used`.

        Returns:
            A partial state update with `iterations`, `limit_hit` (None, an
            execute-set limit, "no_progress", "iterations" or "tool_calls"),
            `last_evidence_count`, `critique` (empty when sufficient) and `sufficient`.
        """

        
        # Read inputs; the round counter is increased only here.
        iterations = state.get("iterations", 0) + 1
        evidence = state.get("evidence", [])
        errors = state.get("errors", [])

        # No evidence: skip the LLM and pass the last errors to the planner as the critique.
        if not evidence:
            grade_result = GradeResult(sufficient=False,
                                       critique="No evidence was retrieved. " + "; ".join(errors[-3:]))

        # Ask the grader LLM; if it fails, accept the evidence rather than discard it.
        else:
            user = f"Question: {state['question']}\n\nEvidence:\n{render_evidence(evidence, per_item=1200, total=6000)}"
            try:
                grade_result = await complete_structured(llm, GRADE_SYSTEM, user, GradeResult)
            except LLMError as exc:
                log.warning("grading failed, accepting evidence", extra={"error": str(exc)})
                grade_result = GradeResult(sufficient=True)

        # An insufficient verdict with a blank critique would give the planner no re-plan context.
        if not grade_result.sufficient and not grade_result.critique.strip():
            grade_result.critique = "The evidence does not fully answer the question; plan only what is still missing."

        # Sufficient clears the limit; otherwise keep any limit execute already set.
        limit = None if grade_result.sufficient else state.get("limit_hit")

        # Stop checks, first match wins: no_progress -> iterations -> tool_calls.
        if not grade_result.sufficient and not limit:
            if iterations > 1 and len(evidence) == state.get("last_evidence_count", 0):
                limit = "no_progress"
            elif iterations >= settings.max_iterations:
                limit = "iterations"
            elif state.get("tool_calls_used", 0) >= settings.max_tool_calls:
                limit = "tool_calls"

        # Log the verdict and return the partial state update for LangGraph.
        log.info("grade", extra={"sufficient": grade_result.sufficient, "critique": grade_result.critique,
                                 "iterations": iterations, "limit_hit": limit})
        return {"iterations": iterations, "limit_hit": limit, "last_evidence_count": len(evidence),
                "critique": "" if grade_result.sufficient else grade_result.critique,
                "sufficient": grade_result.sufficient}

    return grade