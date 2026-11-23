"""Plan node: break the user's question into steps, each assigned to a domain (MCP server).

Steps can depend on each other. If the question is too vague, the planner may ask
for clarification instead, but only once per question.
"""
from __future__ import annotations

import logging
from datetime import date

from ...llm.provider import OpenAICompatProvider, complete_structured
from ...mcp_client import McpHub
from ..prompts import PLAN_SYSTEM
from ..render import one_line
from ..schemas import NO_TOOL, PlanOutput
from ..state import AgentState

log = logging.getLogger(__name__)

HINT_MAX_CHARS = 1000
EVIDENCE_MAX_CHARS = 500


# === Validation ===
# Each check raises ValueError with a message written for the LLM:
# complete_structured feeds it back as a hint for one repair retry.

def validate_plan(plan: PlanOutput, domains: set[str], *, may_clarify: bool) -> None:
    """Raise ValueError if the plan cannot be executed.

    Args:
        plan: Planner output to check.
        domains: Names of the connected MCP servers; `NO_TOOL` is always accepted too.
        may_clarify: Whether the planner may still ask for clarification this conversation.

    Raises:
        ValueError: If clarification is not allowed, steps are empty, step ids repeat,
            a tool_domain is unknown, a dependency is missing or self-referential, or
            the dependencies form a cycle. The message is phrased for the LLM.
    """
    if plan.clarification:
        if not may_clarify:
            raise ValueError("do not ask for clarification again; plan with the most reasonable assumption")
        return  # a clarification needs no steps

    if not plan.steps:
        raise ValueError("steps is empty; add at least one step or ask for clarification")

    step_ids = [step.id for step in plan.steps]
    if len(set(step_ids)) != len(step_ids):
        raise ValueError(f"step ids must be unique, got {step_ids}")

    valid_domains = domains | {NO_TOOL}
    for step in plan.steps:
        if step.tool_domain not in valid_domains:
            raise ValueError(
                f"unknown tool_domain '{step.tool_domain}'. Valid: {', '.join(sorted(valid_domains))}"
            )
        for dep in step.depends_on:
            if dep == step.id:
                raise ValueError(f"step {step.id} cannot depend on itself")
            if dep not in step_ids:
                raise ValueError(f"step {step.id} depends on unknown step '{dep}'. Step ids: {step_ids}")

    if _has_cycle(plan):
        raise ValueError("depends_on contains a cycle")


def _has_cycle(plan: PlanOutput) -> bool:
    """Return True if the steps' depends_on links form a cycle.

    Repeatedly remove steps that are ready to run. If we get stuck, there is a cycle.
    """
    waiting_on = {}

    for step in plan.steps:
        waiting_on[step.id] = set(step.depends_on)

    while waiting_on:
        ready = [sid for sid, deps in waiting_on.items() if not deps & waiting_on.keys()]
        if not ready:
            return True  # every remaining step waits on another remaining step
        for sid in ready:
            del waiting_on[sid]

    return False


# === Prompt building ===

def _describe_domains(domains: list[str], hints: dict[str, str]) -> str:
    """Return one line per domain with its server hint, capped at HINT_MAX_CHARS."""
    lines = []
    for domain in domains:
        lines.append(f"- {domain}: {one_line(hints.get(domain, ''), HINT_MAX_CHARS)}")

    return "\n".join(lines)


def _describe_evidence(evidence: list) -> str:
    """Return one line per evidence item, or "(nothing)" when there is none."""
    if not evidence:
        return "(nothing)"
    return "\n".join(
        f"- {e.source_type}: {e.provenance} — {one_line(e.content, EVIDENCE_MAX_CHARS)}"
        for e in evidence
    )


def _build_prompt(state: AgentState, domains: list[str], hints: dict[str, str]) -> str:
    """Build the planner user prompt, adding the critique and evidence on a re-plan."""
    prompt = (
        f"Today: {date.today().isoformat()}\n"
        f"Domains:\n{_describe_domains(domains, hints)}\n\n"
        f"Question: {state['question']}"
    )

    # On a re-plan, tell the LLM why the last attempt fell short and what we already have.
    if state.get("critique"):
        prompt += (
            "\n\nEarlier results were not enough.\n"
            f"Critique: {state['critique']}\n"
            f"Evidence so far:\n{_describe_evidence(state.get('evidence', []))}"
        )

    return prompt


# === Graph node ===

def make_plan_node(hub: McpHub, llm: OpenAICompatProvider):
    """Build the plan node from the MCP hub and the planner LLM.

    Args:
        hub: Connected MCP servers; supplies the tool domains and their hints.
        llm: Provider used to call the planner model.

    Returns:
        An async LangGraph node that produces a validated plan or a clarification request.
    """

    async def plan(state: AgentState) -> dict:
        """Ask the planner LLM for a validated plan and return it as a partial state update.

        Args:
            state: Current agent state; reads `question`, `clarified`, `critique` and `evidence`.

        Returns:
            A dict with `plan` (the list of steps) and `clarification` (the question to ask
            the user, or None).
        """
        domains = sorted({tool.server for tool in hub.tools()})
        known_domains = set(domains)
        may_clarify = not state.get("clarified")

        # complete_structured's validate hook takes only the plan, so bind the per-call context here.
        def check_plan(p: PlanOutput) -> None:
            """Validate p against this call's domains and clarification allowance."""
            validate_plan(p, known_domains, may_clarify=may_clarify)

        result = await complete_structured(
            llm,
            PLAN_SYSTEM,
            _build_prompt(state, domains, hub.hints()),
            PlanOutput,
            validate=check_plan)

        steps = [step.model_dump() for step in result.steps]
        log.info("plan", extra={
            "question": state["question"],
            "steps": steps,
            "clarification": result.clarification,
        })

        return {"plan": result.steps, "clarification": result.clarification}

    return plan