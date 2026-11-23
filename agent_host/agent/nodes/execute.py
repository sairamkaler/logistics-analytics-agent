"""Execute node: run the plan's steps in dependency-ordered waves.

Every ready step of a wave runs in parallel. SQL steps go through sql_path.py; other domains
use the discovery -> real call round loop in run_generic_step. All steps share one tool budget.
"""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import date

from ...llm.provider import LLMError, OpenAICompatProvider, complete_structured
from ...mcp_client import CallResult, McpHub
from ...settings import HostSettings
from ..evidence import extract
from ..prompts import STEP_SYSTEM
from ..render import render_evidence
from ..schemas import NO_TOOL, Evidence, PlanStep, StepDecision
from ..sql_path import CatalogCache, run_sql_step
from ..state import AgentState
from ..tool_calls import render_tools, run_tools, validate_decision


# === Constants ===

log = logging.getLogger(__name__)

RESULT_CHARS_FOR_LLM = 4000   # how much of one tool result the LLM sees in the next round


# === Types ===

class _Budget:
    """Tool-call budget shared by every step of one execute() run.

    asyncio runs one coroutine at a time and these methods never await, so parallel steps
    can share this object without a lock.

    Attributes:
        left: Tool calls still available to this run.
        limit_hit: Name of the limit that stopped work (e.g. "tool_calls"), or None.
    """

    def __init__(self, left: int, limit_hit: str | None) -> None:
        self.left = left
        self.limit_hit = limit_hit

    def take(self, wanted: int) -> int:
        """Reserve up to `wanted` calls.

        Returns:
            How many calls were granted (0..wanted). If fewer than wanted were granted,
            the tool-call limit was hit.
        """
        granted = min(wanted, self.left)
        if granted < wanted:
            self.limit_hit = "tool_calls"
        self.left -= granted
        return granted

    def spend(self) -> bool:
        """Reserve exactly one call (used by the SQL path); return False if the budget is empty."""
        return self.take(1) == 1


# === Private helpers ===
# Small helpers (pure functions: no state, easy to test on their own)

def _render_result(r: CallResult) -> str:
    """Render one tool result as text, shown to the LLM in the next round of the same step."""
    args = json.dumps(r.arguments, default=str)
    if r.ok:
        body = r.text[:RESULT_CHARS_FOR_LLM]
    else:
        body = f"FAILED {r.error_code or ''}: {r.error or r.text[:500]}"
    return f"{r.server}.{r.tool}({args}) ->\n{body}"


def _call_key(call) -> str:
    """Return a call's identity: same tool + same arguments (key order ignored) = same call."""
    return f"{call.tool}|{json.dumps(call.arguments, sort_keys=True, default=str)}"


def _evidence_key(item: Evidence) -> tuple[str, str, str]:
    """Return the identity of a piece of evidence, used to spot duplicates."""
    return (item.source_type, item.provenance, item.content)


def _step_prompt(today: str, tools, hints, step: PlanStep,
                 dep_evidence: list[Evidence], seen_results: list[str]) -> str:
    """Build the user prompt for one round of a generic step."""
    prompt = (f"Today: {today}\nAvailable tools:\n{render_tools(tools, hints)}\n\n"
              f"Sub-question: {step.sub_question}")
    if dep_evidence:
        prompt += f"\n\nResults of earlier steps:\n{render_evidence(dep_evidence, numbered=False)}"
    if seen_results:
        prompt += "\n\nTool results so far in this step:\n" + "\n\n".join(seen_results)
    return prompt


# === Core logic ===

def merge_evidence(old: list[Evidence], new: list[Evidence]) -> list[Evidence]:
    """Append `new` to `old`, skipping anything already present.

    Args:
        old: Evidence collected so far; not modified.
        new: Evidence to add. Duplicates inside `new` are skipped too.

    Returns:
        A new list: `old` followed by the unseen items of `new`, in order.
    """
    merged = list(old)
    seen_keys = {_evidence_key(item) for item in old}
    for item in new:
        key = _evidence_key(item)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        merged.append(item)
    return merged


def make_execute_node(hub: McpHub, llm: OpenAICompatProvider, settings: HostSettings):
    """Build the execute graph node.

    Args:
        hub: MCP hub that lists the available tools and runs tool calls.
        llm: Provider that chooses the tool calls for each step.
        settings: Host limits: tool-call budget, rounds per step, catalog TTL.

    Returns:
        The async `execute(state)` node function.
    """
    cache = CatalogCache(settings.catalog_ttl_seconds)     # shared by every request this agent serves

    async def execute(state: AgentState) -> dict:
        """Run every tool step of the plan in waves and collect the evidence.

        Args:
            state: Agent state; reads plan, evidence, errors, tool_calls_used and limit_hit.
                Never mutated.

        Returns:
            A state update with keys `evidence`, `errors`, `tool_calls_used` and `limit_hit`.
        """
        evidence: list[Evidence] = list(state.get("evidence", []))    # copies: never mutate state
        errors: list[str] = list(state.get("errors", []))
        budget = _Budget(left=settings.max_tool_calls - state.get("tool_calls_used", 0),
                         limit_hit=state.get("limit_hit"))
        hints = hub.hints()
        today = date.today().isoformat()

        # One step, generic domains (rag, ...).
        async def choose_calls(prompt: str, tools, first_round: bool) -> StepDecision:
            """Ask the LLM which tool calls to make this round."""
            def check(d: StepDecision):
                """Validate the decision, except an empty decision after round 1."""
                # Round 1 must propose valid calls. Later rounds may return no calls
                # (meaning "I'm done"), but any calls they do propose must be valid.
                if d.calls or first_round:
                    return validate_decision(d, tools)
                return None
            return await complete_structured(llm, STEP_SYSTEM, prompt, StepDecision, validate=check)

        async def run_generic_step(step: PlanStep, tools,
                                   dep_evidence: list[Evidence]) -> tuple[list[Evidence], list[str]]:
            """Run one non-SQL step as rounds of LLM-chosen tool calls.

            Args:
                step: The plan step to answer.
                tools: Tools of the step's domain.
                dep_evidence: Evidence produced by the steps this one depends on.

            Returns:
                The step's evidence and its notes. Notes about failed calls are included
                only when the step produced no evidence.
            """
            step_evidence: list[Evidence] = []   # evidence this step produced
            notes: list[str] = []                # not-found / skipped / limit notes (always reported)
            failure_notes: list[str] = []        # failed calls (reported only if the step got no evidence)
            seen_results: list[str] = []         # rendered results, fed back to the LLM next round
            calls_made: set[str] = set()         # repeating a call cannot give new data

            for round_no in range(settings.max_step_rounds):
                if budget.left <= 0:
                    budget.limit_hit = "tool_calls"
                    notes.append(f"step {step.id}: tool call limit reached")
                    break

                prompt = _step_prompt(today, tools, hints, step, dep_evidence, seen_results)
                try:
                    decision = await choose_calls(prompt, tools, first_round=(round_no == 0))
                except LLMError as exc:
                    notes.append(f"step {step.id}: could not choose tools ({exc})")
                    break

                new_calls = [call for call in decision.calls if _call_key(call) not in calls_made]
                calls_to_run = new_calls[:budget.take(len(new_calls))]
                if not calls_to_run:       # LLM is done, only repeated itself, or budget is empty
                    break
                calls_made.update(_call_key(call) for call in calls_to_run)

                results = await run_tools(hub, calls_to_run)
                for result in results:
                    result_evidence, result_notes = extract(result, step.id)
                    step_evidence.extend(result_evidence)
                    if result.ok:
                        notes.extend(result_notes)
                    else:
                        failure_notes.extend(result_notes)
                    seen_results.append(_render_result(result))

                # Another round if the LLM asked for one (discovery call), or if a call failed
                # (so it can fix its arguments from the error message).
                any_call_failed = any(not result.ok for result in results)
                if not decision.more_calls_needed and not any_call_failed:
                    break

            if step_evidence:
                return step_evidence, notes   # the step worked: earlier failures don't matter
            return step_evidence, notes + failure_notes

        # One step, any domain.
        async def run_step(step: PlanStep, dep_evidence: list[Evidence]) -> tuple[list[Evidence], list[str]]:
            """Run one step on the SQL path or the generic round loop, by its tool domain.

            An unexpected exception fails only this step (no evidence, one note), so the other
            steps of the wave keep their evidence. CancelledError is not an Exception and still
            propagates, so the request timeout keeps working.
            """
            try:
                if step.tool_domain == "sql":
                    return await run_sql_step(step, dep_evidence, hub=hub, llm=llm, settings=settings,
                                              cache=cache, spend=budget.spend)
                tools = [t for t in hub.tools() if t.server == step.tool_domain]
                return await run_generic_step(step, tools, dep_evidence)
            except Exception as exc:
                log.exception("step failed", extra={"step": step.id})
                return [], [f"step {step.id} failed: {type(exc).__name__}: {exc}"]

        # Scheduler: run the plan in waves.
        pending = {step.id: step for step in state["plan"] if step.tool_domain != NO_TOOL}
        evidence_by_step: dict[str, list[Evidence]] = {}   # step id -> the evidence it produced
        failed_step_ids: set[str] = set()                  # steps that produced no evidence (or were skipped)

        while pending:
            # A step is ready when none of its dependencies is still pending.
            ready_steps = [step for step in pending.values()
                           if not (set(step.depends_on) & pending.keys())]
            if not ready_steps:                   # a cycle; validate_plan rules this out
                errors.append("plan has unresolved dependencies: " + ", ".join(pending))
                break

            runnable_steps = []
            for step in ready_steps:
                del pending[step.id]
                failed_dependencies = [dep_id for dep_id in step.depends_on if dep_id in failed_step_ids]
                if failed_dependencies:           # a dependency gave nothing: skip, and fail in turn
                    errors.append(f"step {step.id} skipped: "
                                  f"step {', '.join(failed_dependencies)} produced no evidence")
                    failed_step_ids.add(step.id)
                else:
                    runnable_steps.append(step)

            step_tasks = []
            for step in runnable_steps:
                dep_evidence = []
                for dep_id in step.depends_on:
                    dep_evidence += evidence_by_step.get(dep_id, [])
                step_tasks.append(run_step(step, dep_evidence))

            outcomes = await asyncio.gather(*step_tasks)

            for step, (step_evidence, step_notes) in zip(runnable_steps, outcomes):
                evidence_by_step[step.id] = step_evidence
                errors += [note for note in step_notes if note not in errors]
                if step_evidence:
                    evidence = merge_evidence(evidence, step_evidence)
                else:
                    failed_step_ids.add(step.id)

        used = settings.max_tool_calls - budget.left
        log.info("execute", extra={"evidence": len(evidence), "tool_calls_used": used, "errors": errors[-5:]})
        return {"evidence": evidence, "errors": errors, "tool_calls_used": used, "limit_hit": budget.limit_hit}

    return execute