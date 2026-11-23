"""The LangGraph flow and the Agent wrapper that runs it (limits, timeout, clarification)."""
from __future__ import annotations

import asyncio
import logging
import uuid

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from ..llm.provider import OpenAICompatProvider
from ..mcp_client import McpHub
from ..settings import HostSettings
from .nodes.clarify import clarify
from .nodes.execute import make_execute_node
from .nodes.grade_evidence import make_grade_node
from .nodes.plan import make_plan_node
from .nodes.rewrite import make_rewrite_node
from .nodes.synthesize import _LLM_FAILED, _limit_note, make_synthesize_node
from .schemas import NO_TOOL, AgentResult
from .state import AgentState

log = logging.getLogger(__name__)


def _after_plan(state: AgentState) -> str:
    """Route after planning: clarify, execute if any step uses a tool, otherwise synthesize."""
    if state.get("clarification"):
        return "clarify"

    for step in state["plan"]:
        if step.tool_domain != NO_TOOL:
            return "execute"
        
    return "synthesize"


def _clarification_in(snapshot) -> str | None:
    """Return the question the run is paused on (a node called interrupt), or None if nothing is waiting."""
    for task in snapshot.tasks:
        for paused in task.interrupts:
            payload = paused.value
            if isinstance(payload, dict) and "question" in payload:
                return payload["question"]
    return None


def _after_grade(state: AgentState) -> str:
    """Route after grading: synthesize when sufficient or a limit was hit, otherwise plan again."""
    if state.get("sufficient"):
        return "synthesize"

    if state.get("limit_hit"):
        return "synthesize"

    return "plan"


class Agent:
    """Question-answering agent: the compiled LangGraph flow plus limits, timeout and clarification.

    Flow: rewrite -> plan -> [clarify] -> execute -> grade_evidence -> (plan again | synthesize).

    Attributes:
        graph: The compiled LangGraph graph, checkpointed per thread.
    """

    def __init__(self, hub: McpHub, llm: OpenAICompatProvider, settings: HostSettings, checkpointer=None) -> None:
        """Build and compile the graph.

        Args:
            hub: Connected MCP servers used by plan and execute.
            llm: Provider shared by every LLM-backed node.
            settings: Host limits (rounds, tool calls, timeout).
            checkpointer: LangGraph checkpointer for thread state; an InMemorySaver if None.
        """
        self._settings = settings
        self._synthesize = make_synthesize_node(llm, settings)
        g = StateGraph(AgentState)
        g.add_node("rewrite", make_rewrite_node(llm))
        g.add_node("plan", make_plan_node(hub, llm))
        g.add_node("clarify", clarify)
        g.add_node("execute", make_execute_node(hub, llm, settings))
        g.add_node("grade_evidence", make_grade_node(llm, settings))
        g.add_node("synthesize", self._synthesize)
        g.add_edge(START, "rewrite")
        g.add_edge("rewrite", "plan")
        g.add_conditional_edges("plan", _after_plan, ["clarify", "execute", "synthesize"])
        g.add_edge("clarify", "plan")
        g.add_edge("execute", "grade_evidence")
        g.add_conditional_edges("grade_evidence", _after_grade, ["plan", "synthesize"])
        g.add_edge("synthesize", END)
        self.graph = g.compile(checkpointer=checkpointer or InMemorySaver())

    async def ask(self, question: str, thread_id: str | None = None) -> AgentResult:
        """Answer one user turn.

        Per-turn fields are reset; messages and the thread persist.

        Args:
            question: The user's message.
            thread_id: Thread to continue; a new one is created if None.

        Returns:
            The answer with citations, or a pending `clarification` and an empty answer.
        """
        thread_id = thread_id or uuid.uuid4().hex
        turn: AgentState = {
            "messages": [{"role": "user", "content": question}],
            "question": question,
            "plan": [],
            "evidence": [],
            "iterations": 0, 
            "tool_calls_used": 0, "final_answer": "",
            "citations": [], "errors": [], "critique": "", "sufficient": False, "last_evidence_count": 0, "clarification": None,
            "clarified": False, "limit_hit": None,
        }
        return await self._run(turn, thread_id)

    async def resume(self, thread_id: str, answer: str) -> AgentResult:
        """Continue a run that returned `clarification`.

        Args:
            thread_id: Thread paused on the clarification.
            answer: The user's reply to the clarification question.

        Returns:
            The result of the resumed run.

        Raises:
            ValueError: If `answer` is not a string or is blank; the thread stays paused.
        """
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("answer must be a non-empty string")
        return await self._run(Command(resume=answer.strip()), thread_id)

    async def thread_values(self, thread_id: str) -> dict | None:
        """Return the stored state of a thread, or None if it never ran."""
        snap = await self.graph.aget_state({"configurable": {"thread_id": thread_id}})
        return dict(snap.values) if snap.values else None

    async def pending_clarification(self, thread_id: str) -> str | None:
        """Return the question the agent is waiting on, or None if the thread is not paused."""
        return _clarification_in(await self.graph.aget_state({"configurable": {"thread_id": thread_id}}))

    async def _run(self, graph_input, thread_id: str) -> AgentResult:
        """Invoke the graph under the request timeout and build the result from the stored state."""
        config = {"configurable": {"thread_id": thread_id}}
        try:
            async with asyncio.timeout(self._settings.request_timeout_seconds):
                await self.graph.ainvoke(graph_input, config)
        except TimeoutError:
            log.warning("request timeout", extra={"thread_id": thread_id})
            await self._answer_from_partial(config)
        snap = await self.graph.aget_state(config)
        clarification = _clarification_in(snap)
        values = snap.values
        return AgentResult(
            thread_id=thread_id,
            answer="" if clarification else values.get("final_answer", ""),
            citations=values.get("citations", []),
            clarification=clarification,
            plan=values.get("plan", []), evidence=values.get("evidence", []),
            errors=values.get("errors", []), limit_hit=values.get("limit_hit"),
            iterations=values.get("iterations", 0), tool_calls_used=values.get("tool_calls_used", 0))

    async def _answer_from_partial(self, config) -> None:
        """Write an answer after a timeout from whatever the last finished node stored."""
        snap = await self.graph.aget_state(config)
        values = dict(snap.values)
        values["limit_hit"] = "timeout"
        try:
            async with asyncio.timeout(self._settings.synth_grace_seconds):
                patch = await self._synthesize(values)
        except TimeoutError:
            # Only an LLM-written answer can time out, so there is evidence but no draft to cite from.
            log.warning("synthesis timeout", extra={"thread_id": config["configurable"]["thread_id"]})
            answer = f"{_LLM_FAILED}\n\nNote: {_limit_note('timeout', self._settings)}"
            patch = {"final_answer": answer, "citations": [],
                     "messages": [{"role": "assistant", "content": answer}]}
        await self.graph.aupdate_state(config, {**patch, "limit_hit": "timeout"}, as_node="synthesize")
