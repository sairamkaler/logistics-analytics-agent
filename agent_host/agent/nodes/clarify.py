"""Clarify node: pause the graph and ask the user a follow-up question.

Exposes `clarify`. Uses LangGraph interrupt(), so on resume the node re-runs from the top.
"""
from __future__ import annotations

from langgraph.types import interrupt

from ..state import AgentState


def clarify(state: AgentState) -> dict:
    """Ask the pending clarification and append the user's reply to the question.

    Args:
        state: Current graph state; must hold `question` and a pending `clarification`.

    Returns:
        A partial state update: the question with the reply appended in parentheses,
        `clarified` set to True, `clarification` cleared, and the assistant/user
        exchange to append to `messages`.
    """
    
    reply = str(interrupt({"question": state["clarification"]}))
    return {
        "question": f"{state['question']} ({reply})",
        "clarified": True,
        "clarification": None,
        "messages": [{"role": "assistant", "content": state["clarification"]}, {"role": "user", "content": reply}],
    }