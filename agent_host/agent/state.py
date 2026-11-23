"""Shared state of the agent graph: the fields every node reads and returns updates for."""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from .schemas import Citation, Evidence, PlanStep


class AgentState(TypedDict, total=False):
    """State of one agent thread; nodes return partial updates.

    `messages` is appended to (operator.add) and persists across turns; Agent.ask resets the
    per-turn fields at the start of every turn.
    """
    messages: Annotated[list[dict[str, str]], operator.add]   # {"role": "user"|"assistant", "content": ...}
    question: str                  # standalone form of the user's question (set by rewrite)
    plan: list[PlanStep]
    evidence: list[Evidence]
    iterations: int
    tool_calls_used: int
    final_answer: str
    citations: list[Citation]
    errors: list[str]
    # control fields
    critique: str                  # grader's feedback for the next plan
    sufficient: bool               # grader's verdict
    last_evidence_count: int       # to detect a round that found nothing new
    clarification: str | None      # question for the user; routes to the clarify node
    clarified: bool                # ask for clarification at most once per question
    limit_hit: str | None
