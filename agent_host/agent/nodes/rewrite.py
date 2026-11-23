"""Rewrite node: turn a follow-up question into a standalone one.

Example: after "What were sales in September?", the follow-up "and for October?"
becomes "What were sales in October?".

On the first turn there is no history, so the question is used as-is (no LLM call).
"""
from __future__ import annotations

import logging

from ...llm.provider import LLMError, OpenAICompatProvider
from ..prompts import REWRITE_SYSTEM
from ..state import AgentState

log = logging.getLogger(__name__)

HISTORY_MESSAGES = 6        # how many earlier messages to show the LLM
MESSAGE_MAX_CHARS = 500     # each earlier message is cut to this length
REWRITE_MAX_CHARS = 600     # a longer rewrite is treated as a bad answer


# === Formatting helpers ===

def _format_history(history: list[dict]) -> str:
    """Return one line per message as 'role: content', with long content cut short."""
    lines = []
    for message in history:
        content = message["content"][:MESSAGE_MAX_CHARS]
        lines.append(f"{message['role']}: {content}")
    return "\n".join(lines)


def _build_prompt(history: list[dict], question: str) -> str:
    """Build the rewrite user prompt from the recent history and the latest message."""
    return f"Conversation:\n{_format_history(history)}\n\nLast message: {question}"


def _clean_llm_output(text: str) -> str:
    """Remove surrounding whitespace, then one pair of double quotes wrapping the whole text."""
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1].strip()
    return text


def _is_usable(rewritten: str) -> bool:
    """Reject empty or suspiciously long rewrites."""
    return 0 < len(rewritten) <= REWRITE_MAX_CHARS


# === Graph node ===

def make_rewrite_node(llm: OpenAICompatProvider):
    """Build the rewrite node from the LLM provider.

    Args:
        llm: Provider used to rewrite follow-up questions.

    Returns:
        An async LangGraph node that sets `question` to a standalone version of
        the latest message.
    """
    async def rewrite(state: AgentState) -> dict:
        """Rewrite the latest message into a standalone question using recent history.

        Args:
            state: Current agent state; reads `messages`, whose last item is the new question.

        Returns:
            A dict with `question`: the rewrite, or the original message on the first
            turn, on an LLM error, or when the rewrite is empty or too long.
        """
        messages = state["messages"]
        question = messages[-1]["content"]
        earlier_messages = messages[:-1]
        history = earlier_messages[-HISTORY_MESSAGES:]

        # First turn: nothing to resolve against, keep the question as-is.
        if not history:
            return {"question": question}

        try:
            raw_answer = await llm.complete(REWRITE_SYSTEM, _build_prompt(history, question))
        except LLMError as exc:
            log.warning("rewrite failed, using original question", extra={"error": str(exc)})
            return {"question": question}

        rewritten = _clean_llm_output(raw_answer)
        if not _is_usable(rewritten):
            return {"question": question}

        return {"question": rewritten}

    return rewrite