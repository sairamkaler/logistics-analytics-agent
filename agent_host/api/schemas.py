"""Wire models of the HTTP API. The frontend depends on these: change them deliberately."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ..agent.schemas import Citation, Evidence


class ChatRequest(BaseModel):
    """The JSON body that POST /v1/chat accepts."""

    message: str = Field(min_length=1, description="The user's question, or the answer to a clarifying question")
    thread_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$",
                                  description="Omit to start a conversation; send it back to continue one")


class ChatResponse(BaseModel):
    """The JSON body POST /v1/chat returns once the agent has finished."""
    thread_id: str
    answer: str = ""                            # empty while `clarification` is set
    clarification: str | None = None            # send the user's reply as the next message of the same thread
    citations: list[Citation] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    limit_hit: str | None = None                # iterations | tool_calls | no_progress | timeout
    iterations: int = 0
    tool_calls_used: int = 0
    elapsed_ms: float = 0.0


# ---- Other endpoints -----------------------------------------------------------------------------------
class Message(BaseModel):
    """One turn of a conversation, as returned by GET /v1/threads/{id}."""

    role: Literal["user", "assistant"]
    content: str


class ThreadResponse(BaseModel):
    """The JSON body GET /v1/threads/{id} returns: the history and latest answer's sources."""

    thread_id: str
    messages: list[Message]
    pending_clarification: str | None = None
    citations: list[Citation] = Field(default_factory=list)       # of the latest answer
    evidence: list[Evidence] = Field(default_factory=list)


class Health(BaseModel):
    """The liveness body of GET /healthz."""

    status: Literal["ok"] = "ok"


class Component(BaseModel):
    """Readiness of one dependency (an MCP server or the LLM)."""

    ok: bool
    error: str | None = None


class Ready(BaseModel):
    """The readiness body of GET /readyz.

    Attributes:
        status: "ready", "degraded" (some MCP servers down but allowed), or "unavailable".
        servers: Readiness per MCP server name.
        llm: LLM readiness, or None when the provider has no ping.
    """

    status: Literal["ready", "degraded", "unavailable"]
    servers: dict[str, Component]
    llm: Component | None = None
