"""Data models for MCP server specs, tool listings and tool-call results."""
from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ServerSpec(BaseModel):
    """Configuration for one MCP server, as read from the servers file.

    Attributes:
        name: Unique server name; also the prefix of qualified tool names.
        url: Streamable HTTP endpoint of the server.
        auth_env: Name of the variable holding the bearer token; None means no auth.
        timeout_seconds: Limit for connecting and for each tool call attempt.
        expected_tools: Tools the server must offer, or startup fails.
        hint: Short description of the server, passed on to the agent.
    """

    name: str
    url: str
    auth_env: str | None = None
    timeout_seconds: float = 30.0
    expected_tools: list[str] = Field(default_factory=list)
    hint: str = ""


class ServerStatus(str, Enum):
    """Whether a configured server connected at startup."""

    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"


class ToolInfo(BaseModel):
    """One tool offered by a connected server."""

    server: str
    name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)

    @property
    def qualified_name(self) -> str:
        """Return the tool name prefixed with its server, as `server.tool`."""
        return f"{self.server}.{self.name}"


class CallResult(BaseModel):
    """Outcome of one tool call; failures are reported here instead of raised.

    Attributes:
        ok: True only if the call completed and the server did not flag an error.
        error_code: Code parsed from the tool's error payload, when is_error is set.
        text: Text content blocks joined by newlines.
        attempts: Number of attempts made, including retries.
    """

    server: str
    tool: str
    arguments: dict[str, Any]
    ok: bool
    is_error: bool = False           # server returned an isError result
    error_code: str | None = None
    text: str = ""
    data: Any = None                 # structured content when the server provides it
    latency_ms: float
    attempts: int = 1
    error: str | None = None         # transport-level failure message
