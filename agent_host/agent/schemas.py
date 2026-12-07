"""Data shapes of the agent: what the LLM returns (PlanOutput, GradeResult) and what the graph stores."""
from __future__ import annotations

from datetime import date
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

NO_TOOL = "none"     # pseudo-domain for requests no source can answer: never executed, synthesize declines them


class PlanStep(BaseModel):
    id: str = Field(description="Short unique id, e.g. 's1'")
    tool_domain: str = Field(description="Server name from the list (e.g. 'rag' or 'sql'), or 'none' if no domain can answer")
    sub_question: str = Field(description="One self-contained question this step answers")
    depends_on: list[str] = Field(default_factory=list,
                                  description="Ids of steps whose results this step needs. Empty if independent.")
    rationale: str = Field(default="", description="One short sentence")


class PlanOutput(BaseModel):
    steps: list[PlanStep] = Field(default_factory=list)
    clarification: str | None = Field(
        default=None, description="Set ONLY if the question is too ambiguous to plan: one short question for the user.")


class GradeResult(BaseModel):
    sufficient: bool = Field(description="True if the evidence answers the question")
    critique: str = Field(default="", description="If not sufficient: what is missing, in one or two sentences")


class PlannedCall(BaseModel):
    tool: str = Field(description="Qualified tool name exactly as listed, e.g. 'sql.get_metric'")
    arguments: dict[str, Any] = Field(default_factory=dict, description="Arguments matching the tool's input schema")
    reason: str = Field(default="", description="One short sentence")


class RoutingDecision(BaseModel):
    calls: list[PlannedCall] = Field(
        default_factory=list,
        description="Tools to call now. Empty only if no tool can help with the question.")
    rationale: str = Field(default="", description="One short sentence on why these tools")


class StepDecision(RoutingDecision):
    """The tool calls an LLM chose for a step, plus whether the step needs to see these results before it can finish."""
    more_calls_needed: bool = Field(
        default=False,
        description="True if you must see these results before you can finish (discovery calls such as "
                    "list_metrics, describe_tables, list_sources). False if these calls complete the sub-question.")


def _all_keys_required(schema: dict[str, Any]) -> None:
    """Mark every property as required in the JSON schema sent to the LLM.

    Parsing stays lenient, but the schema sent to the LLM requires every key (null allowed).
    With optional keys, constrained decoding lets a small model skip start_date/end_date entirely.
    """
    schema["required"] = list(schema.get("properties", {}))


class SqlPlan(BaseModel):
    """One attempt at a data sub-question: a metric request, or (when no metric fits) a SELECT.
    Field order matters: period_quote comes before the dates so the dates are grounded in it."""
    model_config = ConfigDict(json_schema_extra=_all_keys_required)

    use_metric: bool
    metric: str | None = None
    period_quote: str | None = None     # exact words of the question that name the period
    start_date: date | None = None
    end_date: date | None = None
    filters: dict[str, str] = Field(default_factory=dict)
    group_by: str | None = None          # one of the metric's group_by options, for a breakdown
    as_of: date | None = None
    sql: str | None = None
    reason: str = ""


class Evidence(BaseModel):
    """One citable piece of data produced by a tool call."""
    source_type: str                      # rag | sql (the server name)
    content: str
    provenance: str                       # rag: document id | sql: executed SQL, or metric + params
    truncated: bool = False
    step_id: str = ""


class Citation(BaseModel):
    """An [En] marker in the answer, mapped to the source of evidence item n (1-based)."""
    n: int
    source_type: str
    provenance: str


class AgentResult(BaseModel):
    """Outcome of one agent turn: the answer or a pending clarification, plus run details."""
    thread_id: str
    answer: str = ""
    citations: list[Citation] = Field(default_factory=list)
    clarification: str | None = None      # set when the agent is waiting for the user: call resume()
    plan: list[PlanStep] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    limit_hit: str | None = None          # iterations | tool_calls | no_progress | timeout
    iterations: int = 0
    tool_calls_used: int = 0
