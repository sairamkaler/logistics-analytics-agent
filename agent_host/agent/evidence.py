"""Turn MCP tool results into numbered-citable Evidence. Discovery tools (list_metrics, ...) yield none."""
from __future__ import annotations

import json
from typing import Any, Callable

from ..mcp_client import CallResult
from .schemas import Evidence


# === Constants & types ===

MAX_ROWS_SHOWN = 40

ExtractorFn = Callable[[CallResult, str], tuple[list[Evidence], list[str]]]


# === Private helpers ===

def _parse_payload(result: CallResult) -> dict[str, Any]:
    """Return the result's payload as a dict, from `data` or parsed `text`; {} if neither works."""
    payload = result.data
    if payload is None:
        try:
            payload = json.loads(result.text)
        except ValueError:
            return {}
    return payload if isinstance(payload, dict) else {}


def _format_table(payload: dict[str, Any]) -> str:
    """Format a columns/rows payload as a plain-text table, capped at MAX_ROWS_SHOWN rows."""
    columns = payload.get("columns") or []
    rows = payload.get("rows") or []

    header_line = " | ".join(str(col) for col in columns)
    row_lines = [
        " | ".join(str(cell) for cell in row)
        for row in rows[:MAX_ROWS_SHOWN]
    ]
    lines = [header_line, *row_lines]

    hidden_row_count = len(rows) - MAX_ROWS_SHOWN
    if hidden_row_count > 0:
        lines.append(f"... {hidden_row_count} more rows not shown")

    return "\n".join(lines)


def _extract_rag_search(result: CallResult, step_id: str) -> tuple[list[Evidence], list[str]]:
    """Return one Evidence per RAG chunk, or a "no relevant documents" note when there are none."""
    payload = _parse_payload(result)
    chunks = payload.get("chunks") or []
    if not chunks:
        query = result.arguments.get("query", "")
        return [], [f"rag: no relevant documents for '{query}'"]

    evidence = [
        Evidence(
            source_type=result.server,
            content=chunk["text"],
            provenance=str(chunk.get("source_file") or "unknown"),
            step_id=step_id,
        )
        for chunk in chunks
    ]
    return evidence, []


def _extract_sql_metric(result: CallResult, step_id: str) -> tuple[list[Evidence], list[str]]:
    """Return one Evidence for a metric result: its definition and table, with metric/params as provenance."""
    payload = _parse_payload(result)
    metric_name = payload.get("metric", "")
    unit = payload.get("unit", "")
    definition = payload.get("definition", "")
    content = f"{metric_name} ({unit}): {definition}\n{_format_table(payload)}"

    provenance_metric = payload.get("metric", result.arguments.get("metric"))
    serialized_params = json.dumps(payload.get("params", []))
    filters = result.arguments.get("filters")
    filter_suffix = f" filters={json.dumps(filters)}" if filters else ""
    provenance = f"metric={provenance_metric} params={serialized_params}{filter_suffix}"

    evidence = Evidence(
        source_type=result.server,
        content=content,
        step_id=step_id,
        provenance=provenance,
        truncated=bool(payload.get("truncated")),
    )
    return [evidence], []


def _extract_sql_query(result: CallResult, step_id: str) -> tuple[list[Evidence], list[str]]:
    """Return one Evidence for a read-only SQL result, with the executed SQL as provenance."""
    payload = _parse_payload(result)
    evidence = Evidence(
        source_type=result.server,
        content=_format_table(payload),
        step_id=step_id,
        provenance=str(result.arguments.get("sql", "")),
        truncated=bool(payload.get("truncated")),
    )
    return [evidence], []


# === Dispatch ===

EXTRACTORS: dict[str, ExtractorFn] = {
    "rag.search_documents": _extract_rag_search,
    "sql.get_metric": _extract_sql_metric,
    "sql.execute_readonly_sql": _extract_sql_query,
}


def extract(result: CallResult, step_id: str) -> tuple[list[Evidence], list[str]]:
    """Dispatch a tool result to its registered extractor.

    Args:
        result: Result of one MCP tool call.
        step_id: Id of the plan step that made the call; stored on each Evidence.

    Returns:
        A pair (evidence, notes). A failed call gives no evidence and one failure note;
        a tool with no extractor (a discovery tool) gives neither.
    """
    if not result.ok:
        error_reason = result.error or result.text[:300]
        error_code_suffix = f" [{result.error_code}]" if result.error_code else ""
        return [], [f"{result.server}.{result.tool} failed{error_code_suffix}: {error_reason}"]

    extractor = EXTRACTORS.get(f"{result.server}.{result.tool}")
    if not extractor:
        return [], []

    return extractor(result, step_id)
