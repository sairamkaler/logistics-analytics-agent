"""SQL path (Milestone 3): prefer a metric, else describe_tables -> generate one SELECT -> execute_readonly_sql.

Per attempt the LLM makes ONE structured decision (SqlPlan). Metric arguments are checked against the
catalog and SQL against a few cheap rules *before* any tool call, so common mistakes cost no round trip.
If the server still returns an error the LLM can fix, it is shown the error and tries again, up to
`sql_max_retries` times. No EXPLAIN, no example retrieval.
"""

# === Imports ===

from __future__ import annotations

import json
import logging
import re
import time
from datetime import date
from typing import Any, Callable

from ..llm.provider import LLMError, OpenAICompatProvider, complete_structured
from ..mcp_client import CallResult, McpHub
from ..settings import HostSettings
from .evidence import _parse_payload, extract
from .prompts import SQL_SYSTEM
from .render import render_evidence
from .schemas import Evidence, PlanStep, SqlPlan

log = logging.getLogger(__name__)


# === Constants / Config ===

# Errors the LLM can act on by changing its metric request or SQL. Anything else (database down,
# internal error, transport failure) will not be fixed by rewording, so it is not retried here.
FIXABLE = {"EMPTY_QUERY", "QUERY_TOO_LONG", "PARSE_ERROR", "MULTIPLE_STATEMENTS", "NOT_READONLY", "FORBIDDEN_OPERATION",
           "FORBIDDEN_FUNCTION", "SCHEMA_NOT_ALLOWED", "TABLE_NOT_ALLOWED", "QUERY_TOO_COMPLEX", "UNKNOWN_METRIC",
           "INVALID_ARGUMENT", "PERMISSION_DENIED", "INVALID_OBJECT", "QUERY_TIMEOUT"}

# Parameters every metric takes (or that get_metric has its own argument for); the rest are the metric's optional filters.
_NOT_FILTERS = {"start_date", "end_date", "as_of"}


# === SQL Rule Patterns ===

# Matches "SELECT *", "SELECT DISTINCT *" and "..., * FROM".
_SELECT_STAR = re.compile(r"\bselect\s+(distinct\s+)?\*|,\s*\*\s+from\b", re.IGNORECASE)
# Read-only check: statement must start with SELECT or WITH (an opening parenthesis is allowed).
_STARTS_READONLY = re.compile(r"^\s*\(?\s*(select|with)\b", re.IGNORECASE)
# Quoted strings ('it''s'), quoted names ("a;b") and comments: blanked out before looking for ';'.
_QUOTED_OR_COMMENT = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|--[^\n]*|/\*.*?\*/", re.DOTALL)


# === Period Detection ===
# _MONTH, _YEAR and _QUARTER are plain strings that must be defined before the patterns that embed them.

# Only real month spellings: short form or full name, as a whole word.
_MONTH = (r"\b(jan(uary)?|feb(ruary)?|mar(ch)?|apr(il)?|may|june?|july?|aug(ust)?"
          r"|sep(t(ember)?)?|oct(ober)?|nov(ember)?|dec(ember)?)\b")

_YEAR = r"\b(19|20)\d{2}\b"     # 1900-2099, as a whole number
_QUARTER = r"\bq[1-4]\b"

# Any time word at all.
_PERIOD = re.compile(
    rf"{_YEAR}|{_MONTH}|{_QUARTER}|\b(week|month|quarter|year|ytd|days?|yesterday|today)\b",
    re.IGNORECASE)

# Words that pin down where a period starts.
_EXPLICIT_START = re.compile(
    rf"{_YEAR}|{_MONTH}|{_QUARTER}|\b(last|this|past|previous|current)\b",
    re.IGNORECASE)

# Phrases that give an end but not necessarily a start.
_OPEN_ENDED = re.compile(r"\b(up to|until|till|as of|through|to date|so far|all time|ever|overall)\b", re.IGNORECASE)


def names_a_period(quote: str) -> bool:
    """Return True if the quoted words bound a time window ("September 2026", "last month"); "up to today" does not."""
    if not _PERIOD.search(quote):
        return False
    # An open-ended phrase ("so far") is only a period if something anchors its start ("2026 so far").
    return bool(_EXPLICIT_START.search(quote)) or not _OPEN_ENDED.search(quote)


# === Catalog Cache ===

class CatalogCache:
    """Cache catalog tool results (list_metrics, describe_tables) for a fixed TTL.

    list_metrics / describe_tables never change at runtime; ask once per TTL.
    """

    def __init__(self, ttl: float) -> None:
        self._ttl = ttl
        self._items: dict[str, tuple[float, CallResult]] = {}   # key -> (stored at, result)

    def get(self, key: str) -> CallResult | None:
        """Return the cached result, or None if missing or older than the TTL."""
        hit = self._items.get(key)
        return hit[1] if hit and time.monotonic() - hit[0] < self._ttl else None

    def put(self, key: str, result: CallResult) -> None:
        """Store a result; failures are never cached."""
        if result.ok:
            self._items[key] = (time.monotonic(), result)


# === Catalog Helpers ===

def _catalog(result: CallResult) -> dict[str, Any]:
    """Turn a list_metrics result into {"metrics": {name: metric}} for quick lookup by name."""
    data = _parse_payload(result)              # `data`, or the JSON in `text` when the server sent only text
    return {"metrics": {m["name"]: m for m in data.get("metrics", [])}}


def _filters_of(metric: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return the metric's optional filters by name, leaving out the date and as_of parameters."""
    return {p["name"]: p for p in metric.get("params", []) if p["name"] not in _NOT_FILTERS}


def _needs_period(metric: dict[str, Any]) -> bool:
    """Return True if the metric declares start_date as required (no all-time default)."""
    return any(p["name"] == "start_date" and p.get("required") for p in metric.get("params", []))


def _takes_as_of(metric: dict[str, Any]) -> bool:
    """Return True if the metric lists an as_of parameter (a snapshot metric)."""
    return any(p["name"] == "as_of" for p in metric.get("params", []))


def render_catalog(catalog: dict[str, Any]) -> str:
    """Render the metric catalog for the LLM.

    The LLM sees only the metric names, units, descriptions and optional parameters, not the full schema.
    """
    lines = ["Metrics:"]

    for metric in catalog["metrics"].values():
        name = metric["name"]
        unit = metric.get("unit", "")
        params = metric.get("params", [])

        # Clean up the description: collapse newlines, tabs and extra spaces
        raw_description = str(metric.get("description", ""))
        description = " ".join(raw_description.split())

        # Build the list of optional parameters
        options = []
        for param in params:
            param_name = param["name"]

            # as_of is in _NOT_FILTERS but is still shown, so the LLM knows the metric accepts it.
            if param_name == "as_of":
                options.append("as_of (date)")
                continue

            if param_name in _NOT_FILTERS:
                continue

            allowed_values = param.get("values")
            if allowed_values:
                options.append(f"{param_name} ({'|'.join(allowed_values)})")
            else:
                options.append(param_name)

        # Add the "[optional: ...]" part only if there are options
        if options:
            suffix = f" [optional: {', '.join(options)}]"
        else:
            suffix = ""
        if _needs_period(metric):
            suffix += " [needs a period]"
        if metric.get("group_by"):
            suffix += f" [group_by: {'|'.join(metric['group_by'])}]"
        # Unit goes after the description: next to the name, small models copied it into the metric name.
        lines.append(f"- {name}: {description} Unit: {unit}.{suffix}")

    return "\n".join(lines)


# === Plan Validation ===

def _named_in(value: str, sub_question: str) -> bool:
    """Return True if the sub-question mentions the filter value, or a word of it ("BlueDart" for "BlueDart Express")."""
    text = sub_question.lower()
    # Words shorter than 3 letters are skipped so "of", "a", etc. don't count as a match.
    return value.lower() in text or any(len(w) >= 3 and w in text for w in re.findall(r"\w+", value.lower()))


def validate_plan(plan: SqlPlan, cat: dict[str, Any] | None, have_tables: bool, sub_question: str = "") -> None:
    """Check the LLM's plan before any tool is called.

    Args:
        plan: The LLM's SqlPlan for this attempt.
        cat: Metric catalog from list_metrics, or None if it is unavailable (metric checks are skipped).
        have_tables: Whether the table descriptions were already shown; SQL is checked only then.
        sub_question: The step's sub-question; the period and filters must come from it.

    Raises:
        ValueError: If the plan is invalid. The message is written for the LLM: the
            structured-output repair retry sends it back so the model can fix its plan.
    """
    if plan.use_metric:
        _validate_metric_plan(plan, cat, sub_question)
    elif have_tables:
        _validate_sql_plan(plan)
    # Otherwise: a SQL plan before the tables are shown. run_sql_step fetches them and asks again.


def _validate_metric_plan(plan: SqlPlan, cat: dict[str, Any] | None, sub_question: str) -> None:
    """Check a metric plan: known metric, quoted period, valid dates, as_of and filters."""
    # Without a catalog we can't check anything about metrics.
    if cat is None:
        return

    question = sub_question.lower()

    # 1. The metric must exist in the catalog.
    known_metrics = cat["metrics"]
    if plan.metric not in known_metrics:
        # "<base>_by_<filter>" for a base metric that has that filter: point the model at the filter.
        base, _, dimension = (plan.metric or "").partition("_by_")
        if base in known_metrics and dimension in (known_metrics[base].get("group_by") or []):
            raise ValueError(f"unknown metric '{plan.metric}'. For one row per {dimension}, use metric "
                             f"'{base}' with group_by \"{dimension}\"")
        if base in known_metrics and dimension in _filters_of(known_metrics[base]):
            raise ValueError(f"unknown metric '{plan.metric}'. To restrict to one {dimension}, use metric "
                             f"'{base}' with filters {{\"{dimension}\": \"...\"}}")
        raise ValueError(f"unknown metric '{plan.metric}'. Valid: {', '.join(known_metrics)}")
    metric = known_metrics[plan.metric]

    # 2. A time period is optional, but if given it must be quoted from the sub-question, never invented.
    no_period_hint = ("Do not invent a period: if the sub-question names none, set period_quote, start_date "
                      "and end_date to null (all time).")
    quote = (plan.period_quote or "").strip().lower()

    if not quote:
        # No period: all time. Dates without a quoted period would be invented.
        if plan.start_date is not None or plan.end_date is not None:
            raise ValueError(f"start_date/end_date are set but period_quote is empty. {no_period_hint}")
        if _needs_period(metric):
            raise ValueError(f"metric '{plan.metric}' needs a time period and the sub-question names none: "
                             "set use_metric false and use SQL.")
    else:
        if quote not in question:
            raise ValueError(f"period_quote '{plan.period_quote}' must be copied word for word from the sub-question. {no_period_hint}")

        # The quote may be only part of the period ("so far" in "in 2026 so far"),
        # so it's enough that the quote OR the whole sub-question names a period.
        if not names_a_period(quote) and not names_a_period(sub_question):
            raise ValueError(f"period_quote '{plan.period_quote}' is not a time period. {no_period_hint}")

        # 3. The date range must be complete and in the right order.
        if plan.start_date is None or plan.end_date is None:
            raise ValueError("start_date and end_date are both required when a period is named")
        if plan.start_date >= plan.end_date:
            raise ValueError("start_date must be before end_date (end_date is exclusive: one day D is D to D+1)")

    # 4. as_of is only allowed if the metric supports it.
    if plan.as_of and not _takes_as_of(metric):
        raise ValueError(f"metric '{plan.metric}' has no as_of; set as_of to null")

    # 5. Every filter must be allowed by the metric AND asked for by the sub-question.
    allowed_filters = _filters_of(metric)

    for name, value in plan.filters.items():
        if name not in allowed_filters:
            raise ValueError(f"metric '{plan.metric}' cannot filter by '{name}'. "
                             f"Its filters: {', '.join(allowed_filters) or 'none'}. "
                             "For a breakdown use the metric's group_by option instead")

        allowed_values = allowed_filters[name].get("values")
        if allowed_values and value not in allowed_values:
            raise ValueError(f"filter {name}={value!r} must be one of {allowed_values}")

        if not _named_in(str(value), sub_question):
            hint = (f" For one row per {name}, set group_by \"{name}\" instead of a filter"
                    if name in (metric.get("group_by") or []) else "")
            raise ValueError(f"filter {name}={value!r} is not in the sub-question. "
                             "Remove filters the sub-question does not ask for (use filters: {} if it names none)."
                             + hint)

    # 6. A group_by must be one the metric lists AND a breakdown the sub-question asks for.
    if plan.group_by:
        groups = metric.get("group_by") or []
        if plan.group_by not in groups:
            others = [n for n, m in cat["metrics"].items() if plan.group_by in (m.get("group_by") or [])]
            where = (f"Metrics that can group by '{plan.group_by}': {', '.join(others)}. If none of them measures "
                     "the asked quantity, use SQL" if others else f"No metric groups by '{plan.group_by}': use SQL")
            raise ValueError(f"metric '{plan.metric}' cannot group by '{plan.group_by}'. "
                             f"Its group_by options: {', '.join(groups) or 'none'}. {where}")
        if not _named_in(plan.group_by, sub_question):
            raise ValueError(f"group_by '{plan.group_by}' is not in the sub-question. Set group_by to null "
                             "unless the sub-question asks for one row per value")


def _validate_sql_plan(plan: SqlPlan) -> None:
    """Run cheap pre-checks on the SQL; the server still does the full validation."""
    sql = (plan.sql or "").strip()

    # 1. There must be SQL.
    if not sql:
        raise ValueError("sql is required when use_metric is false")

    # 2. Read-only: must start with SELECT or WITH.
    if not _STARTS_READONLY.match(sql):
        raise ValueError("sql must be a single SELECT (or WITH ... SELECT) statement")

    # 3. Exactly one statement (a trailing ';' is fine; a ';' inside quotes or a comment doesn't count).
    if ";" in _QUOTED_OR_COMMENT.sub(" ", sql).rstrip().rstrip(";"):
        raise ValueError("exactly one statement is allowed")

    # 4. Columns must be named explicitly.
    if _SELECT_STAR.search(sql):
        raise ValueError("do not use SELECT *; name the columns listed for each table")


# === Tool-Call Helpers ===

def metric_arguments(plan: SqlPlan) -> dict[str, Any]:
    """Build get_metric arguments from a validated plan; dates, filters and as_of are sent only when set."""
    args: dict[str, Any] = {"metric": plan.metric}
    if plan.start_date:
        args["start_date"] = plan.start_date.isoformat()
        args["end_date"] = plan.end_date.isoformat()
    if plan.filters:
        args["filters"] = plan.filters
    if plan.group_by:
        args["group_by"] = plan.group_by
    if plan.as_of:
        args["as_of"] = plan.as_of.isoformat()
    return args


def _error_text(r: CallResult) -> str:
    """Return a failed call's error message on one line, capped at 800 characters."""
    return " ".join((r.text if r.is_error else (r.error or r.text)).split())[:800]


# === SQL Step Execution ===

async def run_sql_step(
    step: PlanStep, dep_evidence: list[Evidence], *, hub: McpHub, llm: OpenAICompatProvider, settings: HostSettings,
    cache: CatalogCache, spend: Callable[[], bool],
) -> tuple[list[Evidence], list[str]]:
    """Answer one data sub-question with a metric call or a single read-only SELECT.

    Args:
        step: The plan step; `tool_domain` names the SQL server.
        dep_evidence: Evidence from the steps this one depends on, shown to the LLM.
        hub: MCP hub that runs the tool calls.
        llm: Provider that writes the SqlPlan.
        settings: Host settings; `sql_max_retries` bounds the failed attempts.
        cache: Shared cache for the catalog calls.
        spend: Takes one tool call from the shared budget, False if none is left.

    Returns:
        (evidence, notes): the evidence from the first successful call, or no evidence and
        notes explaining why the step gave up.
    """
    server = step.tool_domain

    async def tool(name: str, args: dict[str, Any], *, cached: bool = False) -> CallResult | None:
        """Run one tool on this server.

        cached=True: use and fill the shared cache. Only for calls whose result does not
        depend on `args` (catalog calls such as list_metrics), because the key ignores args.
        Returns None if the tool-call budget is empty.
        """
        key = f"{server}.{name}"

        # 1. Cache hit: no tool call, no budget used.
        if cached:
            copy = cache.get(key)          # None if missing or older than the TTL
            if copy:
                return copy

        # 2. No budget: stop here.
        if not spend():
            return None

        # 3. Real call (hub.call never raises: a failure comes back as ok=False).
        call_result = await hub.call(server, name, args)

        # 4. Keep only good results, so a failure is not served to every later request.
        if cached and call_result.ok:
            cache.put(key, call_result)

        return call_result

    # --- Load the metric catalog (the step can still go ahead with SQL if this fails) ---
    notes: list[str] = []
    limit_note = f"step {step.id}: tool call limit reached"

    metrics_res = await tool("list_metrics", {}, cached=True)

    if metrics_res is None:
        return [], [limit_note]
    cat = _catalog(metrics_res) if metrics_res.ok else None

    if cat is None:
        notes.append(f"{server}.list_metrics failed: {_error_text(metrics_res)}")

    # --- Loop state ---
    dictionary: str | None = None
    tried: list[str] = []                      # failed attempts shown to the LLM: what was tried and the error
    attempts = 1 + settings.sql_max_retries
    attempt = 0
    last_error = "" 

    def validate_sql_plan(plan: SqlPlan) -> None:
        """Validate a plan for complete_structured; reads `dictionary` at call time, so have_tables is always current."""
        have_tables = dictionary is not None
        validate_plan(plan, cat, have_tables, step.sub_question)

    while attempt < attempts:
        # Build the prompt from everything known so far.
        user = f"Today: {date.today().isoformat()}\nSub-question: {step.sub_question}\n\n"
        if not cat:
            user += "(metric catalog unavailable: write SQL)"
        else:
            user += "Metric catalog:\n" + render_catalog(cat)
        if dictionary:
            user += f"\n\nTables (JSON):\n{dictionary}"
        if dep_evidence:
            user += f"\n\nResults of earlier steps:\n{render_evidence(dep_evidence, numbered=False)}"
        if tried:
            user += "\n\nEarlier attempts that FAILED (fix the cause, do not repeat):\n" + "\n".join(tried)

        try:
            plan = await complete_structured(
                llm,
                SQL_SYSTEM,
                user,
                SqlPlan,
                validate=validate_sql_plan,
            )
        except LLMError as exc:
            return [], notes + [f"step {step.id}: could not build a query ({exc})"]

        # ── Step A: the model picked SQL but hasn't seen the tables yet ──
        # Fetch the table descriptions once, then ask the model again.
        # This isn't a failed attempt, so `attempt` stays the same.
        if not plan.use_metric and dictionary is None:
            tables_result = await tool("describe_tables", {}, cached=True)

            if tables_result is None:          # no tool calls left in the budget
                return [], notes + [limit_note]

            if not tables_result.ok:           # the server couldn't describe the tables
                return [], notes + [f"{server}.describe_tables failed: {_error_text(tables_result)}"]

            table_info = tables_result.data if tables_result.data is not None else tables_result.text
            dictionary = json.dumps(table_info, separators=(",", ":"))
            continue                           # back to the top: the next prompt includes the tables

        # ── Step B: run the plan ──
        attempt += 1

        if plan.use_metric:
            tool_name = "get_metric"
            tool_args = metric_arguments(plan)
            attempt_label = f"get_metric {json.dumps(tool_args)}"
        else:
            tool_name = "execute_readonly_sql"
            tool_args = {"sql": plan.sql}
            attempt_label = f"sql: {plan.sql}"

        result = await tool(tool_name, tool_args)

        # ── Step C: deal with the result ──
        if result is None:                     # no tool calls left in the budget
            return [], notes + [limit_note]

        # success: hand the evidence back
        if result.ok:                          
            evidence, extra_notes = extract(result, step.id)
            return evidence, notes + extra_notes

        # The tool failed. Save the attempt and its error so the next prompt
        # can show the model what went wrong.
        error_code = result.error_code
        last_error = _error_text(result)
        tried.append(f"- {attempt_label}\n  error: {last_error}")
        log.info("sql attempt failed",
                 extra={"step": step.id, "attempt": attempt, "code": error_code, "label": attempt_label[:300]})

        # Some errors can't be fixed by changing the plan (server down, transport timeout, ...).
        # A slow query (QUERY_TIMEOUT) is in FIXABLE: the model can add filters or aggregate.
        if error_code not in FIXABLE:
            return [], notes + [f"{server}.{tool_name} failed [{error_code or 'transport'}]: {last_error}"]

        # A fixable error (bad column, wrong filter, ...): go round again so the model can fix its plan.

    # Every attempt failed with a fixable error.
    return [], notes + [f"{server}: gave up after {attempts} attempts; last error: {last_error}"]