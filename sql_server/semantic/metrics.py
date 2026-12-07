"""
Semantic layer: every business metric is one complete, reviewed .sql file.

    semantic/<database>/freight_revenue.sql      <- the whole query, business rules inside
         |
         v
    load_metrics()  reads the header comments (name, unit, description, params)
         |
    bind(metric, args)  checks the LLM's arguments, returns the values for $1..$n
         |
         v
    QueryExecutor.execute(sql, params)  -> validator -> read-only txn -> row cap

The LLM picks a metric and passes parameter values. It never writes SQL on this path, and no
value is ever put into the SQL text: values are bound as $1..$n.

File format (header = leading "--" comment lines; the rest is the query):

    -- name: cancelled_shipments                (must equal the file name)
    -- unit: shipments
    -- description: what it counts, what it excludes
    -- param: start_date date required Help text for the LLM.
    -- param: mode text optional Help text. values=road,rail,air,sea
    SELECT ... WHERE s.booked_at >= $1::date ... AND ($3::text IS NULL OR c.mode = $3::text)

Params are numbered $1..$n in the order they are declared. Types: date, text.
An optional param that is not given is bound as NULL, so write it as ($n::text IS NULL OR ...).

Optional breakdown: declare one "-- group: <name> <sql expression>" line per allowed dimension and put
{group_select} at the start of the SELECT list and {group_by} at the end of the query. get_metric's
group_by picks one name; the server inserts that reviewed expression (never text from the LLM).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from sql_server.catalog.schema_catalog import CatalogError
from sql_server.errors import ErrorCode, SQLToolError

DATABASE = "logistics"                                   # folder under semantic/ holding this database's metrics
METRICS_DIR = Path(__file__).parent / DATABASE
MAX_WINDOW_DAYS = 400

_PARAM_TYPES = ("date", "text")
_HEADER_KEYS = ("name", "unit", "description")           # every metric file must declare all three
_START_DATE = "start_date"                               # the two params that together form the date window
_END_DATE = "end_date"
_STARTUP_CHECK_DAYS = 30                                 # window used when each metric is test-run at startup


# === Data Models (frozen: built once at startup, shared by every request) ===
@dataclass(frozen=True)
class Param:
    """One parameter declared in a metric file's header."""

    name: str
    type: str                        # "date" | "text"
    required: bool
    description: str
    values: tuple[str, ...] = ()     # allowed values, empty = any text

    def to_dict(self) -> dict[str, Any]:
        """Return the param as a plain dict for the LLM."""
        return {
            "name": self.name,
            "type": self.type,
            "required": self.required,
            "description": self.description,
            "values": list(self.values),
        }


@dataclass(frozen=True)
class Metric:
    """A business metric loaded from one reviewed .sql file."""

    name: str
    description: str                 # what the LLM reads: business wording + what is excluded
    unit: str
    params: tuple[Param, ...]
    sql: str                         # the query text, with $1..$n placeholders and no header
    groups: tuple[tuple[str, str], ...] = ()   # (group_by name, reviewed SQL expression)


# === Loading (startup: a bad file stops the server from starting) ===
_PARAM_LINE = re.compile(r"(\w+)\s+(\w+)\s+(required|optional)\s*(.*)")
_GROUP_LINE = re.compile(r"(\w+)\s+(.+)")
_GROUP_MARKERS = ("{group_select}", "{group_by}")
_VALUES = re.compile(r"\s*values=(\S+)\s*$")
_PLACEHOLDER = re.compile(r"\$(\d+)")


def _parse_param(text: str, where: str) -> Param:
    """Parse the text after '-- param:' into a Param."""
    match = _PARAM_LINE.fullmatch(text.strip())
    if not match or match.group(2) not in _PARAM_TYPES:
        raise CatalogError(
            f"{where}: bad param line '{text}'. "
            f"Use: name <{'|'.join(_PARAM_TYPES)}> <required|optional> help"
        )
    name, type_, requirement, help_text = match.groups()

    values: tuple[str, ...] = ()
    values_match = _VALUES.search(help_text)
    if values_match:
        values = tuple(values_match.group(1).split(","))
        help_text = help_text[:values_match.start()]

    return Param(name, type_, requirement == "required", help_text.strip(), values)


def _split_header(text: str, where: str) -> tuple[dict[str, str], list[Param], list[tuple[str, str]], str]:
    """Split a metric file into its header fields, its declared params, its group_by options and the query text."""
    header: dict[str, str] = {}
    params: list[Param] = []
    groups: list[tuple[str, str]] = []
    query_lines: list[str] = []

    for line in text.splitlines():
        # The header ends at the first non-comment line; a later "--" line belongs to the query.
        if query_lines or not line.startswith("--"):
            query_lines.append(line)
            continue

        key, _, value = line[2:].partition(":")
        key, value = key.strip(), value.strip()
        if key == "param":
            params.append(_parse_param(value, where))
        elif key == "group":
            match = _GROUP_LINE.fullmatch(value)
            if not match:
                raise CatalogError(f"{where}: bad group line '{value}'. Use: name <sql expression>")
            groups.append((match.group(1), match.group(2).strip()))
        elif key in _HEADER_KEYS:
            header[key] = value

    return header, params, groups, "\n".join(query_lines).strip()


def _check_metric(
    header: dict[str, str],
    params: list[Param],
    groups: list[tuple[str, str]],
    sql: str,
    where: str,
    expected_name: str,
) -> None:
    """Raise CatalogError unless the header, the params and the query agree with each other."""
    missing = set(_HEADER_KEYS) - header.keys()
    if missing or not sql:
        raise CatalogError(
            f"{where}: needs a header with {sorted(missing) or ', '.join(_HEADER_KEYS)} and a query"
        )

    if header["name"] != expected_name:
        raise CatalogError(f"{where}: '-- name: {header['name']}' must match the file name")

    if len({p.name for p in params}) != len(params):
        raise CatalogError(f"{where}: duplicate param name")

    if len({name for name, _ in groups}) != len(groups):
        raise CatalogError(f"{where}: duplicate group name")
    # Group lines and the two markers come together: both or neither.
    if any((marker in sql) != bool(groups) for marker in _GROUP_MARKERS):
        raise CatalogError(f"{where}: '-- group:' lines need both {' and '.join(_GROUP_MARKERS)} in the query, "
                           "and the markers need group lines")

    used = {int(n) for n in _PLACEHOLDER.findall(sql)}
    if used != set(range(1, len(params) + 1)):
        raise CatalogError(
            f"{where}: the query uses ${sorted(used)} but {len(params)} params are declared "
            "(numbered $1..$n in order)"
        )


def parse_metric(path: Path) -> Metric:
    """Read one metric file.

    Raises:
        CatalogError: Anything in the file is malformed, so a bad file stops startup.
    """
    where = path.name
    header, params, groups, sql = _split_header(path.read_text(), where)
    _check_metric(header, params, groups, sql, where, expected_name=path.stem)
    return Metric(header["name"], header["description"], header["unit"], tuple(params), sql, tuple(groups))


def load_metrics(directory: Path) -> dict[str, Metric]:
    """Parse every *.sql file in `directory` into a {metric name: Metric} catalog.

    Raises:
        CatalogError: A file is malformed or the directory has no *.sql files.
    """
    # Sorted so files always load in the same (alphabetical) order.
    metric_files = sorted(directory.glob("*.sql")) # it gives a Path object, not a string.

    metrics_by_name: dict[str, Metric] = {}
    for metric_file in metric_files:
        metric = parse_metric(metric_file)
        # If two files define the same name, the later one (alphabetically) wins.
        metrics_by_name[metric.name] = metric

    if not metrics_by_name:
        raise CatalogError(f"No metric files (*.sql) in {directory}")

    return metrics_by_name


# Built once at import time and shared by every request.
METRICS: dict[str, Metric] = load_metrics(METRICS_DIR)


# === Per-request: validate the LLM's arguments ===
def _invalid_argument(message: str, **details: Any) -> SQLToolError:
    """Build an INVALID_ARGUMENT error for the LLM."""
    return SQLToolError(ErrorCode.INVALID_ARGUMENT, message, **details)


def _coerce_date(param: Param, value: Any) -> date:
    """Return the value as a date, accepting a date or an ISO date string."""
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        raise _invalid_argument(
            f"Parameter '{param.name}' must be a date like 2026-09-01, got {value!r}."
        ) from None


def _coerce_text(param: Param, value: Any) -> str:
    """Return the value if it is a non-empty string within the param's allowed values."""
    if not isinstance(value, str) or not value:
        raise _invalid_argument(
            f"Parameter '{param.name}' must be a non-empty string, got {value!r}."
        )
    if param.values and value not in param.values:
        raise _invalid_argument(
            f"Parameter '{param.name}' must be one of {list(param.values)}, got {value!r}.",
            valid_values=list(param.values),
        )
    return value


def _coerce(param: Param, value: Any) -> Any:
    """Convert one argument to its declared type, or raise INVALID_ARGUMENT."""
    if param.type == "date":
        return _coerce_date(param, value)
    return _coerce_text(param, value)


def _reject_unknown_args(metric: Metric, args: dict[str, Any]) -> None:
    """Raise INVALID_ARGUMENT if any argument is not a declared param."""
    known = {p.name for p in metric.params}
    unknown = sorted(set(args) - known)
    if unknown:
        raise _invalid_argument(
            f"Metric '{metric.name}' has no parameter {unknown}.",
            valid_params=sorted(known),
        )


def _bind_value(metric: Metric, param: Param, args: dict[str, Any]) -> Any:
    """Return the value to bind for one param; an optional param that is not given binds as None."""
    raw = args.get(param.name)
    if raw is not None:
        return _coerce(param, raw)
    if param.required:
        raise _invalid_argument(
            f"Parameter '{param.name}' is required for metric '{metric.name}'."
        )
    return None


def _check_window(start: Any, end: Any) -> None:
    """Reject an empty, reversed or overly long date window. A half-given window is not checked."""
    if not (start and end):
        return
    if start >= end:
        raise _invalid_argument("start_date must be before end_date (end_date is exclusive).")
    if (end - start).days > MAX_WINDOW_DAYS:
        raise _invalid_argument(
            f"The window is longer than {MAX_WINDOW_DAYS} days; ask for a shorter range."
        )


def find_metric(name: str) -> Metric:
    """Look a metric up by name, or raise UNKNOWN_METRIC listing the valid names."""
    metric = METRICS.get(name)
    if metric is None:
        raise SQLToolError(
            ErrorCode.UNKNOWN_METRIC,
            f"Unknown metric '{name}'.",
            valid_metrics=sorted(METRICS),
        )
    return metric


def bind(metric: Metric, args: dict[str, Any]) -> tuple[Any, ...]:
    """Check the LLM's arguments against the metric's declared params; return the values for $1..$n.

    Args:
        metric: The metric being run.
        args: Argument values from the LLM, keyed by param name.

    Returns:
        One value per declared param, in $1..$n order; None for an omitted optional param.

    Raises:
        SQLToolError: INVALID_ARGUMENT for an unknown, missing or badly typed argument
            or a bad date window.
    """
    _reject_unknown_args(metric, args)

    values = [_bind_value(metric, p, args) for p in metric.params]

    values_by_name = dict(zip((p.name for p in metric.params), values))
    _check_window(values_by_name.get(_START_DATE), values_by_name.get(_END_DATE))

    return tuple(values)


def sql_for(metric: Metric, group_by: str | None) -> str:
    """Return the metric's query, grouped by one of its declared dimensions or not grouped at all.

    Raises:
        SQLToolError: INVALID_ARGUMENT if the metric has no such group_by option.
    """
    names = [name for name, _ in metric.groups]
    if group_by is not None and group_by not in names:
        raise _invalid_argument(
            f"Metric '{metric.name}' cannot group by {group_by!r}."
            + (f" Valid group_by values: {names}." if names else " It has no group_by option."),
            valid_values=names,
        )
    if not metric.groups:
        return metric.sql

    expression = dict(metric.groups).get(group_by) if group_by else None
    select = f"{expression} AS {group_by}, " if expression else ""
    tail = "GROUP BY 1\nORDER BY 1" if expression else ""
    return metric.sql.replace("{group_select}", select).replace("{group_by}", tail)


# === Startup guard ===
def _startup_args(metric: Metric, window: dict[str, date]) -> dict[str, date]:
    """Pick the window arguments this metric declares; other params are left unset."""
    param_names = {p.name for p in metric.params}
    return {name: value for name, value in window.items() if name in param_names}


async def check_against_database(executor: Any, today: date | None = None) -> None:
    """Run every metric once with LIMIT 0 so a bad column or join stops startup, not a user's question.

    Goes through the normal executor (validator, read-only role), so it also proves the role may read
    what the metrics use.

    Args:
        executor: The QueryExecutor used for real requests.
        today: End of the test window; defaults to the current date.

    Raises:
        CatalogError: Any metric fails to run.
    """
    today = today or date.today()
    window = {_START_DATE: today - timedelta(days=_STARTUP_CHECK_DAYS), _END_DATE: today}

    for metric in METRICS.values():
        args = _startup_args(metric, window)
        # Every group_by variant is its own query, so each one is test-run.
        for group_by in [None, *(name for name, _ in metric.groups)]:
            try:
                await executor.execute(sql_for(metric, group_by) + "\nLIMIT 0", bind(metric, args))
            except SQLToolError as exc:
                raise CatalogError(f"Metric check failed for {metric.name} (group_by={group_by}): {exc}") from exc
