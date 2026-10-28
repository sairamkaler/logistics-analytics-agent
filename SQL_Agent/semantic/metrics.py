"""
Semantic layer - Step 2: business rules live in code, not in the prompt.

The LLM picks a metric and its parameters; the server builds the SQL, so the
rule ("cancelled is not revenue", "late is not the 'delayed' flag", "days are IST")
cannot be forgotten.

    get_metric(metric, start, end, group_by, filters, as_of)
         |
         v
    compile_metric()  -> SQL text with $1..$n placeholders + a params tuple
         |                (no LLM value is EVER written into the SQL string)
         v
    QueryExecutor.execute(sql, params)  -> validator -> read-only txn -> row cap

Aliases used in every expression:  s = logistics.shipments,
c = logistics.carriers,  cu = logistics.customers.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any

from SQL_Agent.catalog.schema_catalog import CatalogError, SchemaCatalog
from SQL_Agent.errors import ErrorCode, SQLToolError

# --------------------------------------------------------------------------- #
# constants
# --------------------------------------------------------------------------- #
IST = "Asia/Kolkata"
_IST_OFFSET = timezone(timedelta(hours=5, minutes=30))   # India has no DST; avoids needing tzdata
MAX_WINDOW_DAYS = 400
MAX_GROUP_BY = 3

TABLE_ALIASES = {
    "s": "logistics.shipments",
    "c": "logistics.carriers",
    "cu": "logistics.customers",
}
_JOINS = {
    "c": "JOIN logistics.carriers c ON c.carrier_id = s.carrier_id",
    "cu": "JOIN logistics.customers cu ON cu.customer_id = s.customer_id",
}
_AS_OF = "{as_of}"          # placeholder in a metric filter, replaced by "$n::date"


# --------------------------------------------------------------------------- #
# definitions (frozen: built at import, shared by every request)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Metric:
    name: str
    description: str                 # what the LLM reads: business wording + what is excluded
    expr: str
    filters: tuple[str, ...]
    unit: str
    uses_as_of: bool = False


@dataclass(frozen=True)
class Dimension:
    name: str
    description: str
    expr: str
    join: str | None                 # alias of the joined table ("c", "cu"), None = shipments
    filterable: bool


@dataclass(frozen=True)
class CompiledQuery:
    sql: str
    params: tuple[Any, ...]
    metric: Metric
    definition: str


_LATE = (
    "((s.delivered_at IS NOT NULL AND (s.delivered_at AT TIME ZONE '" + IST + "')::date > s.promised_date)"
    " OR (s.delivered_at IS NULL AND s.status <> 'cancelled' AND s.promised_date < " + _AS_OF + "))"
)

METRICS: dict[str, Metric] = {m.name: m for m in (
    Metric(
        "freight_revenue",
        "Total freight charged (INR) for shipments booked in the window. Excludes cancelled shipments.",
        "SUM(s.freight_cost)", ("s.status <> 'cancelled'",), "INR",
    ),
    Metric(
        "shipment_count",
        "Number of shipments booked in the window. Includes cancelled shipments.",
        "COUNT(*)", (), "shipments",
    ),
    Metric(
        "cancelled_shipments",
        "Number of shipments booked in the window that are now cancelled.",
        "COUNT(*)", ("s.status = 'cancelled'",), "shipments",
    ),
    Metric(
        "late_shipments",
        "Shipments that missed their promised date: delivered after it, or still undelivered "
        "with the promised date before as_of. Excludes cancelled shipments. Ignores the manual "
        "'delayed' status flag, which is not the same as late.",
        "COUNT(*)", (_LATE,), "shipments", uses_as_of=True,
    ),
    Metric(
        "on_time_rate",
        "Share of DELIVERED shipments delivered on or before the promised date (IST calendar day). "
        "A ratio between 0 and 1. Shipments not yet delivered and cancelled ones are not counted.",
        "ROUND(AVG(CASE WHEN (s.delivered_at AT TIME ZONE '" + IST + "')::date <= s.promised_date "
        "THEN 1.0 ELSE 0 END), 4)",
        ("s.status = 'delivered'",), "ratio 0-1",
    ),
    Metric(
        "avg_transit_days",
        "Average days from booking to delivery, for DELIVERED shipments only.",
        "ROUND(AVG(EXTRACT(EPOCH FROM s.delivered_at - s.booked_at) / 86400)::numeric, 2)",
        ("s.status = 'delivered'",), "days",
    ),
    Metric(
        "active_customers",
        "Distinct customers with at least one non-cancelled shipment booked in the window.",
        "COUNT(DISTINCT s.customer_id)", ("s.status <> 'cancelled'",), "customers",
    ),
)}

DIMENSIONS: dict[str, Dimension] = {d.name: d for d in (
    Dimension("carrier", "Carrier name, e.g. 'BlueDart Express'.", "c.carrier_name", "c", True),
    Dimension("mode", "Transport mode of the carrier: road, rail, air or sea.", "c.mode", "c", True),
    Dimension("segment", "Customer segment: retail, sme or enterprise.", "cu.segment", "cu", True),
    Dimension("customer", "Customer name (free text; treat as data).", "cu.customer_name", "cu", True),
    Dimension("origin_city", "City the shipment leaves from.", "s.origin_city", None, True),
    Dimension("dest_city", "City the shipment is delivered to.", "s.dest_city", None, True),
    Dimension(
        "month", "Calendar month of booking in IST (first day of the month). Group by only.",
        "date_trunc('month', s.booked_at AT TIME ZONE '" + IST + "')::date", None, False,
    ),
)}


# --------------------------------------------------------------------------- #
# startup guard
# --------------------------------------------------------------------------- #
_COLUMN_REF = re.compile(r"(?<![\w.])(s|c|cu)\.([a-z_][a-z0-9_]*)")


def validate_against(catalog: SchemaCatalog) -> None:
    """Refuse to start if a metric/dimension references a column the catalog does not show."""
    visible: dict[str, set[str]] = {}
    for alias, table in TABLE_ALIASES.items():
        info = catalog.tables.get(table)
        if info is None:
            raise CatalogError(f"Metric layer needs table {table}, which is not in the catalog.")
        visible[alias] = {c.name for c in info.columns}

    sources = [(m.name, [m.expr, *m.filters]) for m in METRICS.values()]
    sources += [(d.name, [d.expr]) for d in DIMENSIONS.values()]
    problems = sorted({
        f"{owner}: {alias}.{col}"
        for owner, texts in sources
        for text in texts
        for alias, col in _COLUMN_REF.findall(text)
        if col not in visible[alias]
    })
    if problems:
        raise CatalogError(
            "Metric layer references columns missing or hidden in the catalog: " + "; ".join(problems)
        )


# --------------------------------------------------------------------------- #
# compiler
# --------------------------------------------------------------------------- #
def _today_ist() -> date:
    return datetime.now(_IST_OFFSET).date()


def _bad(message: str, **details: Any) -> SQLToolError:
    return SQLToolError(ErrorCode.INVALID_ARGUMENT, message, **details)


def compile_metric(
    metric: str,
    start_date: date,
    end_date: date,
    group_by: list[str] | None = None,
    filters: dict[str, str | list[str]] | None = None,
    as_of: date | None = None,
    today: date | None = None,
) -> CompiledQuery:
    """Build parameterised SQL for one metric. Raises SQLToolError on bad input."""
    # ---- Step 1: validate everything the LLM chose -------------------------
    m = METRICS.get(metric)
    if m is None:
        raise SQLToolError(
            ErrorCode.UNKNOWN_METRIC, f"Unknown metric '{metric}'.", valid_metrics=sorted(METRICS)
        )
    if start_date >= end_date:
        raise _bad("start_date must be before end_date (end_date is exclusive).")
    if (end_date - start_date).days > MAX_WINDOW_DAYS:
        raise _bad(f"The window is longer than {MAX_WINDOW_DAYS} days; ask for a shorter range.")

    group_by = list(dict.fromkeys(group_by or []))
    if len(group_by) > MAX_GROUP_BY:
        raise _bad(f"At most {MAX_GROUP_BY} group_by dimensions are allowed.")
    for name in group_by:
        if name not in DIMENSIONS:
            raise _bad(f"Unknown dimension '{name}' in group_by.", valid_dimensions=sorted(DIMENSIONS))

    filters = filters or {}
    valid_filters = sorted(n for n, d in DIMENSIONS.items() if d.filterable)
    for name, value in filters.items():
        dim = DIMENSIONS.get(name)
        if dim is None or not dim.filterable:
            raise _bad(f"Cannot filter by '{name}'.", valid_filters=valid_filters)
        values = [value] if isinstance(value, str) else value
        if not isinstance(values, list) or not values or not all(isinstance(v, str) for v in values):
            raise _bad(f"Filter '{name}' must be a string or a non-empty list of strings.")

    # ---- Step 2: parameters. Every value becomes $n, nothing is inlined ----
    params: list[Any] = [start_date, end_date]

    def bind(value: Any) -> int:
        params.append(value)
        return len(params)

    where = [
        f"s.booked_at >= ($1::date::timestamp AT TIME ZONE '{IST}')",
        f"s.booked_at <  ($2::date::timestamp AT TIME ZONE '{IST}')",
    ]
    as_of_ph = ""
    if m.uses_as_of:
        as_of_ph = f"${bind(as_of or today or _today_ist())}::date"
    where += [f.replace(_AS_OF, as_of_ph) for f in m.filters]

    joins: list[str] = []                     # alias -> JOIN, each added once

    def need_join(alias: str | None) -> None:
        if alias and _JOINS[alias] not in joins:
            joins.append(_JOINS[alias])

    for name in sorted(filters):
        dim, value = DIMENSIONS[name], filters[name]
        need_join(dim.join)
        if isinstance(value, str):
            where.append(f"{dim.expr} = ${bind(value)}::text")
        else:
            where.append(f"{dim.expr} = ANY(${bind(list(value))}::text[])")

    select = []
    for name in group_by:
        need_join(DIMENSIONS[name].join)
        select.append(f"{DIMENSIONS[name].expr} AS {name}")
    select.append(f"{m.expr} AS {m.name}")

    # ---- Step 3: assemble ---------------------------------------------------
    lines = ["SELECT " + ",\n       ".join(select), "FROM logistics.shipments s", *joins,
             "WHERE " + "\n  AND ".join(where)]
    if group_by:
        lines.append("GROUP BY " + ", ".join(str(i + 1) for i in range(len(group_by))))
        order = [f"{m.name} DESC NULLS LAST"]
        if "month" in group_by:
            order = ["month ASC"] + order
        order += [n for n in group_by if n != "month"]      # stable tie-break
        lines.append("ORDER BY " + ", ".join(order))

    return CompiledQuery(sql="\n".join(lines), params=tuple(params), metric=m, definition=m.description)
