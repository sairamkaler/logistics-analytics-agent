"""Unit tests for the semantic layer compiler (no database needed)."""
from __future__ import annotations

from datetime import date

import pytest

from SQL_Agent.catalog.schema_catalog import CatalogError, ColumnInfo, SchemaCatalog, TableInfo
from SQL_Agent.errors import ErrorCode, SQLToolError
from SQL_Agent.semantic import metrics as sem
from SQL_Agent.semantic.metrics import compile_metric

START, END = date(2026, 9, 1), date(2026, 10, 1)


def _err(**kw) -> SQLToolError:
    args = {"metric": "freight_revenue", "start_date": START, "end_date": END, **kw}
    with pytest.raises(SQLToolError) as exc:
        compile_metric(**args)
    return exc.value


def test_freight_revenue_by_mode():
    q = compile_metric("freight_revenue", START, END, group_by=["mode"])
    assert "s.status <> 'cancelled'" in q.sql
    assert q.sql.count("JOIN logistics.carriers c") == 1
    assert "JOIN logistics.customers" not in q.sql
    assert "$1" in q.sql and "$2" in q.sql
    assert "2026" not in q.sql                      # no literal dates
    assert q.params == (START, END)


def test_shared_join_added_once():
    q = compile_metric("shipment_count", START, END, group_by=["carrier", "mode"], filters={"mode": "air"})
    assert q.sql.count("JOIN logistics.carriers c") == 1


def test_both_joins_when_needed():
    q = compile_metric("shipment_count", START, END, group_by=["carrier", "segment"])
    assert q.sql.count("JOIN logistics.carriers c") == 1
    assert q.sql.count("JOIN logistics.customers cu") == 1


def test_no_group_by_has_no_group_or_join():
    q = compile_metric("shipment_count", START, END)
    assert "GROUP BY" not in q.sql and "JOIN" not in q.sql


def test_month_orders_ascending():
    q = compile_metric("shipment_count", START, END, group_by=["month"])
    assert "ORDER BY month ASC" in q.sql
    assert "AT TIME ZONE 'Asia/Kolkata'" in q.sql


def test_injection_value_only_in_params():
    evil = "x' OR 1=1--"
    q = compile_metric("shipment_count", START, END, filters={"segment": evil})
    assert evil not in q.sql and "1=1" not in q.sql
    assert evil in q.params
    assert "cu.segment = $3::text" in q.sql


def test_list_filter_uses_any():
    q = compile_metric("shipment_count", START, END, filters={"segment": ["retail", "sme"]})
    assert "cu.segment = ANY($3::text[])" in q.sql
    assert q.params[2] == ["retail", "sme"]


def test_as_of_bound_for_late_and_ignored_otherwise():
    late = compile_metric("late_shipments", START, END, as_of=date(2026, 10, 15))
    assert "$3::date" in late.sql and late.params[2] == date(2026, 10, 15)
    other = compile_metric("freight_revenue", START, END, as_of=date(2026, 10, 15))
    assert other.params == (START, END)


def test_as_of_defaults_to_today():
    q = compile_metric("late_shipments", START, END, today=date(2026, 10, 20))
    assert q.params[2] == date(2026, 10, 20)


def test_unknown_metric_lists_valid():
    e = _err(metric="profit")
    assert e.code == ErrorCode.UNKNOWN_METRIC
    assert "freight_revenue" in e.details["valid_metrics"]


def test_unknown_dimension_lists_valid():
    e = _err(group_by=["email"])
    assert e.code == ErrorCode.INVALID_ARGUMENT
    assert "mode" in e.details["valid_dimensions"] and "email" not in e.details["valid_dimensions"]


def test_month_not_filterable():
    e = _err(filters={"month": "2026-09"})
    assert e.code == ErrorCode.INVALID_ARGUMENT
    assert "month" not in e.details["valid_filters"]


def test_empty_filter_list_rejected():
    assert _err(filters={"segment": []}).code == ErrorCode.INVALID_ARGUMENT


@pytest.mark.parametrize("start,end", [(END, START), (START, START)])
def test_start_must_precede_end(start, end):
    assert _err(start_date=start, end_date=end).code == ErrorCode.INVALID_ARGUMENT


def test_window_too_long():
    assert _err(start_date=date(2025, 1, 1), end_date=date(2026, 2, 6)).code == ErrorCode.INVALID_ARGUMENT  # 401 days


def test_window_400_days_ok():
    compile_metric("shipment_count", date(2025, 1, 1), date(2026, 2, 5))


def test_too_many_group_bys():
    e = _err(group_by=["carrier", "mode", "segment", "month"])
    assert e.code == ErrorCode.INVALID_ARGUMENT


# --------------------------------------------------------------------------- #
# startup guard
# --------------------------------------------------------------------------- #
def _catalog(drop: tuple[str, ...] = ()) -> SchemaCatalog:
    cols = {
        "logistics.shipments": ["shipment_id", "customer_id", "carrier_id", "origin_city", "dest_city",
                                "status", "weight_kg", "freight_cost", "booked_at", "promised_date",
                                "delivered_at"],
        "logistics.carriers": ["carrier_id", "carrier_name", "mode", "country"],
        "logistics.customers": ["customer_id", "customer_name", "segment", "city", "signup_date"],
    }
    tables = {
        name: TableInfo(
            name, None, None,
            tuple(ColumnInfo(c, "text", True, None) for c in names if c not in drop), 0,
        )
        for name, names in cols.items()
    }
    return SchemaCatalog(tables=tables, default_schema="logistics")


def test_validate_against_ok():
    sem.validate_against(_catalog())


def test_validate_against_missing_column():
    with pytest.raises(CatalogError, match="freight_cost"):
        sem.validate_against(_catalog(drop=("freight_cost",)))


def test_validate_against_hidden_dimension_column():
    with pytest.raises(CatalogError, match="c.mode"):
        sem.validate_against(_catalog(drop=("mode",)))
