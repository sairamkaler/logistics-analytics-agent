"""Unit tests for the metric loader and argument binding (no database needed)."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from sql_server.catalog.schema_catalog import CatalogError
from sql_server.errors import ErrorCode, SQLToolError
from sql_server.semantic import metrics as sem

START, END = date(2026, 9, 1), date(2026, 10, 1)
WINDOW = {"start_date": START, "end_date": END}

HEADER = """-- name: demo
-- unit: shipments
-- description: A demo metric.
-- param: start_date date required Start.
-- param: end_date date required End.
-- param: mode text optional Mode. values=road,air
"""
BODY = "SELECT COUNT(*) FROM logistics.shipments WHERE booked_at >= $1 AND booked_at < $2 AND ($3::text IS NULL OR $3::text = 'x')"


def _write(tmp_path: Path, text: str, name: str = "demo") -> Path:
    path = tmp_path / f"{name}.sql"
    path.write_text(text)
    return path


def _err(metric: str, **args) -> SQLToolError:
    with pytest.raises(SQLToolError) as exc:
        sem.bind(sem.find_metric(metric), {**WINDOW, **args})
    return exc.value


# ---- the real metric files ------------------------------------------------ #
def test_every_metric_file_loads_with_a_description_and_the_window_params():
    assert len(sem.METRICS) >= 7
    for m in sem.METRICS.values():
        assert m.description and m.unit
        assert [p.name for p in m.params[:2]] == ["start_date", "end_date"], m.name


def test_business_rules_live_in_the_files():
    assert "s.status <> 'cancelled'" in sem.METRICS["freight_revenue"].sql
    assert "s.status = 'cancelled'" in sem.METRICS["cancelled_shipments"].sql
    assert "'delayed'" not in sem.METRICS["late_shipments"].sql          # late is not the delayed flag


def test_breakdown_metrics_group_by_one_dimension():
    assert "GROUP BY" in sem.sql_for(sem.METRICS["cancelled_shipments"], "mode")
    assert "GROUP BY" not in sem.sql_for(sem.METRICS["cancelled_shipments"], None)
    assert not [name for name in sem.METRICS if "_by_" in name]   # one breakdown style: group_by


# ---- parsing ---------------------------------------------------------------- #
def test_parse_reads_header_params_and_query(tmp_path):
    m = sem.parse_metric(_write(tmp_path, HEADER + BODY))
    assert (m.name, m.unit, m.description) == ("demo", "shipments", "A demo metric.")
    assert [(p.name, p.type, p.required) for p in m.params] == [
        ("start_date", "date", True), ("end_date", "date", True), ("mode", "text", False)]
    assert m.params[2].values == ("road", "air") and m.params[2].description == "Mode."
    assert m.sql == BODY                                                  # header is not part of the query


@pytest.mark.parametrize("text, message", [
    (HEADER.replace("-- name: demo", "-- name: other") + BODY, "must match the file name"),
    (HEADER.replace("-- unit: shipments\n", "") + BODY, "needs a header"),
    (HEADER, "needs a header"),
    (HEADER + BODY.replace("$3", "$4"), "params are declared"),
    (HEADER + "SELECT $1, $2", "params are declared"),                   # $3 declared but never used
    (HEADER.replace("date required Start", "datee required Start") + BODY, "bad param line"),
    (HEADER + "-- param: start_date date required Again.\n" + BODY, "duplicate param"),
    (HEADER + "-- group: mode c.mode\n" + BODY, "need both"),                    # group line, no markers
    (HEADER + BODY.replace("SELECT ", "SELECT {group_select}") + "\n{group_by}", "need both"),  # markers, no lines
    (HEADER + "-- group: mode\n" + BODY, "bad group line"),
])
def test_malformed_file_stops_startup(tmp_path, text, message):
    with pytest.raises(CatalogError, match=message):
        sem.parse_metric(_write(tmp_path, text))


def test_empty_directory_is_an_error(tmp_path):
    with pytest.raises(CatalogError, match="No metric files"):
        sem.load_metrics(tmp_path)


# ---- binding ------------------------------------------------------------------ #
def test_bind_orders_values_and_fills_missing_optionals_with_none():
    assert sem.bind(sem.find_metric("cancelled_shipments"), WINDOW) == (START, END, None, None, None)
    got = sem.bind(sem.find_metric("cancelled_shipments"), {**WINDOW, "mode": "sea", "segment": "retail"})
    assert got == (START, END, "sea", None, "retail")


def test_dates_may_arrive_as_iso_strings():
    got = sem.bind(sem.find_metric("shipment_count"), {"start_date": "2026-09-01", "end_date": "2026-10-01"})
    assert got[:2] == (START, END)


def test_injection_value_is_only_a_bound_value():
    evil = "x' OR 1=1--"
    m = sem.find_metric("shipment_count")
    assert evil in sem.bind(m, {**WINDOW, "carrier": evil})
    assert evil not in m.sql


def test_as_of_is_bound_for_late_and_unknown_for_others():
    assert sem.bind(sem.find_metric("late_shipments"), {**WINDOW, "as_of": date(2026, 10, 15)})[2] == date(2026, 10, 15)
    e = _err("shipment_count", as_of="2026-10-15")
    assert e.code == ErrorCode.INVALID_ARGUMENT and "as_of" in e.message


def test_unknown_metric_lists_valid():
    with pytest.raises(SQLToolError) as exc:
        sem.find_metric("profit")
    assert exc.value.code == ErrorCode.UNKNOWN_METRIC
    assert "freight_revenue" in exc.value.to_dict()["error"]["valid_metrics"]


def test_unknown_parameter_lists_valid_params():
    e = _err("freight_revenue", group_by=["mode"])
    assert e.code == ErrorCode.INVALID_ARGUMENT
    assert "mode" in e.to_dict()["error"]["valid_params"]


def test_missing_required_param():
    with pytest.raises(SQLToolError, match="start_date"):
        sem.bind(sem.find_metric("active_customers"), {"end_date": END})


def test_omitted_dates_mean_all_time():
    assert sem.bind(sem.find_metric("shipment_count"), {}) == (None, None, None, None, None)


def test_group_by_inserts_only_the_reviewed_expression():
    m = sem.find_metric("shipment_count")
    assert [name for name, _ in m.groups] == ["segment", "carrier", "mode", "month"]
    plain = sem.sql_for(m, None)
    assert "{group" not in plain and "GROUP BY" not in plain and plain.startswith("SELECT COUNT(*)")
    grouped = sem.sql_for(m, "carrier")
    assert grouped.startswith("SELECT c.carrier_name AS carrier, COUNT(*)") and grouped.endswith("GROUP BY 1\nORDER BY 1")


@pytest.mark.parametrize("metric, group_by", [("shipment_count", "dest_city"), ("shipment_count", "x; DROP TABLE t"),
                                              ("on_time_rate", "mode")])
def test_group_by_outside_the_declared_list_is_rejected(metric, group_by):
    with pytest.raises(SQLToolError) as exc:
        sem.sql_for(sem.find_metric(metric), group_by)
    assert exc.value.code == ErrorCode.INVALID_ARGUMENT


def test_value_outside_allowed_list_is_rejected():
    e = _err("freight_revenue", mode="rocket")
    assert e.code == ErrorCode.INVALID_ARGUMENT and "road" in e.to_dict()["error"]["valid_values"]


def test_bad_date_and_empty_text_are_rejected():
    with pytest.raises(SQLToolError, match="date"):
        sem.bind(sem.find_metric("freight_revenue"), {"start_date": "soon", "end_date": END})
    assert "non-empty" in _err("freight_revenue", carrier="").message


@pytest.mark.parametrize("start, end", [(END, START), (START, START)])
def test_start_must_precede_end(start, end):
    with pytest.raises(SQLToolError, match="before"):
        sem.bind(sem.find_metric("freight_revenue"), {"start_date": start, "end_date": end})


def test_window_limit():
    with pytest.raises(SQLToolError, match="longer"):
        sem.bind(sem.find_metric("freight_revenue"), {"start_date": date(2025, 1, 1), "end_date": date(2026, 6, 1)})
    sem.bind(sem.find_metric("freight_revenue"), {"start_date": date(2025, 1, 1), "end_date": date(2026, 2, 5)})   # 400 days


# ---- startup check -------------------------------------------------------------- #
class _FakeExecutor:
    def __init__(self, fail_on: str | None = None) -> None:
        self.calls: list[tuple[str, tuple]] = []
        self._fail_on = fail_on

    async def execute(self, sql: str, params: tuple = ()):
        self.calls.append((sql, params))
        if self._fail_on and self._fail_on in sql:
            raise SQLToolError(ErrorCode.INVALID_OBJECT, "column does not exist")


async def test_startup_check_runs_every_metric_with_limit_0():
    ex = _FakeExecutor()
    await sem.check_against_database(ex, today=date(2026, 10, 1))
    variants = [(m, g) for m in sem.METRICS.values() for g in [None, *(n for n, _ in m.groups)]]
    assert len(ex.calls) == len(variants)                        # every group_by variant is test-run
    assert all(sql.endswith("LIMIT 0") and "{group" not in sql for sql, _ in ex.calls)
    assert all(len(params) == len(m.params) for (_, params), (m, _) in zip(ex.calls, variants))


async def test_startup_check_fails_fast_when_the_database_rejects_a_query():
    with pytest.raises(CatalogError, match="Metric check failed"):
        await sem.check_against_database(_FakeExecutor(fail_on="c.mode"))
