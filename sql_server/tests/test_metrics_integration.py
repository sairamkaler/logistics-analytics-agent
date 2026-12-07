"""
Metric tests against the real, deterministically seeded database.
Gold SQL here is written by hand, independent of the metric .sql files.
Skipped cleanly when SQL_DATABASE_URL is unset or unreachable.
"""
from __future__ import annotations

import json
import os
from decimal import Decimal

import asyncpg
import pytest
from mcp import Client

from sql_server.server import create_server

# Sept 2026 in IST = [2026-08-31 18:30 UTC, 2026-09-30 18:30 UTC)
WIN = "booked_at >= TIMESTAMPTZ '2026-08-31 18:30:00+00' AND booked_at < TIMESTAMPTZ '2026-09-30 18:30:00+00'"
ARGS = {"start_date": "2026-09-01", "end_date": "2026-10-01"}
LATE_ARGS = {**ARGS, "as_of": "2026-10-15"}

# Numbers recorded from the seeded database (psql as postgres) for Sept 2026.
HARD = {
    "freight_revenue": Decimal("6763059.55"),
    "shipment_count": Decimal(322),
    "cancelled_shipments": Decimal(48),
    "late_shipments": Decimal(116),
    "on_time_rate": Decimal("0.7980"),
    "avg_transit_days": Decimal("4.01"),
    "active_customers": Decimal(50),
}
HARD_BY_MODE = {
    "road": Decimal("2905705.48"), "air": Decimal("1394217.22"),
    "sea": Decimal("1239407.73"), "rail": Decimal("1223729.12"),
}

GOLD = {
    "freight_revenue": f"SELECT SUM(freight_cost) FROM logistics.shipments WHERE {WIN} AND status != 'cancelled'",
    "shipment_count": f"SELECT COUNT(*) FROM logistics.shipments WHERE {WIN}",
    "cancelled_shipments": f"SELECT COUNT(*) FROM logistics.shipments WHERE {WIN} AND status = 'cancelled'",
    "late_shipments": f"""
        SELECT COUNT(*) FROM logistics.shipments WHERE {WIN} AND status != 'cancelled' AND (
            (delivered_at IS NOT NULL AND delivered_at + INTERVAL '5 hours 30 minutes' >= (promised_date + 1)::timestamp)
         OR (delivered_at IS NULL AND promised_date < DATE '2026-10-15'))""",
    "on_time_rate": f"""
        SELECT ROUND(SUM(CASE WHEN delivered_at + INTERVAL '5 hours 30 minutes' < (promised_date + 1)::timestamp
                              THEN 1 ELSE 0 END)::numeric / COUNT(*), 4)
        FROM logistics.shipments WHERE {WIN} AND status = 'delivered'""",
    "avg_transit_days": f"""
        SELECT ROUND(AVG(EXTRACT(DAY FROM delivered_at - booked_at)
                       + EXTRACT(HOUR FROM delivered_at - booked_at) / 24.0), 2)
        FROM logistics.shipments WHERE {WIN} AND status = 'delivered'""",
    "active_customers": f"""
        SELECT COUNT(*) FROM (SELECT DISTINCT customer_id FROM logistics.shipments
                              WHERE {WIN} AND status != 'cancelled') x""",
}


@pytest.fixture(autouse=True)
async def _require_db():
    url = os.environ.get("SQL_DATABASE_URL")
    if not url:
        pytest.skip("SQL_DATABASE_URL not set")
    try:
        (await asyncpg.connect(url, timeout=3)).terminate()
    except Exception:
        pytest.skip("database unreachable")


async def _gold(sql: str) -> Decimal:
    conn = await asyncpg.connect(os.environ["SQL_DATABASE_URL"])
    try:
        return Decimal(str(await conn.fetchval(sql)))
    finally:
        await conn.close()


async def _metric(client, metric, **kw) -> dict:
    res = await client.call_tool("get_metric", {"metric": metric, **ARGS, **kw})
    payload = res.structured_content or json.loads(res.content[0].text)
    return {"is_error": res.is_error, **payload}


def _scalar(payload: dict) -> Decimal:
    assert not payload["is_error"], payload
    assert payload["row_count"] == 1
    return Decimal(str(payload["rows"][0][-1]))


def _kw(metric: str) -> dict:
    return {"as_of": "2026-10-15"} if metric == "late_shipments" else {}


@pytest.mark.parametrize("metric", sorted(GOLD))
async def test_metric_matches_gold_and_hard_numbers(metric):
    async with Client(create_server()) as client:
        got = _scalar(await _metric(client, metric, **_kw(metric)))
    assert abs(got - await _gold(GOLD[metric])) <= Decimal("0.005")
    assert abs(got - HARD[metric]) <= Decimal("0.005")


async def test_freight_revenue_excludes_cancelled():
    async with Client(create_server()) as client:
        got = _scalar(await _metric(client, "freight_revenue"))
    total = await _gold(f"SELECT SUM(freight_cost) FROM logistics.shipments WHERE {WIN}")
    cancelled = await _gold(f"SELECT SUM(freight_cost) FROM logistics.shipments WHERE {WIN} AND status = 'cancelled'")
    assert got == total - cancelled
    assert got < total


async def test_late_is_not_the_delayed_flag():
    async with Client(create_server()) as client:
        late = _scalar(await _metric(client, "late_shipments", as_of="2026-10-15"))
    delayed = await _gold(f"SELECT COUNT(*) FROM logistics.shipments WHERE {WIN} AND status = 'delayed'")
    assert late != delayed


async def test_active_customers_trap():
    async with Client(create_server()) as client:
        active = _scalar(await _metric(client, "active_customers"))
        count = _scalar(await _metric(client, "shipment_count"))
    assert active <= count
    assert active == await _gold(GOLD["active_customers"])


async def test_shipment_count_group_by_adds_up_and_keeps_cancelled():
    async with Client(create_server()) as client:
        total = _scalar(await _metric(client, "shipment_count"))
        grouped = await _metric(client, "shipment_count", group_by="segment")
    assert not grouped["is_error"], grouped
    assert grouped["columns"] == ["segment", "shipment_count"]
    assert sum(Decimal(str(r[1])) for r in grouped["rows"]) == total
    assert "GROUP BY 1" in grouped["sql"]                        # the response shows the SQL that ran


async def test_additivity_by_mode():
    async with Client(create_server()) as client:
        total = _scalar(await _metric(client, "freight_revenue"))
        grouped = await _metric(client, "freight_revenue", group_by="mode")
    assert not grouped["is_error"]
    by_mode = {r[0]: Decimal(str(r[1])) for r in grouped["rows"]}
    assert sum(by_mode.values()) == total
    assert by_mode == HARD_BY_MODE


async def test_provenance_fields():
    async with Client(create_server()) as client:
        p = await _metric(client, "freight_revenue")
    assert "s.status <> 'cancelled'" in p["sql"]
    assert p["params"] == ["2026-09-01", "2026-10-01", None, None, None]
    assert "cancelled" in p["definition"].lower()
    assert p["unit"] == "INR" and p["metric"] == "freight_revenue"


async def test_unknown_metric_is_error_with_valid_list():
    async with Client(create_server()) as client:
        p = await _metric(client, "profit")
    assert p["is_error"]
    assert p["error"]["code"] == "UNKNOWN_METRIC"
    assert "freight_revenue" in p["error"]["valid_metrics"]


async def test_list_metrics():
    async with Client(create_server()) as client:
        res = await client.call_tool("list_metrics", {})
    out = res.structured_content
    by_name = {m["name"]: m for m in out["metrics"]}
    assert set(HARD) == set(by_name)                             # breakdowns are group_by, not extra metrics
    assert by_name["cancelled_shipments"]["group_by"] == ["mode"]
    mode = next(p for p in by_name["cancelled_shipments"]["params"] if p["name"] == "mode")
    assert mode["required"] is False and mode["values"] == ["road", "rail", "air", "sea"]


async def test_injection_through_mcp_is_just_a_value():
    async with Client(create_server()) as client:
        p = await _metric(client, "shipment_count", filters={"carrier": "x' OR 1=1--"})
    assert not p["is_error"]
    assert p["rows"] == [[0]]


async def test_mode_filter_matches_the_breakdown_row():
    async with Client(create_server()) as client:
        by_mode = await _metric(client, "cancelled_shipments", group_by="mode")
        sea = _scalar(await _metric(client, "cancelled_shipments", filters={"mode": "sea"}))
    assert not by_mode["is_error"]
    assert dict((r[0], Decimal(str(r[1]))) for r in by_mode["rows"])["sea"] == sea


async def test_unknown_filter_is_a_fixable_error():
    async with Client(create_server()) as client:
        p = await _metric(client, "freight_revenue", filters={"dest_city": "Pune"})
    assert p["is_error"] and p["error"]["code"] == "INVALID_ARGUMENT"
    assert "start_date" in p["error"]["valid_params"]
