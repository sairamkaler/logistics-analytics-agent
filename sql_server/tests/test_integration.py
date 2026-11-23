"""
Integration tests against the real logistics_pg database.
Skipped cleanly when SQL_DATABASE_URL is unset or the database is unreachable.
"""
from __future__ import annotations

import json
import os

import asyncpg
import pytest
from mcp import Client

from sql_server.catalog.schema_catalog import CatalogError, SchemaCatalog
from sql_server.config import SQLConfig
from sql_server.database.pool import DatabasePool
from sql_server.server import create_server

PII = ("email", "phone", "contact_email")


async def _db_reachable() -> bool:
    url = os.environ.get("SQL_DATABASE_URL")
    if not url:
        return False
    try:
        conn = await asyncpg.connect(url, timeout=3)
    except Exception:
        return False
    await conn.close()
    return True


@pytest.fixture(autouse=True)
async def _require_db():
    if not await _db_reachable():
        pytest.skip("SQL_DATABASE_URL not set or database unreachable")


def _payload(result) -> dict:
    return result.structured_content or json.loads(result.content[0].text)


async def test_tool_list():
    async with Client(create_server()) as client:
        names = {t.name for t in (await client.list_tools()).tools}
        assert names == {
            "list_tables", "describe_tables", "execute_readonly_sql", "list_metrics", "get_metric",
        }


async def test_list_tables_only_logistics():
    async with Client(create_server()) as client:
        out = _payload(await client.call_tool("list_tables", {}))
        assert sorted(t["name"] for t in out["tables"]) == [
            "logistics.carriers",
            "logistics.customers",
            "logistics.shipments",
        ]


async def test_describe_tables():
    async with Client(create_server()) as client:
        res = await client.call_tool("describe_tables", {"tables": ["shipments", "customers"]})
        assert not res.is_error
        text = json.dumps(_payload(res))
        for pii in PII:
            assert pii not in text

        tables = {t["name"]: t for t in _payload(res)["tables"]}
        assert "SELECT *" in tables["logistics.customers"]["note"]

        ship = tables["logistics.shipments"]
        assert "note" not in ship
        assert ship["primary_key"] == ["shipment_id"]
        assert {"column": "carrier_id", "references": "logistics.carriers.carrier_id"} in ship["foreign_keys"]
        status = next(c for c in ship["columns"] if c["name"] == "status")
        assert status["allowed_values"] == ["booked", "in_transit", "delivered", "delayed", "cancelled"]
        assert "late" in status["description"].lower()   # the comment text came through


async def test_describe_unknown_table():
    async with Client(create_server()) as client:
        res = await client.call_tool("describe_tables", {"tables": ["finance.payroll"]})
        assert res.is_error
        assert _payload(res)["error"]["code"] == "TABLE_NOT_ALLOWED"


async def test_catalog_matches_grants():
    async with Client(create_server()) as client:
        """Every described column must really be selectable (catalog never drifts from grants)."""
        described = _payload(await client.call_tool("describe_tables", {}))
        for t in described["tables"]:
            cols = ", ".join(c["name"] for c in t["columns"])
            res = await client.call_tool("execute_readonly_sql", {"sql": f"SELECT {cols} FROM {t['name']} LIMIT 1"})
            assert not res.is_error, (t["name"], _payload(res))


async def test_select_star_on_customers_denied():
    async with Client(create_server()) as client:
        res = await client.call_tool("execute_readonly_sql", {"sql": "SELECT * FROM customers"})
        assert res.is_error
        assert _payload(res)["error"]["code"] == "PERMISSION_DENIED"


async def test_carriers_rows():
    async with Client(create_server()) as client:
        res = await client.call_tool(
            "execute_readonly_sql", {"sql": "SELECT carrier_name FROM logistics.carriers"}
        )
        assert not res.is_error
        assert _payload(res)["row_count"] == 5


async def test_schema_resource():
    async with Client(create_server()) as client:
        listed = await client.list_resources()
        assert "schema://logistics" in {str(r.uri) for r in listed.resources}
        md = (await client.read_resource("schema://logistics")).contents[0].text
        assert "Join: logistics.shipments.carrier_id -> logistics.carriers.carrier_id" in md
        for pii in PII:
            assert pii not in md


# --------------------------------------------------------------------------- #
# fail-closed loading
# --------------------------------------------------------------------------- #
@pytest.fixture
async def pool():
    p = DatabasePool(SQLConfig())
    await p.start()
    try:
        yield p
    finally:
        await p.close()


async def test_load_missing_table(pool):
    with pytest.raises(CatalogError, match="not found"):
        await SchemaCatalog.load(pool, ["logistics.ghost"], "logistics")


async def test_load_unreadable_table(pool):
    with pytest.raises(CatalogError, match="can SELECT no columns"):
        await SchemaCatalog.load(pool, ["finance.payroll"], "logistics")


async def test_session_timezone_is_ist(pool):
    """Bare date literals in LLM-written SQL must mean IST midnight (the business day)."""
    async with pool.connection() as conn:
        assert await conn.fetchval("SHOW timezone") == "Asia/Kolkata"
        assert await conn.fetchval("SELECT '2026-07-01'::timestamptz = TIMESTAMPTZ '2026-07-01 00:00+05:30'")
