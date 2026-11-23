"""Unit tests for SchemaCatalog (no database needed)."""
from __future__ import annotations

import pytest

from sql_server.catalog.schema_catalog import (
    ColumnInfo,
    ForeignKey,
    SchemaCatalog,
    TableInfo,
    _check_allowed_values,
)
from sql_server.errors import ErrorCode, SQLToolError


# --------------------------------------------------------------------------- #
# CHECK parsing
# --------------------------------------------------------------------------- #
def test_check_enum():
    d = (
        "CHECK (((status)::text = ANY ((ARRAY['booked'::character varying, "
        "'in_transit'::character varying, 'delivered'::character varying])::text[])))"
    )
    assert _check_allowed_values(d) == ("booked", "in_transit", "delivered")


def test_check_enum_escaped_quote():
    d = "CHECK (((x)::text = ANY ((ARRAY['it''s'::character varying, 'ok'::character varying])::text[])))"
    assert _check_allowed_values(d) == ("it's", "ok")


def test_check_numeric_is_not_enum():
    assert _check_allowed_values("CHECK ((weight_kg > (0)::numeric))") == ()


def test_check_not_empty_string_is_not_enum():
    assert _check_allowed_values("CHECK (((customer_name)::text <> ''::text))") == ()


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
def _col(name: str, desc: str | None = None) -> ColumnInfo:
    return ColumnInfo(name, "text", True, desc)


@pytest.fixture
def catalog() -> SchemaCatalog:
    shipments = TableInfo(
        name="logistics.shipments",
        description="Shipments",
        row_estimate=2000,
        columns=(_col("shipment_id"), _col("carrier_id")),
        restricted_column_count=0,
        primary_key=("shipment_id",),
        foreign_keys=(ForeignKey("carrier_id", "logistics.carriers.carrier_id"),),
    )
    customers = TableInfo(
        name="logistics.customers",
        description="Customers",
        row_estimate=None,
        columns=(_col("customer_id"), _col("customer_name", "a | b")),
        restricted_column_count=2,
        primary_key=("customer_id",),
    )
    return SchemaCatalog(
        tables={t.name: t for t in (shipments, customers)},
        default_schema="logistics",
    )


# --------------------------------------------------------------------------- #
# resolve
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "spelling",
    ["shipments", "logistics.shipments", '"shipments"', "SHIPMENTS", "  Logistics.Shipments  "],
)
def test_resolve_spellings(catalog, spelling):
    assert catalog.resolve(spelling).name == "logistics.shipments"


def test_unknown_table_raises_with_allowed_tables(catalog):
    with pytest.raises(SQLToolError) as exc:
        catalog.resolve("finance.payroll")
    assert exc.value.code == ErrorCode.TABLE_NOT_ALLOWED
    err = exc.value.to_dict()["error"]
    assert err["code"] == "TABLE_NOT_ALLOWED"
    assert err["allowed_tables"] == ["logistics.customers", "logistics.shipments"]


# --------------------------------------------------------------------------- #
# describe / list / markdown
# --------------------------------------------------------------------------- #
def test_describe_deduplicates(catalog):
    out = catalog.describe(["shipments", "logistics.shipments", "SHIPMENTS"])
    assert [t["name"] for t in out["tables"]] == ["logistics.shipments"]


def test_describe_all_when_none(catalog):
    assert len(catalog.describe(None)["tables"]) == 2


def test_note_only_when_restricted(catalog):
    tables = {t["name"]: t for t in catalog.describe()["tables"]}
    assert "note" not in tables["logistics.shipments"]
    assert "SELECT *" in tables["logistics.customers"]["note"]
    assert "PERMISSION_DENIED" in tables["logistics.customers"]["note"]


def test_list_tables_shape(catalog):
    t = {x["name"]: x for x in catalog.list_tables()["tables"]}
    assert t["logistics.shipments"]["column_count"] == 2
    assert t["logistics.customers"]["row_estimate"] is None


def test_markdown_escapes_pipes_and_has_join(catalog):
    md = catalog.to_markdown()
    assert "a \\| b" in md
    assert "Join: logistics.shipments.carrier_id -> logistics.carriers.carrier_id" in md
