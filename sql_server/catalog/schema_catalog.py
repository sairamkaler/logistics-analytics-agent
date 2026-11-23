"""
Schema catalog - Step 1.

Replaces the hand-written _SCHEMA_HINT with a data dictionary read from the
database itself, so it can never drift from the real schema.

    startup (lifespan)
        SchemaCatalog.load(pool, allowed_tables, default_schema)
            1. columns      pg_class + pg_attribute + col_description()
                            + has_column_privilege()  -> hide PII columns
            2. constraints  pg_constraint             -> PK, FK, CHECK values
            3. sanity       every allowed table exists and has >= 1 visible column
                            (otherwise REFUSE TO START - same idea as the role check)
        -> immutable SchemaCatalog, kept in AppState

    per tool call
        catalog.list_tables()            cheap overview
        catalog.describe(["shipments"])  full detail for the tables the LLM needs
        catalog.to_markdown()            the schema://logistics resource
"""
from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable

from sql_server.database.pool import DatabasePool
from sql_server.errors import ErrorCode, SQLToolError

logger = logging.getLogger(__name__)


class CatalogError(RuntimeError):
    """The catalog is inconsistent with config -> the server must not start."""


# === Data Models (frozen: built once at startup, shared by every request) ===
@dataclass(frozen=True)
class ForeignKey:
    """A single-column foreign key on a catalog table."""

    column: str
    references: str          # e.g., "logistics.carriers.carrier_id"


@dataclass(frozen=True)
class ColumnInfo:
    """A column the database role is allowed to SELECT.

    Attributes:
        allowed_values: Values from a `col = ANY(ARRAY[...])` CHECK, or empty.
    """

    name: str
    data_type: str           # e.g., "character varying(20)", "numeric(12,2)"
    nullable: bool
    description: str | None
    allowed_values: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return the column as a JSON-ready dict, omitting empty optional fields."""
        data: dict[str, Any] = {
            "name": self.name,
            "type": self.data_type,
            "nullable": self.nullable,
        }
        if self.description:
            data["description"] = self.description
        if self.allowed_values:
            data["allowed_values"] = list(self.allowed_values)
        return data


@dataclass(frozen=True)
class TableInfo:
    """A table's visible columns, keys and metadata as seen by the database role."""

    name: str                          # e.g., "logistics.shipments"
    description: str | None
    row_estimate: int | None           # None if never analyzed (-1 in pg_class)
    columns: tuple[ColumnInfo, ...]    # ONLY columns the role can SELECT
    restricted_column_count: int       # count of hidden PII columns
    primary_key: tuple[str, ...] = ()
    foreign_keys: tuple[ForeignKey, ...] = ()

    @property
    def select_star_allowed(self) -> bool:
        """Return True when no column is hidden, so SELECT * cannot hit a denied column."""
        return self.restricted_column_count == 0

    def summary(self) -> dict[str, Any]:
        """Return a short overview of the table for list_tables."""
        return {
            "name": self.name,
            "description": self.description,
            "row_estimate": self.row_estimate,
            "column_count": len(self.columns),
        }

    def to_dict(self) -> dict[str, Any]:
        """Return full table detail, with a note when SELECT * is not allowed."""
        data: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "row_estimate": self.row_estimate,
            "primary_key": list(self.primary_key),
            "columns": [c.to_dict() for c in self.columns],
            "foreign_keys": [
                {"column": fk.column, "references": fk.references}
                for fk in self.foreign_keys
            ],
        }
        if not self.select_star_allowed:
            data["note"] = (
                "Some columns of this table are restricted. SELECT * will fail with "
                "PERMISSION_DENIED; name the columns listed here explicitly."
            )
        return data


# === SQL Queries (Server-owned, runs on pg_catalog) ===
_COLUMNS_SQL = """
SELECT n.nspname || '.' || c.relname                   AS table_name,
       obj_description(c.oid, 'pg_class')              AS table_comment,
       c.reltuples::bigint                             AS row_estimate,
       a.attname                                       AS column_name,
       format_type(a.atttypid, a.atttypmod)            AS data_type,
       NOT a.attnotnull                                AS nullable,
       col_description(c.oid, a.attnum)                AS column_comment,
       has_column_privilege(c.oid, a.attnum, 'SELECT') AS can_select
FROM pg_catalog.pg_class     c
JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
JOIN pg_catalog.pg_attribute a ON a.attrelid = c.oid
WHERE c.relkind IN ('r', 'p', 'v', 'm')
  AND a.attnum > 0
  AND NOT a.attisdropped
  AND (n.nspname || '.' || c.relname) = ANY($1::text[])
ORDER BY table_name, a.attnum
"""

# Resolves column names directly in SQL instead of mapping attnum arrays in Python.
# Only returns constraints for single/composite columns that exist in the table.
_CONSTRAINTS_SQL = """
SELECT n.nspname || '.' || c.relname               AS table_name,
       con.contype::text                           AS contype,
       a.attname                                   AS column_name,
       rn.nspname || '.' || rc.relname             AS ref_table,
       ra.attname                                  AS ref_column,
       pg_get_constraintdef(con.oid)               AS definition
FROM pg_catalog.pg_constraint con
JOIN pg_catalog.pg_class      c  ON c.oid = con.conrelid
JOIN pg_catalog.pg_namespace  n  ON n.oid = c.relnamespace
JOIN pg_catalog.pg_attribute  a  ON a.attrelid = c.oid AND a.attnum = ANY(con.conkey)
LEFT JOIN pg_catalog.pg_class     rc ON rc.oid = con.confrelid
LEFT JOIN pg_catalog.pg_namespace rn ON rn.oid = rc.relnamespace
LEFT JOIN pg_catalog.pg_attribute ra ON ra.attrelid = rc.oid AND ra.attnum = con.confkey[1]
WHERE con.contype IN ('p', 'f', 'c')
  AND (n.nspname || '.' || c.relname) = ANY($1::text[])
  AND array_length(con.conkey, 1) = 1
"""

_CHECK_IS_ENUM = re.compile(r"=\s*ANY\s*\(", re.IGNORECASE)
_QUOTED = re.compile(r"'((?:[^']|'')*)'")


def _check_allowed_values(definition: str) -> tuple[str, ...]:
    """Extract allowed string values from a Postgres `col = ANY(ARRAY[...])` CHECK."""
    if not _CHECK_IS_ENUM.search(definition):
        return ()
    return tuple(val.replace("''", "'") for val in _QUOTED.findall(definition))


# === Schema Catalog ===
@dataclass(frozen=True)
class SchemaCatalog:
    """Read-only data dictionary of the allowed tables, built once at startup.

    Attributes:
        tables: TableInfo keyed by lowercase "schema.table" name.
        default_schema: Schema used for table names given without one.
        warnings: Missing table or column comments found during load.
    """

    tables: dict[str, TableInfo]
    default_schema: str
    warnings: tuple[str, ...] = field(default=())

    @classmethod
    async def load(
        cls,
        pool: DatabasePool,
        allowed_tables: Iterable[str],
        default_schema: str,
    ) -> "SchemaCatalog":
        """Build the catalog from pg_catalog for the allowed tables.

        Args:
            pool: Database pool used for the two catalog queries.
            allowed_tables: Fully qualified "schema.table" names to expose.
            default_schema: Schema assumed when a lookup omits one.

        Returns:
            A catalog holding only the columns the role can SELECT.

        Raises:
            CatalogError: An allowed table is missing or has no visible column.
        """
        wanted_tables = sorted({t.lower() for t in allowed_tables})

        async with pool.connection() as conn:
            col_rows = await conn.fetch(_COLUMNS_SQL, wanted_tables)
            con_rows = await conn.fetch(_CONSTRAINTS_SQL, wanted_tables)

        # ---- Step 1: Group column rows by table name -----------------------
        rows_by_table: dict[str, list[Any]] = defaultdict(list)
        for row in col_rows:
            rows_by_table[row["table_name"]].append(row)

        # ---- Step 2: Fail closed if any table is missing or unreadable -----
        missing = [t for t in wanted_tables if t not in rows_by_table]
        if missing:
            raise CatalogError(
                f"Allowed tables not found in the database: {', '.join(missing)}."
            )

        visible_cols_by_table: dict[str, set[str]] = {
            t: {r["column_name"] for r in rows if r["can_select"]}
            for t, rows in rows_by_table.items()
        }

        no_access = [t for t in wanted_tables if not visible_cols_by_table[t]]
        if no_access:
            raise CatalogError(
                f"The database role can SELECT no columns of: {', '.join(no_access)}."
            )

        # ---- Step 3: Group PKs, FKs, and CHECK enums (visible cols only) ---
        pks: dict[str, list[str]] = defaultdict(list)
        fks: dict[str, list[ForeignKey]] = defaultdict(list)
        enums: dict[tuple[str, str], tuple[str, ...]] = {}

        for row in con_rows:
            table = row["table_name"]
            col = row["column_name"]

            # Never expose a constraint on a restricted (PII) column
            if col not in visible_cols_by_table.get(table, set()):
                continue

            ctype = row["contype"]
            if ctype == "p":
                pks[table].append(col)
            elif ctype == "f":
                ref_table = row["ref_table"]
                ref_col = row["ref_column"]
                # Only keep FKs where the target table & column are also allowed & visible
                if ref_col in visible_cols_by_table.get(ref_table, set()):
                    fks[table].append(ForeignKey(col, f"{ref_table}.{ref_col}"))
            elif ctype == "c":
                allowed_vals = _check_allowed_values(row["definition"])
                if allowed_vals:
                    enums[(table, col)] = allowed_vals

        # ---- Step 4: Build TableInfo objects and check for missing comments -
        tables: dict[str, TableInfo] = {}
        warnings: list[str] = []

        for table_name in wanted_tables:
            all_rows = rows_by_table[table_name]
            first_row = all_rows[0]

            table_desc = first_row["table_comment"]
            raw_estimate = first_row["row_estimate"]
            row_estimate = raw_estimate if raw_estimate >= 0 else None

            visible_rows = [r for r in all_rows if r["can_select"]]
            restricted_count = len(all_rows) - len(visible_rows)

            columns = tuple(
                ColumnInfo(
                    name=r["column_name"],
                    data_type=r["data_type"],
                    nullable=r["nullable"],
                    description=r["column_comment"],
                    allowed_values=enums.get((table_name, r["column_name"]), ()),
                )
                for r in visible_rows
            )

            tables[table_name] = TableInfo(
                name=table_name,
                description=table_desc,
                row_estimate=row_estimate,
                columns=columns,
                restricted_column_count=restricted_count,
                primary_key=tuple(pks[table_name]),
                foreign_keys=tuple(fks[table_name]),
            )

            # Log warnings if any table or visible column lacks a comment
            if not table_desc:
                warnings.append(f"{table_name}: no table comment")
            missing_col_comments = [c.name for c in columns if not c.description]
            if missing_col_comments:
                warnings.append(
                    f"{table_name}: no comment on {', '.join(missing_col_comments)}"
                )

        for w in warnings:
            logger.warning("catalog: %s (add it to 04_comments.sql)", w)

        summary_log = ", ".join(f"{n} ({len(t.columns)} cols)" for n, t in tables.items())
        logger.info("catalog loaded: %s", summary_log)

        return cls(
            tables=tables,
            default_schema=default_schema.lower(),
            warnings=tuple(warnings),
        )

    # === Tool Lookups ===
    def resolve(self, name: str) -> TableInfo:
        """Resolve 'shipments' or 'logistics.shipments' to its TableInfo.

        Raises:
            SQLToolError: TABLE_NOT_ALLOWED if the table is not in the catalog.
        """
        clean_name = name.strip().strip('"').lower()
        if "." not in clean_name:
            clean_name = f"{self.default_schema}.{clean_name}"

        table = self.tables.get(clean_name)
        if table is None:
            raise SQLToolError(
                ErrorCode.TABLE_NOT_ALLOWED,
                f"Table '{clean_name}' is not available.",
                allowed_tables=sorted(self.tables),
            )
        return table

    def list_tables(self) -> dict[str, Any]:
        """Return a summary of every table in the catalog."""
        return {"tables": [t.summary() for t in self.tables.values()]}

    def describe(self, names: list[str] | None = None) -> dict[str, Any]:
        """Return full detail for the named tables, or for all tables if none are given.

        Args:
            names: Table names, with or without schema; duplicates are dropped.

        Raises:
            SQLToolError: TABLE_NOT_ALLOWED if any name is not in the catalog.
        """
        selected = (
            list(self.tables.values())
            if not names
            else [self.resolve(n) for n in names]
        )
        # De-duplicate while preserving order (e.g. ["shipments", "logistics.shipments"])
        unique_tables = list({t.name: t for t in selected}.values())
        return {"tables": [t.to_dict() for t in unique_tables]}

    # === Resource Rendering (schema://logistics) ===
    def to_markdown(self) -> str:
        """Render the catalog as a Markdown data dictionary."""
        lines = ["# Data dictionary", ""]
        for t in self.tables.values():
            rows_str = (
                f"~{t.row_estimate:,} rows"
                if t.row_estimate is not None
                else "row count unknown"
            )
            lines.append(f"## {t.name} ({rows_str})")
            if t.description:
                lines.append(t.description)
            if t.primary_key:
                lines.append(f"Primary key: {', '.join(t.primary_key)}")
            for fk in t.foreign_keys:
                lines.append(f"Join: {t.name}.{fk.column} -> {fk.references}")
            if not t.select_star_allowed:
                lines.append("Some columns are restricted: never use SELECT * on this table.")

            lines.append("")
            lines.append("| column | type | null | values | description |")
            lines.append("|---|---|---|---|---|")
            for c in t.columns:
                vals = ", ".join(c.allowed_values)
                desc = (c.description or "").replace("|", "\\|")
                null_str = "yes" if c.nullable else "no"
                lines.append(f"| {c.name} | {c.data_type} | {null_str} | {vals} | {desc} |")
            lines.append("")

        return "\n".join(lines).rstrip() + "\n"