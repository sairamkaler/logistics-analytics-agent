"""
Query executor - Step 4.

The ONE path by which LLM-written SQL reaches the database:

    sql (from the LLM)
      |
      v
    1. validator.validate(sql)          -> SQLToolError if unsafe (no DB touched)
    2. clamp max_rows to server limit   -> e.g. asks 1_000_000, gets 500
    3. borrow a pooled connection
    4. BEGIN READ ONLY
    5. SET LOCAL statement_timeout      -> applies to THIS transaction only
    6. prepare + cursor.fetch(limit+1)  -> the +1 row tells us "there's more"
    7. ROLLBACK                         -> always; nothing is ever committed
    8. serialize to JSON-safe values
    9. return QueryResult  - or -  translate DB error to SQLToolError
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import asyncpg

from SQL_Agent.config import SQLConfig
from SQL_Agent.database.pool import DatabasePool, PoolNotStartedError
from SQL_Agent.database.serializer import serialize_rows
from SQL_Agent.errors import ErrorCode, SQLToolError
from SQL_Agent.security.validator import SQLValidator

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class QueryResult:
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    truncated: bool
    truncated_reason: str | None      # "row_limit" | "size_limit" | None
    row_limit: int                    # the limit actually applied (after clamping)
    duration_ms: float
    tables: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "columns": self.columns,
            "rows": self.rows,
            "row_count": self.row_count,
            "truncated": self.truncated,
            "truncated_reason": self.truncated_reason,
            "row_limit": self.row_limit,
            "duration_ms": self.duration_ms,
            "tables": self.tables,
        }


class QueryExecutor:
    def __init__(self, pool: DatabasePool, validator: SQLValidator, config: SQLConfig) -> None:
        self._pool = pool
        self._validator = validator
        self._config = config

    async def execute(self, sql: str, params: tuple = ()) -> QueryResult:
        """Run one validated SELECT. `params` bind $1, $2 ... (server-built metric SQL)."""
        #############################################################
        # Step 1: Check the SQL is safe before touching the database
        #############################################################
        validated = self._validator.validate(sql)
        limit = self._config.default_max_rows

        #############################################################
        # Step 2: Run the query and time it
        #############################################################
        started = time.perf_counter()
        columns, records = await self._run_query(validated.sql, limit, params)
        duration_ms = round((time.perf_counter() - started) * 1000, 2)

        #############################################################
        # Step 3: We asked for limit + 1 rows. If we got the extra one, there were more rows 
        # to indicate the LLM.
        #############################################################
        hit_row_limit = len(records) > limit
        records = records[:limit]

        #############################################################
        # Step 4: Convert rows to JSON-safe values and trim oversized results
        #############################################################
        rows, hit_size_limit = serialize_rows(
            records,
            max_value_length=self._config.max_value_length,
            max_result_bytes=self._config.max_result_bytes,
        )
        #############################################################
        # Step 5: Record why the result was cut short, if it was
        #############################################################
        if hit_size_limit:
            reason = "size_limit"
        elif hit_row_limit:
            reason = "row_limit"
        else:
            reason = None

        result = QueryResult(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=reason is not None,
            truncated_reason=reason,
            row_limit=limit,
            duration_ms=duration_ms,
            tables=sorted(validated.tables),
        )

        logger.info(
            "query ok rows=%d truncated=%s duration_ms=%.1f tables=%s",
            result.row_count, result.truncated, duration_ms, result.tables,
        )
        return result

    async def _run_query(self, sql: str, limit: int, params: tuple = ()) -> tuple[list[str], list]:
        """Borrow a connection, run the SQL read-only with a timeout, return (columns, rows)."""
        timeout_ms = int(self._config.query_timeout_seconds * 1000)
        got_connection = False  # lets us tell "pool was busy" apart from "query was slow"

        try:
            async with self._pool.connection() as conn:
                got_connection = True

                #############################################################
                # Read-only transaction: the database itself blocks any writes
                #############################################################
                async with conn.transaction(readonly=True):
                    await conn.execute(f"SET LOCAL statement_timeout = {timeout_ms}")

                    stmt = await conn.prepare(sql)
                    columns = [attr.name for attr in stmt.get_attributes()]
                    
                    #############################################################
                    # Fetch only limit + 1 rows instead of the whole table
                    #############################################################
                    cursor = await stmt.cursor(*params)
                    records = await cursor.fetch(limit + 1)

            return columns, records

        except SQLToolError:
            raise  
        except Exception as exc:
            raise self._translate_error(exc, got_connection) from exc

    # ------------------------------------------------------------------ #

    def _translate_error(self, exc: Exception, acquired: bool) -> SQLToolError:
        """DB / driver exception -> structured error the LLM can act on."""
        timeout_s = self._config.query_timeout_seconds

        # --- timeouts -------------------------------------------------------
        if isinstance(exc, asyncpg.QueryCanceledError):                  # 57014, server side
            return SQLToolError(
                ErrorCode.QUERY_TIMEOUT,
                f"Query exceeded the {timeout_s:g} second limit. "
                "Add filters (e.g. a date range), aggregate, or reduce joins.",
            )
        if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
            if acquired:                                                  # client-side safety net
                return SQLToolError(
                    ErrorCode.QUERY_TIMEOUT,
                    f"Query exceeded the {timeout_s:g} second limit.",
                )
            return SQLToolError(                                         # waited too long for the pool
                ErrorCode.DB_UNAVAILABLE,
                "The database is busy; no connection became free in time. Retry shortly.",
            )

        # --- permissions (column GRANTs from Step 1 land here) ----------------
        if isinstance(exc, asyncpg.InsufficientPrivilegeError):          # 42501
            return SQLToolError(
                ErrorCode.PERMISSION_DENIED,
                f"{exc.message}. Some columns are restricted: name the columns you "
                "need instead of SELECT *.",
            )

        # --- wrong names: pass Postgres' own hint, it's very good -------------
        if isinstance(
            exc,
            (asyncpg.UndefinedColumnError, asyncpg.UndefinedTableError,
             asyncpg.UndefinedFunctionError, asyncpg.AmbiguousColumnError),
        ):
            details = {"hint": exc.hint} if exc.hint else {}
            return SQLToolError(ErrorCode.INVALID_OBJECT, exc.message, **details)

        if isinstance(exc, asyncpg.ReadOnlySQLTransactionError):          # 25006
            return SQLToolError(ErrorCode.NOT_READONLY, "Only read queries are allowed.")

        # --- can't reach the DB ----------------------------------------------
        if isinstance(
            exc,
            (PoolNotStartedError, asyncpg.TooManyConnectionsError,
             asyncpg.PostgresConnectionError, asyncpg.InterfaceError,
             ConnectionError, OSError),
        ):
            logger.error("database unavailable: %r", exc)
            return SQLToolError(ErrorCode.DB_UNAVAILABLE, "The database is currently unavailable.")

        # --- any other SQL error (division by zero, bad cast, syntax ...) -----
        if isinstance(exc, asyncpg.PostgresError):
            details = {"sqlstate": exc.sqlstate}
            if exc.hint:
                details["hint"] = exc.hint
            return SQLToolError(ErrorCode.DB_ERROR, exc.message, **details)

        # --- a bug in OUR code: log it, tell the LLM nothing internal ---------
        logger.exception("unexpected error while executing query")
        return SQLToolError(ErrorCode.INTERNAL_ERROR, "An internal error occurred.")