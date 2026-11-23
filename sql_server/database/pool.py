"""
Database connection pool.

Why a pool?
    Opening a Postgres connection costs ~20-50 ms (TCP + TLS + auth).
    A pool opens a few connections ONCE at startup and lends them out
    to each tool call, so a query only pays for the query itself.

Lifecycle:
    server startup   -> await pool.start()      (opens connections, safety-checks role)
    each tool call   -> async with pool.connection() as conn: ...
    server shutdown  -> await pool.close()
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

import asyncpg

from sql_server.config import SQLConfig

logger = logging.getLogger(__name__)


class UnsafeDatabaseRoleError(RuntimeError):
    """The server connected with a role that is NOT safely read-only."""


class PoolNotStartedError(RuntimeError):
    """connection() was called before start() or after close()."""


class DatabasePool:
    """asyncpg pool that only lends out connections from a verified read-only role."""

    def __init__(self, config: SQLConfig) -> None:
        self._config = config
        self._pool: asyncpg.Pool | None = None

    # === Startup / Shutdown ===
    async def start(self) -> None:
        """Open the pool and verify the role; do nothing if already started.

        Raises:
            UnsafeDatabaseRoleError: The connected role has dangerous privileges.
        """
        if self._pool is not None:
            return

        self._pool = await asyncpg.create_pool(
            dsn=self._config.database_url,
            min_size=self._config.pool_min_size,
            max_size=self._config.pool_max_size,
            # Client-side safety net: if Postgres somehow doesn't stop the
            # query, asyncpg gives up 1s after the server-side timeout.
            command_timeout=self._config.query_timeout_seconds + 1,
            # Shows up in pg_stat_activity -> easy to spot our connections
            # The business day is IST: bare date literals such as '2026-07-01' compared
            # with a TIMESTAMPTZ column must mean midnight IST, not midnight UTC.
            server_settings={"application_name": "sql_mcp_server", "timezone": "Asia/Kolkata"},
            init=self._init_connection,
        )

        try:
            await self._assert_role_is_safe()
        except Exception:
            await self.close()
            raise

        logger.info(
            "database pool started (min=%d, max=%d)",
            self._config.pool_min_size,
            self._config.pool_max_size,
        )

    async def close(self) -> None:
        """Close the pool if it is open."""
        if self._pool is not None:
            await self._pool.close()
            self._pool = None
            logger.info("database pool closed")

    # === Borrowing a Connection ===
    @asynccontextmanager
    async def connection(self) -> AsyncIterator[asyncpg.Connection]:
        """
        Borrow a connection; it goes back to the pool automatically,
        even if the query raises.

            async with pool.connection() as conn:
                rows = await conn.fetch("SELECT 1")
        """
        if self._pool is None:
            raise PoolNotStartedError("DatabasePool.start() has not been called")

        async with self._pool.acquire(
            timeout=self._config.pool_acquire_timeout_seconds
        ) as conn:
            yield conn

    async def health_check(self) -> bool:
        """Return True if a pooled connection can run SELECT 1 (used by /readyz)."""
        try:
            async with self.connection() as conn:
                return await conn.fetchval("SELECT 1") == 1
        except Exception:
            logger.exception("database health check failed")
            return False

    @property
    def stats(self) -> dict[str, int]:
        """Return pool size, idle and in-use counts for metrics (Step 16)."""
        if self._pool is None:
            return {"size": 0, "idle": 0, "in_use": 0}
        size = self._pool.get_size()
        idle = self._pool.get_idle_size()
        return {"size": size, "idle": idle, "in_use": size - idle}

    # === Internals ===
    async def _init_connection(self, conn: asyncpg.Connection) -> None:
        """Re-apply read-only defaults on every NEW connection the pool opens.

        Defence in depth in case the DB role was ever misconfigured - the role
        should already set these.
        """
        timeout_ms = int(self._config.query_timeout_seconds * 1000)
        await conn.execute("SET default_transaction_read_only = on")
        await conn.execute(f"SET statement_timeout = {timeout_ms}")

    async def _assert_role_is_safe(self) -> None:
        """Refuse to start (fail CLOSED) if connected as a dangerous role.

        Catches the classic mistake of putting the postgres superuser
        password in .env "just to test something".
        """
        async with self.connection() as conn:
            row = await conn.fetchrow(
                """
                SELECT current_user                AS role_name,
                       r.rolsuper                  AS is_superuser,
                       r.rolbypassrls              AS bypasses_rls,
                       r.rolcreaterole             AS can_create_role,
                       r.rolcreatedb               AS can_create_db
                FROM pg_roles r
                WHERE r.rolname = current_user
                """
            )

        problems = [
            name
            for name, bad in (
                ("SUPERUSER", row["is_superuser"]),
                ("BYPASSRLS", row["bypasses_rls"]),
                ("CREATEROLE", row["can_create_role"]),
                ("CREATEDB", row["can_create_db"]),
            )
            if bad
        ]
        if problems:
            raise UnsafeDatabaseRoleError(
                f"Refusing to start: role '{row['role_name']}' has "
                f"{', '.join(problems)}. Use the read-only agent role."
            )
        logger.info("connected as safe role '%s'", row["role_name"])