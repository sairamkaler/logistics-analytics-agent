"""
Configuration for the SQL MCP server.

Every setting can be overridden with an environment variable (or a line in
.env) named SQL_<FIELD_NAME>. For example:

    SQL_DATABASE_URL=postgresql://reader:secret@localhost:5432/logistics
    SQL_AUTH_TOKEN=my-secret-token-123
    SQL_MCP_PORT=8002

Tuple settings are written as JSON lists:

    SQL_ALLOWED_TABLES='["logistics.shipments", "logistics.carriers"]'
"""

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class SQLConfig(BaseSettings):
    """All settings for the SQL MCP server, loaded from SQL_* env vars and .env."""

    model_config = SettingsConfigDict(
        env_prefix="SQL_",   # field `mcp_port` is read from SQL_MCP_PORT
        env_file=".env",     # also read values from .env in the working directory
        extra="ignore",      # skip .env keys that belong to other services
    )

    # === Database connection ===
    database_url: str = Field(repr=False)          # required; hidden from logs

    pool_min_size: int = 1
    pool_max_size: int = 5
    pool_acquire_timeout_seconds: float = 5.0
    query_timeout_seconds: float = 5.0

    # === Query safety ===
    default_schema: str = "logistics"
    allowed_tables: tuple[str, ...] = (
        "logistics.shipments",
        "logistics.carriers",
        "logistics.customers",
    )
    max_sql_length: int = 10_000                   # characters per query
    max_joins: int = 8

    # === Result size ===
    # Results go into the LLM's context window, so keep them small.
    default_max_rows: int = 200
    max_value_length: int = 1_000                  # characters per cell
    max_result_bytes: int = 256_000

    # === MCP HTTP server ===
    mcp_host: str = "127.0.0.1"                    # use 0.0.0.0 inside Docker
    mcp_port: int = 8002
    mcp_allowed_hosts: tuple[str, ...] = ("127.0.0.1:*", "localhost:*")

    # Bearer token clients must send to /mcp. The server won't start without it.
    auth_token: str | None = Field(default=None, repr=False)

    # === Cross-field checks (run once, after all fields are loaded) ===
    @model_validator(mode="after")
    def validate_config(self) -> "SQLConfig":
        """Reject settings that are inconsistent with each other.

        Raises:
            ValueError: Bad database URL scheme, pool min above max, or an
                allowed table not written as 'schema.table'.
        """
        if not self.database_url.startswith(("postgresql://", "postgres://")):
            raise ValueError("SQL_DATABASE_URL must start with postgresql://")

        if self.pool_min_size > self.pool_max_size:
            raise ValueError("SQL_POOL_MIN_SIZE must be <= SQL_POOL_MAX_SIZE")

        for table in self.allowed_tables:
            if table.count(".") != 1:
                raise ValueError(
                    f"Allowed table '{table}' must use the format 'schema.table'"
                )

        return self