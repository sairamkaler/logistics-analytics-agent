from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

class SQLConfig(BaseSettings):
    # Automatically looks for env vars prefixed with SQL_ and loads the .env file
    model_config = SettingsConfigDict(env_prefix="SQL_", env_file=".env", extra="ignore")

    database_url: str = Field(repr=False)

    pool_min_size: int = 1
    pool_max_size: int = 5
    pool_acquire_timeout_seconds: float = 5.0
    query_timeout_seconds: float = 5.0

    default_max_rows: int = 200
    hard_max_rows: int = 500
    # --- result size (Step 4) -------------------------------------------------
    # Results go into the LLM's context window, so they must stay small.
    max_value_length: int = 1000        # chars per cell
    max_result_bytes: int = 256000

    default_schema: str = "logistics"
    
    # Pydantic automatically parses comma-separated strings into lists/tuples
    allowed_tables: tuple[str, ...] = (
        "logistics.shipments",
        "logistics.carriers",
        "logistics.customers",
    )
    max_sql_length: int = 10000
    max_joins: int = 8

     # --- MCP HTTP server (Step 5) -------------------------------------------
    # 127.0.0.1 = only this machine can connect. Use 0.0.0.0 inside Docker.
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8000
    # Add the Docker service name when running in compose (e.g. "sql-mcp:*").
    mcp_allowed_hosts: tuple[str, ...] = ("127.0.0.1:*", "localhost:*")
    # Bearer token every client must send to /mcp. The server refuses to start without it.
    auth_token: str | None = Field(default=None, repr=False)

    @model_validator(mode="after")
    def validate_config(self) -> "SQLConfig":
        if not self.database_url.startswith(("postgresql://", "postgres://")):
            raise ValueError("SQL_DATABASE_URL must be a postgresql:// URL")
        if self.pool_min_size > self.pool_max_size:
            raise ValueError("pool_min_size must be <= pool_max_size")
        if self.hard_max_rows < self.default_max_rows:
            raise ValueError("hard_max_rows must be >= default_max_rows")
        for table in self.allowed_tables:
            if table.count(".") != 1:
                raise ValueError(f"Allowed table '{table}' must be format 'schema.table'")
        return self