"""
SQL validator - Step 3.

Takes the SQL the LLM wrote and either returns a ValidatedQuery or raises
SQLToolError with a structured code. It NEVER touches the database.
"""
from dataclasses import dataclass
import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError
from SQL_Agent.errors import ErrorCode, SQLToolError

# --------------------------------------------------------------------------- #
# Security Policies
# --------------------------------------------------------------------------- #

# We dynamically fetch these classes from sqlglot to tolerate version differences.
# If ANY of these nodes appear in the AST tree, the query is blocked.
FORBIDDEN_NODE_NAMES = [
    # Data changes
    "Insert",
    "Update",
    "Delete",
    "Merge",

    # Schema changes
    "Create",
    "Drop",
    "Alter",
    "TruncateTable",

    # Data movement and permissions
    "Copy",
    "Grant",
    "Revoke",

    # Session and transaction changes
    "Set",
    "Transaction",
    "Commit",
    "Rollback",

    # Other unsafe operations
    "Command",
    "Into",
    "Lock",
]

FORBIDDEN_NODE_CLASSES = tuple(
    getattr(exp, name)
    for name in FORBIDDEN_NODE_NAMES
    if hasattr(exp, name)
)

FORBIDDEN_FUNCTIONS = {
    "set_config", "current_setting",                 # Change/read server settings
    "query_to_xml", "query_to_xml_and_xmlschema",    # Run arbitrary SQL strings
    "cursor_to_xml", "table_to_xml", "table_to_xmlschema",
    "schema_to_xml", "database_to_xml",
    "inet_server_addr", "inet_server_port",          # Leak network info
    "inet_client_addr", "inet_client_port",
}

FORBIDDEN_FUNC_PREFIXES = ("pg_", "dblink", "lo_")


# --------------------------------------------------------------------------- #
# Data Models
# --------------------------------------------------------------------------- #

@dataclass
class ValidatedQuery:
    sql: str                 # The original text to execute
    tables: set[str]         # e.g., {"logistics.shipments"}
    join_count: int


# --------------------------------------------------------------------------- #
# Validator Logic
# --------------------------------------------------------------------------- #

class SQLValidator:
    def __init__(
        self,
        allowed_tables: set[str] | tuple[str, ...],
        default_schema: str = "logistics",
        max_sql_length: int = 10_000,
        max_joins: int = 8,
    ) -> None:
        # Standardize tables to lowercase for safe comparison
        self.allowed_tables = {t.lower() for t in allowed_tables}
        self.allowed_schemas = {t.split(".")[0] for t in self.allowed_tables}
        self.default_schema = default_schema.lower()
        self.max_sql_length = max_sql_length
        self.max_joins = max_joins

    @classmethod
    def from_config(cls, config) -> "SQLValidator":
        return cls(
            allowed_tables=config.allowed_tables,
            default_schema=config.default_schema,
            max_sql_length=config.max_sql_length,
            max_joins=config.max_joins,
        )

    def validate(self, sql: str) -> ValidatedQuery:
        """Runs the query through the full security gauntlet."""
        self._check_size(sql)
        
        tree = self._parse_single_statement(sql)
        
        self._check_is_query(tree)
        self._check_read_only(tree)
        self._check_functions(tree)
        
        tables = self._check_tables(tree)
        join_count = self._check_complexity(tree)
        
        return ValidatedQuery(sql=sql.strip(), tables=tables, join_count=join_count)

    # --- Validation Steps -------------------------------------------------- #

    def _check_size(self, sql: str) -> None:
        if not sql or not sql.strip():
            raise SQLToolError(ErrorCode.EMPTY_QUERY, "The SQL query is empty.")
        if len(sql) > self.max_sql_length:
            raise SQLToolError(
                ErrorCode.QUERY_TOO_LONG,
                f"Query is {len(sql)} characters; the limit is {self.max_sql_length}.",
            )

    def _parse_single_statement(self, sql: str) -> exp.Expression:
        try:
            parsed_statements = sqlglot.parse(sql, read="postgres")

            statements = [
                statement
                for statement in parsed_statements
                if statement is not None
            ]
        except ParseError as e:
            raise SQLToolError(
                ErrorCode.PARSE_ERROR,
                f"Could not parse the SQL as PostgreSQL: {str(e).splitlines()[0]}",
            ) from e

        if not statements:
            raise SQLToolError(ErrorCode.EMPTY_QUERY, "The SQL query contains no statement.")
        if len(statements) > 1:
            raise SQLToolError(
                ErrorCode.MULTIPLE_STATEMENTS,
                f"Send exactly one statement; got {len(statements)}.",
            )
        return statements[0]

    def _check_is_query(self, tree: exp.Expression) -> None:
        if not isinstance(tree, exp.Query):
            raise SQLToolError(
                ErrorCode.NOT_READONLY,
                f"Only SELECT queries are allowed; got {type(tree).__name__.upper()}.",
            )

    def _check_read_only(self, tree: exp.Expression) -> None:
        bad_node = tree.find(*FORBIDDEN_NODE_CLASSES)
        if bad_node:
            raise SQLToolError(
                ErrorCode.FORBIDDEN_OPERATION,
                f"The query contains a forbidden {type(bad_node).__name__.upper()} operation.",
            )

    def _check_functions(self, tree: exp.Expression) -> None:
        for func in tree.find_all(exp.Func):
            # Handle standard functions vs anonymous/unknown functions
            name = str(func.name).lower() if isinstance(func, exp.Anonymous) else func.sql_name().lower()
            
            if name in FORBIDDEN_FUNCTIONS or name.startswith(FORBIDDEN_FUNC_PREFIXES):
                raise SQLToolError(
                    ErrorCode.FORBIDDEN_FUNCTION,
                    f"Function '{name}' is not allowed."
                )

    def _check_tables(self, tree: exp.Expression) -> set[str]:
        cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
        found_tables: set[str] = set()

        for table in tree.find_all(exp.Table):
            if not isinstance(table.this, exp.Identifier) or not table.name:
                continue

            name = table.name.lower()
            schema = (table.db or "").lower()

            # Ignore CTEs (local temporary tables created by WITH clauses)
            if not schema and name in cte_names:
                continue

            if table.catalog:
                raise SQLToolError(
                    ErrorCode.SCHEMA_NOT_ALLOWED,
                    f"Cross-database references ('{table.catalog}.{schema}.{name}') are not allowed."
                )

            # Apply default schema if none is provided
            schema = schema or self.default_schema
            full_table_name = f"{schema}.{name}"

            if schema not in self.allowed_schemas:
                raise SQLToolError(
                    ErrorCode.SCHEMA_NOT_ALLOWED,
                    f"Schema '{schema}' is not available.",
                    allowed_schemas=sorted(self.allowed_schemas),
                )
            if full_table_name not in self.allowed_tables:
                raise SQLToolError(
                    ErrorCode.TABLE_NOT_ALLOWED,
                    f"Table '{full_table_name}' is not available.",
                    allowed_tables=sorted(self.allowed_tables),
                )
                
            found_tables.add(full_table_name)

        return found_tables

    def _check_complexity(self, tree: exp.Expression) -> int:
        joins = len(list(tree.find_all(exp.Join)))
        if joins > self.max_joins:
            raise SQLToolError(
                ErrorCode.QUERY_TOO_COMPLEX,
                f"Query has {joins} joins; the limit is {self.max_joins}."
            )
        return joins