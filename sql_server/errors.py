"""
Structured errors.

The LLM never sees a Python traceback. It sees a stable code plus a
message it can act on, e.g.

    {"error": {"code": "TABLE_NOT_ALLOWED",
               "message": "Table 'finance.payroll' is not available.",
               "allowed_tables": ["logistics.carriers", ...]}}

Codes are stable strings, so the host agent (and your tests) can branch on them.
"""
from enum import Enum
from typing import Any


class ErrorCode(str, Enum):
    """Stable error codes the LLM and host agent can branch on."""

    # validator (Step 3)
    EMPTY_QUERY = "EMPTY_QUERY"
    QUERY_TOO_LONG = "QUERY_TOO_LONG"
    PARSE_ERROR = "PARSE_ERROR"
    MULTIPLE_STATEMENTS = "MULTIPLE_STATEMENTS"
    NOT_READONLY = "NOT_READONLY"
    FORBIDDEN_OPERATION = "FORBIDDEN_OPERATION"
    FORBIDDEN_FUNCTION = "FORBIDDEN_FUNCTION"
    SCHEMA_NOT_ALLOWED = "SCHEMA_NOT_ALLOWED"
    TABLE_NOT_ALLOWED = "TABLE_NOT_ALLOWED"
    QUERY_TOO_COMPLEX = "QUERY_TOO_COMPLEX"
    # semantic layer (Step 2)
    UNKNOWN_METRIC = "UNKNOWN_METRIC"
    INVALID_ARGUMENT = "INVALID_ARGUMENT"    # bad dimension / date range / group_by
    # executor (Step 4)
    QUERY_TIMEOUT = "QUERY_TIMEOUT"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    INVALID_OBJECT = "INVALID_OBJECT"        # column / table / function doesn't exist
    DB_UNAVAILABLE = "DB_UNAVAILABLE"        # can't get a connection
    DB_ERROR = "DB_ERROR"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class SQLToolError(Exception):
    """Every error the server returns to the LLM is one of these.

    Attributes:
        details: Extra fields merged into the error JSON, e.g. allowed_tables.
    """

    def __init__(self, code: ErrorCode, message: str, **details: Any) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details

    def to_dict(self) -> dict[str, Any]:
        """Return the {"error": {...}} JSON shape sent to the LLM."""
        return {"error": {"code": self.code.value, "message": self.message, **self.details}}

    def __repr__(self) -> str:
        return f"SQLToolError({self.code.value}: {self.message})"