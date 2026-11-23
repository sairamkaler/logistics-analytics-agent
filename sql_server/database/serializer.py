"""
Turn database values into JSON-safe values.

asyncpg returns real Python types. json.dumps() can't handle most of them:

    Postgres type     asyncpg gives        we return
    -------------     -------------        ---------
    numeric           Decimal('1234.50')   "1234.50"        (str keeps exact precision)
    timestamptz       datetime(...)        "2026-10-22T10:30:00+00:00"
    date              date(2026, 10, 22)   "2026-10-22"
    interval          timedelta(days=5)    "5 days, 0:00:00"
    uuid              UUID('...')          "..."
    bytea             b'\\x00...'           "<binary 2048 bytes>"   (never dump raw bytes)
    float NaN/inf     float('nan')         "nan"            (not valid JSON otherwise)
    text (huge)       'aaaa....'           first N chars + "...[truncated]"
    array             [1, 2, 3]            [1, 2, 3]        (each element converted)
"""
from __future__ import annotations

import datetime as dt
import json
import math
import uuid
from decimal import Decimal
from typing import Any

TRUNCATION_MARKER = "...[truncated]"


def serialize_value(value: Any, max_length: int = 1000) -> Any:
    """Convert one database value to a JSON-safe value, truncating long strings.

    Args:
        value: A value as returned by asyncpg.
        max_length: Strings longer than this are cut and marked truncated.

    Returns:
        None, bool, int, float, str, list or dict that json.dumps() accepts.
    """
    if value is None or isinstance(value, (bool, int)):
        return value

    if isinstance(value, str):
        if len(value) > max_length:
            return value[:max_length] + TRUNCATION_MARKER
        return value

    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)   # NaN / inf -> "nan" / "inf"

    if isinstance(value, Decimal):
        return str(value)                      # also covers Decimal('NaN') -> "NaN"

    # datetime is a subclass of date -> check it first
    if isinstance(value, (dt.datetime, dt.date, dt.time)):
        return value.isoformat()

    if isinstance(value, dt.timedelta):
        return str(value)

    if isinstance(value, uuid.UUID):
        return str(value)

    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<binary {len(value)} bytes>"

    if isinstance(value, (list, tuple)):          # Postgres arrays, composite records
        return [serialize_value(v, max_length) for v in value]

    if isinstance(value, dict):
        return {str(k): serialize_value(v, max_length) for k, v in value.items()}

    # Anything else (ipaddress, asyncpg Range, Box, ...) -> its text form
    return serialize_value(str(value), max_length)


def serialize_rows(
    records: list[Any],
    max_value_length: int = 1000,
    max_result_bytes: int = 256_000,
) -> tuple[list[list[Any]], bool]:
    """Convert rows and stop early if the JSON would get too big.

    Rows are LISTS, not dicts: `SELECT count(*), count(*)` has two columns
    both named "count" - a dict would silently lose one.

    Args:
        records: Rows as returned by asyncpg.
        max_value_length: Per-string limit passed to serialize_value.
        max_result_bytes: Approximate JSON size budget for all rows.

    Returns:
        (rows, size_truncated): the converted rows, and True if rows were
        dropped to stay under max_result_bytes.
    """
    out: list[list[Any]] = []
    total_bytes = 0
    for record in records:
        row = [serialize_value(v, max_value_length) for v in record]
        row_bytes = len(json.dumps(row, ensure_ascii=False).encode()) + 1   # +1 for the comma
        if total_bytes + row_bytes > max_result_bytes:
            return out, True
        out.append(row)
        total_bytes += row_bytes
    return out, False