"""Structured JSON logging. Extra fields passed via `extra={...}` are emitted as JSON keys."""
from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar
from logging.handlers import RotatingFileHandler
from pathlib import Path

# Set per request so every log line in that request's context carries the same id.
request_id: ContextVar[str] = ContextVar("request_id", default="")

LOG_FILE = Path(__file__).resolve().parent.parent / "logs" / "agent_host.log"

# Attributes every LogRecord has; anything else on a record came from `extra={...}`.
_STANDARD = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    """Format log records as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        """Return the record as a JSON string with request id, extras and traceback."""
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if rid := request_id.get():
            payload["request_id"] = rid
        payload.update({k: v for k, v in record.__dict__.items() if k not in _STANDARD})
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO", log_file: Path = LOG_FILE) -> None:
    """Route root logging to a rotating JSON log file and stderr.

    Replaces any existing root handlers and quiets noisy HTTP/MCP loggers.

    Args:
        level: Root log level name, case-insensitive (e.g. "info").
        log_file: Path of the rotating log file; its directory is created if missing.
    """
    log_file.parent.mkdir(parents=True, exist_ok=True)
    formatter = JsonFormatter()
    file_handler = RotatingFileHandler(          # same rotation as mcp_common.logging_config
        log_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8",
    )
    stream_handler = logging.StreamHandler(sys.stderr)      # stderr keeps stdout clean for the CLI's printed answer
    for handler in (file_handler, stream_handler):
        handler.setFormatter(formatter)
    root = logging.getLogger()
    root.handlers[:] = [file_handler, stream_handler]
    root.setLevel(level.upper())
    for noisy in ("httpx", "httpcore", "mcp"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger("agent_host").info("logging to %s", log_file)
