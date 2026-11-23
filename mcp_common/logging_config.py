"""Root logging setup shared by the MCP servers: rotating file plus stderr."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sys

def configure_logging(log_file: Path) -> None:

    """Configure shared handlers and format across all modules.

    Args:
        log_file: Path of the rotating log file; parent directories are created.
    """
    log_file.parent.mkdir(parents=True, exist_ok=True)

    handlers = [
        RotatingFileHandler(
            log_file,
            maxBytes=10 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        ),
        logging.StreamHandler(sys.stderr),
    ]

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(filename)s:%(lineno)d | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )
    logging.captureWarnings(True)