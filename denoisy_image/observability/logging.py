"""Structured logging helpers shared across executables."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict

_DEFAULT_KEYS = {
    "name",
    "msg",
    "args",
    "levelname",
    "levelno",
    "pathname",
    "filename",
    "module",
    "exc_info",
    "exc_text",
    "stack_info",
    "lineno",
    "funcName",
    "created",
    "msecs",
    "relativeCreated",
    "thread",
    "threadName",
    "processName",
    "process",
}


class JsonLogFormatter(logging.Formatter):
    """Emit log records as JSON for easier ingestion by tooling."""

    def format(self, record: logging.LogRecord) -> str:  # noqa: D401 - inherited docs
        payload: Dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        if record.stack_info:
            payload["stack_info"] = record.stack_info

        for key, value in record.__dict__.items():
            if key in _DEFAULT_KEYS:
                continue
            payload[key] = value
        return json.dumps(payload, sort_keys=True)


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure the project logger if no handlers are present."""

    logger = logging.getLogger("denoisy_image")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
    logger.setLevel(level.upper())
    logger.propagate = False
    return logger


def get_logger(name: str) -> logging.Logger:
    """Retrieve a namespaced logger under the project root."""

    setup_logging()
    return logging.getLogger(f"denoisy_image.{name}")


__all__ = ["JsonLogFormatter", "setup_logging", "get_logger"]
