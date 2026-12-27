"""Runtime context helpers used to correlate logs, metrics, and traces."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Mapping
from uuid import uuid4


@dataclass(frozen=True, slots=True)
class RunContext:
    """Capture invocation metadata for observability correlation."""

    run_id: str
    command: str
    started_at: datetime
    tags: Mapping[str, str]

    @classmethod
    def for_cli(cls, command: str, *, tags: Mapping[str, str] | None = None) -> "RunContext":
        """Create a context for CLI/agent driven executions."""

        base_tags = {"actor": "cli"}
        if tags:
            base_tags |= dict(tags)
        return cls(
            run_id=uuid4().hex,
            command=command,
            started_at=datetime.now(timezone.utc),
            tags=MappingProxyType(dict(sorted(base_tags.items()))),
        )

    def with_tags(self, **tags: str) -> "RunContext":
        """Return a new context enriched with additional tags."""

        merged = dict(self.tags)
        merged.update(tags)
        return RunContext(
            run_id=self.run_id,
            command=self.command,
            started_at=self.started_at,
            tags=MappingProxyType(dict(sorted(merged.items()))),
        )

    def extra(self, **fields: object) -> dict[str, object]:
        """Produce an ``extra`` payload for structured log records."""

        payload: dict[str, object] = {
            "run_id": self.run_id,
            "command": self.command,
            "started_at": self.started_at.isoformat(),
        }
        payload.update(self.tags)
        payload.update(fields)
        return payload

    def bind_logger(
        self, logger: logging.Logger, *, component: str | None = None
    ) -> logging.LoggerAdapter:
        """Attach the context metadata to a logger via ``LoggerAdapter``."""

        context = {
            "run_id": self.run_id,
            "command": self.command,
            "started_at": self.started_at.isoformat(),
            **self.tags,
        }
        if component is not None:
            context.setdefault("component", component)
        return logging.LoggerAdapter(logger, context)

    def span_attributes(self, **attrs: object) -> dict[str, object]:
        """Return attributes to attach to tracing spans."""

        payload: dict[str, object] = {
            "run_id": self.run_id,
            "command": self.command,
            **self.tags,
        }
        payload.update(attrs)
        return payload


__all__ = ["RunContext"]
