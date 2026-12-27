"""Reference extension that persists a structured training audit log."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Deque, Mapping

from denoisy_image.domain.events import TrainingEvent, TrainingEventListener
from denoisy_image.extensions.base import Extension, ExtensionContext
from denoisy_image.observability.logging import get_logger


@dataclass(slots=True)
class _AuditRecord:
    name: str
    epoch: int | None
    payload: dict[str, object]
    timestamp: str


class _AuditListener(TrainingEventListener):
    def __init__(self, context: ExtensionContext, path: Path, retention: int) -> None:
        self._logger = get_logger("extensions.training_audit")
        self._path = path
        self._records: Deque[_AuditRecord] = deque(maxlen=retention)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        metrics = context.metrics
        self._counter = None
        if metrics is not None:
            self._counter = metrics.counter(
                "training_audit_writes_total",
                description="Number of times the audit log was flushed",
            )

    def handle(self, event: TrainingEvent) -> None:
        timestamp = datetime.now(tz=timezone.utc).isoformat()
        self._records.append(
            _AuditRecord(
                name=event.name,
                epoch=event.epoch,
                payload=dict(event.payload),
                timestamp=timestamp,
            )
        )
        if event.name == "training_finished":
            self._flush()

    def _flush(self) -> None:
        serialisable = [
            {
                "name": record.name,
                "epoch": record.epoch,
                "timestamp": record.timestamp,
                "payload": record.payload,
            }
            for record in self._records
        ]
        self._path.write_text(json.dumps(serialisable, indent=2))
        self._logger.info("Wrote training audit", extra={"path": str(self._path)})
        if self._counter is not None:
            self._counter.inc()


class TrainingAuditExtension(Extension):
    """Persist the last N training events to disk for offline diagnostics."""

    name = "training-audit"
    version = "1.0.0"

    def register(self, context: ExtensionContext, options: Mapping[str, object]) -> None:
        raw_path = options.get("path", "reports/training_audit.json")
        if not isinstance(raw_path, str):
            raise TypeError("'path' option for training-audit must be a string")
        retention = int(options.get("retention", 32))
        listener = _AuditListener(context, Path(raw_path), retention)
        context.publisher.subscribe(listener)


__all__ = ["TrainingAuditExtension"]
