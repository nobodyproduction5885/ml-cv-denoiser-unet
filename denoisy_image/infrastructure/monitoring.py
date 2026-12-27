"""Lightweight observability helpers built on top of training events."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List

from denoisy_image.domain.events import TrainingEvent, TrainingEventListener


@dataclass(slots=True)
class TrainingMonitor(TrainingEventListener):
    """Collect telemetry emitted by :class:`TrainingService`."""

    started_at: datetime | None = None
    finished_at: datetime | None = None
    epochs: List[Dict[str, Any]] = field(default_factory=list)
    checkpoints: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def handle(self, event: TrainingEvent) -> None:
        if event.name == "training_started":
            self.started_at = datetime.now(tz=timezone.utc)
            self.metadata.update(event.payload)
        elif event.name == "epoch_completed":
            self.epochs.append(dict(event.payload))
        elif event.name == "checkpoint_saved":
            self.checkpoints.append(dict(event.payload))
        elif event.name == "training_finished":
            self.finished_at = datetime.now(tz=timezone.utc)
            self.metadata.update(event.payload)

    def summary(self) -> Dict[str, Any]:
        """Return an aggregated summary useful for CLI output."""

        return {
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "epochs": self.epochs,
            "checkpoints": self.checkpoints,
            "metadata": self.metadata,
        }


__all__ = ["TrainingMonitor"]
