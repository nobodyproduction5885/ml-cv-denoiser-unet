"""Foundational extension interfaces and context objects."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol

from denoisy_image.domain.config import Config
from denoisy_image.domain.events import TrainingEventPublisher
from denoisy_image.observability.metrics import MetricsRegistry
from denoisy_image.observability.tracing import Tracer


@dataclass(slots=True)
class ExtensionContext:
    """Provide extensions with shared application services."""

    config: Config
    publisher: TrainingEventPublisher
    metrics: MetricsRegistry | None
    tracer: Tracer | None


class Extension(Protocol):
    """Small plugin unit that may register listeners or hooks."""

    name: str
    version: str

    def register(self, context: ExtensionContext, options: Mapping[str, object]) -> None:
        """Allow the extension to subscribe to events or configure hooks."""


__all__ = ["Extension", "ExtensionContext"]
