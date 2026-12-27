"""Domain-level event primitives supporting training instrumentation.

The clean-architecture design used throughout the project routes cross-cutting
concerns (logging, telemetry, callbacks) via events rather than direct coupling
between the application and infrastructure layers.  The dataclasses and
protocols defined here capture the minimal surface that callers can rely on
without pulling in heavy dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Protocol


def _empty_payload() -> Mapping[str, Any]:
    return MappingProxyType({})


@dataclass(frozen=True, slots=True)
class TrainingEvent:
    """Immutable payload describing an event emitted during training."""

    name: str
    epoch: int | None = None
    step: int | None = None
    payload: Mapping[str, Any] = field(default_factory=_empty_payload)

    def with_payload(self, **payload: Any) -> "TrainingEvent":
        """Return a copy of the event with the provided payload merged in."""

        if not payload:
            return self
        merged: dict[str, Any] = dict(self.payload)
        merged.update(payload)
        return TrainingEvent(
            name=self.name, epoch=self.epoch, step=self.step, payload=MappingProxyType(merged)
        )


class TrainingEventListener(Protocol):
    """Consumer interface for code reacting to training events."""

    def handle(self, event: TrainingEvent) -> None:  # pragma: no cover - behavioural contract
        ...


class TrainingEventPublisher(Protocol):
    """Publish events to all registered listeners."""

    def subscribe(
        self, listener: TrainingEventListener
    ) -> None:  # pragma: no cover - behavioural contract
        ...

    def publish(self, event: TrainingEvent) -> None:  # pragma: no cover - behavioural contract
        ...

    def listeners(
        self,
    ) -> Iterable[TrainingEventListener]:  # pragma: no cover - behavioural contract
        ...


class NullTrainingEventPublisher(TrainingEventPublisher):
    """No-op publisher used when instrumentation is disabled."""

    def subscribe(self, listener: TrainingEventListener) -> None:
        return None

    def publish(self, event: TrainingEvent) -> None:
        return None

    def listeners(self) -> Iterable[TrainingEventListener]:
        return ()
