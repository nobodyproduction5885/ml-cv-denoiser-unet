"""Infrastructure utilities for training event distribution."""

from __future__ import annotations

from typing import Iterable, List

from denoisy_image.domain.events import TrainingEvent, TrainingEventListener, TrainingEventPublisher


class SynchronousTrainingEventPublisher(TrainingEventPublisher):
    """Immediate, in-process publisher used by the sandbox environment."""

    def __init__(self) -> None:
        self._listeners: List[TrainingEventListener] = []

    def subscribe(self, listener: TrainingEventListener) -> None:
        if listener not in self._listeners:
            self._listeners.append(listener)

    def publish(self, event: TrainingEvent) -> None:
        for listener in list(self._listeners):
            listener.handle(event)

    def listeners(self) -> Iterable[TrainingEventListener]:
        return tuple(self._listeners)


__all__ = ["SynchronousTrainingEventPublisher"]
