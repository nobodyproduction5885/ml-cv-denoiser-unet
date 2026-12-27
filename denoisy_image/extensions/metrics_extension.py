"""Reference extension updating metrics based on training events."""

from __future__ import annotations

from typing import Mapping

from denoisy_image.domain.events import TrainingEvent, TrainingEventListener
from denoisy_image.extensions.base import Extension, ExtensionContext


class _MetricsListener(TrainingEventListener):
    def __init__(self, context: ExtensionContext, buckets: tuple[float, ...]) -> None:
        self._metrics = context.metrics
        self._hist = None
        if self._metrics is not None:
            self._hist = self._metrics.histogram(
                "training_validation_loss", description="Validation loss per epoch", buckets=buckets
            )

    def handle(self, event: TrainingEvent) -> None:
        if event.name == "epoch_completed" and self._hist is not None:
            val_loss = event.payload.get("val_loss")
            if isinstance(val_loss, (int, float)):
                self._hist.observe(float(val_loss))


class TrainingMetricsExtension(Extension):
    """Collect validation loss metrics across epochs."""

    name = "training-metrics"
    version = "1.0.0"

    def register(self, context: ExtensionContext, options: Mapping[str, object]) -> None:
        buckets = tuple(float(b) for b in options.get("buckets", (0.01, 0.05, 0.1, 0.5, 1.0)))
        listener = _MetricsListener(context, buckets)
        context.publisher.subscribe(listener)


__all__ = ["TrainingMetricsExtension"]
