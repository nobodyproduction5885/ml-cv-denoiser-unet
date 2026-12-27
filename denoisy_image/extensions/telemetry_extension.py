"""Reference extension demonstrating metrics and tracing integration."""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

from denoisy_image.domain.events import TrainingEvent, TrainingEventListener
from denoisy_image.extensions.base import Extension, ExtensionContext
from denoisy_image.observability.logging import get_logger


class _HeartbeatListener(TrainingEventListener):
    """Emit metrics and spans for selected training lifecycle events."""

    def __init__(self, context: ExtensionContext, events: Sequence[str]) -> None:
        self._logger = get_logger("extensions.telemetry")
        self._metrics = context.metrics
        self._tracer = context.tracer
        self._events = tuple(events)

    def handle(self, event: TrainingEvent) -> None:
        if event.name not in self._events:
            return
        if self._metrics is not None:
            self._metrics.counter(
                "telemetry_extension_events_total",
                description="Training events captured by TelemetryHeartbeatExtension",
            ).inc()
        payload = {"event": event.name}
        payload.update(dict(event.payload))
        self._logger.info("Telemetry heartbeat", extra=payload)
        if self._tracer is not None:
            with self._tracer.span(f"extensions.telemetry.{event.name}", **payload):
                pass


class TelemetryHeartbeatExtension(Extension):
    """Instrumentation-focused extension that records lifecycle heartbeats."""

    name = "telemetry-heartbeat"
    version = "1.0.0"

    def register(self, context: ExtensionContext, options: Mapping[str, object]) -> None:
        events = self._normalise_events(options.get("events"))
        listener = _HeartbeatListener(context, events)
        context.publisher.subscribe(listener)

    @staticmethod
    def _normalise_events(raw: object) -> Iterable[str]:
        if raw is None:
            return ("training_started", "training_finished")
        if isinstance(raw, str):
            return (raw,)
        if isinstance(raw, Iterable):
            return tuple(str(item) for item in raw)
        raise TypeError("'events' option must be a string or iterable of strings")


__all__ = ["TelemetryHeartbeatExtension"]
