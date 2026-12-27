"""Telemetry helpers orchestrating metrics and tracing instrumentation."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Iterable, Iterator

from denoisy_image.observability.context import RunContext
from denoisy_image.observability.metrics import CounterMetric, MetricsRegistry
from denoisy_image.observability.tracing import Tracer


@dataclass(slots=True)
class TelemetryRouter:
    """Fan out observability concerns to metrics and tracing back-ends."""

    component: str
    metrics: MetricsRegistry | None = None
    tracer: Tracer | None = None
    context: RunContext | None = None

    def bind_logger(
        self, logger: logging.Logger, *, component: str | None = None
    ) -> logging.LoggerAdapter:
        """Bind the shared run context (when available) to ``logger``."""

        if self.context is None:
            return logging.LoggerAdapter(logger, {})
        return self.context.bind_logger(logger, component=component or self.component)

    def span(self, name: str, **attrs: object):
        """Create a tracing span enriched with context metadata."""

        if self.tracer is None:
            return nullcontext()
        attributes = (
            self.context.span_attributes(component=self.component, **attrs)
            if self.context
            else attrs
        )
        return self.tracer.span(name, **attributes)

    def observe_latency(
        self,
        name: str,
        *,
        description: str = "",
        buckets: Iterable[float] | None = None,
    ) -> Iterator[None]:
        """Measure latency via histogram buckets when metrics are enabled."""

        if self.metrics is None:
            return nullcontext()
        kwargs = {"description": description}
        if buckets is not None:
            kwargs["buckets"] = buckets
        return self.metrics.observe_latency(name, **kwargs)

    def counter(self, name: str, *, description: str = "") -> CounterMetric | None:
        """Retrieve (or lazily create) a counter metric."""

        if self.metrics is None:
            return None
        return self.metrics.counter(name, description=description)


__all__ = ["TelemetryRouter"]
