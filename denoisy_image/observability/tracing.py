"""Lightweight structured tracing primitives with export hooks."""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter
from typing import Deque, Dict, Iterable, Iterator, List, Optional, Protocol

from denoisy_image.observability.logging import get_logger


@dataclass(slots=True)
class Span:
    """Represents a unit of work in a trace tree."""

    name: str
    start_time: float
    end_time: float | None = None
    attributes: Dict[str, object] | None = None

    def finish(self) -> None:
        self.end_time = perf_counter()

    @property
    def duration(self) -> float:
        if self.end_time is None:
            return perf_counter() - self.start_time
        return self.end_time - self.start_time


@dataclass(slots=True)
class SpanRecord:
    """Immutable representation of a completed span."""

    name: str
    duration: float
    attributes: Dict[str, object]
    parent: str | None


class SpanExporter(Protocol):
    """Exporter interface for completed spans."""

    def export(self, record: SpanRecord) -> None:
        """Persist or forward a span record."""


class InMemorySpanExporter:
    """Collect spans in-memory for diagnostics and HTTP export."""

    def __init__(self, capacity: int = 256) -> None:
        if capacity <= 0:
            raise ValueError("Span exporter capacity must be positive")
        self._buffer: Deque[SpanRecord] = deque(maxlen=capacity)

    def export(self, record: SpanRecord) -> None:
        self._buffer.append(record)

    def records(self) -> List[SpanRecord]:
        """Return a snapshot of the collected span records."""

        return list(self._buffer)

    def as_dicts(self) -> List[Dict[str, object]]:
        """Return span records formatted as serialisable dictionaries."""

        return [
            {
                "name": record.name,
                "duration": record.duration,
                "attributes": dict(record.attributes),
                "parent": record.parent,
            }
            for record in self._buffer
        ]


class CompositeSpanExporter(SpanExporter):
    """Fan-out exporter that forwards spans to multiple exporters."""

    def __init__(self, exporters: Iterable[SpanExporter]) -> None:
        self._exporters = tuple(exporters)

    def export(self, record: SpanRecord) -> None:
        for exporter in self._exporters:
            exporter.export(record)


class Tracer:
    """Create spans and emit structured logs for observability."""

    def __init__(
        self,
        name: str = "denoisy_image.tracer",
        *,
        exporter: SpanExporter | None = None,
    ) -> None:
        self._name = name
        self._logger = get_logger(name)
        self._stack: List[Span] = []
        self._exporter = exporter

    @contextmanager
    def span(self, name: str, **attributes: object) -> Iterator[Span]:
        span = Span(name=name, start_time=perf_counter(), attributes=dict(attributes))
        self._stack.append(span)
        self._logger.debug("Span started", extra={"span": name, "attributes": attributes})
        try:
            yield span
        except Exception as exc:  # pragma: no cover - defensive logging path
            self._logger.exception(
                "Span failed",
                extra={"span": name, "attributes": attributes, "error": str(exc)},
            )
            raise
        finally:
            parent = self._stack[-2].name if len(self._stack) > 1 else None
            span.finish()
            self._stack.pop()
            payload = {
                "span": name,
                "duration": span.duration,
                "attributes": attributes,
            }
            if self._stack:
                payload["parent"] = self._stack[-1].name
            self._logger.debug("Span finished", extra=payload)
            if self._exporter is not None:
                self._exporter.export(
                    SpanRecord(
                        name=name,
                        duration=span.duration,
                        attributes=dict(attributes),
                        parent=parent,
                    )
                )

    def current(self) -> Optional[Span]:
        return self._stack[-1] if self._stack else None


__all__ = [
    "CompositeSpanExporter",
    "InMemorySpanExporter",
    "Span",
    "SpanExporter",
    "SpanRecord",
    "Tracer",
]
