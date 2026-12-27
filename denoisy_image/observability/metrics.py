"""In-process metrics utilities with Prometheus-compatible export."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock
from time import perf_counter
from typing import DefaultDict, Dict, Iterable, Iterator


@dataclass(slots=True)
class CounterMetric:
    """Simple monotonically increasing counter."""

    name: str
    description: str
    value: float = 0.0

    def inc(self, amount: float = 1.0) -> None:
        if amount < 0:
            raise ValueError("Counter increments must be positive")
        self.value += amount


@dataclass(slots=True)
class HistogramMetric:
    """Histogram metric storing bucketed observations."""

    name: str
    description: str
    buckets: tuple[float, ...]
    counts: DefaultDict[float, int]
    sum: float
    count: int

    def __init__(self, name: str, description: str, buckets: Iterable[float]):
        ordered = tuple(sorted(set(float(b) for b in buckets)))
        if not ordered:
            raise ValueError("Histogram requires at least one bucket")
        self.name = name
        self.description = description
        self.buckets = ordered
        self.counts = defaultdict(int)
        self.sum = 0.0
        self.count = 0

    def observe(self, value: float) -> None:
        self.count += 1
        self.sum += value
        for bucket in self.buckets:
            if value <= bucket:
                self.counts[bucket] += 1
        self.counts[float("inf")] += 1


class MetricsRegistry:
    """Thread-safe registry for counters and histograms."""

    def __init__(self) -> None:
        self._counters: Dict[str, CounterMetric] = {}
        self._histograms: Dict[str, HistogramMetric] = {}
        self._lock = Lock()

    def counter(self, name: str, description: str = "") -> CounterMetric:
        with self._lock:
            metric = self._counters.get(name)
            if metric is None:
                metric = CounterMetric(name=name, description=description)
                self._counters[name] = metric
            return metric

    def histogram(
        self, name: str, *, description: str = "", buckets: Iterable[float] = (0.1, 0.5, 1, 2, 5)
    ) -> HistogramMetric:
        with self._lock:
            metric = self._histograms.get(name)
            if metric is None:
                metric = HistogramMetric(name=name, description=description, buckets=buckets)
                self._histograms[name] = metric
            return metric

    def export_prometheus(self) -> str:
        """Render metrics in the text exposition format."""

        lines: list[str] = []
        with self._lock:
            for metric in self._counters.values():
                if metric.description:
                    lines.append(f"# HELP {metric.name} {metric.description}")
                lines.append(f"# TYPE {metric.name} counter")
                lines.append(f"{metric.name} {metric.value}")

            for metric in self._histograms.values():
                if metric.description:
                    lines.append(f"# HELP {metric.name} {metric.description}")
                lines.append(f"# TYPE {metric.name} histogram")
                for bucket in metric.buckets + (float("inf"),):
                    bucket_label = bucket if bucket != float("inf") else "+Inf"
                    value = metric.counts.get(bucket, 0)
                    lines.append(f"{metric.name}_bucket{{le=\"{bucket_label}\"}} {value}")
                lines.append(f"{metric.name}_sum {metric.sum}")
                lines.append(f"{metric.name}_count {metric.count}")
        return "\n".join(lines)

    @contextmanager
    def observe_latency(
        self,
        name: str,
        *,
        description: str = "",
        buckets: Iterable[float] = (0.05, 0.1, 0.25, 0.5, 1, 2),
    ) -> Iterator[None]:
        histogram = self.histogram(name, description=description, buckets=buckets)
        start = perf_counter()
        try:
            yield None
        finally:
            histogram.observe(perf_counter() - start)


__all__ = ["CounterMetric", "HistogramMetric", "MetricsRegistry"]
