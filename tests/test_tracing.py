from __future__ import annotations

import pytest

from denoisy_image.observability.tracing import (
    CompositeSpanExporter,
    InMemorySpanExporter,
    SpanRecord,
    Tracer,
)


def test_in_memory_span_exporter_records_spans() -> None:
    exporter = InMemorySpanExporter(capacity=2)
    tracer = Tracer("test", exporter=exporter)

    with tracer.span("outer", purpose="test"):
        with tracer.span("inner", detail=1):
            pass

    spans = exporter.as_dicts()
    assert len(spans) == 2
    names = {span["name"] for span in spans}
    assert names == {"outer", "inner"}
    inner = next(span for span in spans if span["name"] == "inner")
    assert inner["parent"] == "outer"


def test_in_memory_span_exporter_capacity_enforced() -> None:
    exporter = InMemorySpanExporter(capacity=1)
    tracer = Tracer("test", exporter=exporter)

    with tracer.span("first"):
        pass
    with tracer.span("second"):
        pass

    spans = exporter.as_dicts()
    assert len(spans) == 1
    assert spans[0]["name"] == "second"


class _DummyExporter:
    def __init__(self) -> None:
        self.records: list[SpanRecord] = []

    def export(self, record: SpanRecord) -> None:
        self.records.append(record)


def test_composite_span_exporter_fan_outs() -> None:
    exporter_a = _DummyExporter()
    exporter_b = _DummyExporter()
    composite = CompositeSpanExporter([exporter_a, exporter_b])

    record = SpanRecord(name="unit", duration=0.1, attributes={}, parent=None)
    composite.export(record)

    assert exporter_a.records == [record]
    assert exporter_b.records == [record]


def test_in_memory_span_exporter_rejects_invalid_capacity() -> None:
    with pytest.raises(ValueError):
        InMemorySpanExporter(capacity=0)
