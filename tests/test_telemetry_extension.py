from denoisy_image.domain.events import TrainingEvent
from denoisy_image.extensions import ExtensionContext
from denoisy_image.extensions.telemetry_extension import TelemetryHeartbeatExtension
from denoisy_image.infrastructure import JsonConfigProvider
from denoisy_image.infrastructure.events import SynchronousTrainingEventPublisher
from denoisy_image.observability import InMemorySpanExporter, MetricsRegistry, Tracer


def test_telemetry_extension_emits_metrics_and_spans() -> None:
    config = JsonConfigProvider().load()
    publisher = SynchronousTrainingEventPublisher()
    metrics = MetricsRegistry()
    exporter = InMemorySpanExporter(capacity=4)
    tracer = Tracer("tests.telemetry_extension", exporter=exporter)
    context = ExtensionContext(config=config, publisher=publisher, metrics=metrics, tracer=tracer)

    extension = TelemetryHeartbeatExtension()
    extension.register(context, {"events": ["training_started"]})

    publisher.publish(TrainingEvent(name="training_started"))
    publisher.publish(TrainingEvent(name="epoch_completed", epoch=1))

    assert metrics.counter("telemetry_extension_events_total").value == 1
    assert any(
        record.name == "extensions.telemetry.training_started" for record in exporter.records()
    )
