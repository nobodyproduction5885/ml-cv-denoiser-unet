from __future__ import annotations

import json

from denoisy_image.domain.events import TrainingEvent
from denoisy_image.extensions import ExtensionContext
from denoisy_image.extensions.audit_extension import TrainingAuditExtension
from denoisy_image.infrastructure import JsonConfigProvider
from denoisy_image.infrastructure.events import SynchronousTrainingEventPublisher
from denoisy_image.observability import MetricsRegistry, Tracer


def test_training_audit_extension_writes_recent_events(tmp_path) -> None:
    config = JsonConfigProvider().load()
    publisher = SynchronousTrainingEventPublisher()
    metrics = MetricsRegistry()
    context = ExtensionContext(config=config, publisher=publisher, metrics=metrics, tracer=Tracer())

    target = tmp_path / "audit.json"
    extension = TrainingAuditExtension()
    extension.register(context, {"path": str(target), "retention": 2})

    publisher.publish(TrainingEvent(name="training_started"))
    publisher.publish(TrainingEvent(name="epoch_completed", epoch=1).with_payload(loss=0.5))
    publisher.publish(TrainingEvent(name="training_finished"))

    data = json.loads(target.read_text())
    assert [entry["name"] for entry in data] == ["epoch_completed", "training_finished"]
    assert metrics.counter("training_audit_writes_total").value == 1
