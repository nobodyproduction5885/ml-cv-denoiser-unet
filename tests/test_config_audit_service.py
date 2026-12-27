from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import pytest

from denoisy_image.domain.config import Config, ExtensionConfig
from denoisy_image.infrastructure.config_audit import AuditTelemetry, ConfigurationAuditService
from denoisy_image.infrastructure.config_loader import load_config
from denoisy_image.observability import MetricsRegistry, RunContext, TelemetryRouter, Tracer
from tests.test_pairedimage_dataset import _write_pair


@pytest.fixture()
def audited_config(tmp_path: Path) -> Config:
    base = load_config()
    directories = base.directories
    data_dirs = directories.data

    train_dir = tmp_path / "train"
    val_dir = tmp_path / "val"
    test_dir = tmp_path / "test"
    play_dir = tmp_path / "play"
    play_output_dir = tmp_path / "play_output"
    stage_dir = tmp_path / "stage"
    for directory in (
        train_dir,
        val_dir,
        test_dir,
        play_dir,
        play_output_dir,
        stage_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    _write_pair(train_dir, "sample_train")
    _write_pair(val_dir, "sample_val")
    _write_pair(test_dir, "sample_test")

    data_replacement = replace(
        data_dirs,
        train=train_dir,
        val=val_dir,
        test=test_dir,
        play_data=play_dir,
        play_data_output=play_output_dir,
        stage_data=stage_dir,
    )

    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    config_dir = tmp_path / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    utils_dir = tmp_path / "utils"
    utils_dir.mkdir(parents=True, exist_ok=True)

    directories_replacement = replace(
        directories,
        data=data_replacement,
        models=models_dir,
        config=config_dir,
        tests=tests_dir,
        utils=utils_dir,
    )

    training = replace(base.training, img_height=2, img_width=2)
    model = replace(base.model, path=models_dir, file_name="checkpoint.pt")

    return replace(
        base,
        directories=directories_replacement,
        training=training,
        model=model,
        extensions=(),
    )


def test_configuration_audit_reports_success(audited_config: Config) -> None:
    service = ConfigurationAuditService()
    report = service.audit(audited_config)

    assert report.passed
    assert report.error_count == 0
    assert report.warning_count == 1  # missing checkpoint is treated as a warning

    pairs_item = next(item for item in report.items if item.name == "datasets.train.pairs")
    assert pairs_item.passed
    assert pairs_item.severity == "info"

    shape_item = next(item for item in report.items if item.name == "datasets.train.sample_shape")
    assert shape_item.passed
    assert shape_item.severity == "info"

    checkpoint_item = next(item for item in report.items if item.name == "model.checkpoint_file")
    assert not checkpoint_item.passed
    assert checkpoint_item.severity == "warning"


def test_configuration_audit_flags_extension_errors(audited_config: Config) -> None:
    bad_extension = ExtensionConfig(
        path="nonexistent.module:MissingExtension",
        enabled=True,
        options=MappingProxyType({}),
    )
    config_with_extension = replace(audited_config, extensions=(bad_extension,))

    service = ConfigurationAuditService()
    report = service.audit(config_with_extension)

    assert not report.passed
    assert report.error_count == 1
    extension_item = next(
        item
        for item in report.items
        if item.name == "extensions.nonexistent.module:MissingExtension"
    )
    assert not extension_item.passed
    assert extension_item.severity == "error"

    serialised = report.as_dict()
    assert serialised["error_count"] == 1
    assert any(
        item["name"] == "extensions.nonexistent.module:MissingExtension"
        for item in serialised["items"]
    )


def test_configuration_audit_detects_invalid_extension_reference(
    audited_config: Config,
) -> None:
    bad_extension = ExtensionConfig(
        path="invalid_extension_path",
        enabled=True,
        options=MappingProxyType({}),
    )
    config_with_extension = replace(audited_config, extensions=(bad_extension,))

    service = ConfigurationAuditService()
    report = service.audit(config_with_extension)

    item = next(
        entry for entry in report.items if entry.name == "extensions.invalid_extension_path"
    )
    assert not item.passed
    assert item.severity == "error"
    assert "Invalid extension reference" in item.message


def test_configuration_audit_detects_extension_instantiation_failure(
    audited_config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module_path = tmp_path / "bad_extension.py"
    module_path.write_text(
        """
class BadExtension:
    def __init__(self):
        raise RuntimeError('boom')

    def register(self, context, options):
        raise AssertionError('should not run')
"""
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    bad_extension = ExtensionConfig(
        path="bad_extension:BadExtension",
        enabled=True,
        options=MappingProxyType({}),
    )
    config_with_extension = replace(audited_config, extensions=(bad_extension,))

    service = ConfigurationAuditService()
    report = service.audit(config_with_extension)

    item = next(
        entry for entry in report.items if entry.name == "extensions.bad_extension:BadExtension"
    )
    assert not item.passed
    assert item.severity == "error"
    assert "Failed to instantiate extension" in item.message


def test_configuration_audit_detects_non_callable_register(
    audited_config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module_path = tmp_path / "not_callable.py"
    module_path.write_text(
        """
class NotCallableExtension:
    def __init__(self):
        self.register = 'not callable'
"""
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    bad_extension = ExtensionConfig(
        path="not_callable:NotCallableExtension",
        enabled=True,
        options=MappingProxyType({}),
    )
    config_with_extension = replace(audited_config, extensions=(bad_extension,))

    service = ConfigurationAuditService()
    report = service.audit(config_with_extension)

    item = next(
        entry
        for entry in report.items
        if entry.name == "extensions.not_callable:NotCallableExtension"
    )
    assert not item.passed
    assert item.severity == "error"
    assert "not callable" in item.message


def test_configuration_audit_emits_metrics(audited_config: Config) -> None:
    metrics = MetricsRegistry()
    tracer = Tracer("tests.config_audit")
    context = RunContext.for_cli("config-audit-test")
    router = TelemetryRouter(
        component="config.audit",
        metrics=metrics,
        tracer=tracer,
        context=context,
    )
    service = ConfigurationAuditService(telemetry=AuditTelemetry(router=router))

    report = service.audit(audited_config)

    assert metrics.counter("config_audit_runs_total").value == 1
    assert metrics.counter("config_audit_items_total").value == len(report.items)
    assert metrics.counter("config_audit_errors_total").value == report.error_count
