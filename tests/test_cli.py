import json

from denoisy_image.cli import run_cli
from denoisy_image.domain.interfaces import ConfigAuditItem, ConfigAuditReport
from denoisy_image.infrastructure.health import HealthCheckResult, HealthReport


class DummySummary:
    def as_dict(self) -> dict[str, str]:
        return {"status": "ok"}


class DummyTrainingService:
    called = False

    def __init__(self, *_: object, **__: object) -> None:
        pass

    def run(self, config: object | None = None) -> DummySummary:
        DummyTrainingService.called = True
        return DummySummary()


def test_cli_train_writes_summary(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("denoisy_image.cli.TrainingService", DummyTrainingService)
    summary_path = tmp_path / "summary.json"

    exit_code = run_cli(["train", "--summary", str(summary_path)])

    assert exit_code == 0
    assert summary_path.exists()
    assert json.loads(summary_path.read_text()) == {"status": "ok"}
    assert DummyTrainingService.called


def test_cli_extensions_list(monkeypatch) -> None:
    monkeypatch.setattr("denoisy_image.cli.TrainingService", DummyTrainingService)
    exit_code = run_cli(["extensions", "list"])

    assert exit_code == 0


def test_cli_scaffold_extension_creates_file(tmp_path) -> None:
    target_dir = tmp_path / "extensions"
    exit_code = run_cli(
        [
            "extensions",
            "scaffold",
            "custom_logger",
            "--directory",
            str(target_dir),
            "--log-level",
            "ERROR",
            "--force",
        ]
    )

    assert exit_code == 0
    module_path = target_dir / "custom_logger.py"
    assert module_path.exists()


def test_cli_health_command_passes(monkeypatch) -> None:
    # Ensure real training is not invoked when defaulting to train without args
    monkeypatch.setattr("denoisy_image.cli.TrainingService", DummyTrainingService)
    exit_code = run_cli(["health"])
    assert exit_code == 0


def test_cli_observability_command_runs() -> None:
    exit_code = run_cli(
        [
            "observability",
            "--port",
            "0",
            "--cycles",
            "1",
            "--heartbeat-interval",
            "0",
            "--log-level",
            "ERROR",
        ]
    )
    assert exit_code == 0


class DummyDatasetSummary:
    def __init__(self) -> None:
        self.splits = ()
        self.total_pairs = 0

    def as_dict(self) -> dict[str, str]:
        return {"status": "ok"}


class DummyDatasetSummaryService:
    def summarize(self, _: object) -> DummyDatasetSummary:
        return DummyDatasetSummary()


def test_cli_summarize_data_writes_output(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "denoisy_image.cli.FilesystemDatasetSummaryService", DummyDatasetSummaryService
    )
    output_path = tmp_path / "summary.json"

    exit_code = run_cli(["summarize-data", "--output", str(output_path)])

    assert exit_code == 0
    assert json.loads(output_path.read_text()) == {"status": "ok"}


class DummyAuditService:
    def audit(self, _: object) -> ConfigAuditReport:
        item = ConfigAuditItem(
            name="directories.data.train",
            passed=True,
            severity="info",
            message="Train directory present",
            suggestion=None,
        )
        return ConfigAuditReport(items=(item,))


def test_cli_config_audit_writes_output(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "denoisy_image.cli.ConfigurationAuditService",
        lambda *_, **__: DummyAuditService(),
    )
    output_path = tmp_path / "audit.json"

    exit_code = run_cli(["config-audit", "--output", str(output_path)])

    assert exit_code == 0
    payload = json.loads(output_path.read_text())
    assert payload["passed"] is True
    assert payload["error_count"] == 0


def test_cli_diagnostics_generates_bundle(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "denoisy_image.cli.ConfigurationAuditService",
        lambda *_, **__: DummyAuditService(),
    )
    monkeypatch.setattr(
        "denoisy_image.cli.FilesystemDatasetSummaryService", DummyDatasetSummaryService
    )
    monkeypatch.setattr(
        "denoisy_image.cli.run_health_checks",
        lambda _config: HealthReport(
            checks=[HealthCheckResult(name="environment", passed=True, message="ok")]
        ),
    )

    bundle_path = tmp_path / "diagnostics.json"
    exit_code = run_cli(["diagnostics", "--output", str(bundle_path), "--trace-buffer", "8"])

    assert exit_code == 0
    payload = json.loads(bundle_path.read_text())
    assert payload["audit"]["passed"] is True
    assert payload["health"]["passed"] is True
    assert payload["dataset"]["status"] == "ok"
    assert isinstance(payload["metrics"], str)
    assert isinstance(payload["traces"], list)
