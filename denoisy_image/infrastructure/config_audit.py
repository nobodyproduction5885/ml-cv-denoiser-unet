"""Infrastructure service performing configuration audits."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Iterable

from denoisy_image.domain.config import Config
from denoisy_image.domain.interfaces import (
    ConfigAuditItem,
    ConfigAuditReport,
    ConfigAuditService,
    DatasetSummaryService,
    Severity,
)
from denoisy_image.infrastructure.data_summary import FilesystemDatasetSummaryService
from denoisy_image.observability.logging import get_logger
from denoisy_image.observability.telemetry import TelemetryRouter

_SAMPLE_SHAPE_MISMATCH = "Sample shape {shape} differs from configured training size {size}"


@dataclass(slots=True)
class AuditTelemetry:
    """Bridge configuration audit outcomes to observability back-ends."""

    router: TelemetryRouter | None = None

    def span(self, name: str, **attrs: object):
        if self.router is None:
            return nullcontext()
        return self.router.span(name, **attrs)

    def _counter(self, name: str, description: str):
        if self.router is None:
            return None
        return self.router.counter(name, description=description)

    def record_item(self, item: ConfigAuditItem) -> None:
        checks = self._counter(
            "config_audit_items_total",
            "Total configuration audit checks executed",
        )
        if checks is not None:
            checks.inc()
        errors = self._counter(
            "config_audit_errors_total",
            "Configuration audit errors encountered",
        )
        warnings = self._counter(
            "config_audit_warnings_total",
            "Configuration audit warnings encountered",
        )
        if item.severity == "error" and errors is not None:
            errors.inc()
        elif item.severity == "warning" and warnings is not None:
            warnings.inc()

    def record_report(self, report: ConfigAuditReport) -> None:
        runs = self._counter(
            "config_audit_runs_total",
            "Number of configuration audit executions",
        )
        if runs is not None:
            runs.inc()
        if self.router is not None:
            with self.router.span(
                "config.audit.report",
                passed=report.passed,
                errors=report.error_count,
                warnings=report.warning_count,
            ):
                pass


@dataclass(frozen=True, slots=True)
class _ExtensionProbe:
    """Lightweight representation of an extension import target."""

    module: str
    attribute: str

    @classmethod
    def parse(cls, path: str) -> "_ExtensionProbe":
        module_name, sep, attribute = path.partition(":")
        if not module_name or not sep or not attribute:
            raise ValueError("Extension path must follow 'module:attribute' format")
        return cls(module=module_name, attribute=attribute)


class ConfigurationAuditService(ConfigAuditService):
    """Run actionable validation against configuration files."""

    def __init__(
        self,
        *,
        dataset_summary_service: DatasetSummaryService | None = None,
        telemetry: AuditTelemetry | None = None,
        logger=None,
    ) -> None:
        self._summary = dataset_summary_service or FilesystemDatasetSummaryService()
        self._telemetry = telemetry or AuditTelemetry()
        self._logger = logger or get_logger("config.audit")

    def audit(self, config: Config) -> ConfigAuditReport:  # noqa: D401 - protocol docs
        items: list[ConfigAuditItem] = []
        with self._telemetry.span("config.audit"):
            with self._telemetry.span("config.audit.directories"):
                items.extend(self._check_directories(config))
            with self._telemetry.span("config.audit.model"):
                items.extend(self._inspect_model(config))
            with self._telemetry.span("config.audit.datasets"):
                items.extend(self._inspect_datasets(config))
            with self._telemetry.span("config.audit.extensions"):
                items.extend(self._inspect_extensions(config))
            with self._telemetry.span("config.audit.observability"):
                items.extend(self._inspect_observability(config))
        report = ConfigAuditReport(items=tuple(items))
        self._telemetry.record_report(report)
        return report

    def _record_items(self, items: Iterable[ConfigAuditItem]) -> tuple[ConfigAuditItem, ...]:
        recorded: list[ConfigAuditItem] = []
        for item in items:
            self._telemetry.record_item(item)
            recorded.append(item)
        return tuple(recorded)

    def _check_directories(self, config: Config) -> Iterable[ConfigAuditItem]:
        directories = config.directories
        results: list[ConfigAuditItem] = []

        def _check(path: Path, *, name: str, required: bool) -> None:
            exists = path.exists()
            severity: Severity
            if exists:
                severity = "info"
                message = f"{path} present"
            else:
                severity = "error" if required else "warning"
                message = f"Missing path: {path}"
            suggestion = None if exists else f"Create the directory '{path}'"
            results.append(
                ConfigAuditItem(
                    name=name,
                    passed=exists or not required,
                    severity=severity,
                    message=message,
                    suggestion=suggestion,
                )
            )

        data_dirs = directories.data
        _check(data_dirs.train, name="directories.data.train", required=True)
        _check(data_dirs.val, name="directories.data.val", required=True)
        _check(data_dirs.test, name="directories.data.test", required=True)
        _check(directories.models, name="directories.models", required=False)
        _check(directories.config, name="directories.config", required=False)
        _check(directories.tests, name="directories.tests", required=False)
        _check(directories.utils, name="directories.utils", required=False)

        return self._record_items(results)

    def _inspect_model(self, config: Config) -> Iterable[ConfigAuditItem]:
        items: list[ConfigAuditItem] = []
        checkpoint_dir = config.model.path
        exists = checkpoint_dir.exists()
        items.append(
            ConfigAuditItem(
                name="model.checkpoint_directory",
                passed=exists,
                severity="error" if not exists else "info",
                message=(
                    f"{checkpoint_dir} present" if exists else f"Missing path: {checkpoint_dir}"
                ),
                suggestion=(None if exists else f"Create '{checkpoint_dir}' or update model.path"),
            )
        )

        checkpoint_path = config.model.checkpoint_path
        if checkpoint_path.exists():
            message = f"Checkpoint available at {checkpoint_path}"
            severity: Severity = "info"
            passed = True
        else:
            message = f"No checkpoint found at {checkpoint_path}"
            severity = "warning"
            passed = False
        items.append(
            ConfigAuditItem(
                name="model.checkpoint_file",
                passed=passed,
                severity=severity,
                message=message,
                suggestion=("Run training to generate the checkpoint" if not passed else None),
            )
        )

        return self._record_items(items)

    def _inspect_datasets(self, config: Config) -> Iterable[ConfigAuditItem]:
        results: list[ConfigAuditItem] = []
        try:
            summary = self._summary.summarize(config)
        except FileNotFoundError as exc:
            results.append(
                ConfigAuditItem(
                    name="datasets.discovery",
                    passed=False,
                    severity="error",
                    message=str(exc),
                    suggestion="Verify dataset paths and matching '_before'/'_after' files",
                )
            )
            return self._record_items(results)
        except Exception as exc:  # pragma: no cover - defensive logging path
            self._logger.exception("Dataset inspection failed", extra={"error": repr(exc)})
            results.append(
                ConfigAuditItem(
                    name="datasets.discovery",
                    passed=False,
                    severity="error",
                    message=f"Failed to inspect datasets: {exc}",
                    suggestion="Review dataset integrity and transforms",
                )
            )
            return self._record_items(results)

        expected_size = config.training.image_size
        for split in summary.splits:
            with self._telemetry.span(
                "config.audit.dataset", split=split.name, directory=str(split.directory)
            ):
                results.append(
                    ConfigAuditItem(
                        name=f"datasets.{split.name}.pairs",
                        passed=True,
                        severity="info",
                        message=f"{split.total_pairs} pairs discovered in {split.directory}",
                    )
                )

                sample_shape = split.sample_shape
                if sample_shape is None:
                    results.append(
                        ConfigAuditItem(
                            name=f"datasets.{split.name}.sample_shape",
                            passed=False,
                            severity="warning",
                            message="Unable to infer sample shape from dataset sample",
                            suggestion=(
                                "Ensure datasets return PIL images or tensors with shape metadata"
                            ),
                        )
                    )
                else:
                    matches = tuple(sample_shape) == expected_size
                    severity = "info" if matches else "warning"
                    results.append(
                        ConfigAuditItem(
                            name=f"datasets.{split.name}.sample_shape",
                            passed=matches,
                            severity=severity,
                            message=(
                                "Sample shape matches training size"
                                if matches
                                else _SAMPLE_SHAPE_MISMATCH.format(
                                    shape=sample_shape,
                                    size=expected_size,
                                )
                            ),
                            suggestion=(
                                None
                                if matches
                                else "Update training image size or add preprocessing transforms"
                            ),
                        )
                    )

        return self._record_items(results)

    def _inspect_extensions(self, config: Config) -> Iterable[ConfigAuditItem]:
        results: list[ConfigAuditItem] = []
        for extension in config.extensions:
            with self._telemetry.span(
                "config.audit.extension", path=extension.path, enabled=extension.enabled
            ):
                if not extension.enabled:
                    results.append(
                        ConfigAuditItem(
                            name=f"extensions.{extension.path}",
                            passed=True,
                            severity="info",
                            message="Extension disabled",
                        )
                    )
                    continue

                try:
                    probe = _ExtensionProbe.parse(extension.path)
                except ValueError as exc:
                    results.append(
                        ConfigAuditItem(
                            name=f"extensions.{extension.path}",
                            passed=False,
                            severity="error",
                            message=f"Invalid extension reference: {exc}",
                            suggestion=(
                                "Ensure the extension path follows the 'module:attribute' format"
                            ),
                        )
                    )
                    continue

                try:
                    module = import_module(probe.module)
                except Exception as exc:
                    results.append(
                        ConfigAuditItem(
                            name=f"extensions.{extension.path}",
                            passed=False,
                            severity="error",
                            message=f"Failed to import extension module: {exc}",
                            suggestion="Verify module path and attribute name",
                        )
                    )
                    continue

                try:
                    target = getattr(module, probe.attribute)
                except AttributeError as exc:
                    results.append(
                        ConfigAuditItem(
                            name=f"extensions.{extension.path}",
                            passed=False,
                            severity="error",
                            message=f"Extension attribute missing: {exc}",
                            suggestion="Verify module path and attribute name",
                        )
                    )
                    continue

                try:
                    instance = target() if isinstance(target, type) else target
                except Exception as exc:
                    results.append(
                        ConfigAuditItem(
                            name=f"extensions.{extension.path}",
                            passed=False,
                            severity="error",
                            message=f"Failed to instantiate extension: {exc}",
                            suggestion="Ensure the extension can be constructed without arguments",
                        )
                    )
                    continue

                register = getattr(instance, "register", None)
                if register is None:
                    results.append(
                        ConfigAuditItem(
                            name=f"extensions.{extension.path}",
                            passed=False,
                            severity="error",
                            message="Extension does not expose a 'register' attribute",
                            suggestion="Implement a register method or update the configuration",
                        )
                    )
                    continue

                if not callable(register):
                    results.append(
                        ConfigAuditItem(
                            name=f"extensions.{extension.path}",
                            passed=False,
                            severity="error",
                            message="Extension 'register' attribute is not callable",
                            suggestion="Provide a callable register method on the extension",
                        )
                    )
                    continue

                results.append(
                    ConfigAuditItem(
                        name=f"extensions.{extension.path}",
                        passed=True,
                        severity="info",
                        message="Extension import successful",
                        suggestion=None,
                    )
                )

        return self._record_items(results)

    def _inspect_observability(self, config: Config) -> Iterable[ConfigAuditItem]:
        observability = config.observability
        port = observability.port
        within_range = 0 <= port <= 65535
        results = [
            ConfigAuditItem(
                name="observability.port",
                passed=within_range,
                severity="info" if within_range else "error",
                message=f"Observability port set to {port}",
                suggestion=(
                    None if within_range else "Choose a port between 0 and 65535 inclusive"
                ),
            )
        ]
        if observability.enabled and port == 0:
            results.append(
                ConfigAuditItem(
                    name="observability.bind",
                    passed=False,
                    severity="warning",
                    message="Observability enabled with ephemeral port 0",
                    suggestion="Pin a fixed port to expose metrics predictably",
                )
            )
        # TODO(P2, 4h): surface remote observability target verification once
        # multi-node orchestration lands.
        return self._record_items(results)


__all__ = ["ConfigurationAuditService", "AuditTelemetry"]
