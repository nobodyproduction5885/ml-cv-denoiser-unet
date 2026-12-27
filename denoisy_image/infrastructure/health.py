"""Environment health checks exposed via the CLI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

from denoisy_image.domain.config import Config


@dataclass(slots=True)
class HealthCheckResult:
    """Outcome of a single health check."""

    name: str
    passed: bool
    message: str


@dataclass(slots=True)
class HealthReport:
    """Aggregate of all performed health checks."""

    checks: List[HealthCheckResult]

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    def as_rows(self) -> Iterable[Tuple[str, str]]:
        for check in self.checks:
            status = "PASS" if check.passed else "FAIL"
            yield status, f"{check.name}: {check.message}"


def _path_exists(path: Path) -> bool:
    return path.exists()


def run_health_checks(config: Config) -> HealthReport:
    """Execute built-in health checks against the provided configuration."""

    checks: List[HealthCheckResult] = []
    directories = [
        ("data.train", config.directories.data.train),
        ("data.val", config.directories.data.val),
        ("data.test", config.directories.data.test),
        ("models", config.directories.models),
    ]
    for label, path in directories:
        exists = _path_exists(path)
        message = f"{path}" if exists else f"Missing path: {path}"
        checks.append(HealthCheckResult(name=label, passed=exists, message=message))

    checkpoint_parent = config.model.path
    exists = _path_exists(checkpoint_parent)
    checks.append(
        HealthCheckResult(
            name="model.checkpoint_path",
            passed=exists,
            message=str(checkpoint_parent if exists else f"Missing path: {checkpoint_parent}"),
        )
    )

    return HealthReport(checks=checks)


__all__ = ["HealthCheckResult", "HealthReport", "run_health_checks"]
