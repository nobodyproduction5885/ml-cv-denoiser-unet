"""Domain-level abstractions used to enforce clean architecture boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable, Literal, Protocol, Sequence, Tuple

from denoisy_image.domain.config import Config, ReproducibilityConfig

if TYPE_CHECKING:  # pragma: no cover - imported for typing only
    import torch

TensorBatch = Tuple["torch.Tensor", "torch.Tensor"]


class BatchLoader(Protocol):
    """Minimal protocol describing the batch loaders used throughout training."""

    def __iter__(self) -> Iterable[TensorBatch]:  # pragma: no cover - interface only
        ...

    def __len__(self) -> int:  # pragma: no cover - interface only
        ...


class ConfigProvider(Protocol):
    """Provide validated configuration objects for the application layer."""

    def load(self) -> Config:
        """Return the parsed configuration."""


class DataLoaderFactory(Protocol):
    """Create dataloaders for the different dataset splits."""

    def build(self, config: Config) -> tuple[BatchLoader, BatchLoader, BatchLoader]:
        """Return train, validation, and test dataloaders."""


class ModelFactory(Protocol):
    """Instantiate the neural network used for training."""

    def build(self, config: Config) -> "torch.nn.Module":
        """Create a fresh model instance."""


class OptimizerProtocol(Protocol):
    """Minimal optimizer behaviour required by the training loop."""

    def zero_grad(self) -> None:  # pragma: no cover - interface only
        ...

    def step(self) -> None:  # pragma: no cover - interface only
        ...


class LRSchedulerProtocol(Protocol):
    """Protocol capturing the scheduler surface used by the application layer."""

    def step(self, metric: float) -> None:  # pragma: no cover - interface only
        ...


class OptimizerFactory(Protocol):
    """Create the optimizer and learning rate scheduler for training."""

    def build(
        self,
        model: "torch.nn.Module",
        config: Config,
    ) -> tuple[OptimizerProtocol, LRSchedulerProtocol]:
        """Return the optimizer/scheduler pair configured for the run."""


LossFn = Callable[["torch.Tensor", "torch.Tensor"], "torch.Tensor"]


class LossFactory(Protocol):
    """Construct the composite loss functions required during training."""

    def build(self, device: "torch.Device") -> tuple[LossFn, LossFn]:
        """Return the L1 and MSE criteria bound to the requested device."""


class CheckpointService(Protocol):
    """Persist and restore model checkpoints."""

    def load(self, model: "torch.nn.Module", path: Path, device: "torch.Device") -> bool:
        """Attempt to load a checkpoint into ``model`` returning ``True`` when successful."""

    def save(self, state_dict: dict[str, "torch.Tensor"], path: Path) -> None:
        """Persist the model ``state_dict`` to ``path``."""


class MetricsPlotter(Protocol):
    """Plot metric curves recorded during training."""

    def save(
        self,
        train_losses: Sequence[float],
        val_losses: Sequence[float],
        train_psnrs: Sequence[float],
        val_psnrs: Sequence[float],
        config: Config,
    ) -> Path:
        """Persist the metric plots and return the created file path."""


class ReproducibilityService(Protocol):
    """Configure global randomness sources for deterministic runs."""

    def configure(self, config: ReproducibilityConfig) -> None:
        """Apply reproducibility settings prior to training."""


class TrainingLoop(Protocol):
    """Abstraction over the training and validation computations."""

    def train_one_epoch(
        self,
        model: "torch.nn.Module",
        device: "torch.Device",
        train_loader: BatchLoader,
        optimizer: OptimizerProtocol,
        l1_criterion: LossFn,
        mse_criterion: LossFn,
        accumulation_steps: int,
        psnr_max_pixel: float,
    ) -> tuple[float, float]:
        """Run one epoch returning loss and PSNR metrics."""

    def validate(
        self,
        model: "torch.nn.Module",
        device: "torch.Device",
        val_loader: BatchLoader,
        l1_criterion: LossFn,
        mse_criterion: LossFn,
        psnr_max_pixel: float,
    ) -> tuple[float, float]:
        """Evaluate the model returning loss and PSNR metrics."""


class TestLoop(Protocol):
    """Abstraction over the final evaluation stage."""

    def test(
        self,
        model: "torch.nn.Module",
        device: "torch.Device",
        test_loader: BatchLoader,
        l1_criterion: LossFn,
        mse_criterion: LossFn,
        psnr_max_pixel: float,
    ) -> tuple[float, float]:
        """Evaluate the model against the held-out test split."""


@dataclass(frozen=True)
class TrainingSummary:
    """Immutable snapshot of the results produced by the training use case."""

    train_losses: Sequence[float]
    val_losses: Sequence[float]
    train_psnrs: Sequence[float]
    val_psnrs: Sequence[float]
    best_val_loss: float
    best_val_psnr: float
    test_loss: float
    test_psnr: float
    metrics_path: Path
    checkpoint_path: Path

    def as_dict(self) -> dict[str, object]:
        """Expose the summary as a serialisable mapping for logging/tests."""

        return {
            "train_losses": list(self.train_losses),
            "val_losses": list(self.val_losses),
            "train_psnrs": list(self.train_psnrs),
            "val_psnrs": list(self.val_psnrs),
            "best_val_loss": self.best_val_loss,
            "best_val_psnr": self.best_val_psnr,
            "test_loss": self.test_loss,
            "test_psnr": self.test_psnr,
            "metrics_path": str(self.metrics_path),
            "checkpoint_path": str(self.checkpoint_path),
        }


@dataclass(frozen=True, slots=True)
class DatasetSplitSummary:
    """Summary statistics for a single dataset split."""

    name: str
    directory: Path
    total_pairs: int
    sample_shape: tuple[int, int] | None
    examples: tuple[tuple[str, str], ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "directory": str(self.directory),
            "total_pairs": self.total_pairs,
            "sample_shape": list(self.sample_shape) if self.sample_shape else None,
            "examples": [list(pair) for pair in self.examples],
        }


@dataclass(frozen=True, slots=True)
class DatasetSummary:
    """Aggregated overview of all dataset splits configured for training."""

    splits: tuple[DatasetSplitSummary, ...]
    total_pairs: int

    def as_dict(self) -> dict[str, object]:
        return {
            "total_pairs": self.total_pairs,
            "splits": [split.as_dict() for split in self.splits],
        }


class DatasetSummaryService(Protocol):
    """Produce dataset summaries for observability or diagnostics."""

    def summarize(self, config: Config) -> DatasetSummary:
        """Return a :class:`DatasetSummary` for the configured datasets."""


Severity = Literal["info", "warning", "error"]


@dataclass(frozen=True, slots=True)
class ConfigAuditItem:
    """Outcome of a single configuration audit check."""

    name: str
    passed: bool
    severity: Severity
    message: str
    suggestion: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "passed": self.passed,
            "severity": self.severity,
            "message": self.message,
            "suggestion": self.suggestion,
        }


@dataclass(frozen=True, slots=True)
class ConfigAuditReport:
    """Aggregate of audit items describing configuration health."""

    items: tuple[ConfigAuditItem, ...]

    @property
    def passed(self) -> bool:
        return all(item.passed or item.severity != "error" for item in self.items)

    @property
    def error_count(self) -> int:
        return sum(1 for item in self.items if item.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for item in self.items if item.severity == "warning")

    def as_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "items": [item.as_dict() for item in self.items],
        }


class ConfigAuditService(Protocol):
    """Analyse the configuration and report actionable diagnostics."""

    def audit(self, config: Config) -> ConfigAuditReport:
        """Return a :class:`ConfigAuditReport` summarising configuration health."""
