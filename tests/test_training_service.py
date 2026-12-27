from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Callable, Iterable, Sequence

import pytest
import torch

from denoisy_image.application import TrainingDependencies, TrainingService
from denoisy_image.domain.config import Config
from denoisy_image.domain.events import TrainingEvent, TrainingEventListener, TrainingEventPublisher
from denoisy_image.infrastructure.config_loader import load_config

LossCallable = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


class StaticBatchLoader:
    """Minimal batch loader satisfying :class:`BatchLoader` without side effects."""

    def __init__(self, length: int = 1) -> None:
        self._length = length

    def __iter__(self) -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
        dummy = torch.tensor([0.0])
        for _ in range(self._length):
            yield dummy, dummy

    def __len__(self) -> int:
        return self._length


class StubConfigProvider:
    def __init__(self, config: Config) -> None:
        self._config = config
        self.calls = 0

    def load(self) -> Config:
        self.calls += 1
        return self._config


class StubDataLoaderFactory:
    def __init__(self) -> None:
        self.calls: list[Config] = []

    def build(
        self, config: Config
    ) -> tuple[StaticBatchLoader, StaticBatchLoader, StaticBatchLoader]:
        self.calls.append(config)
        loader = StaticBatchLoader()
        return loader, loader, loader


class RecordingEventPublisher(TrainingEventPublisher):
    def __init__(self) -> None:
        self._listeners: list[TrainingEventListener] = []
        self.events: list[TrainingEvent] = []

    def subscribe(self, listener: TrainingEventListener) -> None:
        self._listeners.append(listener)

    def publish(self, event: TrainingEvent) -> None:
        self.events.append(event)
        for listener in list(self._listeners):
            listener.handle(event)

    def listeners(self) -> Iterable[TrainingEventListener]:
        return tuple(self._listeners)


class FakeModel:
    def __init__(self) -> None:
        self.to_calls: list[object] = []
        self.load_state_dict_calls: list[dict[str, torch.Tensor]] = []
        self.state_dict_calls = 0

    def to(self, device: object) -> "FakeModel":
        self.to_calls.append(device)
        return self

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor

    def state_dict(self) -> dict[str, torch.Tensor]:
        self.state_dict_calls += 1
        return {"weight": torch.tensor([1.0])}

    def load_state_dict(self, state_dict: dict[str, torch.Tensor]) -> "FakeModel":
        self.load_state_dict_calls.append(state_dict)
        return self


class StubModelFactory:
    def __init__(self) -> None:
        self.created: list[Config] = []
        self.model = FakeModel()

    def build(self, config: Config) -> FakeModel:
        self.created.append(config)
        return self.model


class StubOptimizer:
    def __init__(self) -> None:
        self.zero_grad_calls = 0
        self.step_calls = 0

    def zero_grad(self) -> None:
        self.zero_grad_calls += 1

    def step(self) -> None:
        self.step_calls += 1


class StubScheduler:
    def __init__(self) -> None:
        self.metrics: list[float] = []

    def step(self, metric: float) -> None:
        self.metrics.append(metric)


class StubOptimizerFactory:
    def __init__(self) -> None:
        self.optimizer = StubOptimizer()
        self.scheduler = StubScheduler()
        self.calls = 0

    def build(self, model: FakeModel, config: Config) -> tuple[StubOptimizer, StubScheduler]:
        self.calls += 1
        return self.optimizer, self.scheduler


class StubLossFactory:
    def build(
        self, device: object
    ) -> tuple[LossCallable, LossCallable]:  # pragma: no cover - simple stub
        def _loss(_: torch.Tensor, __: torch.Tensor) -> torch.Tensor:
            return torch.tensor(0.0)

        return _loss, _loss


class StubCheckpointService:
    def __init__(self, should_load: bool = False) -> None:
        self.should_load = should_load
        self.load_calls: list[Path] = []
        self.saved: list[Path] = []

    def load(self, model: FakeModel, path: Path, device: object) -> bool:
        self.load_calls.append(path)
        if self.should_load:
            model.load_state_dict({"weight": torch.tensor([2.0])})
        return self.should_load

    def save(self, state_dict: dict[str, torch.Tensor], path: Path) -> None:
        self.saved.append(path)


class StubReproducibilityService:
    def __init__(self) -> None:
        self.calls: list[object] = []

    def configure(self, config: object) -> None:
        self.calls.append(config)


class StubTrainingLoop:
    def __init__(self, epoch_metrics: Sequence[dict[str, tuple[float, float]]]) -> None:
        self._metrics = list(epoch_metrics)
        self.train_calls = 0
        self.val_calls = 0

    def train_one_epoch(
        self,
        model: FakeModel,
        device: object,
        train_loader: StaticBatchLoader,
        optimizer: StubOptimizer,
        l1_criterion: LossCallable,
        mse_criterion: LossCallable,
        accumulation_steps: int,
        psnr_max_pixel: float,
    ) -> tuple[float, float]:
        metrics = self._metrics[self.train_calls]["train"]
        self.train_calls += 1
        return metrics

    def validate(
        self,
        model: FakeModel,
        device: object,
        val_loader: StaticBatchLoader,
        l1_criterion: LossCallable,
        mse_criterion: LossCallable,
        psnr_max_pixel: float,
    ) -> tuple[float, float]:
        metrics = self._metrics[self.val_calls]["val"]
        self.val_calls += 1
        return metrics


class StubTestLoop:
    def __init__(self, result: tuple[float, float]) -> None:
        self.result = result
        self.calls = 0

    def test(
        self,
        model: FakeModel,
        device: object,
        test_loader: StaticBatchLoader,
        l1_criterion: LossCallable,
        mse_criterion: LossCallable,
        psnr_max_pixel: float,
    ) -> tuple[float, float]:
        self.calls += 1
        return self.result


class StubMetricsPlotter:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.calls: list[
            tuple[Sequence[float], Sequence[float], Sequence[float], Sequence[float], Config]
        ] = []

    def save(
        self,
        train_losses: Sequence[float],
        val_losses: Sequence[float],
        train_psnrs: Sequence[float],
        val_psnrs: Sequence[float],
        config: Config,
    ) -> Path:
        self.calls.append((train_losses, val_losses, train_psnrs, val_psnrs, config))
        return self.path


def _tuned_config(config: Config, tmp_path: Path) -> Config:
    model = replace(config.model, path=tmp_path, file_name="stub_checkpoint.json")
    training = replace(config.training, epochs=3, early_stopping_patience=1)
    return replace(config, model=model, training=training)


def test_training_service_tracks_progress_and_persists_checkpoint(tmp_path: Path) -> None:
    base_config = load_config()
    config = _tuned_config(base_config, tmp_path)

    training_loop = StubTrainingLoop(
        [
            {"train": (1.5, 9.5), "val": (1.0, 10.0)},
            {"train": (1.2, 10.2), "val": (1.5, 9.8)},
            {"train": (1.1, 10.5), "val": (1.4, 9.6)},
        ]
    )
    optimizer_factory = StubOptimizerFactory()
    checkpoint_service = StubCheckpointService(should_load=False)
    metrics_path = tmp_path / "metrics.txt"
    publisher = RecordingEventPublisher()
    reproducibility = StubReproducibilityService()
    dependencies = TrainingDependencies(
        config_provider=StubConfigProvider(config),
        data_factory=StubDataLoaderFactory(),
        model_factory=StubModelFactory(),
        optimizer_factory=optimizer_factory,
        loss_factory=StubLossFactory(),
        checkpoint_service=checkpoint_service,
        training_loop=training_loop,
        test_loop=StubTestLoop((0.75, 11.0)),
        metrics_plotter=StubMetricsPlotter(metrics_path),
        reproducibility_service=reproducibility,
        event_publisher=publisher,
    )

    service = TrainingService(dependencies)
    summary = service.run()

    assert summary.best_val_loss == pytest.approx(1.0)
    assert summary.best_val_psnr == pytest.approx(10.0)
    assert summary.metrics_path == metrics_path
    assert summary.checkpoint_path == config.model.checkpoint_path
    assert summary.test_loss == pytest.approx(0.75)
    assert summary.test_psnr == pytest.approx(11.0)

    assert summary.train_losses == [1.5, 1.2]
    assert summary.val_losses == [1.0, 1.5]
    assert optimizer_factory.scheduler.metrics == [1.0, 1.5]
    assert checkpoint_service.saved == [config.model.checkpoint_path]
    assert training_loop.train_calls == 2
    assert training_loop.val_calls == 2

    assert reproducibility.calls and reproducibility.calls[0] is config.reproducibility

    assert [event.name for event in publisher.events] == [
        "reproducibility_configured",
        "training_started",
        "epoch_started",
        "epoch_completed",
        "checkpoint_saved",
        "epoch_started",
        "epoch_completed",
        "early_stopping",
        "training_finished",
    ]
