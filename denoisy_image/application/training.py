"""Application layer orchestrating the training workflow."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from dataclasses import dataclass

import torch

from denoisy_image.domain.config import Config

from denoisy_image.domain.events import (
    NullTrainingEventPublisher,
    TrainingEvent,
    TrainingEventPublisher,
)
from denoisy_image.domain.interfaces import (
    CheckpointService,
    ConfigProvider,
    DataLoaderFactory,
    LossFactory,
    MetricsPlotter,
    ModelFactory,
    OptimizerFactory,
    ReproducibilityService,
    TestLoop,
    TrainingLoop,
    TrainingSummary,
)
from denoisy_image.observability.metrics import MetricsRegistry
from denoisy_image.observability.tracing import Tracer


@dataclass(slots=True)
class TrainingDependencies:
    """Collection of infrastructure dependencies for the use case."""

    config_provider: ConfigProvider
    data_factory: DataLoaderFactory
    model_factory: ModelFactory
    optimizer_factory: OptimizerFactory
    loss_factory: LossFactory
    checkpoint_service: CheckpointService
    training_loop: TrainingLoop
    test_loop: TestLoop
    metrics_plotter: MetricsPlotter
    reproducibility_service: ReproducibilityService | None = None
    event_publisher: TrainingEventPublisher | None = None
    logger: logging.Logger | None = None
    metrics_registry: MetricsRegistry | None = None
    tracer: Tracer | None = None


class TrainingService:
    """Coordinate the end-to-end training lifecycle using injected services."""

    def __init__(self, dependencies: TrainingDependencies) -> None:
        self._deps = dependencies
        self._events = dependencies.event_publisher or NullTrainingEventPublisher()
        self._logger = dependencies.logger or logging.getLogger("denoisy_image.training")
        self._metrics = dependencies.metrics_registry
        self._tracer = dependencies.tracer

    def _span(self, name: str, **attrs: object):
        return self._tracer.span(name, **attrs) if self._tracer else nullcontext()

    def _latency(self, name: str, *, description: str = ""):
        if self._metrics is None:
            return nullcontext()
        return self._metrics.observe_latency(name, description=description)

    def run(self, config: Config | None = None) -> TrainingSummary:
        """Execute the training, validation, and testing sequence."""

        if self._metrics is not None:
            self._metrics.counter(
                "training_runs_total", description="Number of orchestrated training runs"
            ).inc()

        with self._latency("training_run_seconds", description="Duration of a training run"):
            with self._span("training.run"):
                return self._execute(config)

    def _execute(self, config: Config | None) -> TrainingSummary:
        self._logger.debug("Loading configuration")
        with self._span("config.load"):
            cfg = config or self._deps.config_provider.load()
        reproducibility = self._deps.reproducibility_service
        if reproducibility:
            reproducibility.configure(cfg.reproducibility)
            reproducibility_payload = {
                "seed": cfg.reproducibility.seed,
                "deterministic_algorithms": cfg.reproducibility.enable_deterministic_algorithms,
                "enforce_cudnn_determinism": cfg.reproducibility.enforce_cudnn_determinism,
            }
            self._logger.info("Configured reproducibility", extra=reproducibility_payload)
            self._events.publish(
                TrainingEvent(name="reproducibility_configured").with_payload(
                    **reproducibility_payload
                )
            )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._logger.info("Resolved training device", extra={"device": str(device)})
        with self._span("data.build"):
            train_loader, val_loader, test_loader = self._deps.data_factory.build(cfg)
        with self._span("model.build"):
            model = self._deps.model_factory.build(cfg).to(device)

        optimizer, scheduler = self._deps.optimizer_factory.build(model, cfg)
        l1_criterion, mse_criterion = self._deps.loss_factory.build(device)

        model_path = cfg.model.checkpoint_path
        checkpoint_loaded = self._deps.checkpoint_service.load(model, model_path, device)
        if checkpoint_loaded:
            self._logger.info("Loaded checkpoint", extra={"path": str(model_path)})
            self._events.publish(
                TrainingEvent(name="checkpoint_loaded").with_payload(path=str(model_path))
            )
        else:
            self._logger.info("Starting new training run", extra={"path": str(model_path)})

        best_val_loss = float("inf")
        best_val_psnr = 0.0
        epochs_since_improvement = 0
        train_losses: list[float] = []
        val_losses: list[float] = []
        train_psnrs: list[float] = []
        val_psnrs: list[float] = []

        training_cfg = cfg.training
        psnr_cfg = cfg.metrics.psnr

        self._events.publish(
            TrainingEvent(
                name="training_started",
                payload={"total_epochs": training_cfg.epochs, "checkpoint_path": str(model_path)},
            )
        )
        self._logger.info("Starting training", extra={"epochs": training_cfg.epochs})

        val_hist = (
            self._metrics.histogram(
                "validation_loss", description="Validation loss recorded per epoch"
            )
            if self._metrics
            else None
        )

        for epoch in range(training_cfg.epochs):
            epoch_index = epoch + 1
            self._events.publish(
                TrainingEvent(
                    name="epoch_started",
                    epoch=epoch_index,
                    payload={"epochs": training_cfg.epochs},
                )
            )
            self._logger.debug(
                "Epoch started", extra={"epoch": epoch_index, "epochs": training_cfg.epochs}
            )
            with self._latency(
                "training_epoch_seconds", description="Duration of a training epoch"
            ):
                train_loss, train_psnr = self._deps.training_loop.train_one_epoch(
                    model,
                    device,
                    train_loader,
                    optimizer,
                    l1_criterion,
                    mse_criterion,
                    training_cfg.accumulation_steps,
                    psnr_cfg.max_pixel,
                )
                val_loss, val_psnr = self._deps.training_loop.validate(
                    model,
                    device,
                    val_loader,
                    l1_criterion,
                    mse_criterion,
                    psnr_cfg.max_pixel,
                )
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            train_psnrs.append(train_psnr)
            val_psnrs.append(val_psnr)
            scheduler.step(val_loss)
            if val_hist is not None:
                val_hist.observe(val_loss)
            if self._metrics is not None:
                self._metrics.counter(
                    "training_epochs_total", description="Total number of epochs processed"
                ).inc()
            epoch_payload = {
                "epoch": epoch_index,
                "epochs": training_cfg.epochs,
                "train_loss": train_loss,
                "train_psnr": train_psnr,
                "val_loss": val_loss,
                "val_psnr": val_psnr,
            }
            self._logger.info(
                "Epoch completed",
                extra=epoch_payload,
            )
            self._events.publish(
                TrainingEvent(name="epoch_completed", epoch=epoch_index, payload=epoch_payload)
            )

            if val_loss < best_val_loss or val_psnr > best_val_psnr:
                best_val_loss = min(val_loss, best_val_loss)
                best_val_psnr = max(val_psnr, best_val_psnr)
                epochs_since_improvement = 0
                self._deps.checkpoint_service.save(model.state_dict(), model_path)
                checkpoint_payload = {
                    "path": str(model_path),
                    "epoch": epoch_index,
                    "val_loss": val_loss,
                    "val_psnr": val_psnr,
                }
                self._logger.info("Checkpoint saved", extra=checkpoint_payload)
                self._events.publish(
                    TrainingEvent(
                        name="checkpoint_saved", epoch=epoch_index, payload=checkpoint_payload
                    )
                )
            else:
                epochs_since_improvement += 1
                self._logger.debug(
                    "No improvement observed",
                    extra={"epoch": epoch_index, "since_improvement": epochs_since_improvement},
                )

            if epochs_since_improvement >= training_cfg.early_stopping_patience:
                self._logger.warning(
                    "Early stopping triggered",
                    extra={"epoch": epoch_index, "since_improvement": epochs_since_improvement},
                )
                self._events.publish(
                    TrainingEvent(
                        name="early_stopping",
                        epoch=epoch_index,
                        payload={"since_improvement": epochs_since_improvement},
                    )
                )
                if self._metrics is not None:
                    self._metrics.counter(
                        "training_early_stops_total",
                        description="Number of runs stopped early due to convergence",
                    ).inc()
                break

        with self._span("testing.evaluate"):
            test_loss, test_psnr = self._deps.test_loop.test(
                model,
                device,
                test_loader,
                l1_criterion,
                mse_criterion,
                psnr_cfg.max_pixel,
            )

        metrics_path = self._deps.metrics_plotter.save(
            train_losses,
            val_losses,
            train_psnrs,
            val_psnrs,
            cfg,
        )
        final_payload = {
            "test_loss": test_loss,
            "test_psnr": test_psnr,
            "metrics_path": str(metrics_path),
        }
        self._logger.info("Testing completed", extra=final_payload)
        self._events.publish(TrainingEvent(name="training_finished", payload=final_payload))

        return TrainingSummary(
            train_losses=train_losses,
            val_losses=val_losses,
            train_psnrs=train_psnrs,
            val_psnrs=val_psnrs,
            best_val_loss=best_val_loss,
            best_val_psnr=best_val_psnr,
            test_loss=test_loss,
            test_psnr=test_psnr,
            metrics_path=metrics_path,
            checkpoint_path=model_path,
        )
