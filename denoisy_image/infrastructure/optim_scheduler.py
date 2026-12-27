"""Optimizer and scheduler factory helpers.

The repository targets educational usage so the implementation only supports a
single optimizer/scheduler pairing.  The functions are structured to make it
straightforward to expand the surface area when experimenting locally—simply
add additional ``elif`` branches and update :mod:`utils.config_schema` to accept
the new parameters.
"""

from __future__ import annotations

from typing import Iterable, Protocol, Tuple

import torch.optim as optim

from torch import Parameter

from denoisy_image.domain.config import Config, ConfigError
from denoisy_image.domain.interfaces import LRSchedulerProtocol, OptimizerFactory, OptimizerProtocol


class ModuleProtocol(Protocol):
    """Protocol for retrieving trainable parameters from a module."""

    def parameters(self) -> Iterable[Parameter]:  # pragma: no cover - interface only
        ...


def setup_optimizer_scheduler(
    model: ModuleProtocol, config: Config
) -> Tuple[OptimizerProtocol, LRSchedulerProtocol]:
    """Build optimiser and scheduler instances based on the configuration.

    Args:
        model: Module exposing ``parameters``.
        config: Parsed configuration holding optimizer and scheduler metadata.

    Returns:
        Instantiated optimizer and learning rate scheduler ready for training.
    """

    optimizer_type = config.optimizer.type.lower()
    params = config.optimizer.params

    if optimizer_type == "adam":
        optimizer = optim.Adam(model.parameters(), lr=params.lr, weight_decay=params.weight_decay)
    else:  # pragma: no cover - defensive branch
        raise ConfigError(f"Unsupported optimizer type '{config.optimizer.type}'")

    scheduler_cfg = config.scheduler
    scheduler_type = scheduler_cfg.type
    scheduler_params = scheduler_cfg.params

    if scheduler_type == "ReduceLROnPlateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=scheduler_params.mode,
            factor=scheduler_params.factor,
            patience=scheduler_params.patience,
            verbose=scheduler_params.verbose,
        )
    else:  # pragma: no cover - defensive branch
        raise ConfigError(f"Unsupported scheduler type '{scheduler_type}'")

    return optimizer, scheduler


class TorchOptimizerFactory(OptimizerFactory):
    """Adapter producing torch-based optimizers and schedulers."""

    def build(
        self, model: ModuleProtocol, config: Config
    ) -> tuple[OptimizerProtocol, LRSchedulerProtocol]:
        return setup_optimizer_scheduler(model, config)
