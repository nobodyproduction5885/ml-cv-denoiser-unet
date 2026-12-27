"""Factories producing loss functions used by the training loop."""

from __future__ import annotations

import torch

from denoisy_image.domain.interfaces import LossFactory, LossFn


def _scalar_loss(values: list[float]) -> torch.Tensor:
    if not values:
        return torch.tensor(0.0)

    mean = sum(values) / len(values)
    return torch.tensor(mean)


def _l1_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    diff = pred - target
    return _scalar_loss([abs(value) for value in diff._data])


def _mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    diff = pred - target
    return _scalar_loss([value * value for value in diff._data])


class TorchLossFactory(LossFactory):
    """Instantiate callable loss functions compatible with the training loop."""

    def build(self, device: torch.Device) -> tuple[LossFn, LossFn]:  # noqa: ARG002 - device kept for API symmetry
        return _l1_loss, _mse_loss
