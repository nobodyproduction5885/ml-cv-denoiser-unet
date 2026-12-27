"""Model evaluation utilities for the hold-out test split.

The testing helper intentionally mirrors :func:`utils.training.validate` to
reinforce the mental model that both loops share the same loss composition.
Separating the logic keeps ``main.py`` concise and provides a single place to
document how PSNR and loss are aggregated.
"""

from __future__ import annotations

import torch

from denoisy_image.domain.interfaces import BatchLoader, LossFn, TestLoop

from .metrics import psnr


def _test(
    model: torch.nn.Module,
    device: torch.Device,
    test_loader: BatchLoader,
    l1_criterion: LossFn,
    mse_criterion: LossFn,
    psnr_max_pixel: float,
) -> tuple[float, float]:
    """Evaluate the model on the test set.

    Args:
        model: The trained network to evaluate.
        device: Device that tensors are transferred to before inference.
        test_loader: Dataloader yielding paired tensors for testing.
        l1_criterion: Callable computing the L1 loss component.
        mse_criterion: Callable computing the MSE loss component.
        psnr_max_pixel: Maximum pixel intensity for PSNR calculations.

    Returns:
        The averaged loss and PSNR across the entire test dataset.
    """

    model.eval()
    test_running_loss = 0.0
    test_running_psnr = 0.0
    with torch.no_grad():
        for before_image, after_image in test_loader:
            before_image, after_image = before_image.to(device), after_image.to(device)
            outputs = model(before_image)

            l1_loss = l1_criterion(outputs, after_image)
            mse_loss = mse_criterion(outputs, after_image)
            loss = l1_loss + mse_loss

            test_running_loss += loss.item()
            test_running_psnr += psnr(outputs, after_image, max_pixel=psnr_max_pixel)

        test_loss = test_running_loss / len(test_loader)
        test_psnr = test_running_psnr / len(test_loader)

    return test_loss, test_psnr


def test(
    model: torch.nn.Module,
    device: torch.Device,
    test_loader: BatchLoader,
    l1_criterion: LossFn,
    mse_criterion: LossFn,
    psnr_max_pixel: float,
) -> tuple[float, float]:
    """Public wrapper for backwards compatibility."""

    return _test(model, device, test_loader, l1_criterion, mse_criterion, psnr_max_pixel)


class TorchTestLoop(TestLoop):
    """Test loop implementation leveraging the torch shim."""

    def test(
        self,
        model: torch.nn.Module,
        device: torch.Device,
        test_loader: BatchLoader,
        l1_criterion: LossFn,
        mse_criterion: LossFn,
        psnr_max_pixel: float,
    ) -> tuple[float, float]:
        return _test(model, device, test_loader, l1_criterion, mse_criterion, psnr_max_pixel)
