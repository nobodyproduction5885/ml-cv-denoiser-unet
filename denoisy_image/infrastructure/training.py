"""Training and validation helpers used by the orchestration script.

The project intentionally keeps the training loop compact so it can be digested
quickly by readers who may be new to PyTorch.  The helpers below provide the
core mechanics for the educational U-Net: gradient accumulation, PSNR tracking,
and validation.  They mirror the real-world structure closely enough that
developers can use the module as a reference when porting the ideas to a full
torch installation.
"""

from __future__ import annotations

import torch

from denoisy_image.domain.interfaces import BatchLoader, LossFn, OptimizerProtocol, TrainingLoop

from .metrics import psnr

TensorBatch = tuple[torch.Tensor, torch.Tensor]


def _train_one_epoch(
    model: torch.nn.Module,
    device: torch.Device,
    train_loader: BatchLoader,
    optimizer: OptimizerProtocol,
    l1_criterion: LossFn,
    mse_criterion: LossFn,
    accumulation_steps: int,
    psnr_max_pixel: float,
) -> tuple[float, float]:
    """Train the model for a single epoch and return averaged metrics.

    Args:
        model: Module to update.  The object only needs to implement ``train``
            and ``__call__`` which keeps the function compatible with both the
            real torch API and the shim bundled with the repository.
        device: Target device.  The stub device implements ``to``/``cuda`` in a
            minimal fashion but mirrors real usage patterns.
        train_loader: Dataloader yielding ``(before, after)`` tensors.
        optimizer: Optimizer compliant with :class:`OptimizerProtocol` which
            exposes ``zero_grad`` and ``step``.
        l1_criterion: Loss function computing the L1 term of the objective.
        mse_criterion: Loss function computing the MSE term of the objective.
        accumulation_steps: Number of batches to accumulate gradients across
            before stepping the optimizer.  The final, smaller shard of an epoch
            is stepped automatically.
        psnr_max_pixel: Upper bound of pixel intensity used when computing
            PSNR.

    Returns:
        A tuple containing the average loss and PSNR over the epoch.
    """

    model.train()
    running_loss = 0.0
    running_psnr = 0.0

    for index, (before_imgs, after_imgs) in enumerate(train_loader):
        before_imgs, after_imgs = before_imgs.to(device), after_imgs.to(device)
        optimizer.zero_grad()
        outputs = model(before_imgs)
        l1_loss = l1_criterion(outputs, after_imgs)
        mse_loss = mse_criterion(outputs, after_imgs)
        loss = l1_loss + mse_loss

        loss.backward()
        if (index + 1) % accumulation_steps == 0 or index == len(train_loader) - 1:
            optimizer.step()
            optimizer.zero_grad()

        running_loss += loss.item()
        running_psnr += psnr(outputs, after_imgs, max_pixel=psnr_max_pixel)

    num_batches = len(train_loader)
    avg_loss = running_loss / num_batches
    avg_psnr = running_psnr / num_batches
    return avg_loss, avg_psnr


def _validate(
    model: torch.nn.Module,
    device: torch.Device,
    val_loader: BatchLoader,
    l1_criterion: LossFn,
    mse_criterion: LossFn,
    psnr_max_pixel: float,
) -> tuple[float, float]:
    """Evaluate the model on the validation set.

    Args:
        model: Module to evaluate.  The instance is temporarily switched into
            eval mode to disable training-only behavior.
        device: Device to move the batch tensors to.
        val_loader: Dataloader yielding ``(before, after)`` tensors for
            validation.
        l1_criterion: Loss function mirroring the training L1 component.
        mse_criterion: Loss function mirroring the training MSE component.
        psnr_max_pixel: Maximum pixel value used by the PSNR calculation.

    Returns:
        The average validation loss and PSNR.
    """

    model.eval()
    val_running_loss = 0.0
    val_running_psnr = 0.0

    with torch.no_grad():
        for before_imgs, after_imgs in val_loader:
            before_imgs, after_imgs = before_imgs.to(device), after_imgs.to(device)
            outputs = model(before_imgs)
            l1_loss = l1_criterion(outputs, after_imgs)
            mse_loss = mse_criterion(outputs, after_imgs)
            loss = l1_loss + mse_loss

            val_running_loss += loss.item()
            val_running_psnr += psnr(outputs, after_imgs, max_pixel=psnr_max_pixel)

    num_batches = len(val_loader)
    avg_loss = val_running_loss / num_batches
    avg_psnr = val_running_psnr / num_batches
    return avg_loss, avg_psnr


def train_one_epoch(
    model: torch.nn.Module,
    device: torch.Device,
    train_loader: BatchLoader,
    optimizer: OptimizerProtocol,
    l1_criterion: LossFn,
    mse_criterion: LossFn,
    accumulation_steps: int,
    psnr_max_pixel: float,
) -> tuple[float, float]:
    """Public wrapper maintained for backwards compatibility."""

    return _train_one_epoch(
        model,
        device,
        train_loader,
        optimizer,
        l1_criterion,
        mse_criterion,
        accumulation_steps,
        psnr_max_pixel,
    )


def validate(
    model: torch.nn.Module,
    device: torch.Device,
    val_loader: BatchLoader,
    l1_criterion: LossFn,
    mse_criterion: LossFn,
    psnr_max_pixel: float,
) -> tuple[float, float]:
    """Public wrapper maintained for backwards compatibility."""

    return _validate(
        model,
        device,
        val_loader,
        l1_criterion,
        mse_criterion,
        psnr_max_pixel,
    )


class TorchTrainingLoop(TrainingLoop):
    """Implementation of the training loop backed by the torch shim."""

    def train_one_epoch(
        self,
        model: torch.nn.Module,
        device: torch.Device,
        train_loader: BatchLoader,
        optimizer: OptimizerProtocol,
        l1_criterion: LossFn,
        mse_criterion: LossFn,
        accumulation_steps: int,
        psnr_max_pixel: float,
    ) -> tuple[float, float]:
        return _train_one_epoch(
            model,
            device,
            train_loader,
            optimizer,
            l1_criterion,
            mse_criterion,
            accumulation_steps,
            psnr_max_pixel,
        )

    def validate(
        self,
        model: torch.nn.Module,
        device: torch.Device,
        val_loader: BatchLoader,
        l1_criterion: LossFn,
        mse_criterion: LossFn,
        psnr_max_pixel: float,
    ) -> tuple[float, float]:
        return _validate(
            model,
            device,
            val_loader,
            l1_criterion,
            mse_criterion,
            psnr_max_pixel,
        )
