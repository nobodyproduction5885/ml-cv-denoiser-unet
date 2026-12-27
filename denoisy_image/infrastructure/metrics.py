"""Evaluation metrics used during training and testing.

Only peak signal-to-noise ratio (PSNR) is implemented today, but the structure
encourages adding additional helpers without changing call sites.  Keeping the
logic centralised avoids duplicating numerical stability tweaks—such as the
``eps`` guard—across the training, validation, and testing loops.
"""

from __future__ import annotations

from typing import Literal

import torch

Reduction = Literal["mean", "none"]


def psnr(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    max_pixel: float = 1.0,
    eps: float = 1e-10,
    reduction: Reduction = "mean",
) -> float | torch.Tensor:
    """Peak signal-to-noise ratio between two batches of tensors.

    Args:
        pred: Batch of predicted images.
        target: Batch of ground-truth images.
        max_pixel: Maximum representable pixel intensity.
        eps: Numerical stability constant added inside the square-root.
        reduction: Either ``"mean"`` for a scalar average or ``"none"`` for a
            tensor of per-sample scores.

    Returns:
        A scalar PSNR value or tensor depending on ``reduction``.
    """

    mse = torch.mean((pred - target) ** 2, dim=(1, 2, 3))
    psnr_val = 20 * torch.log10(max_pixel / torch.sqrt(mse + eps))

    if reduction == "mean":
        return float(psnr_val.mean().cpu().item())
    if reduction == "none":
        return psnr_val.cpu()
    raise ValueError("Invalid reduction mode. Supported modes are 'mean' and 'none'.")
