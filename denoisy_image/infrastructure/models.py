"""Infrastructure model factories for the clean architecture boundary."""

from __future__ import annotations

from typing import Protocol

import torch

from denoisy_image.domain.config import Config
from denoisy_image.domain.interfaces import ModelFactory
from denoisy_image.domain.models.unet import UNet


class SupportsTo(Protocol):
    """Minimal protocol capturing the ``to`` method of torch modules."""

    def to(self, device: torch.Device) -> "SupportsTo":  # pragma: no cover - interface only
        ...


class UNetFactory(ModelFactory):
    """Create U-Net instances backed by the domain implementation."""

    def __init__(self, model_size: str = "default"):
        self.model_size = model_size

    def build(self, config: Config) -> torch.nn.Module:
        # The configuration does not currently influence model topology but the
        # parameter is accepted so future architecture experiments remain in the
        # infrastructure layer without leaking details into the application.
        if self.model_size == "default":
            return UNet()
        elif self.model_size == "small":
            # Import and use the small model implementation
            from denoisy_image.models.small_unet import SmallUNet
            return SmallUNet()
        elif self.model_size == "xs":
            # Import and use the extra-small model implementation
            from denoisy_image.models.xs_unet import XSUNet
            return XSUNet()
        else:
            raise ValueError(f"Unknown model size: {self.model_size}")
