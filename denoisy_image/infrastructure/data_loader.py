"""Data loading utilities for paired noisy/clean image datasets.

The real project uses standard ``torchvision`` transforms and ``DataLoader``
objects.  This kata replicates that structure closely using the in-repo torch
shim so that downstream code remains familiar to PyTorch users while keeping
runtime dependencies minimal.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from torch.utils.data import DataLoader

from denoisy_image.domain.config import Config, TrainingConfig
from denoisy_image.domain.interfaces import BatchLoader, DataLoaderFactory

from .paired_image_dataset import PairedImageDataset
from .transforms import get_transforms as _build_transforms

if TYPE_CHECKING:  # pragma: no cover - typing only
    import torch

TensorPair = tuple["torch.Tensor", "torch.Tensor"]


def get_transforms(config: Config) -> Any:
    """Return the transform pipeline configured for this project.

    The function is a thin wrapper retained for backwards compatibility with
    earlier iterations of the repository.  Returning ``Any`` ensures callers can
    swap in either the shimmed transform objects or, in downstream forks,
    ``torchvision`` transforms without rewriting the entrypoints.
    """

    return _build_transforms(config)


def _create_dataset(directory: Path, transform: Any) -> PairedImageDataset:
    """Instantiate a :class:`PairedImageDataset` for the provided directory."""
    return PairedImageDataset(
        directory,
        before_transform=transform,
        after_transform=transform,
    )


def _build_loader(
    dataset: PairedImageDataset,
    *,
    training_cfg: TrainingConfig,
    shuffle: bool,
) -> DataLoader[TensorPair]:
    """Construct a deterministic :class:`~torch.utils.data.DataLoader`.

    Setting ``seed`` when ``shuffle`` is enabled mirrors the deterministic
    behavior of the production pipeline.  When ``shuffle`` is disabled the seed
    remains ``None`` allowing for stable ordering, which is particularly
    important for validation and testing phases.
    """
    seed = 0 if shuffle else None
    return DataLoader(
        dataset,
        batch_size=training_cfg.batch_size,
        shuffle=shuffle,
        pin_memory=training_cfg.pin_memory,
        num_workers=training_cfg.num_workers,
        seed=seed,
    )


def get_dataloaders(
    config: Config,
) -> tuple[BatchLoader, BatchLoader, BatchLoader]:
    """Create dataloaders for the configured train/val/test splits.

    Args:
        config: Parsed configuration describing dataset locations, transforms,
            and loader parameters.

    Returns:
        A tuple containing the train, validation, and test dataloaders.
    """

    transform = get_transforms(config)
    training_cfg = config.training
    directories = config.directories.data

    train_dataset = _create_dataset(directories.train, transform)
    val_dataset = _create_dataset(directories.val, transform)
    test_dataset = _create_dataset(directories.test, transform)

    train_loader = _build_loader(
        train_dataset,
        training_cfg=training_cfg,
        shuffle=training_cfg.shuffle,
    )
    val_loader = _build_loader(
        val_dataset,
        training_cfg=training_cfg,
        shuffle=False,
    )
    test_loader = _build_loader(
        test_dataset,
        training_cfg=training_cfg,
        shuffle=False,
    )

    return train_loader, val_loader, test_loader


class TorchDataLoaderFactory(DataLoaderFactory):
    """Build dataloaders backed by the torch shim implementations."""

    def build(self, config: Config) -> tuple[BatchLoader, BatchLoader, BatchLoader]:
        return get_dataloaders(config)
