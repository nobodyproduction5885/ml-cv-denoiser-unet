"""Plotting helpers for visualising training curves."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

try:  # pragma: no cover - optional dependency
    import matplotlib.pyplot as plt
except ModuleNotFoundError:  # pragma: no cover - fallback path
    plt = None

from denoisy_image.domain.config import Config
from denoisy_image.domain.interfaces import MetricsPlotter


def _next_available_path(directory: Path, base_name: str, extension: str) -> Path:
    """Return a new path that avoids clobbering existing metric plots."""

    path = directory / f"{base_name}{extension}"
    counter = 1
    while path.exists():
        path = directory / f"{base_name}_{counter}{extension}"
        counter += 1
    return path


def plot_metrics(
    train_losses: Iterable[float],
    val_losses: Iterable[float],
    train_psnrs: Iterable[float],
    val_psnrs: Iterable[float],
    config: Config,
) -> Path:
    """Persist loss/PSNR curves to disk and return the created path.

    Args:
        train_losses: Sequence of loss values recorded during training.
        val_losses: Sequence of validation losses recorded each epoch.
        train_psnrs: Sequence of PSNR scores recorded during training.
        val_psnrs: Sequence of validation PSNR scores.
        config: Parsed configuration used to resolve the metrics directory.

    Returns:
        Path pointing to the saved PNG file containing both curves.
    """

    model_dir = config.model.path
    model_dir.mkdir(parents=True, exist_ok=True)
    if plt is None:
        save_path = _next_available_path(model_dir, "metrics_figure", ".txt")
        lines = [
            "Matplotlib is not available in this environment. Saved metrics as text.",
            f"Training Losses: {list(train_losses)}",
            f"Validation Losses: {list(val_losses)}",
            f"Training PSNRs: {list(train_psnrs)}",
            f"Validation PSNRs: {list(val_psnrs)}",
        ]
        save_path.write_text("\n".join(lines), encoding="utf8")
        print(f"Metrics summary saved to {save_path}")
        return save_path

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(list(train_losses), label="Training Loss")
    plt.plot(list(val_losses), label="Validation Loss")
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(list(train_psnrs), label="Training PSNR")
    plt.plot(list(val_psnrs), label="Validation PSNR")
    plt.title("Training and Validation PSNR")
    plt.xlabel("Epoch")
    plt.ylabel("PSNR")
    plt.legend()
    plt.grid(True)

    save_path = _next_available_path(model_dir, "metrics_figure", ".png")

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Metrics figure saved to {save_path}")
    return save_path


class MatplotlibMetricsPlotter(MetricsPlotter):
    """Adapter saving training metrics using matplotlib."""

    def save(
        self,
        train_losses: Iterable[float],
        val_losses: Iterable[float],
        train_psnrs: Iterable[float],
        val_psnrs: Iterable[float],
        config: Config,
    ) -> Path:
        return plot_metrics(train_losses, val_losses, train_psnrs, val_psnrs, config)
