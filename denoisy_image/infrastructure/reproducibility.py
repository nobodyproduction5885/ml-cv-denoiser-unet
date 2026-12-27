"""Reproducibility utilities for aligning random number generators."""

from __future__ import annotations

import importlib.util
import random
from types import ModuleType
from typing import Callable

import torch

from denoisy_image.domain.config import ReproducibilityConfig
from denoisy_image.domain.interfaces import ReproducibilityService
from denoisy_image.observability.logging import get_logger

np: ModuleType | None = None
_numpy_spec = importlib.util.find_spec("numpy")  # pragma: no cover - optional dependency
if _numpy_spec is not None:  # pragma: no cover - optional dependency
    np = importlib.import_module("numpy")


def _call_if_available(obj: object, attribute: str, *args: object) -> bool:
    """Call ``getattr(obj, attribute)`` if callable.

    Returns ``True`` when the attribute existed and could be invoked.  The
    helper keeps :class:`TorchReproducibilityService` resilient to the limited
    torch shim bundled with the repository while still integrating with a full
    PyTorch installation when available.
    """

    target = getattr(obj, attribute, None)
    if callable(target):
        target(*args)
        return True
    return False


class TorchReproducibilityService(ReproducibilityService):
    """Coordinate RNG seeding across Python, NumPy, and torch."""

    def __init__(self) -> None:
        self._logger = get_logger("reproducibility")

    def configure(self, config: ReproducibilityConfig) -> None:  # noqa: D401 - protocol docs
        random.seed(config.seed)
        if np is not None:
            np.random.seed(config.seed)
        else:
            self._logger.debug(
                "NumPy not installed; skipping RNG seeding",
                extra={"seed": config.seed},
            )

        manual_seed_invoked = _call_if_available(torch, "manual_seed", config.seed)
        if not manual_seed_invoked:
            generator = getattr(torch, "random", None)
            _call_if_available(generator, "manual_seed", config.seed)

        cuda = getattr(torch, "cuda", None)
        is_cuda_available: Callable[[], bool] | None = None
        if cuda is not None:
            is_cuda_available = getattr(cuda, "is_available", None)
            if callable(is_cuda_available) and is_cuda_available():
                _call_if_available(cuda, "manual_seed_all", config.seed)

        if config.enable_deterministic_algorithms:
            enabled = _call_if_available(torch, "use_deterministic_algorithms", True)
            if not enabled:
                self._logger.debug(
                    "Torch deterministic algorithms toggle unavailable; skipping",
                    extra={"seed": config.seed},
                )

        backends = getattr(torch, "backends", None)
        cudnn = getattr(backends, "cudnn", None) if backends is not None else None
        if cudnn is not None:
            if hasattr(cudnn, "benchmark"):
                setattr(cudnn, "benchmark", not config.enforce_cudnn_determinism)
            if hasattr(cudnn, "deterministic"):
                setattr(cudnn, "deterministic", config.enforce_cudnn_determinism)

        self._logger.debug(
            "Applied reproducibility configuration",
            extra={
                "seed": config.seed,
                "deterministic_algorithms": config.enable_deterministic_algorithms,
                "enforce_cudnn_determinism": config.enforce_cudnn_determinism,
            },
        )


__all__ = ["TorchReproducibilityService"]
