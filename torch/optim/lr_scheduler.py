"""Learning rate scheduler stubs used by the project tests."""

from __future__ import annotations

from typing import List

from . import Optimizer


class ReduceLROnPlateau:
    """Simplified ReduceLROnPlateau implementation with deterministic behaviour."""

    def __init__(
        self,
        optimizer: Optimizer,
        *,
        mode: str = "min",
        factor: float = 0.1,
        patience: int = 10,
        verbose: bool = False,
    ) -> None:
        if mode not in {"min", "max"}:
            raise ValueError("mode must be 'min' or 'max'")
        if not 0.0 < factor < 1.0:
            raise ValueError("factor must lie in the interval (0, 1)")
        if patience < 0:
            raise ValueError("patience must be non-negative")

        self.optimizer = optimizer
        self.mode = mode
        self.factor = factor
        self.patience = patience
        self.verbose = verbose

        self.best: float | None = None
        self._bad_epochs = 0
        self._last_lr: List[float] = [group["lr"] for group in self.optimizer.param_groups]

    def step(self, metric: float) -> None:
        if self.best is None or self._is_improvement(metric):
            self.best = metric
            self._bad_epochs = 0
            return

        self._bad_epochs += 1
        if self._bad_epochs >= self.patience:
            self._reduce_lr()
            self._bad_epochs = 0

    def get_last_lr(self) -> List[float]:
        return list(self._last_lr)

    # ------------------------------------------------------------------
    # internal helpers
    def _is_improvement(self, metric: float) -> bool:
        if self.best is None:
            return True
        if self.mode == "min":
            return metric < self.best
        return metric > self.best

    def _reduce_lr(self) -> None:
        new_lrs: List[float] = []
        for group in self.optimizer.param_groups:
            lr = float(group["lr"]) * self.factor
            group["lr"] = lr
            new_lrs.append(lr)
        self._last_lr = new_lrs
        if self.verbose:
            print(f"Reducing learning rate to {new_lrs}")


__all__ = ["ReduceLROnPlateau"]
