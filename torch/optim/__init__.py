"""Lightweight optimizers mirroring the PyTorch API surface used in tests."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, MutableMapping

from .. import Parameter


class Optimizer:
    """Base class implementing the minimal Optimizer protocol."""

    def __init__(
        self,
        params: Iterable[Parameter],
        *,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
    ) -> None:
        self._params = [param for param in params if isinstance(param, Parameter)]
        self.defaults: Dict[str, float] = {"lr": float(lr), "weight_decay": float(weight_decay)}
        self.param_groups: List[MutableMapping[str, Any]] = [
            {"params": self._params, **self.defaults}
        ]
        self.state: Dict[int, Dict[str, Any]] = {}

    def zero_grad(self) -> None:
        for param in self._params:
            if hasattr(param, "grad"):
                param.grad = None  # type: ignore[attr-defined]

    def step(self) -> None:
        # The stub does not perform gradient based updates but mirrors the API.
        return None


class Adam(Optimizer):
    """Stateless Adam optimiser stub."""

    def __init__(
        self,
        params: Iterable[Parameter],
        lr: float = 1e-3,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, lr=lr, weight_decay=weight_decay)


from . import lr_scheduler  # noqa: E402


__all__ = ["Optimizer", "Adam", "lr_scheduler"]
