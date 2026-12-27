"""Checkpoint persistence adapters bridging the domain and filesystem."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Protocol

import torch

from denoisy_image.domain.interfaces import CheckpointService


class SupportsStateDict(Protocol):
    """Protocol describing the minimal state-dict contract."""

    def state_dict(self) -> dict[str, Any]:  # pragma: no cover - interface only
        ...

    def load_state_dict(self, state_dict: dict[str, Any]) -> "SupportsStateDict": ...


def _resolve_loader(device: torch.Device) -> Callable[[Path], dict[str, Any]]:
    """Return a callable that loads a state dictionary from disk."""

    if hasattr(torch, "load"):
        signature = getattr(torch.load, "__code__", None)

        def _load(path: Path) -> dict[str, Any]:
            kwargs: dict[str, Any] = {}
            if signature and "map_location" in signature.co_varnames:
                kwargs["map_location"] = device
            return torch.load(str(path), **kwargs)

        return _load

    raise RuntimeError("No torch-compatible load helper is available")


def _resolve_saver() -> Callable[[dict[str, Any], Path], None]:
    """Return a callable capable of serialising state dictionaries."""
    if hasattr(torch, "save_state_dict"):
        return lambda state, path: torch.save_state_dict(state, str(path))
    if hasattr(torch, "save"):
        return lambda state, path: torch.save(state, str(path))
    raise RuntimeError("No torch-compatible save helper is available")


def save_checkpoint(state_dict: dict[str, Any], filename: str | Path = "other_model.json") -> None:
    """Persist a state dictionary to disk.

    Args:
        state_dict: Model parameters typically produced by ``model.state_dict``.
        filename: Destination file.  Parent directories are created as needed.
    """
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    saver = _resolve_saver()
    saver(state_dict, path)
    print(f"Checkpoint saved to {path}")


def load_checkpoint(model: SupportsStateDict, filename: str | Path, device: torch.Device) -> None:
    """Load parameters from disk into ``model``.

    Args:
        model: Module exposing ``load_state_dict``.
        filename: Path to the previously saved checkpoint.
        device: Device that tensors should be mapped to while loading.
    """
    path = Path(filename)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    loader = _resolve_loader(device)
    checkpoint = loader(path)
    model.load_state_dict(checkpoint)
    print(f"Checkpoint loaded from {path}")


class FileCheckpointService(CheckpointService):
    """File-system backed checkpoint persistence."""

    def __init__(self, default_path: str | Path | None = None) -> None:
        self._default_path = Path(default_path) if default_path is not None else None

    def load(self, model: SupportsStateDict, path: Path, device: torch.Device) -> bool:
        target = path
        if not target.exists():
            return False
        load_checkpoint(model, target, device)
        return True

    def save(self, state_dict: dict[str, torch.Tensor], path: Path) -> None:
        save_checkpoint(state_dict, path)

    @property
    def default_path(self) -> Path | None:
        """Return the default checkpoint location when configured."""

        return self._default_path
