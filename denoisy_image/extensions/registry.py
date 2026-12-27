"""Dynamic discovery and lifecycle management for extensions."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Iterable, List, Mapping, Sequence

from denoisy_image.domain.config import ExtensionConfig
from denoisy_image.extensions.base import Extension, ExtensionContext
from denoisy_image.observability.logging import get_logger


@dataclass(slots=True)
class RegisteredExtension:
    """Runtime record of an activated extension."""

    name: str
    version: str
    options: Mapping[str, object]


class ExtensionRegistry:
    """Load and register extensions declared in configuration."""

    def __init__(self) -> None:
        self._logger = get_logger("extensions.registry")
        self._extensions: List[RegisteredExtension] = []

    def load(self, configs: Sequence[ExtensionConfig], context: ExtensionContext) -> None:
        for cfg in configs:
            if not cfg.enabled:
                self._logger.debug("Skipping disabled extension", extra={"path": cfg.path})
                continue
            extension = self._import(cfg.path)
            extension.register(context, cfg.options)
            self._extensions.append(
                RegisteredExtension(
                    name=extension.name, version=extension.version, options=cfg.options
                )
            )
            self._logger.info(
                "Extension registered",
                extra={"extension": extension.name, "version": extension.version},
            )

    def _import(self, path: str) -> Extension:
        module_name, _, attr = path.partition(":")
        if not module_name or not attr:
            raise ImportError(f"Extension path '{path}' must follow 'module:attribute' format")
        module = importlib.import_module(module_name)
        extension = getattr(module, attr)
        if isinstance(extension, type):
            instance = extension()
        else:
            instance = extension
        if not hasattr(instance, "register"):
            raise TypeError(f"Extension '{path}' does not provide a 'register' method")
        return instance  # type: ignore[return-value]

    @property
    def active(self) -> Iterable[RegisteredExtension]:
        return tuple(self._extensions)


__all__ = ["ExtensionRegistry", "RegisteredExtension"]
