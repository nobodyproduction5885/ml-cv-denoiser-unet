"""Configuration loading helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from denoisy_image.domain.config import Config, ConfigError
from denoisy_image.domain.interfaces import ConfigProvider


def _read_json(path: Path) -> dict[str, Any]:
    """Read ``path`` into a dictionary while normalising error messages."""
    try:
        return cast(dict[str, Any], json.loads(path.read_text()))
    except FileNotFoundError as exc:  # pragma: no cover - defensive
        raise ConfigError(f"Configuration file '{path}' not found") from exc
    except json.JSONDecodeError as exc:  # pragma: no cover - invalid JSON
        raise ConfigError(f"Configuration file '{path}' is not valid JSON") from exc


def load_config(config_path: str | Path = Path("config/config.json")) -> Config:
    """Load and validate the project configuration.

    Args:
        config_path: Location of the JSON configuration file.

    Returns:
        A fully validated :class:`Config` instance ready for consumption by the
        rest of the project.
    """

    path = Path(config_path)
    raw_config = _read_json(path)
    try:
        return Config.from_dict(raw_config)
    except ConfigError as exc:
        raise ConfigError(f"Failed to parse configuration at '{path}': {exc}") from exc


class JsonConfigProvider(ConfigProvider):
    """Load configuration files from JSON on disk."""

    def __init__(self, path: str | Path = Path("config/config.json")) -> None:
        self._path = Path(path)

    def load(self) -> Config:
        return load_config(self._path)
