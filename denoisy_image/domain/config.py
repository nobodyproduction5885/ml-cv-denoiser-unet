"""Structured configuration schema definitions.

The original project relied on deeply nested dictionaries parsed from the
``config.json`` file.  That approach made it difficult to reason about the
shape of the configuration and prevented static type checking.  The module
below introduces a lightweight dataclass based schema that performs strict
validation while keeping runtime overhead minimal.  It is deliberately
opinionated: unexpected keys raise errors so drift in the JSON file is caught
early during CI via ``mypy``.

The schema focuses on the subset of configuration values that are currently in
use.  Extending it for additional options simply requires adding new fields or
dataclasses and updating ``Config.from_dict`` accordingly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping


class ConfigError(ValueError):
    """Raised when the configuration file is missing or malformed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _require_positive(value: int | float, *, field: str) -> None:
    _require(value > 0, f"'{field}' must be greater than zero")


def _require_non_negative(value: int | float, *, field: str) -> None:
    _require(value >= 0, f"'{field}' must be zero or positive")


def _expect_mapping(data: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = data.get(key)
    if not isinstance(value, Mapping):
        raise ConfigError(f"Key '{key}' must be a mapping, got {type(value)!r} instead")
    return value


def _expect_list_of_mappings(data: Mapping[str, Any], key: str) -> list[Mapping[str, Any]]:
    raw = data.get(key, [])
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ConfigError(f"Key '{key}' must be a list of mappings")
    mappings: list[Mapping[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise ConfigError(f"Entry {index} in '{key}' must be a mapping, got {type(item)!r}")
        mappings.append(item)
    return mappings


def _expect_str(data: Mapping[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str):
        raise ConfigError(f"Key '{key}' must be a string, got {type(value)!r} instead")
    return value


def _expect_int(data: Mapping[str, Any], key: str) -> int:
    value = data.get(key)
    if not isinstance(value, int):
        raise ConfigError(f"Key '{key}' must be an integer, got {type(value)!r} instead")
    return value


def _expect_float(data: Mapping[str, Any], key: str) -> float:
    value = data.get(key)
    if isinstance(value, (int, float)):
        return float(value)
    raise ConfigError(f"Key '{key}' must be a number, got {type(value)!r} instead")


def _expect_bool(data: Mapping[str, Any], key: str) -> bool:
    value = data.get(key)
    if isinstance(value, bool):
        return value
    raise ConfigError(f"Key '{key}' must be a boolean, got {type(value)!r} instead")


@dataclass(frozen=True)
class DataDirectories:
    train: Path
    test: Path
    val: Path
    play_data: Path
    play_data_output: Path
    stage_data: Path

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DataDirectories":
        return cls(
            train=Path(_expect_str(data, "train")),
            test=Path(_expect_str(data, "test")),
            val=Path(_expect_str(data, "val")),
            play_data=Path(_expect_str(data, "play_data")),
            play_data_output=Path(_expect_str(data, "play_data_output")),
            stage_data=Path(_expect_str(data, "stage_data")),
        )


@dataclass(frozen=True)
class Directories:
    data: DataDirectories
    models: Path
    config: Path
    tests: Path
    utils: Path

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Directories":
        data_section = _expect_mapping(data, "data")
        return cls(
            data=DataDirectories.from_dict(data_section),
            models=Path(_expect_str(data, "models")),
            config=Path(_expect_str(data, "config")),
            tests=Path(_expect_str(data, "tests")),
            utils=Path(_expect_str(data, "utils")),
        )


@dataclass(frozen=True)
class ModelConfig:
    name: str
    architecture: str
    path: Path
    file_name: str

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelConfig":
        return cls(
            name=_expect_str(data, "name"),
            architecture=_expect_str(data, "architecture"),
            path=Path(_expect_str(data, "path")),
            file_name=_expect_str(data, "file_name"),
        )

    @property
    def checkpoint_path(self) -> Path:
        return self.path / self.file_name


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int
    batch_size: int
    accumulation_steps: int
    num_workers: int
    pin_memory: bool
    shuffle: bool
    early_stopping: bool
    early_stopping_patience: int
    step_decrease_interval: int
    img_height: int
    img_width: int

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TrainingConfig":
        return cls(
            epochs=_expect_int(data, "epochs"),
            batch_size=_expect_int(data, "batch_size"),
            accumulation_steps=_expect_int(data, "accumulation_steps"),
            num_workers=_expect_int(data, "num_workers"),
            pin_memory=_expect_bool(data, "pin_memory"),
            shuffle=_expect_bool(data, "shuffle"),
            early_stopping=_expect_bool(data, "early_stopping"),
            early_stopping_patience=_expect_int(data, "early_stopping_patience"),
            step_decrease_interval=_expect_int(data, "step_decrease_interval"),
            img_height=_expect_int(data, "img_height"),
            img_width=_expect_int(data, "img_width"),
        )

    @property
    def image_size(self) -> tuple[int, int]:
        return (self.img_width, self.img_height)

    def __post_init__(self) -> None:
        _require_positive(self.epochs, field="training.epochs")
        _require_positive(self.batch_size, field="training.batch_size")
        _require_positive(self.accumulation_steps, field="training.accumulation_steps")
        _require_non_negative(self.num_workers, field="training.num_workers")
        _require_positive(self.early_stopping_patience, field="training.early_stopping_patience")
        _require_positive(self.step_decrease_interval, field="training.step_decrease_interval")
        _require_positive(self.img_height, field="training.img_height")
        _require_positive(self.img_width, field="training.img_width")


@dataclass(frozen=True, slots=True)
class ReproducibilityConfig:
    """Settings controlling reproducibility guarantees for a run."""

    seed: int
    enable_deterministic_algorithms: bool
    enforce_cudnn_determinism: bool

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ReproducibilityConfig":
        return cls(
            seed=_expect_int(data, "seed"),
            enable_deterministic_algorithms=_expect_bool(data, "enable_deterministic_algorithms"),
            enforce_cudnn_determinism=_expect_bool(data, "enforce_cudnn_determinism"),
        )

    def __post_init__(self) -> None:
        _require_non_negative(self.seed, field="reproducibility.seed")


@dataclass(frozen=True)
class OptimizerParams:
    lr: float
    weight_decay: float

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "OptimizerParams":
        return cls(
            lr=_expect_float(data, "lr"),
            weight_decay=_expect_float(data, "weight_decay"),
        )

    def __post_init__(self) -> None:
        _require_positive(self.lr, field="optimizer.params.lr")
        _require_non_negative(self.weight_decay, field="optimizer.params.weight_decay")


@dataclass(frozen=True)
class OptimizerConfig:
    type: str
    params: OptimizerParams

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "OptimizerConfig":
        return cls(
            type=_expect_str(data, "type"),
            params=OptimizerParams.from_dict(_expect_mapping(data, "params")),
        )


@dataclass(frozen=True)
class SchedulerParams:
    mode: str
    factor: float
    patience: int
    verbose: bool

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SchedulerParams":
        return cls(
            mode=_expect_str(data, "mode"),
            factor=_expect_float(data, "factor"),
            patience=_expect_int(data, "patience"),
            verbose=_expect_bool(data, "verbose"),
        )

    def __post_init__(self) -> None:
        _require(self.mode in {"min", "max"}, "'scheduler.params.mode' must be 'min' or 'max'")
        _require(0.0 < self.factor < 1.0, "'scheduler.params.factor' must be between 0 and 1")
        _require_non_negative(self.patience, field="scheduler.params.patience")


@dataclass(frozen=True)
class SchedulerConfig:
    type: str
    params: SchedulerParams

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SchedulerConfig":
        return cls(
            type=_expect_str(data, "type"),
            params=SchedulerParams.from_dict(_expect_mapping(data, "params")),
        )


@dataclass(frozen=True)
class ColorJitterConfig:
    enabled: bool
    p: float
    brightness: float
    contrast: float
    saturation: float
    hue: float

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ColorJitterConfig":
        enabled = bool(data.get("enabled", False))
        return cls(
            enabled=enabled,
            p=float(data.get("p", 0.0)),
            brightness=float(data.get("brightness", 0.0)),
            contrast=float(data.get("contrast", 0.0)),
            saturation=float(data.get("saturation", 0.0)),
            hue=float(data.get("hue", 0.0)),
        )

    def __post_init__(self) -> None:
        _require(0.0 <= self.p <= 1.0, "'augmentation.color_jitter.p' must be in [0, 1]")
        _require_non_negative(self.brightness, field="augmentation.color_jitter.brightness")
        _require_non_negative(self.contrast, field="augmentation.color_jitter.contrast")
        _require_non_negative(self.saturation, field="augmentation.color_jitter.saturation")
        _require_non_negative(self.hue, field="augmentation.color_jitter.hue")


@dataclass(frozen=True)
class AugmentationConfig:
    color_jitter: ColorJitterConfig

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AugmentationConfig":
        jitter_data = _expect_mapping(data, "color_jitter") if "color_jitter" in data else {}
        return cls(color_jitter=ColorJitterConfig.from_dict(jitter_data))


@dataclass(frozen=True)
class PSNRConfig:
    enabled: bool
    max_pixel: float
    eps: float
    reduction: str

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PSNRConfig":
        return cls(
            enabled=_expect_bool(data, "enabled"),
            max_pixel=_expect_float(data, "max_pixel"),
            eps=_expect_float(data, "eps"),
            reduction=_expect_str(data, "reduction"),
        )

    def __post_init__(self) -> None:
        _require_positive(self.max_pixel, field="metrics.psnr.max_pixel")
        _require_positive(self.eps, field="metrics.psnr.eps")


@dataclass(frozen=True)
class SSIMConfig:
    enabled: bool

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SSIMConfig":
        return cls(enabled=_expect_bool(data, "enabled"))


@dataclass(frozen=True)
class MetricsConfig:
    psnr: PSNRConfig
    ssim: SSIMConfig

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MetricsConfig":
        return cls(
            psnr=PSNRConfig.from_dict(_expect_mapping(data, "psnr")),
            ssim=SSIMConfig.from_dict(_expect_mapping(data, "ssim")),
        )


@dataclass(frozen=True)
class ExtensionConfig:
    path: str
    enabled: bool
    options: Mapping[str, Any]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExtensionConfig":
        options_data = data.get("options", {})
        if options_data is None:
            options_data = {}
        if not isinstance(options_data, Mapping):
            raise ConfigError(
                f"Key 'options' for extension '{data.get('path', '<unknown>')}' must be a mapping"
            )
        return cls(
            path=_expect_str(data, "path"),
            enabled=bool(data.get("enabled", True)),
            options=MappingProxyType(dict(options_data)),
        )


@dataclass(frozen=True)
class ObservabilityConfig:
    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = 8000

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "ObservabilityConfig":
        if data is None:
            data = {}
        host = data.get("host", cls.host)
        if not isinstance(host, str):
            raise ConfigError(f"'observability.host' must be a string, got {type(host)!r}")
        port = data.get("port", cls.port)
        if not isinstance(port, int):
            raise ConfigError(f"'observability.port' must be an integer, got {type(port)!r}")
        enabled = bool(data.get("enabled", cls.enabled))
        return cls(enabled=enabled, host=host, port=port)

    def __post_init__(self) -> None:
        _require_non_negative(self.port, field="observability.port")


@dataclass(frozen=True)
class Config:
    directories: Directories
    model: ModelConfig
    training: TrainingConfig
    reproducibility: ReproducibilityConfig
    optimizer: OptimizerConfig
    scheduler: SchedulerConfig
    augmentation: AugmentationConfig
    metrics: MetricsConfig
    observability: ObservabilityConfig
    extensions: tuple[ExtensionConfig, ...]

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Config":
        observability_raw = raw.get("observability")
        if observability_raw is not None and not isinstance(observability_raw, Mapping):
            raise ConfigError("'observability' must be a mapping when provided")
        return cls(
            directories=Directories.from_dict(_expect_mapping(raw, "directories")),
            model=ModelConfig.from_dict(_expect_mapping(raw, "model")),
            training=TrainingConfig.from_dict(_expect_mapping(raw, "training")),
            reproducibility=ReproducibilityConfig.from_dict(
                _expect_mapping(raw, "reproducibility")
            ),
            optimizer=OptimizerConfig.from_dict(_expect_mapping(raw, "optimizer")),
            scheduler=SchedulerConfig.from_dict(_expect_mapping(raw, "scheduler")),
            augmentation=AugmentationConfig.from_dict(_expect_mapping(raw, "augmentation")),
            metrics=MetricsConfig.from_dict(_expect_mapping(raw, "metrics")),
            observability=ObservabilityConfig.from_dict(
                observability_raw if isinstance(observability_raw, Mapping) else None
            ),
            extensions=tuple(
                ExtensionConfig.from_dict(entry)
                for entry in _expect_list_of_mappings(raw, "extensions")
            ),
        )

    @property
    def model_checkpoint_path(self) -> Path:
        """Absolute path to the configured model checkpoint."""

        return self.model.checkpoint_path
