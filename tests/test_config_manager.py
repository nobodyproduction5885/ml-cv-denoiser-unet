from __future__ import annotations

import json
from pathlib import Path

import pytest

from utils.config_manager import load_config
from utils.config_schema import ConfigError


def test_load_config_parses_fixture(tmp_path: Path) -> None:
    source = Path("config/config.json")
    config_path = tmp_path / "config.json"
    config_path.write_text(source.read_text())

    config = load_config(config_path)

    assert config.model.file_name == "other_model.json"
    assert config.training.image_size == (config.training.img_width, config.training.img_height)
    assert config.observability.port == 9700
    assert config.extensions
    assert config.extensions[0].path.endswith("TrainingMetricsExtension")


def test_load_config_reports_invalid_json(tmp_path: Path) -> None:
    broken = tmp_path / "config.json"
    broken.write_text("{ invalid")

    with pytest.raises(ConfigError):
        load_config(broken)


def test_load_config_validates_numeric_ranges(tmp_path: Path) -> None:
    raw = json.loads(Path("config/config.json").read_text())
    raw["training"]["batch_size"] = 0

    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(raw))

    with pytest.raises(ConfigError, match="batch_size"):
        load_config(config_path)
