from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from utils.config_manager import load_config
from utils.transforms import Compose, get_transforms, tensor_to_pil


def test_get_transforms_returns_compose() -> None:
    config = load_config()
    transforms = get_transforms(config)

    assert isinstance(transforms, Compose)


def test_tensor_roundtrip(tmp_path: Path) -> None:
    config = load_config()
    transforms = get_transforms(config)

    size = (config.training.img_width, config.training.img_height)
    image = Image.new("RGB", size, color=(0, 255, 0))
    tensor = transforms(image)
    restored = tensor_to_pil(tensor)

    output_path = tmp_path / "roundtrip.png"
    restored.save(output_path)

    assert output_path.exists()
    assert isinstance(tensor, torch.Tensor)
