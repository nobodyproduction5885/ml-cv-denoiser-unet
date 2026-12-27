from __future__ import annotations

from pathlib import Path

import torch

from model_parts.unet import UNet
from utils.config_manager import load_config


def test_unet_parameter_loading(tmp_path: Path) -> None:
    config = load_config()

    state_dict = {
        "encoder.weight": torch.tensor([2.0]),
        "encoder.bias": torch.tensor([0.5]),
        "mid.weight": torch.tensor([1.5]),
        "mid.bias": torch.tensor([-0.5]),
        "decoder.weight": torch.tensor([0.75]),
        "decoder.bias": torch.tensor([0.0]),
    }

    checkpoint_path = tmp_path / config.model.file_name
    torch.save(state_dict, str(checkpoint_path))

    loaded_model = UNet()
    loaded_model.load_state_dict(torch.load(str(checkpoint_path), map_location=torch.device("cpu")))

    params = list(loaded_model.parameters())
    assert len(params) == 6
    assert torch.allclose(params[0], torch.tensor([2.0]))
