from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image

from utils.config_manager import load_config
from utils.data_loading import get_dataloaders


class DummyDataset(Dataset[Tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, samples: List[Tuple[torch.Tensor, torch.Tensor]]) -> None:
        self._samples = samples

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._samples[index]


def make_sample(value: float) -> Tuple[torch.Tensor, torch.Tensor]:
    tensor = torch.tensor([[value]])
    return tensor, tensor * 2


def test_dataloader_batches_and_stacks() -> None:
    dataset = DummyDataset([make_sample(float(value)) for value in range(5)])
    loader = DataLoader(dataset, batch_size=2, shuffle=False)

    batches = list(loader)
    assert len(batches) == 3

    first_before, first_after = batches[0]
    assert first_before.shape == (2, 1, 1)
    assert first_after.shape == (2, 1, 1)


def test_dataloader_shuffle_is_deterministic_with_seed() -> None:
    dataset = DummyDataset([make_sample(float(value)) for value in range(3)])
    loader = DataLoader(dataset, batch_size=1, shuffle=True, seed=42)

    first_epoch = [batch[0].tolist() for batch in loader]
    second_epoch = [batch[0].tolist() for batch in loader]
    assert first_epoch == second_epoch


def test_dataloader_drop_last() -> None:
    dataset = DummyDataset([make_sample(float(value)) for value in range(5)])
    loader = DataLoader(dataset, batch_size=2, shuffle=False, drop_last=True)

    assert len(loader) == 2
    assert len(list(loader)) == 2


def _write_pair(directory: Path, stem: str) -> None:
    before = directory / f"{stem}_before.png"
    after = directory / f"{stem}_after.png"
    image = Image.new("RGB", (2, 2), color=(255, 255, 255))
    image.save(before)
    image.save(after)


def test_get_dataloaders_disables_eval_shuffle(tmp_path: Path) -> None:
    raw_config = json.loads(Path("config/config.json").read_text())

    for split in ("train", "val", "test"):
        split_dir = tmp_path / split
        split_dir.mkdir(parents=True, exist_ok=True)
        _write_pair(split_dir, stem="sample")
        raw_config["directories"]["data"][split] = str(split_dir)

    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(raw_config))
    config = load_config(config_path)

    train_loader, val_loader, test_loader = get_dataloaders(config)

    assert train_loader.shuffle is config.training.shuffle
    assert val_loader.shuffle is False
    assert test_loader.shuffle is False

    expected_seed = 0 if config.training.shuffle else None
    assert train_loader.seed == expected_seed
    assert val_loader.seed is None
    assert test_loader.seed is None
