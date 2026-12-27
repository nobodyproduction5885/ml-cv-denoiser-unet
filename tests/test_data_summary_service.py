from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from denoisy_image.domain.config import Config
from denoisy_image.infrastructure.config_loader import load_config
from denoisy_image.infrastructure.data_summary import FilesystemDatasetSummaryService
from tests.test_pairedimage_dataset import _write_pair


@pytest.fixture()
def dataset_config(tmp_path: Path) -> Config:
    base = load_config()
    data_dirs = base.directories
    paired = data_dirs.data

    train_dir = tmp_path / "train"
    val_dir = tmp_path / "val"
    test_dir = tmp_path / "test"
    play_dir = tmp_path / "play"
    play_output_dir = tmp_path / "play_output"
    stage_dir = tmp_path / "stage"
    for directory in (train_dir, val_dir, test_dir, play_dir, play_output_dir, stage_dir):
        directory.mkdir(parents=True, exist_ok=True)

    _write_pair(train_dir, "train_sample")
    _write_pair(val_dir, "val_sample")
    _write_pair(test_dir, "test_sample")

    new_data = replace(
        paired,
        train=train_dir,
        val=val_dir,
        test=test_dir,
        play_data=play_dir,
        play_data_output=play_output_dir,
        stage_data=stage_dir,
    )
    updated_directories = replace(data_dirs, data=new_data)
    return replace(base, directories=updated_directories)


def test_dataset_summary_reports_counts(dataset_config: Config) -> None:
    service = FilesystemDatasetSummaryService()
    summary = service.summarize(dataset_config)

    assert summary.total_pairs == 3
    assert {split.name for split in summary.splits} == {"train", "val", "test"}
    for split in summary.splits:
        assert split.total_pairs == 1
        assert split.sample_shape == (2, 2)
        assert split.examples[0][0].endswith("_before.png")
        assert split.examples[0][1].endswith("_after.png")


def test_dataset_summary_handles_tensor_transforms(monkeypatch, dataset_config: Config) -> None:
    class TensorDataset:
        def __init__(self, directory: Path) -> None:
            self.directory = directory

        def __len__(self) -> int:
            return 1

        def __getitem__(self, index: int):
            class FakeTensor:
                shape = (1, 3, 3)

            tensor = FakeTensor()
            return tensor, tensor

        @property
        def pairs(self):
            return (("tensor_before.png", "tensor_after.png"),)

    monkeypatch.setattr(
        "denoisy_image.infrastructure.data_summary.PairedImageDataset",
        TensorDataset,
    )

    service = FilesystemDatasetSummaryService()
    summary = service.summarize(dataset_config)

    train_split = next(split for split in summary.splits if split.name == "train")
    assert train_split.sample_shape == (3, 3)


def test_dataset_summary_handles_sampling_errors(monkeypatch, dataset_config: Config) -> None:
    class FailingDataset:
        def __init__(self, directory: Path) -> None:
            self.directory = directory
            self._pairs = (("fail_before.png", "fail_after.png"),)

        def __len__(self) -> int:
            return 1

        def __getitem__(self, index: int):
            raise RuntimeError("boom")

        @property
        def pairs(self):
            return self._pairs

    monkeypatch.setattr(
        "denoisy_image.infrastructure.data_summary.PairedImageDataset",
        FailingDataset,
    )

    service = FilesystemDatasetSummaryService()
    summary = service.summarize(dataset_config)

    train_split = next(split for split in summary.splits if split.name == "train")
    assert train_split.sample_shape is None
    assert train_split.examples == (("fail_before.png", "fail_after.png"),)
