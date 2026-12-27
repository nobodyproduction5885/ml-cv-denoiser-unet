from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image

from utils.pairedimage_dataset import PairedImageDataset


def _write_pair(
    directory: Path,
    stem: str,
    *,
    before_ext: str = "png",
    after_ext: str = "png",
    color: tuple[int, int, int] = (255, 0, 0),
) -> None:
    before = directory / f"{stem}_before.{before_ext}"
    after = directory / f"{stem}_after.{after_ext}"
    image = Image.new("RGB", (2, 2), color=color)
    image.save(before)
    image.save(after)


def test_dataset_loads_tensor_pairs(tmp_path: Path) -> None:
    _write_pair(tmp_path, "sample")

    def _to_tensor(image: Image.Image) -> torch.Tensor:
        data = list(image.getdata())
        tensor = torch.tensor([[pixel[0] for pixel in data]], dtype=torch.float32)
        width, height = image.size
        return tensor.view(1, height, width)

    dataset = PairedImageDataset(
        tmp_path,
        before_transform=_to_tensor,
        after_transform=_to_tensor,
    )

    assert len(dataset) == 1
    before, after = dataset[0]
    assert isinstance(before, torch.Tensor)
    assert before.shape == (1, 2, 2)
    assert torch.allclose(before, after)


def test_dataset_requires_existing_directory(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError):
        PairedImageDataset(missing)


def test_dataset_requires_matching_after_file(tmp_path: Path) -> None:
    before = tmp_path / "orphan_before.png"
    image = Image.new("RGB", (2, 2), color=(0, 0, 0))
    image.save(before)

    with pytest.raises(FileNotFoundError, match="Missing matching '_after' files"):
        PairedImageDataset(tmp_path)


def test_dataset_rejects_directory_without_pairs(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="contains no files"):
        PairedImageDataset(tmp_path)


def test_dataset_rejects_after_without_before(tmp_path: Path) -> None:
    after = tmp_path / "lonely_after.png"
    image = Image.new("RGB", (2, 2), color=(0, 0, 0))
    image.save(after)

    with pytest.raises(FileNotFoundError, match="Missing matching '_before' files"):
        PairedImageDataset(tmp_path)


def test_dataset_requires_pairs_even_with_other_files(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("metadata only")

    with pytest.raises(
        FileNotFoundError,
        match="does not contain any '_before'/'_after' pairs",
    ):
        PairedImageDataset(tmp_path)


def test_dataset_detects_duplicate_pairs(tmp_path: Path) -> None:
    _write_pair(tmp_path, "sample")
    Image.new("RGB", (2, 2), color=(123, 123, 123)).save(tmp_path / "sample_before.jpg")

    with pytest.raises(FileNotFoundError, match="Multiple '_before' files"):
        PairedImageDataset(tmp_path)


def test_dataset_detects_duplicate_after_files(tmp_path: Path) -> None:
    _write_pair(tmp_path, "sample")
    Image.new("RGB", (2, 2), color=(1, 2, 3)).save(tmp_path / "sample_after.jpg")

    with pytest.raises(FileNotFoundError, match="Multiple '_after' files"):
        PairedImageDataset(tmp_path)


def test_dataset_supports_mixed_extensions(tmp_path: Path) -> None:
    _write_pair(
        tmp_path,
        "blend",
        before_ext="jpg",
        after_ext="png",
        color=(10, 20, 30),
    )

    dataset = PairedImageDataset(tmp_path)

    assert len(dataset) == 1
    before, after = dataset[0]
    assert before.size == after.size == (2, 2)


def test_dataset_orders_pairs_by_stem(tmp_path: Path) -> None:
    _write_pair(tmp_path, "beta", color=(0, 0, 0))
    _write_pair(tmp_path, "alpha", color=(10, 10, 10))

    dataset = PairedImageDataset(tmp_path)

    assert dataset.pairs == (
        ("alpha_before.png", "alpha_after.png"),
        ("beta_before.png", "beta_after.png"),
    )


def test_pairs_property_returns_snapshot(tmp_path: Path) -> None:
    _write_pair(tmp_path, "sample")

    dataset = PairedImageDataset(tmp_path)

    first_snapshot = dataset.pairs
    second_snapshot = dataset.pairs

    assert first_snapshot is not second_snapshot
    assert first_snapshot == second_snapshot


def test_path_pairs_expose_absolute_paths(tmp_path: Path) -> None:
    _write_pair(tmp_path, "sample")

    dataset = PairedImageDataset(tmp_path)

    ((before_path, after_path),) = dataset.path_pairs
    assert before_path.is_absolute()
    assert after_path.is_absolute()
    assert before_path.parent == tmp_path
    assert after_path.parent == tmp_path
