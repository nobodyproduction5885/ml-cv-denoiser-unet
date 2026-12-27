"""Dataset for paired before/after images.

The loader mimics the ergonomics of ``torchvision.datasets.ImageFolder`` while
being purpose-built for ``*_before``/``*_after`` naming conventions.  It is
careful to surface actionable error messages so configuration mistakes are easy
to diagnose during onboarding.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from PIL import Image
from torch.utils.data import Dataset

if TYPE_CHECKING:  # pragma: no cover - typing only
    import torch

Transform = Callable[["Image.SimpleImage"], "torch.Tensor | Image.SimpleImage"]


@dataclass(frozen=True, slots=True)
class _ImagePair:
    before: Path
    after: Path


@dataclass(slots=True)
class _PairAccumulator:
    before: Path | None = None
    after: Path | None = None
    before_duplicates: list[Path] = field(default_factory=list)
    after_duplicates: list[Path] = field(default_factory=list)

    def add_before(self, candidate: Path) -> None:
        if self.before is None:
            self.before = candidate
            return
        self.before_duplicates.append(candidate)

    def add_after(self, candidate: Path) -> None:
        if self.after is None:
            self.after = candidate
            return
        self.after_duplicates.append(candidate)


class PairedImageDataset(
    Dataset[tuple["torch.Tensor | Image.SimpleImage", "torch.Tensor | Image.SimpleImage"]]
):
    """Dataset exposing image pairs stored as ``*_before``/``*_after`` files."""

    __slots__ = ("directory", "before_transform", "after_transform", "_pairs")

    def __init__(
        self,
        directory: Path,
        *,
        before_transform: Transform | None = None,
        after_transform: Transform | None = None,
    ) -> None:
        if not directory.exists():
            raise FileNotFoundError(f"Dataset directory '{directory}' does not exist")

        directory = directory.resolve()
        self.directory = directory
        self.before_transform = before_transform
        self.after_transform = after_transform

        self._pairs: tuple[_ImagePair, ...] = tuple(self._discover_pairs(directory))

    def __len__(self) -> int:
        return len(self._pairs)

    def __getitem__(
        self, idx: int
    ) -> tuple["torch.Tensor | Image.SimpleImage", "torch.Tensor | Image.SimpleImage"]:
        before_image_path = self._pairs[idx].before
        after_image_path = self._pairs[idx].after

        if not before_image_path.exists():  # pragma: no cover - defensive filesystem guard
            raise FileNotFoundError(f"Before image '{before_image_path}' no longer exists")
        if not after_image_path.exists():  # pragma: no cover - defensive filesystem guard
            raise FileNotFoundError(f"After image '{after_image_path}' no longer exists")

        with Image.open(before_image_path) as before_image:
            before_rgb = before_image.convert("RGB")
        with Image.open(after_image_path) as after_image:
            after_rgb = after_image.convert("RGB")

        if self.before_transform:
            before_result = self.before_transform(before_rgb)
        else:
            before_result = before_rgb

        if self.after_transform:
            after_result = self.after_transform(after_rgb)
        else:
            after_result = after_rgb

        return before_result, after_result

    @staticmethod
    def _discover_pairs(directory: Path) -> list[_ImagePair]:
        files = [path for path in sorted(directory.iterdir()) if path.is_file()]
        if not files:
            raise FileNotFoundError(f"Dataset directory '{directory}' contains no files")

        buckets: dict[str, _PairAccumulator] = {}
        for path in files:
            stem = path.stem
            if stem.endswith("_before"):
                base = stem[: -len("_before")]
                bucket = buckets.setdefault(base, _PairAccumulator())
                bucket.add_before(path)
            elif stem.endswith("_after"):
                base = stem[: -len("_after")]
                bucket = buckets.setdefault(base, _PairAccumulator())
                bucket.add_after(path)

        if not buckets:
            raise FileNotFoundError(
                f"Dataset directory '{directory}' does not contain any '_before'/'_after' pairs"
            )

        duplicate_before = [
            candidate.before_duplicates
            for candidate in buckets.values()
            if candidate.before_duplicates
        ]
        if duplicate_before:
            duplicates = ", ".join(
                sorted(path.name for paths in duplicate_before for path in paths)
            )
            raise FileNotFoundError(
                f"Multiple '_before' files refer to the same sample in '{directory}': {duplicates}"
            )

        duplicate_after = [
            candidate.after_duplicates
            for candidate in buckets.values()
            if candidate.after_duplicates
        ]
        if duplicate_after:
            duplicates = ", ".join(sorted(path.name for paths in duplicate_after for path in paths))
            raise FileNotFoundError(
                f"Multiple '_after' files refer to the same sample in '{directory}': {duplicates}"
            )

        missing_after = []
        orphan_after = []
        resolved_pairs: list[_ImagePair] = []
        for base, candidate in sorted(buckets.items()):
            if candidate.before:
                if not candidate.after:
                    before_path = candidate.before
                    suffix = before_path.suffix or ""
                    missing_after.append(f"{base}_after{suffix}")
                    continue
                resolved_pairs.append(
                    _ImagePair(
                        before=candidate.before,
                        after=candidate.after,
                    )
                )
            elif candidate.after:
                orphan_after.append(candidate.after)

        if missing_after:
            missing = ", ".join(sorted(missing_after))
            raise FileNotFoundError(
                f"Missing matching '_after' files for dataset '{directory}': {missing}"
            )

        if orphan_after:
            missing = ", ".join(sorted(path.name for path in orphan_after))
            raise FileNotFoundError(
                f"Missing matching '_before' files for dataset '{directory}': {missing}"
            )

        if not resolved_pairs:
            raise FileNotFoundError(
                f"Dataset directory '{directory}' does not contain any '_before'/'_after' pairs"
            )

        return resolved_pairs

    @property
    def pairs(self) -> tuple[tuple[str, str], ...]:
        """Return discovered file name pairs for inspection and testing."""

        return tuple((pair.before.name, pair.after.name) for pair in self._pairs)

    @property
    def path_pairs(self) -> tuple[tuple[Path, Path], ...]:
        """Return the fully-qualified before/after paths for advanced diagnostics."""

        return tuple((pair.before, pair.after) for pair in self._pairs)
