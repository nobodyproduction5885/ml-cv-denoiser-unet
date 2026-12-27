"""Dataset summarisation helpers used by the CLI and health tooling."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Iterable, Sequence

from denoisy_image.domain.config import Config
from denoisy_image.domain.interfaces import (
    DatasetSplitSummary,
    DatasetSummary,
    DatasetSummaryService,
)
from denoisy_image.observability.logging import get_logger

from .paired_image_dataset import PairedImageDataset


@dataclass(slots=True)
class _SplitInspection:
    """Internal structure holding inspection results before freezing them."""

    name: str
    dataset: PairedImageDataset

    @property
    def directory(self) -> Path:  # pragma: no cover - simple proxy
        return self.dataset.directory


def _infer_shape(sample: object) -> tuple[int, int] | None:
    if sample is None:
        return None
    size = getattr(sample, "size", None)
    if callable(size):
        resolved = size()
    elif size is not None:
        resolved = size
    else:
        shape = getattr(sample, "shape", None)
        if shape is None:
            return None
        if len(shape) < 2:
            return None
        height, width = int(shape[-2]), int(shape[-1])
        return (width, height)
    if isinstance(resolved, Iterable):
        resolved = tuple(int(value) for value in resolved)
        if len(resolved) >= 2:
            return (resolved[0], resolved[1])
    return None


class FilesystemDatasetSummaryService(DatasetSummaryService):
    """Create dataset summaries by inspecting the configured directories."""

    def __init__(self) -> None:
        self._logger = get_logger("dataset_summary")

    def summarize(self, config: Config) -> DatasetSummary:  # noqa: D401 - protocol docs
        data_dirs = config.directories.data
        inspections = (
            _SplitInspection("train", PairedImageDataset(data_dirs.train)),
            _SplitInspection("val", PairedImageDataset(data_dirs.val)),
            _SplitInspection("test", PairedImageDataset(data_dirs.test)),
        )

        summaries: list[DatasetSplitSummary] = []
        for inspection in inspections:
            dataset = inspection.dataset
            sample_shape = None
            if len(dataset) > 0:
                try:
                    before, _ = dataset[0]
                except Exception as exc:  # pragma: no cover - defensive guard
                    self._logger.warning(
                        "Failed to inspect dataset sample",
                        extra={
                            "split": inspection.name,
                            "directory": str(dataset.directory),
                            "error": repr(exc),
                        },
                    )
                else:
                    sample_shape = _infer_shape(before)

            raw_examples = getattr(dataset, "pairs", ())
            if isinstance(raw_examples, Sequence):
                examples = tuple(raw_examples[:5])
            else:
                examples = tuple(islice(raw_examples, 5))
            summaries.append(
                DatasetSplitSummary(
                    name=inspection.name,
                    directory=dataset.directory,
                    total_pairs=len(dataset),
                    sample_shape=sample_shape,
                    examples=examples,
                )
            )
            self._logger.debug(
                "Inspected dataset split",
                extra={
                    "split": inspection.name,
                    "directory": str(dataset.directory),
                    "pairs": len(dataset),
                },
            )

        total_pairs = sum(summary.total_pairs for summary in summaries)
        return DatasetSummary(splits=tuple(summaries), total_pairs=total_pairs)


__all__ = ["FilesystemDatasetSummaryService"]
