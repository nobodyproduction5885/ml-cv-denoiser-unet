"""Minimal DataLoader/Dataset implementations for the torch subset."""

from __future__ import annotations

import math
import random
from typing import Any, Callable, Generic, Iterator, List, TypeVar

T_co = TypeVar("T_co", covariant=True)
T = TypeVar("T")


class Dataset(Generic[T_co]):
    """Abstract base class for datasets."""

    def __len__(self) -> int:  # pragma: no cover - interface only
        raise NotImplementedError

    def __getitem__(self, index: int) -> T_co:  # pragma: no cover - interface only
        raise NotImplementedError


class DataLoader(Generic[T]):
    """Serial data loader supporting batching and deterministic shuffling."""

    def __init__(
        self,
        dataset: Dataset[T],
        batch_size: int = 1,
        shuffle: bool = False,
        *,
        pin_memory: bool = False,
        num_workers: int = 0,
        drop_last: bool = False,
        seed: int | None = None,
        collate_fn: Callable[[List[T]], T] | None = None,
    ) -> None:
        self.dataset = dataset
        self.batch_size = max(1, int(batch_size))
        self.shuffle = shuffle
        self.pin_memory = pin_memory
        self.num_workers = num_workers
        self.drop_last = drop_last
        self.seed = seed
        self._collate_fn = collate_fn

    def __iter__(self) -> Iterator[T]:
        indices: List[int] = list(range(len(self.dataset)))
        if self.shuffle:
            rng = random.Random(self.seed)
            rng.shuffle(indices)

        batch: List[T] = []
        for index in indices:
            batch.append(self.dataset[index])
            if len(batch) == self.batch_size:
                yield self._collate(batch)
                batch = []

        if batch and not self.drop_last:
            yield self._collate(batch)

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.dataset) // self.batch_size
        return math.ceil(len(self.dataset) / self.batch_size)

    def _collate(self, batch: List[T]) -> T:
        if self._collate_fn is not None:
            return self._collate_fn(batch)
        if len(batch) == 1:
            return batch[0]

        first = batch[0]
        if isinstance(first, tuple):
            items: List[Any] = []
            for group in zip(*batch):
                items.append(self._collate(list(group)))
            return tuple(items)  # type: ignore[return-value]

        if _looks_like_tensor(first):
            from .. import stack

            return stack(batch)  # type: ignore[arg-type]

        return batch  # type: ignore[return-value]


def _looks_like_tensor(value: Any) -> bool:
    return value.__class__.__name__ == "Tensor"


__all__ = ["DataLoader", "Dataset"]
