from __future__ import annotations

import random
from types import SimpleNamespace

import pytest
import torch

from denoisy_image.domain.config import ReproducibilityConfig
from denoisy_image.infrastructure.reproducibility import TorchReproducibilityService

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy optional
    np = None  # type: ignore[assignment]


@pytest.fixture()
def restore_rng_state():
    if np is None:
        pytest.skip("NumPy is required for this test")
    random_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        yield
    finally:
        random.setstate(random_state)
        np.random.set_state(numpy_state)


def test_reproducibility_seeds_python_and_numpy(restore_rng_state) -> None:
    assert np is not None
    config = ReproducibilityConfig(
        seed=123,
        enable_deterministic_algorithms=False,
        enforce_cudnn_determinism=False,
    )
    service = TorchReproducibilityService()

    service.configure(config)
    python_first = [random.random() for _ in range(3)]
    numpy_first = np.random.rand(3)

    service.configure(config)
    python_second = [random.random() for _ in range(3)]
    numpy_second = np.random.rand(3)

    assert python_first == python_second
    assert np.allclose(numpy_first, numpy_second)


def test_reproducibility_invokes_optional_torch_hooks(monkeypatch, restore_rng_state) -> None:
    assert np is not None
    manual_seed_calls: list[int] = []
    monkeypatch.setattr(torch, "manual_seed", manual_seed_calls.append, raising=False)

    cuda_namespace = SimpleNamespace()
    monkeypatch.setattr(torch, "cuda", cuda_namespace, raising=False)
    monkeypatch.setattr(cuda_namespace, "is_available", lambda: True, raising=False)
    cuda_seed_calls: list[int] = []
    monkeypatch.setattr(cuda_namespace, "manual_seed_all", cuda_seed_calls.append, raising=False)

    deterministic_calls: list[bool] = []
    monkeypatch.setattr(
        torch, "use_deterministic_algorithms", deterministic_calls.append, raising=False
    )

    cudnn_namespace = SimpleNamespace(benchmark=True, deterministic=False)
    monkeypatch.setattr(torch, "backends", SimpleNamespace(cudnn=cudnn_namespace), raising=False)

    config = ReproducibilityConfig(
        seed=42,
        enable_deterministic_algorithms=True,
        enforce_cudnn_determinism=True,
    )

    service = TorchReproducibilityService()
    service.configure(config)

    assert manual_seed_calls == [42]
    assert cuda_seed_calls == [42]
    assert deterministic_calls == [True]
    assert cudnn_namespace.deterministic is True
    assert cudnn_namespace.benchmark is False


def test_reproducibility_gracefully_handles_absent_numpy(monkeypatch) -> None:
    monkeypatch.setattr("denoisy_image.infrastructure.reproducibility.np", None, raising=False)

    config = ReproducibilityConfig(
        seed=55,
        enable_deterministic_algorithms=False,
        enforce_cudnn_determinism=False,
    )

    service = TorchReproducibilityService()
    state = random.getstate()
    try:
        service.configure(config)
    finally:
        random.setstate(state)
