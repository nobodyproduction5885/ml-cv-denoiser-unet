# ./tests/test_gpu.py
from __future__ import annotations

import torch


def test_tensor_addition_runs_on_cpu() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.tensor([1.0, 2.0, 3.0]).to(device)
    y = torch.tensor([4.0, 5.0, 6.0]).to(device)
    z = x + y

    assert torch.allclose(z.cpu(), torch.tensor([5.0, 7.0, 9.0]))
