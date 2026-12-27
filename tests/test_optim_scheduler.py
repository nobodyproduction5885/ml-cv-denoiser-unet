from __future__ import annotations

from model_parts.unet import UNet
from utils.config_manager import load_config
from utils.optim_scheduler import setup_optimizer_scheduler


def test_reduce_lr_on_plateau_reduces_learning_rate() -> None:
    config = load_config("config/config.json")
    model = UNet()

    optimizer, scheduler = setup_optimizer_scheduler(model, config)
    initial_lr = optimizer.param_groups[0]["lr"]

    patience = config.scheduler.params.patience
    for _ in range(patience + 1):
        scheduler.step(0.1)

    reduced_lr = optimizer.param_groups[0]["lr"]
    assert reduced_lr == initial_lr * config.scheduler.params.factor
    assert scheduler.get_last_lr()[0] == reduced_lr
