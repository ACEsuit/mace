"""The optimizer a training run steps its model with."""

from __future__ import annotations

import torch
from mace_core.config import OptimizerConfig

__all__ = ["adam_optimizer"]


def adam_optimizer(model: torch.nn.Module, config: OptimizerConfig) -> torch.optim.Adam:
    """Adam over every parameter of ``model``, as ``config`` sets it.

    Every parameter is in one group, at one learning rate and with no weight
    decay.
    """
    return torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        betas=config.betas,
        amsgrad=config.amsgrad,
    )
