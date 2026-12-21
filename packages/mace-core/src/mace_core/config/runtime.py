"""The ``runtime`` section of a training run: where it writes, what it runs on,
what it is seeded with and how much it logs."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, NonNegativeInt

from mace_core.config.base import ConfigSection
from mace_core.kernels.precision import ModelPrecision

__all__ = ["RuntimeConfig"]


class RuntimeConfig(ConfigSection):
    """How a training run is executed.

    Attributes:
        work_dir: Where the run writes its split indices and its checkpoint.
            Created when the run starts.
        seed: Seeds the split, the initial weights and the batch order.
        device: The device the model trains on, a name the framework
            resolves.
        precision: The dtype the model computes in, and the batches' floats.
        backend: The kernel backend's registered name.
        log_level: The lowest level of the records the run logs.
    """

    work_dir: Path
    seed: NonNegativeInt = 123
    device: str = Field(default="cpu", min_length=1)
    precision: ModelPrecision = "float64"
    backend: str = Field(default="reference", min_length=1)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
