"""The ``loss`` section of a training run."""

from __future__ import annotations

from pydantic import Field

from mace_core.config.base import ConfigSection, PositiveFiniteFloat

__all__ = ["LossConfig"]


class LossConfig(ConfigSection):
    """What the loss fits, and how much each term counts.

    Attributes:
        weights: One weight per fitted quantity, keyed by the name the model's
            observable catalogue gives it: an observable (``energy``) or a
            derivative (``forces``). A quantity without a weight is not fitted.
    """

    weights: dict[str, PositiveFiniteFloat] = Field(min_length=1)
