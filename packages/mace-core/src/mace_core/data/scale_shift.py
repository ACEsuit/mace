"""Each head's scale and shift, once measured.

A head's :class:`~mace_core.config.model.ScaleShiftConfig` names the methods;
:func:`scale_and_shift` turns them into two numbers from the head's measured
statistics, before the model is built. :class:`ResolvedScaleShift` holds the
numbers of every head, in the order a graph's head index counts them, and is
what the model's energy head is built from.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Annotated

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from mace_core.data.statistics import DatasetStatistics
from mace_core.heads import HeadName

if TYPE_CHECKING:
    from mace_core.config.model import ScaleShiftConfig

logger = logging.getLogger(__name__)

__all__ = ["ResolvedScaleShift", "scale_and_shift"]

#: The statistic each method is taken from, by its name on
#: :class:`DatasetStatistics`; a method without one is a scale of one or a
#: shift of zero.
_STATISTIC_OF: dict[str, str] = {
    "std": "energy_std",
    "rms_forces": "rms_forces",
    "rms_dipoles": "rms_dipoles",
    "mean": "energy_mean",
}

_Scale = Annotated[float, Field(gt=0, allow_inf_nan=False)]


def scale_and_shift(
    config: ScaleShiftConfig, statistics: DatasetStatistics
) -> tuple[float, float]:
    """``(scale, shift)`` of one head, from its configured methods and its
    measured statistics.

    A zero scale becomes one, with a warning: a set whose spread is zero gives
    nothing to scale by, and dividing the targets by it would not be a model.

    Raises:
        ValueError: If a method needs a statistic the head's data does not
            give, which is what a head without the matching labels measures.
    """
    needed = [
        _STATISTIC_OF[method]
        for method in (config.scale, config.shift)
        if method in _STATISTIC_OF
    ]
    missing = [name for name in needed if getattr(statistics, name) is None]
    if missing:
        raise ValueError(
            f"scale_shift (scale {config.scale!r}, shift {config.shift!r}) needs "
            f"{missing}, which the head's data did not provide. Label the "
            f"data, or choose methods it can provide."
        )
    scale = 1.0
    if config.scale in _STATISTIC_OF:
        scale = float(getattr(statistics, _STATISTIC_OF[config.scale]))
    if scale == 0.0:
        logger.warning(
            "scale_shift scale %r measured zero; using a scale of one.", config.scale
        )
        scale = 1.0
    shift = 0.0
    if config.shift in _STATISTIC_OF:
        shift = float(getattr(statistics, _STATISTIC_OF[config.shift]))
    return scale, shift


class ResolvedScaleShift(BaseModel):
    """Every head's scale and shift.

    Attributes:
        heads: The head names, in the order a graph's ``head`` index counts
            them, each once.
        scale: One positive scale per head, in ``heads`` order. A head's
            interaction energy is multiplied by it.
        shift: One shift per head, in eV/atom.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    heads: tuple[HeadName, ...] = Field(min_length=1)
    scale: tuple[_Scale, ...]
    shift: tuple[FiniteFloat, ...]

    @model_validator(mode="after")
    def _one_value_per_head(self) -> ResolvedScaleShift:
        if len(set(self.heads)) != len(self.heads):
            raise ValueError(f"the heads {list(self.heads)} repeat a name.")
        for name, values in (("scale", self.scale), ("shift", self.shift)):
            if len(values) != len(self.heads):
                raise ValueError(
                    f"{name} has {len(values)} value(s) and there are "
                    f"{len(self.heads)} head(s), {list(self.heads)}; there is "
                    f"one per head."
                )
        return self
