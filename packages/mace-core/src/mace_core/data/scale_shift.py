"""Each head's scale and shift, from its configured methods and its measured
statistics.

A head's :class:`~mace_core.config.model.ScaleShiftConfig` names the methods,
and :func:`resolve_scale_shift` turns every head's into two numbers before the
model is built.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from mace_core.config.base import PositiveFiniteFloat
from mace_core.heads import HeadName

if TYPE_CHECKING:
    from mace_core.config.model import ScaleShiftConfig
    from mace_core.data.statistics import DatasetStatistics

logger = logging.getLogger(__name__)

__all__ = ["ResolvedScaleShift", "resolve_scale_shift"]

#: A scale: greater than zero and finite.
_Scale = PositiveFiniteFloat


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

    def in_order(self, heads: Sequence[HeadName]) -> ResolvedScaleShift:
        """The same values with their heads in the order of ``heads``.

        Raises:
            ValueError: If ``heads`` names other heads than these.
        """
        if sorted(heads) != sorted(self.heads):
            raise ValueError(
                f"the scale and shift are for the heads {list(self.heads)}, "
                f"and the model's are {list(heads)}."
            )
        position = {head: index for index, head in enumerate(self.heads)}
        return ResolvedScaleShift(
            heads=tuple(heads),
            scale=tuple(self.scale[position[head]] for head in heads),
            shift=tuple(self.shift[position[head]] for head in heads),
        )


#: The statistic each method is taken from, by its name on
#: :class:`~mace_core.data.statistics.DatasetStatistics`. ``None`` is a scale
#: of one or a shift of zero.
_STATISTIC_OF: dict[str, str | None] = {
    "std": "energy_std",
    "rms_forces": "rms_forces",
    "rms_dipoles": "rms_dipoles",
    "mean": "energy_mean",
    "none": None,
}


def resolve_scale_shift(
    configs: Mapping[str, ScaleShiftConfig],
    statistics: Mapping[str, DatasetStatistics],
) -> ResolvedScaleShift:
    """Every head's scale and shift, in the head order of ``configs``.

    Args:
        configs: Each head's methods, as ``ModelConfig.scale_shift`` holds
            them. Its order is the head order of the result.
        statistics: Each head's measured statistics, for the same heads.

    A zero scale becomes one, with a warning: a set whose spread is zero gives
    nothing to scale by, and dividing the targets by it would not be a model.

    Raises:
        ValueError: If ``statistics`` covers other heads than ``configs``, or
            if a head's method needs a statistic its data does not give, which
            is what a head without the matching labels measures.
    """
    if set(statistics) != set(configs):
        raise ValueError(
            f"scale_shift names the heads {sorted(configs)} and the statistics "
            f"cover {sorted(statistics)}; every head has exactly one of each."
        )
    scales, shifts = [], []
    for head, config in configs.items():
        measured = statistics[head]
        scale_statistic = _STATISTIC_OF[config.scale]
        shift_statistic = _STATISTIC_OF[config.shift]
        needed = [name for name in (scale_statistic, shift_statistic) if name]
        missing = [name for name in needed if getattr(measured, name) is None]
        if missing:
            raise ValueError(
                f"head {head!r}: scale {config.scale!r} and shift "
                f"{config.shift!r} need {missing}, which its data did not "
                f"provide: the labels are missing, or a spread was asked of "
                f"fewer than two labelled structures. Label the data, or "
                f"choose methods it can provide."
            )
        scale = 1.0
        if scale_statistic is not None:
            scale = float(getattr(measured, scale_statistic))
        if scale == 0.0:
            logger.warning(
                "head %r: scale %r measured zero; using a scale of one.",
                head,
                config.scale,
            )
            scale = 1.0
        shift = 0.0
        if shift_statistic is not None:
            shift = float(getattr(measured, shift_statistic))
        scales.append(scale)
        shifts.append(shift)
    return ResolvedScaleShift(heads=tuple(configs), scale=scales, shift=shifts)
