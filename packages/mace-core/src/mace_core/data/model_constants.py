"""The constants of a model: what it holds that is neither learned nor
configured, as one record.

The data stage makes the record from a run's training data, and the model
builder takes every such value from here and nowhere else. A saved model holds
them in its state.
It is serialisable, so a run can record what its model was built from.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from mace_core.data.e0s import ResolvedE0s
from mace_core.data.scale_shift import ResolvedScaleShift
from mace_core.heads import HeadName
from mace_core.quantities import AtomicNumber

__all__ = [
    "InputStandardization",
    "ModelConstants",
]


class InputStandardization(BaseModel):
    """What a standardized embedding feature subtracts from its input and
    divides it by: the input's mean and standard deviation over the training
    data."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mean: FiniteFloat
    std: Annotated[float, Field(ge=0, allow_inf_nan=False)]


class ModelConstants(BaseModel):
    """Every value a model holds that its training data decided.

    Attributes:
        elements: The atomic numbers the model covers. A set: the element
            embedding orders its table, ascending, so one set gives one
            table.
        avg_num_neighbors: The average neighbour count over every head's
            training structures, which a block without a learned density
            divides its messages by.
        e0s: Each head's isolated-atom energies, one for every element.
        scale_shift: Each head's scale and shift, in the model's head order.
        input_standardization: The mean and standard deviation of each input
            the model standardizes, by input name.

    Raises:
        ValueError: naming the heads or the elements, if the scale and shift
            and the E0s name different heads, or a head's E0s leave out an
            element.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    elements: frozenset[AtomicNumber] = Field(min_length=1)
    avg_num_neighbors: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    e0s: ResolvedE0s
    scale_shift: ResolvedScaleShift
    input_standardization: dict[str, InputStandardization] = Field(default_factory=dict)

    @property
    def heads(self) -> tuple[HeadName, ...]:
        """The head names, in the order a graph's ``head`` index counts."""
        return self.scale_shift.heads

    @model_validator(mode="after")
    def _scale_shift_and_e0s_name_the_same_heads(self) -> ModelConstants:
        if set(self.scale_shift.heads) != set(self.e0s.values):
            raise ValueError(
                f"the scale and shift are for the heads "
                f"{sorted(self.scale_shift.heads)} and the isolated-atom "
                f"energies are resolved for {sorted(self.e0s.values)}; every "
                f"head has both."
            )
        return self

    @model_validator(mode="after")
    def _every_head_has_an_energy_per_element(self) -> ModelConstants:
        for head, energies in self.e0s.values.items():
            missing_elements = sorted(self.elements - set(energies))
            if missing_elements:
                raise ValueError(
                    f"head {head!r} has no isolated-atom energy for the elements "
                    f"{missing_elements}, which the model covers."
                )
        return self
