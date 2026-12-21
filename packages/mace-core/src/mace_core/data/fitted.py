"""What a model takes from its training data, as one record.

The data stage makes it once per run, and the model builder reads every value
it builds from the data here and nowhere else. It is serialisable, so a run
can record what its model was built from.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mace_core.data.e0s import ResolvedE0s
from mace_core.data.statistics import DatasetStatistics, InputMoments
from mace_core.heads import HeadName
from mace_core.quantities import AtomicNumber

__all__ = ["FittedValues"]


class FittedValues(BaseModel):
    """Every value a model is built from that its training data decides.

    Attributes:
        elements: The atomic numbers the model covers. A set: the element
            embedding orders its table, ascending, so one set gives one
            table.
        statistics: Each head's statistics over its training structures.
        e0s: Each head's isolated-atom energies, one for every element.
        input_moments: The moments over every head's training structures of
            each input the model standardizes, by input name.

    Raises:
        ValueError: naming the head and the elements, if the statistics and
            the E0s name different heads, a head's E0s leave out an element,
            or a head's statistics were measured against other isolated-atom
            energies than its E0s.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, ser_json_inf_nan="constants")

    elements: frozenset[AtomicNumber] = Field(min_length=1)
    statistics: dict[HeadName, DatasetStatistics] = Field(min_length=1)
    e0s: ResolvedE0s
    input_moments: dict[str, InputMoments] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _statistics_and_e0s_name_the_same_heads(self) -> FittedValues:
        if set(self.statistics) != set(self.e0s.values):
            raise ValueError(
                f"the statistics are measured for the heads "
                f"{sorted(self.statistics)} and the isolated-atom energies are "
                f"resolved for {sorted(self.e0s.values)}; every head has both."
            )
        return self

    @model_validator(mode="after")
    def _every_head_has_an_energy_per_element(self) -> FittedValues:
        for head, energies in self.e0s.values.items():
            missing_elements = sorted(self.elements - set(energies))
            if missing_elements:
                raise ValueError(
                    f"head {head!r} has no isolated-atom energy for the elements "
                    f"{missing_elements}, which the model covers."
                )
        return self

    @model_validator(mode="after")
    def _statistics_are_measured_against_the_e0s(self) -> FittedValues:
        """The statistics may record fewer elements than the E0s, as a
        prepared dataset records its own, but no other energy."""
        for head, statistics in self.statistics.items():
            energies = self.e0s.values[head]
            differing_elements = sorted(
                z
                for z, energy in statistics.atomic_energies.items()
                if energies.get(z) != energy
            )
            if differing_elements:
                raise ValueError(
                    f"head {head!r}: its statistics were measured against other "
                    f"isolated-atom energies than its E0s for the elements "
                    f"{differing_elements}, so its scale and shift would belong "
                    f"to other energies."
                )
        return self
