"""Head names, and the values a model holds per head once they are resolved.

A head is one level of theory a model is fitted to. Its name keys every
per-head setting and value, so it lives here, where the configuration, the
data layer and the output layer can all read it without importing each other.

The isolated-atom energies, the scale and the shift of each head are resolved
to numbers once, before the model is built, and the model reads these records
and parses nothing. They import nothing beyond pydantic, so the model's energy
head reads them without loading the data layer and its file parsers.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    PositiveInt,
    StringConstraints,
    model_validator,
)

__all__ = [
    "DEFAULT_HEAD",
    "E0Source",
    "HeadName",
    "ResolvedE0s",
    "ResolvedScaleShift",
]

#: The head of a model fitted to one level of theory.
DEFAULT_HEAD = "Default"

#: A head name: at least one character that is not whitespace.
HeadName = Annotated[str, StringConstraints(pattern=r"\S")]

#: Where a head's values came from: a table written in the configuration, the
#: isolated-atom structures of its training data, a least-squares fit to its
#: training energies, a foundation model's own table, or a foundation model's
#: table corrected against the head's data.
E0Source = Literal["table", "isolated_atoms", "average", "foundation", "estimated"]

_Scale = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class ResolvedE0s(BaseModel):
    """One isolated-atom energy per head and element, in eV.

    Attributes:
        values: ``head -> atomic number -> energy``. Plain floats, which are
            float64 whatever the model computes in.
        provenance: ``head -> where its values came from``, one entry per
            head of ``values``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    values: dict[HeadName, dict[PositiveInt, FiniteFloat]] = Field(min_length=1)
    provenance: dict[HeadName, E0Source]

    @model_validator(mode="after")
    def _one_provenance_per_head(self) -> ResolvedE0s:
        if set(self.provenance) != set(self.values):
            raise ValueError(
                f"provenance covers the heads {sorted(self.provenance)} and values "
                f"covers {sorted(self.values)}; every head has exactly one."
            )
        return self

    def to_array(
        self, heads: Sequence[str], atomic_numbers: Sequence[int]
    ) -> list[list[float]]:
        """The ``[n_heads, n_elements]`` table, rows and columns in the given
        orders.

        A nested list, since this package holds no array library; the caller
        makes it a tensor.

        Raises:
            KeyError: If a head or an element has no energy. A zero in its
                place would shift every energy by a constant per atom of that
                element, which trains as a bad fit rather than failing.
        """
        table = []
        for head in heads:
            if head not in self.values:
                raise KeyError(
                    f"head {head!r} has no isolated-atom energies; the heads "
                    f"that have them are {sorted(self.values)}."
                )
            row = self.values[head]
            missing = [z for z in atomic_numbers if z not in row]
            if missing:
                raise KeyError(
                    f"head {head!r} has no isolated-atom energy for the atomic "
                    f"number(s) {missing}; it covers {sorted(row)}."
                )
            table.append([row[z] for z in atomic_numbers])
        return table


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
