"""The ``data`` section of a training run: where each head's structures come
from, how they are split, and where its isolated-atom energies come from."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, FiniteFloat

from mace_core.config.base import ConfigSection
from mace_core.heads import HeadName
from mace_core.neighbors.backends import SearchedNeighborListConfig
from mace_core.quantities import AtomicNumberKey

__all__ = [
    "DataConfig",
    "E0sAverage",
    "E0sConfig",
    "E0sTable",
    "HeadDataConfig",
    "ValidationConfig",
    "ValidationFile",
    "ValidationFraction",
]


class E0sTable(ConfigSection):
    """Isolated-atom energies written out, one per element, in eV.

    A head's table gives an energy for every element of the run, in any
    head's training or validation structures, since the model holds one table
    per head over all of them. Entries for elements the run does not hold are ignored.
    A run from a checkpoint keeps the checkpoint's energies, and a table that
    differs from them is an error.
    """

    kind: Literal["table"] = "table"
    values: dict[AtomicNumberKey, FiniteFloat] = Field(min_length=1)


class E0sAverage(ConfigSection):
    """Isolated-atom energies fitted by least squares to the head's training
    energies.

    The fit gives an energy for every element of the run, in any head's
    training or validation structures, so each of them must be in the head's
    energy-labelled training structures; an element that is not is an error,
    never a zero. Compositions that leave an energy undetermined give the
    minimum-norm solution and a logged warning. A run from a checkpoint fits
    nothing and keeps the checkpoint's energies.
    """

    kind: Literal["average"] = "average"


#: Where a head's isolated-atom energies come from.
E0sConfig = Annotated[E0sTable | E0sAverage, Field(discriminator="kind")]


class ValidationFraction(ConfigSection):
    """Hold out a random fraction of the training file, seeded by the run."""

    kind: Literal["fraction"] = "fraction"
    fraction: float = Field(default=0.1, gt=0, lt=1)


class ValidationFile(ConfigSection):
    """Validate on a file of its own; the whole training file trains."""

    kind: Literal["file"] = "file"
    path: str = Field(min_length=1)


#: Where a head's validation structures come from.
ValidationConfig = Annotated[
    ValidationFraction | ValidationFile, Field(discriminator="kind")
]


class HeadDataConfig(ConfigSection):
    """One head's data."""

    train_file: str = Field(min_length=1)
    validation: ValidationConfig = ValidationFraction()
    e0s: E0sConfig


class DataConfig(ConfigSection):
    """Every head's data, and the neighbour list the graphs are built with.

    ``heads`` is where a training run declares its heads, each once. Its order
    is the model's head order.

    ``neighbor_list`` left as ``None`` takes the framework's default backend.
    """

    heads: dict[HeadName, HeadDataConfig] = Field(min_length=1)
    neighbor_list: SearchedNeighborListConfig | None = None
