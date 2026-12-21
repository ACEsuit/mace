"""The ``data`` section of a training run: where each head's structures come
from, how its files are read and split, and where its isolated-atom energies
come from."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import AfterValidator, Field, FiniteFloat, model_validator

from mace_core.config.base import ConfigSection
from mace_core.data.backend import ReadOptions
from mace_core.data.keys import (
    KeySpecification,
    check_file_key,
    check_property_name,
)
from mace_core.heads import HeadName
from mace_core.neighbors.backends import SearchedNeighborListConfig
from mace_core.quantities import AtomicNumberKey

__all__ = [
    "DataConfig",
    "E0sAverage",
    "E0sConfig",
    "E0sTable",
    "FileKeyOverrides",
    "HeadDataConfig",
    "ValidationConfig",
    "ValidationFile",
    "ValidationFraction",
    "head_key_specification",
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
    minimum-norm solution and a logged warning. A least-squares solve that
    fails is an error naming the head, never an all-zero table. A run from a
    checkpoint fits nothing and keeps the checkpoint's energies.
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


#: The file key each named property is read from: ``energy = "dft_energy"``
#: reads the energy from ``dft_energy``. Only the properties of the key table
#: can be named.
FileKeyOverrides = dict[
    Annotated[str, AfterValidator(check_property_name)],
    Annotated[str, AfterValidator(check_file_key)],
]


class HeadDataConfig(ConfigSection):
    """One head's data.

    Attributes:
        file_keys: File keys of this head's files, over the run-wide
            ``data.file_keys``.
        read_options: The options this head's files are parsed with, its
            validation file included.
    """

    train_file: str = Field(min_length=1)
    validation: ValidationConfig = ValidationFraction()
    e0s: E0sConfig
    file_keys: FileKeyOverrides = Field(default_factory=dict)
    read_options: ReadOptions = ReadOptions()


class DataConfig(ConfigSection):
    """Every head's data, and the neighbour list the graphs are built with.

    ``heads`` is where a training run declares its heads, each once. Its order
    is the model's head order.

    ``neighbor_list`` left as ``None`` takes the framework's default backend.

    ``file_keys`` gives the file keys every head's files are read with; a
    head's own ``file_keys`` take precedence over them.
    """

    heads: dict[HeadName, HeadDataConfig] = Field(min_length=1)
    neighbor_list: SearchedNeighborListConfig | None = None
    file_keys: FileKeyOverrides = Field(default_factory=dict)

    @model_validator(mode="after")
    def _each_head_reads_each_file_key_once(self) -> DataConfig:
        """Two properties read from one file key, once a head's file keys
        are merged over the run-wide ones, read one quantity twice."""
        for head in self.heads:
            try:
                head_key_specification(self, head)
            except ValueError as error:
                raise ValueError(f"the file keys of head {head!r}: {error}") from error
        return self


def head_key_specification(data: DataConfig, head: str) -> KeySpecification:
    """The file keys ``head``'s files are read with: the default keys, then
    ``data.file_keys``, then the head's own ``file_keys``.

    Raises:
        ValueError: if two properties of the head read one file key.
    """
    return KeySpecification.from_defaults().set_file_keys(
        {**data.file_keys, **data.heads[head].file_keys}
    )
