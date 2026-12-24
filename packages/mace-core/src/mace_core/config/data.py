"""The ``data`` section of a training run: where each head's structures come
from, and how its files are read and split."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import AfterValidator, Field, model_validator

from mace_core.config.base import ConfigSection
from mace_core.data.backend import ReadOptions
from mace_core.data.keys import (
    KeySpecification,
    check_file_key,
    check_property_name,
)
from mace_core.heads import HeadName
from mace_core.neighbors.backends import SearchedNeighborListConfig

__all__ = [
    "DataConfig",
    "FileKeyOverrides",
    "HeadDataConfig",
    "ValidationConfig",
    "ValidationFile",
    "ValidationFraction",
    "head_key_specification",
]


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
