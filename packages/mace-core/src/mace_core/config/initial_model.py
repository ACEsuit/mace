"""The ``initial_model`` section of a training run: the model it starts from,
a new one or a checkpoint's.

A new model takes each head's isolated-atom energies from here. A checkpoint
holds its own, so a run that starts from one has no place to write others.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, FiniteFloat

from mace_core.config.base import ConfigSection
from mace_core.heads import HeadName
from mace_core.quantities import AtomicNumberKey

__all__ = [
    "CheckpointModel",
    "E0sAverage",
    "E0sConfig",
    "E0sTable",
    "InitialModelConfig",
    "NewModel",
]


class E0sTable(ConfigSection):
    """Isolated-atom energies written out, one per element, in eV.

    A head's table gives an energy for every element of the run, in any
    head's training or validation structures, since the model holds one table
    per head over all of them. Entries for elements the run does not hold are
    ignored.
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
    fails is an error naming the head, never an all-zero table.
    """

    kind: Literal["average"] = "average"


#: Where a head's isolated-atom energies come from.
E0sConfig = Annotated[E0sTable | E0sAverage, Field(discriminator="kind")]


class NewModel(ConfigSection):
    """Build a new model. Its learned weights are drawn, seeded by
    ``runtime.seed``, and its constants are measured over the run's data.

    Attributes:
        e0s: Where each head's isolated-atom energies come from, one entry
            for every head of ``data.heads``.
    """

    kind: Literal["new"] = "new"
    e0s: dict[HeadName, E0sConfig]


class CheckpointModel(ConfigSection):
    """Load the model a checkpoint holds, its constants included.

    The checkpoint's model section must be this run's: a checkpoint loads
    into the architecture it was saved with.
    """

    kind: Literal["checkpoint"] = "checkpoint"
    path: Path


#: The model a run starts from. Not part of the ``model`` section, which
#: describes the architecture and is what a checkpoint records.
InitialModelConfig = Annotated[NewModel | CheckpointModel, Field(discriminator="kind")]
