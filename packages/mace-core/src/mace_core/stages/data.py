"""The data stage of a training run: what the model is built from.

It builds no graphs. It opens each head's files, splits them (writing the
validation indices to the work directory), resolves the isolated-atom
energies once and measures each head's statistics over its training
structures. The loaders are the training loop's, since their layout comes
from the built model.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import assert_never

from mace_core.config.data import HeadDataConfig, ValidationFile, ValidationFraction
from mace_core.config.training import TrainingConfig
from mace_core.data.keys import KeySpecification
from mace_core.data.model_constants import InputStandardization, ModelConstants
from mace_core.data.registry import open_dataset
from mace_core.data.scale_shift import resolve_scale_shift
from mace_core.data.splitting import HeadSplit, random_train_valid_split
from mace_core.data.statistics import (
    InputMoments,
    collect_atomic_numbers,
    compute_statistics,
    joint_avg_num_neighbors,
    joint_input_moments,
    measure_input_moments,
)
from mace_core.neighbors import NeighborListBackend
from mace_core.stages.e0_resolution import (
    HeadE0Inputs,
    model_elements,
    resolve_e0s,
)

__all__ = ["DataBundle", "HeadData", "load_data_bundle"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True, eq=False)
class HeadData:
    """One head's structures, split into its training and validation
    structures."""

    name: str
    split: HeadSplit


@dataclass(frozen=True, eq=False)
class DataBundle:
    """What the data stage hands to the model stage and the training loop.

    Attributes:
        heads: One entry per head, in the order the config declares them.
        constants: What the model is built from: its elements (every element
            in any head's structures, training and validation alike, as legacy
            builds its element table), the average neighbour count, each
            head's isolated-atom energies, scale and shift, and the mean and
            standard deviation of each input the model standardizes, all
            measured over the training structures.
        neighbor_backend: The neighbour-list backend the statistics were
            measured with, which the loaders build their graphs with too.
    """

    heads: tuple[HeadData, ...]
    constants: ModelConstants
    neighbor_backend: NeighborListBackend

    def __post_init__(self) -> None:
        object.__setattr__(self, "heads", tuple(self.heads))


def load_data_bundle(
    config: TrainingConfig, *, neighbor_backend: NeighborListBackend
) -> DataBundle:
    """Read, split and measure every head's structures.

    Args:
        config: The run's config. Its ``data`` section says where each head's
            structures are, ``runtime`` seeds the split and names the
            directory the split's indices are written to, and ``model`` gives
            the cutoff and the inputs to standardize.
        neighbor_backend: The neighbour-list backend the framework resolved
            for the run.

    Raises:
        OSError: if the work directory cannot be created, before anything is
            read.
        DataBackendError: naming the structure, if one cannot be read.
        ValueError: if the isolated-atom energies cannot be resolved, or a
            standardized input is carried by no training structure.
    """
    config.runtime.work_dir.mkdir(parents=True, exist_ok=True)
    key_spec = config.key_specification()
    heads = tuple(
        HeadData(head, _split(head, f"head{position}", head_config, config, key_spec))
        for position, (head, head_config) in enumerate(config.data.heads.items())
    )
    e0_inputs = {
        head_data.name: HeadE0Inputs(
            e0s_config=config.data.heads[head_data.name].e0s,
            split=head_data.split,
            elements=_elements(head_data.split),
        )
        for head_data in heads
    }
    e0s = resolve_e0s(e0_inputs)
    for head_data in heads:
        logger.info(
            "Head %r: isolated-atom energies of %d elements from %s",
            head_data.name,
            len(e0s.values[head_data.name]),
            e0s.provenance[head_data.name],
        )
    statistics = {
        head_data.name: compute_statistics(
            head_data.split.train_backend,
            head_data.split.train_indices,
            cutoff=config.model.r_max,
            atomic_energies=e0s.values[head_data.name],
            e0_source=e0s.provenance[head_data.name],
            neighbor_backend=neighbor_backend,
        )
        for head_data in heads
    }
    return DataBundle(
        heads=heads,
        constants=ModelConstants(
            elements=model_elements(e0_inputs),
            avg_num_neighbors=joint_avg_num_neighbors(list(statistics.values())),
            e0s=e0s,
            scale_shift=resolve_scale_shift(config.model.scale_shift, statistics),
            input_standardization={
                name: InputStandardization(mean=moments.mean, std=moments.std)
                for name, moments in _input_moments(config, heads).items()
            },
        ),
        neighbor_backend=neighbor_backend,
    )


def _split(
    head: str,
    index_prefix: str,
    head_config: HeadDataConfig,
    config: TrainingConfig,
    key_spec: KeySpecification,
) -> HeadSplit:
    """Open one head's files and split its structures."""
    train_backend = open_dataset(head_config.train_file, key_spec=key_spec, head=head)
    validation = head_config.validation
    match validation:
        case ValidationFile():
            valid_backend = open_dataset(validation.path, key_spec=key_spec, head=head)
            return HeadSplit(
                train_backend,
                range(len(train_backend)),
                valid_backend,
                range(len(valid_backend)),
            )
        case ValidationFraction():
            train_indices, valid_indices = random_train_valid_split(
                range(len(train_backend)),
                validation.fraction,
                config.runtime.seed,
                config.runtime.work_dir,
                prefix=index_prefix,
            )
            return HeadSplit(train_backend, train_indices, train_backend, valid_indices)
        case _:
            assert_never(validation)


def _elements(split: HeadSplit) -> frozenset[int]:
    """Every element of a head's training and validation structures."""
    return frozenset(
        collect_atomic_numbers(split.train_backend, split.train_indices)
    ) | frozenset(collect_atomic_numbers(split.valid_backend, split.valid_indices))


def _input_moments(
    config: TrainingConfig, heads: tuple[HeadData, ...]
) -> dict[str, InputMoments]:
    """The moments of each standardized input over every head's training
    structures.

    Raises:
        ValueError: if no training structure of any head carries one. A head
            that lacks an input another head carries is valid: inputs have an
            absent value.
    """
    standardized_input_names = config.model.standardized_inputs()
    if not standardized_input_names:
        return {}
    input_moments = joint_input_moments(
        [
            measure_input_moments(
                head_data.split.train_backend,
                head_data.split.train_indices,
                names=standardized_input_names,
            )
            for head_data in heads
        ]
    )
    unmeasured_names = [
        name for name in standardized_input_names if name not in input_moments
    ]
    if unmeasured_names:
        raise ValueError(
            f"model.embedding_features standardizes {unmeasured_names}, and no "
            f"training structure of any head carries it."
        )
    return input_moments
