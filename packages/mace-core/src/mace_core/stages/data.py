"""The data stage of a training run: each head's structures, and the
constants of a new model measured over them.

:func:`load_data_bundle` opens each head's files and splits them, writing the
validation indices to the work directory. :func:`measure_constants` resolves
the isolated-atom energies and measures the statistics. Neither builds a
graph: the loaders are the training loop's, since their layout comes from the
built model.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import assert_never

from mace_core.config.data import (
    ValidationFile,
    ValidationFraction,
    head_key_specification,
)
from mace_core.config.initial_model import E0sConfig
from mace_core.config.model import ModelConfig
from mace_core.config.training import TrainingConfig
from mace_core.data.model_constants import InputStandardization, ModelConstants
from mace_core.data.registry import open_dataset
from mace_core.data.scale_shift import resolve_scale_shift
from mace_core.data.splitting import HeadSplit, random_train_valid_split
from mace_core.data.statistics import (
    InputMoments,
    collect_atomic_numbers,
    collect_labelled_names,
    compute_statistics,
    joint_avg_num_neighbors,
    joint_input_moments,
    measure_input_moments,
)
from mace_core.heads import HeadName
from mace_core.neighbors import NeighborListBackend
from mace_core.stages.e0_resolution import (
    HeadE0Inputs,
    resolve_e0s,
)

__all__ = ["DataBundle", "HeadData", "load_data_bundle", "measure_constants"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True, eq=False)
class HeadData:
    """One head's structures, split into its training and validation
    structures, and the elements either holds."""

    name: str
    split: HeadSplit
    elements: frozenset[int]


@dataclass(frozen=True, eq=False)
class DataBundle:
    """What the data stage hands to the model stage and the training loop.

    Attributes:
        heads: One entry per head, in the order the config declares them.
        neighbor_backend: The neighbour-list backend the statistics are
            measured with and the loaders build their graphs with.
    """

    heads: tuple[HeadData, ...]
    neighbor_backend: NeighborListBackend

    def __post_init__(self) -> None:
        object.__setattr__(self, "heads", tuple(self.heads))

    @property
    def elements(self) -> frozenset[int]:
        """Every element of any head's structures, training and validation
        alike."""
        return frozenset().union(*(head_data.elements for head_data in self.heads))


def load_data_bundle(
    config: TrainingConfig, *, neighbor_backend: NeighborListBackend
) -> DataBundle:
    """Open and split every head's structures.

    Args:
        config: The run's config. Its ``data`` section says where each head's
            structures are and how they are read, and ``runtime`` seeds the
            split and names the directory the split's indices are written to.
        neighbor_backend: The neighbour-list backend the framework resolved
            for the run.

    Raises:
        OSError: if the work directory cannot be created, before anything is
            read.
        DataBackendError: naming the structure, if one cannot be read.
        ValueError: if a quantity ``loss.weights`` trains is carried by no
            training structure, or by none of a head whose own ``file_keys``
            say where to read it.
    """
    config.runtime.work_dir.mkdir(parents=True, exist_ok=True)
    splits = {
        head: _split(head, f"head{position}", config)
        for position, head in enumerate(config.data.heads)
    }
    heads = tuple(
        HeadData(head, split, _elements(split)) for head, split in splits.items()
    )
    _check_trained_labels(config, heads)
    return DataBundle(heads=heads, neighbor_backend=neighbor_backend)


def measure_constants(
    model: ModelConfig, e0s: Mapping[HeadName, E0sConfig], bundle: DataBundle
) -> ModelConstants:
    """The constants of a new model, measured over ``bundle``'s training
    structures.

    It resolves the isolated-atom energies and searches the neighbours of
    every training structure. A model from a checkpoint holds its constants
    in its saved state.

    Args:
        model: The model's section, which gives the cutoff, each head's scale
            and shift methods and the inputs to standardize.
        e0s: Where each head's isolated-atom energies come from, one entry
            for every head of ``bundle``.
        bundle: The run's structures, from :func:`load_data_bundle`.

    Raises:
        ValueError: if the isolated-atom energies cannot be resolved, or a
            standardized input is carried by no training structure.
    """
    heads = bundle.heads
    resolved_e0s = resolve_e0s(
        {
            head_data.name: HeadE0Inputs(
                e0s_config=e0s[head_data.name],
                split=head_data.split,
                elements=head_data.elements,
            )
            for head_data in heads
        }
    )
    for head_data in heads:
        logger.info(
            "Head %r: isolated-atom energies of %d elements from %s",
            head_data.name,
            len(resolved_e0s.values[head_data.name]),
            resolved_e0s.provenance[head_data.name],
        )
    statistics = {
        head_data.name: compute_statistics(
            head_data.split.train_backend,
            head_data.split.train_indices,
            cutoff=model.r_max,
            atomic_energies=resolved_e0s.values[head_data.name],
            e0_source=resolved_e0s.provenance[head_data.name],
            neighbor_backend=bundle.neighbor_backend,
        )
        for head_data in heads
    }
    return ModelConstants(
        elements=bundle.elements,
        avg_num_neighbors=joint_avg_num_neighbors(list(statistics.values())),
        e0s=resolved_e0s,
        scale_shift=resolve_scale_shift(model.scale_shift, statistics),
        input_standardization={
            name: InputStandardization(mean=moments.mean, std=moments.std)
            for name, moments in _input_moments(model, heads).items()
        },
    )


def _split(head: str, index_prefix: str, config: TrainingConfig) -> HeadSplit:
    """Open one head's files and split its structures.

    A validation file is read with the head's file keys and read options, so
    its structures are weighted and filtered like the training ones.
    """
    head_config = config.data.heads[head]
    key_spec = head_key_specification(config.data, head)
    train_backend = open_dataset(
        head_config.train_file,
        key_spec=key_spec,
        head=head,
        read_options=head_config.read_options,
    )
    validation = head_config.validation
    match validation:
        case ValidationFile():
            valid_backend = open_dataset(
                validation.path,
                key_spec=key_spec,
                head=head,
                read_options=head_config.read_options,
            )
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


def _check_trained_labels(config: TrainingConfig, heads: tuple[HeadData, ...]) -> None:
    """Refuse a run that would leave a trained quantity out without saying so.

    A misspelt file key reads as a missing label, and the loss skips those.
    A head may lack a quantity another head trains. A head whose own
    ``file_keys`` name the quantity may not, since they say its files hold it.

    Raises:
        ValueError: naming every such quantity and the file key it is read
            from.
    """
    trained_names = sorted(config.loss.weights)
    labelled_names = {
        head_data.name: collect_labelled_names(
            head_data.split.train_backend,
            head_data.split.train_indices,
            names=trained_names,
        )
        for head_data in heads
    }
    problems: list[str] = []
    for name in trained_names:
        if not any(name in labelled for labelled in labelled_names.values()):
            file_keys = {
                head: head_key_specification(config.data, head).file_key(name)
                for head in labelled_names
            }
            problems.append(
                f"loss.weights trains {name!r}, and no training structure of any "
                f"head carries it. The file key each head reads it from is "
                f"{file_keys}. Correct file_keys, or drop the weight."
            )
            continue
        for head, labelled in labelled_names.items():
            file_key = config.data.heads[head].file_keys.get(name)
            if file_key is not None and name not in labelled:
                problems.append(
                    f"data.heads.{head}.file_keys.{name} is {file_key!r}, and no "
                    f"training structure of the head carries it. Correct the "
                    f"key, or drop it if the head has no {name}."
                )
    if problems:
        raise ValueError(" ".join(problems))


def _elements(split: HeadSplit) -> frozenset[int]:
    """Every element of a head's training and validation structures."""
    return frozenset(
        collect_atomic_numbers(split.train_backend, split.train_indices)
    ) | frozenset(collect_atomic_numbers(split.valid_backend, split.valid_indices))


def _input_moments(
    model: ModelConfig, heads: tuple[HeadData, ...]
) -> dict[str, InputMoments]:
    """The moments of each standardized input over every head's training
    structures.

    Raises:
        ValueError: if no training structure of any head carries one. A head
            that lacks an input another head carries is valid: inputs have an
            absent value.
    """
    standardized_input_names = model.standardized_inputs()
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
