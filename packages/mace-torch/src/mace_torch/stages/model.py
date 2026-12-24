"""The model stage of a training run: the built model, with its weights.

It decides how the model gets its weights and constructs nothing itself:
:func:`~mace_torch.models.build.build` makes a model from the data and its
weights are drawn, or :func:`~mace_torch.models.build.load` makes the model a
checkpoint holds.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any, assert_never

from mace_core.config import (
    CheckpointModel,
    ModelConfig,
    NewModel,
    TrainingConfig,
)
from mace_core.kernels.protocol import KernelBackend
from mace_core.metadata import ModelMetadata
from mace_core.stages import DataBundle, measure_constants
from pydantic import ValidationError

from mace_torch.kernels import initialize_model_weights
from mace_torch.kernels.dtypes import ModelDtypes
from mace_torch.models.build import build, load
from mace_torch.models.checkpoint import read_checkpoint
from mace_torch.models.model import MACEModel

__all__ = ["model_stage"]


def model_stage(
    config: TrainingConfig,
    bundle: DataBundle,
    *,
    backend: KernelBackend,
    dtypes: ModelDtypes,
) -> MACEModel:
    """The model the run starts from, the one ``config.initial_model`` names.

    A new model's weights are drawn and its constants are measured over the
    run's data. A model from a checkpoint holds the checkpoint's own, nothing
    is measured, and it may cover more elements than the run's data.

    Args:
        config: The run's config. ``initial_model`` names the model, and
            ``runtime.seed`` seeds a new one's weights.
        bundle: The run's structures.
        backend: The kernel backend.
        dtypes: The dtypes the model is built with and its device.

    Raises:
        OSError: if the checkpoint cannot be read.
        ValueError: if the checkpoint's model section cannot be read or is
            not the run's, naming the keys that differ, its state does not
            fit that section, or its model lacks an element of the run's
            data; or if a new model's constants cannot be measured.
    """
    initial_model = config.initial_model
    match initial_model:
        case NewModel():
            constants = measure_constants(config.model, initial_model.e0s, bundle)
            model = build(config.model, constants, backend=backend, dtypes=dtypes)
            initialize_model_weights(model, config.runtime.seed)
        case CheckpointModel():
            checkpoint = read_checkpoint(initial_model.path)
            _check_saved_model(config.model, checkpoint.metadata, initial_model.path)
            model = load(config.model, checkpoint.state, backend=backend, dtypes=dtypes)
            _check_covers(model, bundle.elements, initial_model.path)
        case _:
            assert_never(initial_model)
    return model


def _check_saved_model(model: ModelConfig, metadata: ModelMetadata, path: Path) -> None:
    """Refuse, before the model is built, a checkpoint whose model section is
    not the run's: a checkpoint loads into the architecture it was saved
    with."""
    saved_sections: dict[str, Any] = metadata.config.resolved
    if "model" not in saved_sections:
        raise ValueError(f"initial_model.path {path} records no model section.")
    try:
        saved_model = ModelConfig.model_validate(saved_sections["model"])
    except ValidationError as error:
        raise ValueError(
            f"initial_model.path {path} records a model section this version cannot "
            f"read: {error}"
        ) from error
    if list(saved_model.scale_shift) != list(model.scale_shift):
        raise ValueError(
            f"initial_model.path {path} holds a model of the heads "
            f"{list(saved_model.scale_shift)} and this run's model section "
            f"names {list(model.scale_shift)}; a saved model's constants are "
            f"stored by head position, so the order is the saved one."
        )
    saved = saved_model.model_dump(mode="json")
    current = model.model_dump(mode="json")
    differing_keys = sorted(
        key
        for key in saved.keys() | current.keys()
        if saved.get(key) != current.get(key)
    )
    if differing_keys:
        raise ValueError(
            f"initial_model.path {path} holds a model whose section differs from this "
            f"run's model section in {differing_keys}; a checkpoint loads into "
            f"the model it was saved with."
        )


def _check_covers(model: MACEModel, elements: Iterable[int], path: Path) -> None:
    """Refuse a checkpoint whose element table lacks an element of the run's
    data, before a batch of that data is built."""
    covered = model.backbone.element_embedding.atomic_numbers.tolist()
    uncovered = sorted(set(elements) - set(covered))
    if uncovered:
        raise ValueError(
            f"the run's data holds the elements {uncovered}, which the model in "
            f"initial_model.path {path} does not cover; it covers {covered}."
        )
