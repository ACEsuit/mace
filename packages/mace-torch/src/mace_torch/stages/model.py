"""The model stage of a training run: the built model, with its weights.

It decides how the model gets its weights and constructs nothing itself:
:func:`~mace_torch.models.build.build` constructs, then either the learned
weights are drawn or a checkpoint is loaded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, assert_never

from mace_core.config import (
    CheckpointWeights,
    ModelConfig,
    RandomWeights,
    TrainingConfig,
)
from mace_core.data import FittedValues
from mace_core.metadata import ModelMetadata

from mace_torch.kernels import initialize_model_weights, load_canonical_state
from mace_torch.kernels.dtypes import ModelDtypes
from mace_torch.models.build import build
from mace_torch.models.checkpoint import read_checkpoint
from mace_torch.models.model import MACEModel

__all__ = ["model_stage"]


def model_stage(
    config: TrainingConfig,
    fitted: FittedValues,
    *,
    backend,
    dtypes: ModelDtypes,
) -> MACEModel:
    """The run's model, built from ``config.model`` and ``fitted``, with the
    weights ``config.weights`` names.

    Args:
        config: The run's config. ``weights`` says where the weights come
            from, and ``runtime.seed`` seeds the ones that are drawn.
        fitted: What the data stage measured.
        backend: The kernel backend.
        dtypes: The dtypes the model is built with and its device.

    Raises:
        OSError: if the checkpoint cannot be read.
        ValueError: if the checkpoint's model section is not the run's,
            naming the keys that differ, or its state does not fit the model
            built from this run's data.
    """
    weights = config.weights
    match weights:
        case RandomWeights():
            model = build(config.model, fitted, backend=backend, dtypes=dtypes)
            initialize_model_weights(model, config.runtime.seed)
        case CheckpointWeights():
            checkpoint = read_checkpoint(weights.path)
            _check_saved_model(config.model, checkpoint.metadata, weights.path)
            model = build(config.model, fitted, backend=backend, dtypes=dtypes)
            load_canonical_state(model, checkpoint.state)
        case _:
            assert_never(weights)
    return model


def _check_saved_model(model: ModelConfig, metadata: ModelMetadata, path: Path) -> None:
    """Refuse, before the model is built, a checkpoint whose model section is
    not the run's: a checkpoint loads into the architecture it was saved
    with."""
    saved_sections: dict[str, Any] = metadata.config.resolved
    if "model" not in saved_sections:
        raise ValueError(f"weights.path {path} records no model section.")
    saved = ModelConfig.model_validate(saved_sections["model"]).model_dump(mode="json")
    current = model.model_dump(mode="json")
    differing_keys = sorted(
        key
        for key in saved.keys() | current.keys()
        if saved.get(key) != current.get(key)
    )
    if differing_keys:
        raise ValueError(
            f"weights.path {path} holds a model whose section differs from this "
            f"run's model section in {differing_keys}; a checkpoint loads into "
            f"the model it was saved with."
        )
