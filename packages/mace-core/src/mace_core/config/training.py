"""The root of a training run's config, and the sections only training reads.

A training run declares each head once, under ``data.heads``. The model's
per-head scale and shift take their keys from there when the file does not
write them, so a run whose head is not called ``Default`` names it once.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, FiniteFloat, PositiveInt, model_validator

from mace_core.config.base import BaseConfig, ConfigSection, PositiveFiniteFloat
from mace_core.config.data import DataConfig
from mace_core.config.loss import LossConfig
from mace_core.config.model import ModelConfig
from mace_core.config.runtime import RuntimeConfig
from mace_core.data.default_keys import DefaultKeys
from mace_core.observables import uncomputable_reason
from mace_core.outputs import ENERGY

__all__ = [
    "CheckpointWeights",
    "LoopConfig",
    "OptimizerConfig",
    "RandomWeights",
    "TrainingConfig",
    "WeightsConfig",
]


#: A moving average's decay rate: zero or more, below one.
_DecayRate = Annotated[FiniteFloat, Field(ge=0, lt=1)]


class OptimizerConfig(ConfigSection):
    """The Adam optimizer's settings.

    Attributes:
        learning_rate: Adam's learning rate, held for the whole run.
        betas: The decay rates of Adam's first and second moment estimates.
        amsgrad: Use the AMSGrad variant, which keeps the running maximum of
            the second moment estimate.
    """

    learning_rate: PositiveFiniteFloat = 0.01
    betas: tuple[_DecayRate, _DecayRate] = (0.9, 0.999)
    amsgrad: bool = True


class LoopConfig(ConfigSection):
    """How long the loop runs and how it batches.

    Attributes:
        max_num_epochs: Passes over the training structures.
        batch_size: Structures per training batch.
        valid_batch_size: Structures per validation batch.
    """

    max_num_epochs: PositiveInt = 2048
    batch_size: PositiveInt = 10
    valid_batch_size: PositiveInt = 10


class RandomWeights(ConfigSection):
    """Draw the built model's learned weights, seeded by ``runtime.seed``."""

    kind: Literal["random"] = "random"


class CheckpointWeights(ConfigSection):
    """Load the built model's weights and constants from a checkpoint.

    The checkpoint's model section must be this run's: a checkpoint loads
    into the architecture it was saved with.
    """

    kind: Literal["checkpoint"] = "checkpoint"
    path: Path


#: How a built model gets its weights. Not part of the ``model`` section,
#: which describes the architecture and is what a checkpoint records.
WeightsConfig = Annotated[
    RandomWeights | CheckpointWeights, Field(discriminator="kind")
]


class TrainingConfig(BaseConfig):
    """Everything one training run reads, validated across sections.

    Every refusal that follows from the sections is made here, before any
    structure is read.
    """

    model: ModelConfig = ModelConfig()
    data: DataConfig
    loss: LossConfig
    optimizer: OptimizerConfig = OptimizerConfig()
    loop: LoopConfig = LoopConfig()
    runtime: RuntimeConfig
    weights: WeightsConfig = RandomWeights()

    @model_validator(mode="before")
    @classmethod
    def _scale_shift_follows_the_data_heads(cls, document: Any) -> Any:
        """Key ``model.scale_shift`` by ``data.heads`` when the file does not
        write it, and put it in their order when it names the same heads."""
        data_head_names = _declared_heads(document)
        if data_head_names is None:
            return document
        model_section = document.get("model", {})
        if isinstance(model_section, ModelConfig):
            model_section = model_section.model_dump(exclude_unset=True)
        if not isinstance(model_section, Mapping):
            return document
        scale_shift = model_section.get("scale_shift")
        if scale_shift is None:
            scale_shift = {head: {} for head in data_head_names}
        elif isinstance(scale_shift, Mapping) and set(scale_shift) == set(
            data_head_names
        ):
            scale_shift = {head: scale_shift[head] for head in data_head_names}
        else:
            return document
        return {**document, "model": {**model_section, "scale_shift": scale_shift}}

    @model_validator(mode="after")
    def _model_heads_are_the_data_heads(self) -> TrainingConfig:
        model_head_names = sorted(self.model.scale_shift)
        data_head_names = sorted(self.data.heads)
        if model_head_names != data_head_names:
            raise ValueError(
                f"model.scale_shift names the heads {model_head_names} and "
                f"data.heads names {data_head_names}. Declare the heads under "
                f"data.heads only, or name the same heads in both."
            )
        return self

    @model_validator(mode="after")
    def _the_model_outputs_an_energy(self) -> TrainingConfig:
        if ENERGY not in {
            observable.name for observable in self.model.observables.observables
        }:
            raise ValueError(
                "model.observables declares no 'energy'. A training run builds "
                "its model from isolated-atom energies and an energy scale, "
                "so it trains energy models only so far."
            )
        return self

    @model_validator(mode="after")
    def _loss_weights_name_catalogue_quantities(self) -> TrainingConfig:
        output_names = self.model.observables.names()
        unknown_names = sorted(set(self.loss.weights) - set(output_names))
        if unknown_names:
            raise ValueError(
                f"loss.weights names {unknown_names}, which the observable "
                f"catalogue does not declare; it declares {sorted(output_names)}."
            )
        return self

    @model_validator(mode="after")
    def _trained_derivatives_are_computable(self) -> TrainingConfig:
        for derivative in self.model.observables.requested_derivatives():
            if derivative.name not in self.loss.weights:
                continue
            reason = uncomputable_reason(derivative)
            if reason is not None:
                raise ValueError(
                    f"loss.weights.{derivative.name} trains a derivative the "
                    f"engine cannot compute: {reason} Drop the weight."
                )
        return self

    @model_validator(mode="after")
    def _read_names_have_a_file_key(self) -> TrainingConfig:
        """Every input the data carries and every trained quantity is a
        property of the key table, the quantities a training run reads."""
        readable_names = set(DefaultKeys.convention_names())
        input_names = {declaration.name for declaration in self.model.data_inputs()}
        for subject, names in (
            ("model.observables declares the inputs", input_names),
            ("loss.weights trains", set(self.loss.weights)),
        ):
            unread_names = sorted(names - readable_names)
            if unread_names:
                raise ValueError(
                    f"{subject} {unread_names}, which a training run does not "
                    f"read: it reads the quantities {sorted(readable_names)} "
                    f"only."
                )
        return self


def _declared_heads(document: Any) -> list[str] | None:
    """The head names ``data.heads`` declares, or ``None`` when the input is not
    shaped well enough to say; field validation then reports it."""
    if not isinstance(document, Mapping):
        return None
    data = document.get("data")
    if isinstance(data, DataConfig):
        return list(data.heads)
    if isinstance(data, Mapping) and isinstance(data.get("heads"), Mapping):
        return list(data["heads"])
    return None
