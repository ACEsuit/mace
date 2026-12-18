"""Building a model from its config and what the data stage measured, and the
graph layout its batches are built with."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Set

from mace_core.config import ModelConfig
from mace_core.data import (
    DatasetStatistics,
    InputMoments,
    ResolvedE0s,
    joint_avg_num_neighbors,
    resolve_scale_shift,
)
from mace_core.graph.layout import GraphLayout, graph_layout
from mace_core.observables import DerivativeSpec, ObservableSpec

from mace_torch.kernels.dtypes import ModelDtypes
from mace_torch.models.model import MACEModel
from mace_torch.models.outputs import MACEOutputs
from mace_torch.nn.backbone import MACEBackbone

__all__ = ["build", "model_layout"]


def build(
    config: ModelConfig,
    atomic_numbers: Set[int],
    statistics: Mapping[str, DatasetStatistics],
    e0s: ResolvedE0s,
    *,
    input_moments: Mapping[str, InputMoments] | None = None,
    backend,
    dtypes: ModelDtypes,
) -> MACEModel:
    """A model with fresh, uninitialised weights.

    The weights are drawn by
    :func:`~mace_torch.kernels.initialize_model_weights` with the run's seed,
    or loaded from a checkpoint.

    Args:
        config: The architecture and the declared observables. The head order
            is that of ``config.scale_shift``.
        atomic_numbers: The model's elements.
        statistics: Each head's statistics over its training structures,
            keyed like ``config.scale_shift``.
        e0s: Each head's isolated-atom energies.
        input_moments: The moments of each input the model standardizes.
        backend: The kernel backend.
        dtypes: The dtypes the model is built with and the device it lives
            on, as :func:`~mace_torch.kernels.dtypes.model_dtypes` resolves
            them.

    Raises:
        ValueError: if the statistics do not match the heads, or a
            standardized input has no moments.
    """
    backbone = MACEBackbone(
        backend,
        config,
        atomic_numbers,
        avg_num_neighbors=joint_avg_num_neighbors(list(statistics.values())),
        precision=dtypes.precision,
        input_moments=input_moments,
    )
    outputs = MACEOutputs(
        backend,
        config,
        backbone.layer_irreps,
        dtypes,
        atomic_numbers=backbone.element_embedding.atomic_numbers,
        e0s=e0s,
        scale_shift=resolve_scale_shift(config.scale_shift, statistics),
    )
    return MACEModel(backbone, outputs).to(dtypes.device)


def model_layout(
    config: ModelConfig,
    model: MACEModel,
    *,
    targets: Iterable[ObservableSpec | DerivativeSpec] = (),
) -> GraphLayout:
    """The layout of the batches ``model`` reads: its element table, heads,
    cutoff, dtype and declared inputs, and the labels ``targets`` names."""
    return graph_layout(
        model.backbone.element_embedding.atomic_numbers,
        cutoff=config.r_max,
        heads=tuple(config.scale_shift),
        float_dtype=model.backbone.precision,
        inputs=config.batched_inputs(),
        classes=config.input_classes(),
        targets=targets,
    )
