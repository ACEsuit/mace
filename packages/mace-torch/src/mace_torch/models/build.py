"""Building a model from its config and what the data stage measured, and the
graph layout its batches are built with."""

from __future__ import annotations

from collections.abc import Iterable

from mace_core.batch import BatchRequirement
from mace_core.config import ModelConfig
from mace_core.data import FittedValues, joint_avg_num_neighbors, resolve_scale_shift
from mace_core.graph.layout import GraphLayout, graph_layout
from mace_core.kernels.precision import ModelPrecision
from mace_core.observables import DerivativeSpec, ObservableSpec

from mace_torch.kernels.dtypes import ModelDtypes
from mace_torch.models.model import MACEModel
from mace_torch.models.outputs import MACEOutputs
from mace_torch.nn.backbone import MACEBackbone

__all__ = ["build", "model_layout"]


def build(
    config: ModelConfig,
    fitted: FittedValues,
    *,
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
        fitted: Every value the model takes from its training data.
        backend: The kernel backend.
        dtypes: The dtypes the model is built with and the device it lives
            on, as :func:`~mace_torch.kernels.dtypes.model_dtypes` resolves
            them.

    Raises:
        ValueError: if the heads of ``fitted`` are not those of
            ``config.scale_shift``, or an input the config standardizes has
            no moments.
    """
    backbone = MACEBackbone(
        backend,
        config,
        fitted.elements,
        avg_num_neighbors=joint_avg_num_neighbors(list(fitted.statistics.values())),
        precision=dtypes.precision,
        input_moments=fitted.input_moments,
    )
    outputs = MACEOutputs(
        backend,
        config,
        backbone.layer_irreps,
        dtypes,
        atomic_numbers=backbone.element_embedding.atomic_numbers,
        e0s=fitted.e0s,
        scale_shift=resolve_scale_shift(config.scale_shift, fitted.statistics),
    )
    return MACEModel(backbone, outputs).to(dtypes.device)


def model_layout(
    config: ModelConfig,
    elements: Iterable[int],
    precision: ModelPrecision,
    *,
    targets: Iterable[ObservableSpec | DerivativeSpec] = (),
    requirements: Iterable[BatchRequirement] = (),
) -> GraphLayout:
    """The layout of the batches a model reads, and of the labels
    ``targets`` names.

    Without ``targets`` it is the model's own layout, which evaluation reads;
    training adds the loss's targets.

    Args:
        config: The model's config: its cutoff, heads and declared inputs.
        elements: The elements the model supports, read from the model, such
            as its element embedding's table. A structure holding another
            element is refused when it is batched.
        precision: The dtype the model computes in, which the batches' floats
            take.
        targets: The observables and derivatives the loss fits.
        requirements: The batch requirements its batches are built with:
            the edge order the kernel backend reads.
    """
    return graph_layout(
        elements,
        cutoff=config.r_max,
        heads=tuple(config.scale_shift),
        float_dtype=precision,
        inputs=config.batched_inputs(),
        classes=config.input_classes(),
        targets=targets,
        requirements=requirements,
    )
