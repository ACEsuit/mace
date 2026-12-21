"""Building a model from its config and what the data stage measured, and the
graph layout its batches are built with.

One builder per part turns configuration into kernel specifications and
modules, with a closed ``match`` on the configuration class where the part
has kinds. A new kind of block is a configuration variant and a case in its
builder.

A built model has every learned weight at zero.
:func:`~mace_torch.kernels.initialize_model_weights` or
:func:`~mace_torch.kernels.load_canonical_state` fills it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import SupportsIndex, assert_never

from mace_core.batch import BatchRequirement
from mace_core.clebsch_gordan.irreps import Irreps
from mace_core.config import (
    AgnesiTransformConfig,
    AgnosticInteractionConfig,
    BesselBasisConfig,
    ChebyshevBasisConfig,
    DistanceTransformConfig,
    GaussianBasisConfig,
    InteractionConfig,
    ModelConfig,
    NoDistanceTransformConfig,
    NonlinearInteractionConfig,
    PolynomialCutoffConfig,
    RadialBasisConfig,
    SoftTransformConfig,
)
from mace_core.data import (
    FittedValues,
    InputMoments,
    joint_avg_num_neighbors,
    resolve_scale_shift,
)
from mace_core.graph.layout import GraphLayout, graph_layout, input_field
from mace_core.kernels.precision import ModelPrecision, Precision
from mace_core.kernels.protocol import KernelBackend
from mace_core.kernels.specs import (
    BesselBasisSpec,
    ChebyshevBasisSpec,
    GaussianBasisSpec,
    RadialBasisSpec,
    SphericalHarmonicsSpec,
)
from mace_core.observables import DerivativeSpec, ObservableSpec

from mace_torch.kernels.dtypes import ModelDtypes
from mace_torch.models.model import MACEModel
from mace_torch.models.outputs import MACEOutputs
from mace_torch.nn.backbone import MACEBackbone
from mace_torch.nn.embedding import DistanceTransform, EdgeEmbedding, ElementEmbedding
from mace_torch.nn.feature_embedding import JointFeatureEmbedding
from mace_torch.nn.interaction import (
    Convolution,
    Interaction,
    InteractionBlock,
    NonLinearInteractionBlock,
    ResidualInteractionBlock,
)
from mace_torch.nn.normalization import (
    AverageNeighbourNormalization,
    LearnedDensityNormalization,
    Normalization,
)
from mace_torch.nn.product_basis import EquivariantProductBasisBlock
from mace_torch.nn.radial import AgnesiTransform, IdentityTransform, SoftTransform

__all__ = [
    "LayerShape",
    "build",
    "build_backbone",
    "build_convolution",
    "build_distance_transform",
    "build_edge_embedding",
    "build_feature_embedding",
    "build_interaction",
    "build_product",
    "layer_shapes",
    "model_layout",
    "radial_basis_spec",
]


def build(
    config: ModelConfig,
    fitted: FittedValues,
    *,
    backend: KernelBackend,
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
    backbone = build_backbone(
        config,
        fitted.elements,
        avg_num_neighbors=joint_avg_num_neighbors(list(fitted.statistics.values())),
        input_moments=fitted.input_moments,
        backend=backend,
        precision=dtypes.precision,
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


# ---------------------------------------------------------------------------
# The backbone
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerShape:
    """What one layer reads and returns, one channel of each, derived from
    the layer's position and the declared observables.

    Attributes:
        first: Whether it is the first layer, which reads the element
            embedding.
        irreps_in: The node features it reads: the element embedding's
            scalars in the first layer, every irrep of ``max_L`` after it.
        irreps_message: What its interaction returns and its product basis
            reads: every irrep of ``max_ell``.
        irreps_out: The node features it returns, which is also what a skip
            connection carries to the product basis: every irrep of
            ``max_L``, and in the last layer the irreps the heads read.
    """

    first: bool
    irreps_in: str
    irreps_message: str
    irreps_out: str


def layer_shapes(config: ModelConfig) -> tuple[LayerShape, ...]:
    """The shape of each of ``config.layers``, first to last."""
    hidden = str(Irreps.spherical_harmonics(config.max_L))
    message = str(Irreps.spherical_harmonics(config.max_ell))
    return tuple(
        LayerShape(
            first=index == 0,
            irreps_in="0e" if index == 0 else hidden,
            irreps_message=message,
            irreps_out=irreps_out,
        )
        for index, irreps_out in enumerate(config.layer_irreps)
    )


def build_backbone(
    config: ModelConfig,
    atomic_numbers: Iterable[SupportsIndex],
    *,
    avg_num_neighbors: float,
    input_moments: Mapping[str, InputMoments] | None = None,
    backend: KernelBackend,
    precision: Precision,
) -> MACEBackbone:
    """The backbone ``config`` describes, every learned weight at zero.

    Args:
        config: The architecture. Its ``clebsch_gordan_basis`` reaches every
            symmetric contraction's specification unchanged.
        atomic_numbers: The elements, in any order. The element embedding
            holds them ascending, each once, and saves that table.
        avg_num_neighbors: The dataset's average neighbour count, the
            normalization of every block without a learned density.
        input_moments: The moments over the training data of the input of
            every standardized embedding feature, by name.
        backend: The kernel backend.
        precision: The dtype name every part is built and computes in.
    """
    element_embedding = ElementEmbedding(atomic_numbers, config.num_channels, precision)
    edge_embedding = build_edge_embedding(config, backend=backend, precision=precision)
    interactions, products = [], []
    for layer, shape in zip(config.layers, layer_shapes(config), strict=True):
        interactions.append(
            build_interaction(
                layer.interaction,
                shape,
                config,
                edge_embedding,
                num_elements=element_embedding.num_elements,
                avg_num_neighbors=avg_num_neighbors,
                backend=backend,
                precision=precision,
            )
        )
        products.append(
            build_product(
                layer.correlation,
                shape,
                config,
                num_elements=element_embedding.num_elements,
                backend=backend,
                precision=precision,
            )
        )
    return MACEBackbone(
        element_embedding,
        edge_embedding,
        interactions,
        products,
        build_feature_embedding(config, input_moments, precision=precision),
    )


def build_edge_embedding(
    config: ModelConfig, *, backend: KernelBackend, precision: Precision
) -> EdgeEmbedding:
    """The spherical harmonics up to ``config.max_ell`` and the radial
    embedding the radial basis, cutoff and distance transform sections
    describe."""
    return EdgeEmbedding(
        backend,
        SphericalHarmonicsSpec(lmax=config.max_ell, precision=precision),
        radial_basis_spec(
            config.radial_basis, config.cutoff, config.r_max, precision=precision
        ),
        build_distance_transform(config.distance_transform, precision=precision),
    )


def build_feature_embedding(
    config: ModelConfig,
    input_moments: Mapping[str, InputMoments] | None,
    *,
    precision: Precision,
) -> JointFeatureEmbedding | None:
    """The joint embedding of ``config.embedding_features``, or ``None`` for
    a model without any."""
    if not config.embedding_features:
        return None
    return JointFeatureEmbedding(
        [
            (feature, input_field(config.observables.input(feature.name)))
            for feature in config.embedding_features
        ],
        config.num_channels,
        precision,
        input_moments,
    )


def build_interaction(
    interaction: InteractionConfig,
    shape: LayerShape,
    config: ModelConfig,
    edge_embedding: EdgeEmbedding,
    *,
    num_elements: int,
    avg_num_neighbors: float,
    backend: KernelBackend,
    precision: Precision,
) -> Interaction:
    """The interaction block ``interaction`` names, of ``shape``.

    Args:
        interaction: The layer's interaction section, which decides the block.
        shape: What the layer reads and returns.
        config: The model section, for what every layer shares: the width
            and the radial network's hidden widths.
        edge_embedding: The edge embedding the block reads, for its harmonics,
            its radial width and the kernel specifications a fused span starts
            from.
        num_elements: How many elements the element table has.
        avg_num_neighbors: The dataset's average neighbour count, the
            normalization of a block without a learned density.
        backend: The kernel backend.
        precision: The dtype name the block is built and computes in.
    """
    match interaction:
        case NonlinearInteractionConfig():
            irreps_up, num_up_features = interaction.convolved(
                irreps_node=shape.irreps_in,
                num_features=config.num_channels,
            )
            return NonLinearInteractionBlock(
                backend,
                irreps_node=shape.irreps_in,
                irreps_up=irreps_up,
                irreps_edge=str(edge_embedding.edge_attribute_irreps),
                irreps_target=shape.irreps_message,
                irreps_skip_out=shape.irreps_out,
                num_radial=edge_embedding.num_radial,
                num_features=config.num_channels,
                num_up_features=num_up_features,
                num_elements=num_elements,
                radial_hidden=tuple(config.radial_mlp),
                edge_members=edge_embedding.kernel_specs,
                precision=precision,
            )
        case AgnosticInteractionConfig(residual=True):
            return ResidualInteractionBlock(
                backend,
                build_convolution(
                    interaction,
                    shape,
                    config,
                    edge_embedding,
                    avg_num_neighbors=avg_num_neighbors,
                    backend=backend,
                    precision=precision,
                ),
                irreps_skip_out=shape.irreps_out,
                num_elements=num_elements,
            )
        case AgnosticInteractionConfig():
            return InteractionBlock(
                backend,
                build_convolution(
                    interaction,
                    shape,
                    config,
                    edge_embedding,
                    avg_num_neighbors=avg_num_neighbors,
                    backend=backend,
                    precision=precision,
                ),
                num_elements=num_elements,
            )
        case _ as unreachable:
            assert_never(unreachable)


def build_convolution(
    interaction: AgnosticInteractionConfig,
    shape: LayerShape,
    config: ModelConfig,
    edge_embedding: EdgeEmbedding,
    *,
    avg_num_neighbors: float,
    backend: KernelBackend,
    precision: Precision,
) -> Convolution:
    """The convolution of a standard block of ``shape``, with its
    normalization: a density learned per atom when the section asks for one,
    the average neighbour count otherwise.

    ``interaction.envelope`` places the envelope for both the convolution's
    radial network and a learned density's.
    """
    normalization: Normalization
    if interaction.density:
        normalization = LearnedDensityNormalization(
            backend, edge_embedding.num_radial, interaction.envelope, precision
        )
    else:
        normalization = AverageNeighbourNormalization(avg_num_neighbors, precision)
    return Convolution(
        backend,
        irreps_node=shape.irreps_in,
        irreps_edge=str(edge_embedding.edge_attribute_irreps),
        irreps_target=shape.irreps_message,
        num_radial=edge_embedding.num_radial,
        num_features=config.num_channels,
        radial_hidden=tuple(config.radial_mlp),
        envelope=interaction.envelope,
        normalization=normalization,
        edge_members=edge_embedding.kernel_specs,
        precision=precision,
    )


def build_product(
    correlation: int,
    shape: LayerShape,
    config: ModelConfig,
    *,
    num_elements: int,
    backend: KernelBackend,
    precision: Precision,
) -> EquivariantProductBasisBlock:
    """The product basis block of a layer of ``shape``, of body order
    ``correlation``.

    With ``config.use_agnostic_product`` the block holds one set of
    contraction weights, shared by every element.
    """
    return EquivariantProductBasisBlock(
        backend,
        irreps_in=shape.irreps_message,
        irreps_out=shape.irreps_out,
        correlation=correlation,
        num_elements=num_elements,
        share_weights=config.use_agnostic_product,
        num_features=config.num_channels,
        basis=config.clebsch_gordan_basis,
        precision=precision,
    )


def radial_basis_spec(
    radial_basis: RadialBasisConfig,
    cutoff: PolynomialCutoffConfig,
    r_max: float,
    *,
    precision: Precision,
) -> RadialBasisSpec:
    """The kernel specification of the basis and envelope the sections describe.

    ``r_max`` is in Angstrom and sets both; the Chebyshev basis does not use it.
    Every option of the basis section reaches the specification, so a backend
    sees the whole radial embedding it is asked to build.
    """
    num_basis, order = radial_basis.num_basis, cutoff.polynomial_order
    match radial_basis:
        case BesselBasisConfig():
            return BesselBasisSpec(
                num_basis=num_basis,
                cutoff=r_max,
                cutoff_order=order,
                trainable=radial_basis.trainable,
                precision=precision,
            )
        case GaussianBasisConfig():
            return GaussianBasisSpec(
                num_basis=num_basis,
                cutoff=r_max,
                cutoff_order=order,
                trainable=radial_basis.trainable,
                precision=precision,
            )
        case ChebyshevBasisConfig():
            return ChebyshevBasisSpec(
                num_basis=num_basis,
                cutoff=r_max,
                cutoff_order=order,
                include_constant=radial_basis.include_constant,
                precision=precision,
            )
        case _ as unreachable:
            assert_never(unreachable)


def build_distance_transform(
    config: DistanceTransformConfig, *, precision: Precision
) -> DistanceTransform:
    """The transform a config section describes, holding its constants in
    ``precision``. The kind ``none`` is the transform that changes nothing."""
    match config:
        case NoDistanceTransformConfig():
            return IdentityTransform()
        case AgnesiTransformConfig():
            return AgnesiTransform(
                exponent_q=config.exponent_q,
                exponent_p=config.exponent_p,
                amplitude=config.amplitude,
                trainable=config.trainable,
                precision=precision,
            )
        case SoftTransformConfig():
            return SoftTransform(
                steepness=config.steepness,
                trainable=config.trainable,
                precision=precision,
            )
        case _ as unreachable:
            assert_never(unreachable)


# ---------------------------------------------------------------------------
# The graph layout
# ---------------------------------------------------------------------------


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
        inputs=config.data_inputs(),
        classes=config.input_classes(),
        targets=targets,
        requirements=requirements,
    )
