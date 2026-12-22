"""Building a model from its config and its constants, building it back from
a saved state, and the graph layout its batches are built with.

:func:`build` is the one construction path: it makes every part at its final
shape and reads neither a generator nor a file. :func:`load` is :func:`build`
for the elements of a saved state, followed by that state.

One builder per part turns configuration into kernel specifications and
modules, with a closed ``match`` on the configuration class where the part
has kinds. A new kind of block is a configuration variant and a case in its
builder.

A built model has every learned weight at zero.
:func:`~mace_torch.kernels.initialize_model_weights` or
:func:`~mace_torch.kernels.load_canonical_state` fills it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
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
    NoPairRepulsionConfig,
    ReadoutConfig,
    SoftTransformConfig,
    ZBLPairRepulsionConfig,
)
from mace_core.data import (
    InputStandardization,
    ModelConstants,
    ResolvedE0s,
    ResolvedScaleShift,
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
from mace_core.outputs import ENERGY
from mace_core.units import dipole_unit
from torch import Tensor, nn

from mace_torch.kernels import load_canonical_state
from mace_torch.kernels.dtypes import ModelDtypes
from mace_torch.models.dipole import ChargeDipole
from mace_torch.models.energy import EnergyObservable
from mace_torch.models.model import MACEModel
from mace_torch.models.outputs import MACEOutputs
from mace_torch.models.readouts import (
    ObservableGroup,
    ObservableModule,
    ObservableReadout,
)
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
    AverageNeighbours,
    LearnedDensity,
)
from mace_torch.nn.product_basis import EquivariantProductBasisBlock
from mace_torch.nn.radial import (
    AgnesiTransform,
    IdentityTransform,
    SoftTransform,
    ZBLBasis,
)

__all__ = [
    "LayerShape",
    "build",
    "build_backbone",
    "build_convolution",
    "build_distance_transform",
    "build_edge_embedding",
    "build_feature_embedding",
    "build_interaction",
    "build_outputs",
    "build_pair_repulsion",
    "build_product",
    "layer_shapes",
    "load",
    "model_layout",
    "radial_basis_spec",
]

#: Where a model's canonical state holds its element table, as
#: ``atomic_numbers``.
_ELEMENT_TABLE_PATH = "backbone.element_embedding"


def build(
    config: ModelConfig,
    constants: ModelConstants,
    *,
    backend: KernelBackend,
    dtypes: ModelDtypes,
) -> MACEModel:
    """The model ``config`` describes, holding ``constants``: every part at
    its final shape, every learned weight at zero.

    The weights are drawn by
    :func:`~mace_torch.kernels.initialize_model_weights` with the run's seed,
    or loaded by :func:`load`.

    Args:
        config: The architecture and the declared observables.
        constants: Every value the model takes from its training data. Its
            heads are put in the order of ``config.scale_shift`` by name.
        backend: The kernel backend.
        dtypes: The dtypes the model is built with and the device it lives
            on, as :func:`~mace_torch.kernels.dtypes.model_dtypes` resolves
            them.

    Raises:
        ValueError: if an input the config standardizes has no
            standardization in ``constants``, or ``constants`` names other
            heads than the config, naming them.
    """
    backbone = build_backbone(
        config,
        constants.elements,
        avg_num_neighbors=constants.avg_num_neighbors,
        input_standardization=constants.input_standardization,
        backend=backend,
        precision=dtypes.precision,
    )
    outputs = build_outputs(
        config,
        backbone.layer_irreps,
        backbone.element_embedding.atomic_numbers,
        e0s=constants.e0s,
        scale_shift=constants.scale_shift,
        backend=backend,
        dtypes=dtypes,
    )
    return MACEModel(backbone, outputs).to(dtypes.device)


def load(
    config: ModelConfig,
    state: Mapping[str, Mapping[str, Tensor]],
    *,
    backend: KernelBackend,
    dtypes: ModelDtypes,
) -> MACEModel:
    """The saved model: the one ``config`` describes, holding ``state``.

    It is built for the elements of the state, whatever data the run has, with
    neutral constants. Every constant a model holds is in its state, so loading
    the state replaces each of them or fails.

    Args:
        config: The model section the state was saved with.
        state: A model's canonical state, ``{module path: {tensor name:
            tensor}}``.
        backend: The kernel backend, which need not be the one the state was
            saved under.
        dtypes: The dtypes the model is built with and its device.

    Raises:
        ValueError: if ``state`` holds no element table or one that is not
            ascending, or does not fit the model ``config`` describes: a
            tensor missing, unexpected or of another shape, each named.
    """
    constants = _neutral_constants(config, _saved_elements(state))
    model = build(config, constants, backend=backend, dtypes=dtypes)
    load_canonical_state(model, state)
    return model


def _saved_elements(state: Mapping[str, Mapping[str, Tensor]]) -> frozenset[int]:
    """The elements of the model ``state`` was saved from."""
    table = state.get(_ELEMENT_TABLE_PATH, {}).get("atomic_numbers")
    if table is None:
        raise ValueError(
            f"the state holds no element table at "
            f"'{_ELEMENT_TABLE_PATH}.atomic_numbers'; its paths are "
            f"{sorted(state)}."
        )
    return frozenset(table.tolist())


def _neutral_constants(config: ModelConfig, elements: frozenset[int]) -> ModelConstants:
    """Constants that change nothing, for a model whose own are loaded into
    it: 0 for an energy, a shift and a mean, 1 for a scale, a neighbour count
    and a standard deviation."""
    heads = tuple(config.scale_shift)
    return ModelConstants(
        elements=elements,
        avg_num_neighbors=1.0,
        e0s=ResolvedE0s(
            values={head: dict.fromkeys(elements, 0.0) for head in heads},
            provenance=dict.fromkeys(heads, "saved_model"),
        ),
        scale_shift=ResolvedScaleShift(
            heads=heads,
            scale=tuple(1.0 for _ in heads),
            shift=tuple(0.0 for _ in heads),
        ),
        input_standardization={
            name: InputStandardization(mean=0.0, std=1.0)
            for name in config.standardized_inputs()
        },
    )


# ---------------------------------------------------------------------------
# The backbone
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerShape:
    """What one layer reads and returns, one channel of each, derived from
    the layer's position and the declared observables.

    Attributes:
        irreps_in: The node features it reads: the element embedding's
            scalars in the first layer, every irrep of ``max_L`` after it.
        irreps_message: What its interaction returns and its product basis
            reads: every irrep of ``max_ell``.
        irreps_out: The node features it returns, which is also what a skip
            connection carries to the product basis: every irrep of
            ``max_L``, and in the last layer the irreps the heads read.
    """

    irreps_in: str
    irreps_message: str
    irreps_out: str


def layer_shapes(config: ModelConfig) -> tuple[LayerShape, ...]:
    """The shape of each of ``config.layers``, first to last."""
    scalar = str(Irreps.spherical_harmonics(0))
    hidden = str(Irreps.spherical_harmonics(config.max_L))
    message = str(Irreps.spherical_harmonics(config.max_ell))
    return tuple(
        LayerShape(
            irreps_in=scalar if index == 0 else hidden,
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
    input_standardization: Mapping[str, InputStandardization] | None = None,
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
        input_standardization: The mean and standard deviation over the
            training data of the input of every standardized embedding
            feature, by name.
        backend: The kernel backend.
        precision: The dtype name every part is built and computes in.
    """
    element_embedding = ElementEmbedding(atomic_numbers, config.num_channels, precision)
    edge_embedding = build_edge_embedding(config, backend=backend, precision=precision)
    interactions, products = [], []
    for layer, shape in zip(config.layers, layer_shapes(config), strict=True):
        interactions.append(
            build_interaction(
                config,
                layer.interaction,
                shape,
                edge_embedding,
                num_elements=element_embedding.num_elements,
                avg_num_neighbors=avg_num_neighbors,
                backend=backend,
                precision=precision,
            )
        )
        products.append(
            build_product(
                config,
                layer.correlation,
                shape,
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
        build_feature_embedding(
            config, input_standardization=input_standardization, precision=precision
        ),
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
        radial_basis_spec(config, precision=precision),
        build_distance_transform(config.distance_transform, precision=precision),
    )


def build_feature_embedding(
    config: ModelConfig,
    *,
    input_standardization: Mapping[str, InputStandardization] | None,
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
        input_standardization,
    )


def build_interaction(
    config: ModelConfig,
    interaction: InteractionConfig,
    shape: LayerShape,
    edge_embedding: EdgeEmbedding,
    *,
    num_elements: int,
    avg_num_neighbors: float,
    backend: KernelBackend,
    precision: Precision,
) -> Interaction:
    """The interaction block ``interaction`` names, of ``shape``.

    Args:
        config: The model section, for what every layer shares: the width
            and the radial network's hidden widths.
        interaction: The layer's interaction section, which decides the block.
        shape: What the layer reads and returns.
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
        case AgnosticInteractionConfig():
            convolution = build_convolution(
                config,
                interaction,
                shape,
                edge_embedding,
                avg_num_neighbors=avg_num_neighbors,
                backend=backend,
                precision=precision,
            )
            if interaction.residual:
                return ResidualInteractionBlock(
                    backend,
                    convolution,
                    irreps_skip_out=shape.irreps_out,
                    num_elements=num_elements,
                )
            return InteractionBlock(backend, convolution, num_elements=num_elements)
        case _ as unreachable:
            assert_never(unreachable)


def build_convolution(
    config: ModelConfig,
    interaction: AgnosticInteractionConfig,
    shape: LayerShape,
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
    return Convolution(
        backend,
        irreps_node=shape.irreps_in,
        irreps_edge=str(edge_embedding.edge_attribute_irreps),
        irreps_target=shape.irreps_message,
        num_radial=edge_embedding.num_radial,
        num_features=config.num_channels,
        radial_hidden=tuple(config.radial_mlp),
        envelope=interaction.envelope,
        normalization=(
            LearnedDensity()
            if interaction.density
            else AverageNeighbours(avg_num_neighbors)
        ),
        edge_members=edge_embedding.kernel_specs,
        precision=precision,
    )


def build_product(
    config: ModelConfig,
    correlation: int,
    shape: LayerShape,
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


def radial_basis_spec(config: ModelConfig, *, precision: Precision) -> RadialBasisSpec:
    """The kernel specification of ``config.radial_basis`` under the
    polynomial envelope of order ``config.cutoff.polynomial_order`` that ends
    at ``config.r_max``, in Angstrom."""
    radial_basis = config.radial_basis
    shared = {
        "num_basis": radial_basis.num_basis,
        "cutoff": config.r_max,
        "cutoff_order": config.cutoff.polynomial_order,
        "precision": precision,
    }
    match radial_basis:
        case BesselBasisConfig():
            return BesselBasisSpec(**shared, trainable=radial_basis.trainable)
        case GaussianBasisConfig():
            return GaussianBasisSpec(**shared, trainable=radial_basis.trainable)
        case ChebyshevBasisConfig():
            return ChebyshevBasisSpec(
                **shared, include_constant=radial_basis.include_constant
            )
        case _ as unreachable:
            assert_never(unreachable)


def build_distance_transform(
    distance_transform: DistanceTransformConfig, *, precision: Precision
) -> DistanceTransform:
    """The transform the section describes, holding its constants in
    ``precision``. The kind ``none`` is the transform that changes nothing."""
    match distance_transform:
        case NoDistanceTransformConfig():
            return IdentityTransform()
        case AgnesiTransformConfig():
            return AgnesiTransform(
                exponent_q=distance_transform.exponent_q,
                exponent_p=distance_transform.exponent_p,
                amplitude=distance_transform.amplitude,
                trainable=distance_transform.trainable,
                precision=precision,
            )
        case SoftTransformConfig():
            return SoftTransform(
                steepness=distance_transform.steepness,
                trainable=distance_transform.trainable,
                precision=precision,
            )
        case _ as unreachable:
            assert_never(unreachable)


# ---------------------------------------------------------------------------
# The outputs
# ---------------------------------------------------------------------------

#: The energy read out of the node embedding: one linear map per head, without
#: a gate.
_EMBEDDING_READOUT = ReadoutConfig(layers="last")


def build_pair_repulsion(
    config: ModelConfig, *, precision: Precision
) -> ZBLBasis | None:
    """The pair repulsion ``config.pair_repulsion`` names, for the energy
    observable, or ``None`` for a model without one."""
    match config.pair_repulsion:
        case NoPairRepulsionConfig():
            return None
        case ZBLPairRepulsionConfig():
            return ZBLBasis(
                polynomial_order=config.cutoff.polynomial_order, precision=precision
            )
        case _ as unreachable:
            assert_never(unreachable)


def build_outputs(
    config: ModelConfig,
    layer_irreps: Sequence[str],
    atomic_numbers: Tensor,
    *,
    e0s: ResolvedE0s,
    scale_shift: ResolvedScaleShift,
    backend: KernelBackend,
    dtypes: ModelDtypes,
) -> MACEOutputs:
    """The outputs of ``config``: one module per declared observable, read
    out as ``config.readout`` says, once per head of ``config.scale_shift``,
    and followed by what ``config.outputs`` adds.

    Args:
        config: The model section.
        layer_irreps: Each layer's node-feature declaration, as the backbone
            reports it in ``layer_irreps``.
        atomic_numbers: The element embedding's table,
            :attr:`ElementEmbedding.atomic_numbers`, which the columns of the
            isolated-atom energies follow.
        e0s: Every head's isolated-atom energies, which the energy reads.
        scale_shift: Every head's scale and shift, which the energy reads,
            put in the order of ``config.scale_shift`` by head name.
        backend: The kernel backend.
        dtypes: The model's dtypes. The energy takes all of them; every other
            observable computes at ``dtypes.compute``.
    """
    group_of = {name: group for group in config.readout.groups for name in group}
    observables: dict[str, nn.Module] = {}
    for declaration in config.observables.observables:
        members = group_of.get(declaration.name, (declaration.name,))
        key = "+".join(members)
        if key in observables:
            continue
        readout = _build_readout(
            config,
            members,
            layer_irreps,
            config.readout,
            backend=backend,
            precision=dtypes.precision,
        )
        if len(members) == 1:
            observables[key] = _build_observable(
                config,
                declaration,
                readout,
                atomic_numbers,
                e0s=e0s,
                scale_shift=scale_shift,
                backend=backend,
                dtypes=dtypes,
            )
        else:
            observables[key] = ObservableGroup(
                readout,
                {
                    member: _build_observable(
                        config,
                        config.observables.observable(member),
                        None,
                        atomic_numbers,
                        e0s=e0s,
                        scale_shift=scale_shift,
                        backend=backend,
                        dtypes=dtypes,
                    )
                    for member in members
                },
            )
    return MACEOutputs(observables, _build_charge_dipole(config))


def _build_readout(
    config: ModelConfig,
    members: Sequence[str],
    irreps: Sequence[str],
    readout: ReadoutConfig,
    *,
    backend: KernelBackend,
    precision: Precision,
) -> ObservableReadout:
    """One readout of the observables ``members`` name, out of node features
    of ``irreps`` per layer, once per head."""
    return ObservableReadout(
        backend,
        [config.observables.observable(member) for member in members],
        irreps,
        len(config.scale_shift),
        readout,
        precision=precision,
    )


def _build_observable(
    config: ModelConfig,
    declaration: ObservableSpec,
    readout: ObservableReadout | None,
    atomic_numbers: Tensor,
    *,
    e0s: ResolvedE0s,
    scale_shift: ResolvedScaleShift,
    backend: KernelBackend,
    dtypes: ModelDtypes,
) -> ObservableModule:
    """The module of one declared observable, with ``readout`` or, for a
    member of a group, with ``None``. The energy is its own module, which
    reads ``atomic_numbers``, ``e0s`` and ``scale_shift``."""
    if declaration.name == ENERGY:
        return _build_energy(
            config,
            declaration,
            readout,
            atomic_numbers,
            e0s=e0s,
            scale_shift=scale_shift,
            backend=backend,
            dtypes=dtypes,
        )
    return ObservableModule(
        declaration,
        readout,
        dtype=dtypes.compute,
        symmetric_matrix=declaration.name in config.outputs.symmetric_matrices,
        per_atom_name=config.outputs.atomic_contributions.get(declaration.name),
    )


def _build_energy(
    config: ModelConfig,
    declaration: ObservableSpec,
    readout: ObservableReadout | None,
    atomic_numbers: Tensor,
    *,
    e0s: ResolvedE0s,
    scale_shift: ResolvedScaleShift,
    backend: KernelBackend,
    dtypes: ModelDtypes,
) -> EnergyObservable:
    """The energy observable, with the pair repulsion and, when
    ``config.readout.from_embedding`` asks for one, the readout of the node
    embedding."""
    embedding_readout = None
    if config.readout.from_embedding:
        embedding_readout = _build_readout(
            config,
            [ENERGY],
            [f"{config.num_channels}x0e"],
            _EMBEDDING_READOUT,
            backend=backend,
            precision=dtypes.precision,
        )
    return EnergyObservable(
        declaration,
        readout,
        e0s,
        scale_shift.in_order(tuple(config.scale_shift)),
        atomic_numbers,
        zbl_in_scale_shift=(
            isinstance(config.pair_repulsion, ZBLPairRepulsionConfig)
            and config.pair_repulsion.scaled
        ),
        dtypes=dtypes,
        pair_repulsion=build_pair_repulsion(config, precision=dtypes.precision),
        embedding_readout=embedding_readout,
    )


def _build_charge_dipole(config: ModelConfig) -> ChargeDipole | None:
    """The charge part of the dipole, when ``config.outputs`` names where the
    charges come from."""
    source = config.outputs.dipole_charges
    if source == "none":
        return None
    dipole = config.observables.observable("dipole")
    return ChargeDipole(source, unit_factor=1.0 / dipole_unit(dipole.units))


# ---------------------------------------------------------------------------
# The graph layout
# ---------------------------------------------------------------------------


def model_layout(
    config: ModelConfig,
    atomic_numbers: Iterable[int],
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
        atomic_numbers: The elements the model supports, read from the model,
            such as its element embedding's table. A structure holding another
            element is refused when it is batched.
        precision: The dtype the model computes in, which the batches' floats
            take.
        targets: The observables and derivatives the loss fits.
        requirements: The batch requirements its batches are built with:
            the edge order the kernel backend reads.
    """
    return graph_layout(
        atomic_numbers,
        cutoff=config.r_max,
        heads=tuple(config.scale_shift),
        float_dtype=precision,
        inputs=config.data_inputs(),
        classes=config.input_classes(),
        targets=targets,
        requirements=requirements,
    )
