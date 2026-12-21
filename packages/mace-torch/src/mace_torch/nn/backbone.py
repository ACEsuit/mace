"""The backbone: node features in, node features out.

The first of the two layers the architecture is split into. It is a learned
descriptor and nothing else: **no readouts, no heads, no scale and shift, no
gradient calls**. Forces and stress are taken by a derivative engine around it,
which is what keeps a compiled graph whole. The model that holds it beside the
output layer is a separate class.

Four things it does not do, each replacing something the frozen tree does:

* It resolves no backend in ``forward``. Every op is built once from a
  kernel specification and held.
* It branches on no fusion attribute. A block asks the backend for a fused
  span once, at build, and the answer changes nothing it computes here.
* It holds nothing of a domain decomposition. ``forward`` is a function of
  a graph whose nodes it owns. A caller that splits a system across domains
  runs the same layers one at a time, through :meth:`MACEBackbone.embed`,
  :meth:`MACEBackbone.layer` and :meth:`MACEBackbone.collect`, with the ghost
  atoms as trailing node slots, and exchanges their features between the
  layers itself.
* It writes nothing into the graph it is given.

**What it saves** is what :func:`mace_torch.kernels.canonical_state`
collects from it: the element table and the learned weights, and the average
neighbour count in every convolution normalized by it. What the config fixes
is rebuilt from it.

**The graph.** A flat dict, read and never written. The backbone reads
``positions``, ``node_atomic_numbers``, ``edge_index`` and ``shifts``, and
with declared embedding features ``batch`` and each embedded input by name,
nothing else. The element one-hot is formed here from the atomic numbers, and
the edge vectors from the positions and the shifts, so a strain applied to
both upstream reaches every edge quantity.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import SupportsIndex, assert_never

import torch
from mace_core.clebsch_gordan.irreps import Irrep, Irreps
from mace_core.config.model import (
    DistanceTransformConfig,
    ModelConfig,
    NoDistanceTransformConfig,
)
from mace_core.data import InputMoments
from mace_core.graph.layout import input_field
from mace_core.kernels.precision import Precision
from mace_core.kernels.specs import (
    DistanceTransformSpec,
    KernelSpec,
    RadialBasisSpec,
    SphericalHarmonicsSpec,
)
from torch import Tensor, nn

from mace_torch.backends import require_built
from mace_torch.kernels.dtypes import TORCH_DTYPES
from mace_torch.nn.edges import EdgeInputs, edge_vectors
from mace_torch.nn.embedding import (
    ElementEmbedding,
    RadialEmbeddingBlock,
    build_distance_transform,
    radial_basis_spec,
)
from mace_torch.nn.feature_embedding import JointFeatureEmbedding
from mace_torch.nn.interaction import (
    InteractionBlock,
    NonLinearInteractionBlock,
    ResidualInteractionBlock,
)
from mace_torch.nn.product_basis import EquivariantProductBasisBlock

__all__ = [
    "LayerInputs",
    "MACEBackbone",
    "NodeFeatures",
]


@dataclass(frozen=True, eq=False)
class LayerInputs:
    """What every layer reads besides the previous layer's features.

    Formed once by :meth:`MACEBackbone.embed` and handed unchanged to every
    :meth:`MACEBackbone.layer` and to :meth:`MACEBackbone.collect`. Every
    field covers every node of the graph, ghosts included. The first three
    are the edge part and the rest the node part.

    Attributes:
        edges: The edge vectors with what the interactions derive from them,
            each computed by the first layer that reads it.
        sender: ``[n_edges]``, int64, row 0 of the edge index.
        receiver: ``[n_edges]``, int64, row 1 of the edge index.
        node_attrs: ``[n_nodes, n_elements]``, the element one-hot, in the
            model's precision.
        element_index: ``[n_nodes]``, int64, each node's column of the
            element table.
        product_element_index: ``[n_nodes]``, int64, the element each
            product basis contracts with: ``element_index``, or all zeros for
            an element-agnostic product.
        embedding: ``[n_nodes, num_channels]``, what the first layer reads.
        num_nodes: The node count, the number of rows every layer's input
            has.

    Fields are tensors, so two instances compare by identity.
    """

    edges: EdgeInputs
    sender: Tensor
    receiver: Tensor
    node_attrs: Tensor
    element_index: Tensor
    product_element_index: Tensor
    embedding: Tensor
    num_nodes: int


@dataclass(frozen=True, eq=False)
class NodeFeatures:
    """Every layer's node features, the backbone's whole output.

    Attributes:
        layers: One ``[n_nodes, dim_layer]`` tensor per interaction, grouped
            by irrep in the canonical ``mul_ir``. The last layer carries
            ``last_layer_irreps``, its scalars by default.
        node_attrs: ``[n_nodes, n_elements]``, the element one-hot the
            backbone formed, in the model's precision.
        element_index: ``[n_nodes]``, int64, each node's column of the
            element table, the index the one-hot was formed from.
        embedding: ``[n_nodes, num_channels]``, what the first layer reads:
            the element embedding, with the feature embedding added.

    What reads the elements after the backbone reads ``node_attrs`` and
    ``element_index`` and forms no lookup of its own. From a caller that
    ran the layers with ``num_local``, every field holds the local nodes
    only. Fields are tensors, so two instances compare by identity.
    """

    layers: tuple[Tensor, ...]
    node_attrs: Tensor
    element_index: Tensor
    embedding: Tensor


@contextlib.contextmanager
def _default_dtype(dtype: torch.dtype) -> Iterator[None]:
    """Build modules that take their dtype from the process default in ``dtype``.

    The radial embedding's constants, the Bessel frequencies and the covalent
    radii among them, are computed at construction in the default dtype. A
    float64 model built under a float32 default would compute them in float32
    and cast them, which is a different model from the first digit that
    matters.
    """
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


# ---------------------------------------------------------------------------
# Construction helpers. Each answers one question about the configuration.
# ---------------------------------------------------------------------------


def _edge_members(
    radial: RadialBasisSpec,
    harmonics: SphericalHarmonicsSpec,
    transform: DistanceTransformConfig,
    precision: Precision,
) -> tuple[KernelSpec, ...]:
    """The specifications of what every edge convolution starts from.

    The radial basis with its envelope, the harmonics, and the distance
    transform when there is one. The radial basis states whether the envelope
    multiplies the basis or the radial networks' output, so a backend that
    handles only one of the two declines the other.
    """
    members: tuple[KernelSpec, ...] = (radial, harmonics)
    if not isinstance(transform, NoDistanceTransformConfig):
        members += (DistanceTransformSpec(kind=transform.kind, precision=precision),)
    return members


def _split_channels(irreps: str) -> tuple[str, int]:
    """A whole declaration as one channel's and the channel count.

    Its terms share one multiplicity: ``ModelConfig`` refuses ``edge_irreps``
    otherwise.
    """
    terms = Irreps.parse(irreps).terms
    return "+".join(str(ir) for _, ir in terms), terms[0][0]


def _nonlinear_up_projection(
    config: ModelConfig, first: bool, irreps_node: str, num_features: int
) -> tuple[str, int]:
    """What a ``nonlinear`` layer convolves: one channel's irreps and the width.

    Three cases:

    * Without ``edge_irreps``, and in the first layer unless
      ``use_edge_irreps_first`` is set, the node features as they come in.
    * In the first layer with ``use_edge_irreps_first``, the scalars of
      ``edge_irreps`` only.
    * In every later layer, ``edge_irreps`` whole.
    """
    if config.edge_irreps is None or (first and not config.use_edge_irreps_first):
        return irreps_node, num_features
    if first:
        return "0e", Irreps.parse(config.edge_irreps).multiplicity(Irrep(0, 1))
    return _split_channels(config.edge_irreps)


class MACEBackbone(nn.Module):
    """The equivariant message-passing backbone, a learned descriptor.

    Three parts, built in this order in ``__init__`` and run in it by
    :meth:`forward`, which is :meth:`embed`, :meth:`layer` once per layer
    and :meth:`collect`:

    * **Edges.** The spherical harmonics and the radial embedding of every
      edge vector, computed once and read by every layer.
    * **Nodes.** The element embedding: each node's column of the element
      table, its one-hot, and the learned scalars the first layer reads.
    * **Layers.** ``num_interactions`` pairs of an interaction block and a
      product basis block. Every layer's features are kept: they are the
      descriptors.

    Args:
        backend: The kernel backend. Consulted at construction only.
        config: The architecture. Its ``clebsch_gordan_basis`` reaches every
            symmetric contraction's specification unchanged.
        atomic_numbers: The elements, in any order. The element embedding
            holds them ascending, each once, as the columns of the element
            one-hot, and saves that table, so a model built from a saved state
            reads it from there.
        avg_num_neighbors: The dataset's average neighbour count, the
            normalization of every block without a learned density.
        precision: The dtype name every op is built and computes in.
        input_moments: The moments over the training data of the input of
            every standardized embedding feature, by name, as
            :func:`~mace_core.data.measure_input_moments` gives them. The
            embedding saves them, so a model built from a saved state reads
            them from there, as it does its isolated-atom energies.
    """

    def __init__(
        self,
        backend,
        config: ModelConfig,
        atomic_numbers: Iterable[SupportsIndex],
        avg_num_neighbors: float = 1.0,
        precision: Precision = "float64",
        input_moments: Mapping[str, InputMoments] | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.precision = precision
        self.num_features = config.num_channels

        # Edges.
        harmonics = SphericalHarmonicsSpec(lmax=config.max_ell, precision=precision)
        radial = radial_basis_spec(
            config.radial_basis,
            config.cutoff,
            config.r_max,
            apply_cutoff=config.apply_cutoff,
            precision=precision,
        )
        self.spherical_harmonics = require_built(backend, harmonics)
        # The distance transform is the model's own module, not an op, so it
        # takes the precision from the default dtype it is built under.
        with _default_dtype(TORCH_DTYPES[precision]):
            self.radial_embedding = RadialEmbeddingBlock(
                require_built(backend, radial),
                build_distance_transform(config.distance_transform),
            )
        # What every convolution produces and every product basis reads.
        target_irreps = str(Irreps.spherical_harmonics(config.max_ell))
        edge_members = _edge_members(
            radial, harmonics, config.distance_transform, precision
        )

        # Nodes.
        self.element_embedding = ElementEmbedding(
            atomic_numbers, self.num_features, precision
        )
        self.feature_embedding = (
            JointFeatureEmbedding(
                [
                    (feature, input_field(config.observables.input(feature.name)))
                    for feature in config.embedding_features
                ],
                self.num_features,
                TORCH_DTYPES[precision],
                input_moments,
            )
            if config.embedding_features
            else None
        )

        # Layers. The first reads the element embedding's scalars, every later
        # one the hidden irreps, and the last returns `last_layer_irreps`.
        hidden_irreps = str(Irreps.spherical_harmonics(config.max_L))
        last = config.num_interactions - 1
        interactions, products, layer_irreps = [], [], []
        for layer in range(config.num_interactions):
            irreps_in = "0e" if layer == 0 else hidden_irreps
            irreps_out = config.last_layer_irreps if layer == last else hidden_irreps
            interactions.append(
                self._build_interaction(
                    backend,
                    layer,
                    irreps_in,
                    irreps_out,
                    target_irreps,
                    edge_members,
                    avg_num_neighbors,
                )
            )
            products.append(self._build_product(backend, target_irreps, irreps_out))
            layer_irreps.append(
                str(Irreps.parse(irreps_out).with_channels(self.num_features))
            )
        self.interactions = nn.ModuleList(interactions)
        self.products = nn.ModuleList(products)
        #: Each layer's output declaration, grouped.
        self.layer_irreps = tuple(layer_irreps)

    # ------------------------------------------------------------------
    # Construction. The builders read what the backbone keeps from ``self``
    # and take what ``__init__`` derives along the way as arguments.
    # ------------------------------------------------------------------

    def _build_interaction(
        self,
        backend,
        layer: int,
        irreps_in: str,
        irreps_out: str,
        target_irreps: str,
        edge_members: tuple[KernelSpec, ...],
        avg_num_neighbors: float,
    ) -> nn.Module:
        """The interaction block of layer ``layer``, of the kind it names.

        Args:
            irreps_in: One channel of the node features the layer reads.
            irreps_out: One channel of the features the layer returns, which
                is what a skip connection carries to the product basis.
            target_irreps: One channel of what the convolution produces.
        """
        config = self.config
        kind = config.interaction_of(layer)
        common = {
            "irreps_node": irreps_in,
            "irreps_edge": target_irreps,
            "irreps_target": target_irreps,
            "num_radial": self.radial_embedding.num_basis,
            "num_features": self.num_features,
            "num_elements": self.element_embedding.num_elements,
            "radial_hidden": tuple(config.radial_mlp),
            "precision": self.precision,
            "envelope_outside": not config.apply_cutoff,
            "edge_members": edge_members,
        }
        if kind == "nonlinear":
            irreps_up, num_up_features = _nonlinear_up_projection(
                config, layer == 0, irreps_in, self.num_features
            )
            return NonLinearInteractionBlock(
                backend,
                irreps_up=irreps_up,
                irreps_skip_out=irreps_out,
                num_up_features=num_up_features,
                **common,
            )
        elif kind in ("plain", "density"):
            return InteractionBlock(
                backend,
                avg_num_neighbors=avg_num_neighbors,
                learned_density=kind == "density",
                **common,
            )
        elif kind in ("residual", "density_residual"):
            return ResidualInteractionBlock(
                backend,
                irreps_skip_out=irreps_out,
                avg_num_neighbors=avg_num_neighbors,
                learned_density=kind == "density_residual",
                **common,
            )
        assert_never(kind)

    def _build_product(
        self, backend, target_irreps: str, irreps_out: str
    ) -> EquivariantProductBasisBlock:
        """The product basis block from ``target_irreps`` to ``irreps_out``."""
        config = self.config
        return EquivariantProductBasisBlock(
            backend,
            irreps_in=target_irreps,
            irreps_out=irreps_out,
            correlation=config.correlation,
            num_elements=(
                1
                if config.use_agnostic_product
                else self.element_embedding.num_elements
            ),
            num_features=self.num_features,
            basis=config.clebsch_gordan_basis,
            precision=self.precision,
        )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, graph: Mapping[str, Tensor]) -> NodeFeatures:
        """Every layer's node features, for a graph whose nodes are all local.

        Args:
            graph: The flat dict. Read, never written.
        """
        features, inputs = self.embed(graph)
        layers = []
        for index in range(len(self.interactions)):
            features = self.layer(index, features, inputs)
            layers.append(features)
        return self.collect(layers, inputs)

    # ------------------------------------------------------------------
    # The steps of forward. A caller that owns only some of the graph's
    # nodes runs them itself and exchanges between the layers: ``embed``,
    # then for each layer past the first its exchange followed by ``layer``,
    # then ``collect``. The steps are differentiable and detach nothing.
    # ------------------------------------------------------------------

    def embed(self, graph: Mapping[str, Tensor]) -> tuple[Tensor, LayerInputs]:
        """What the first layer reads, and what every layer reads.

        Args:
            graph: The flat dict. Read, never written. Ghost atoms are its
                trailing node slots, with every edge into a local node.

        Returns:
            ``[n_nodes, num_channels]``, the element embedding with the
            feature embedding added, and the :class:`LayerInputs` to hand to
            every :meth:`layer` and to :meth:`collect`.
        """
        sender, receiver = graph["edge_index"][0], graph["edge_index"][1]
        element = self.element_embedding(graph["node_atomic_numbers"])
        embedding = element.features
        if self.feature_embedding is not None:
            embedding = embedding + self.feature_embedding(graph)
        inputs = LayerInputs(
            edges=self._edge_inputs(graph, sender, receiver),
            sender=sender,
            receiver=receiver,
            node_attrs=element.one_hot,
            element_index=element.index,
            product_element_index=(
                torch.zeros_like(element.index)
                if self.config.use_agnostic_product
                else element.index
            ),
            embedding=embedding,
            num_nodes=graph["positions"].shape[0],
        )
        return embedding, inputs

    def layer(
        self,
        index: int,
        features: Tensor,
        inputs: LayerInputs,
        num_local: int | None = None,
    ) -> Tensor:
        """Layer ``index``: its interaction, then its product basis.

        Every node, ghosts included, takes part in the convolution as a
        sender. A ghost's own message is incomplete, its neighbours living in
        another domain, so only the first ``num_local`` nodes go on to the
        product basis.

        Args:
            index: Which layer, from 0.
            features: ``[n_nodes, width]``, one row per node of the graph.
                For layer 0, what :meth:`embed` returned. For a later layer,
                the previous layer's result, which a caller with ghosts has
                first exchanged into every node's slots. Only the row count
                is checked here: the width is whatever the layer reads.
            inputs: What :meth:`embed` returned.
            num_local: How many leading nodes are local. ``None`` means every
                node.

        Returns:
            ``[num_local, width]``, what the next layer reads and what
            :meth:`collect` takes as this layer's features.
        """
        if features.shape[0] != inputs.num_nodes:
            raise ValueError(
                f"layer {index} was given features for {features.shape[0]} "
                f"node(s) and the graph has {inputs.num_nodes}. A layer reads "
                f"one row per node, ghosts included: past the first layer, "
                f"exchange the previous layer's local features into every "
                f"node's slots before calling it."
            )
        local = slice(num_local)
        message, carried = self.interactions[index](
            features,
            inputs.edges,
            inputs.node_attrs,
            inputs.sender,
            inputs.receiver,
            inputs.num_nodes,
        )
        return self.products[index](
            message[local],
            inputs.product_element_index[local],
            None if carried is None else carried[local],
        )

    def collect(
        self,
        layers: Sequence[Tensor],
        inputs: LayerInputs,
        num_local: int | None = None,
    ) -> NodeFeatures:
        """The backbone's output, from what each :meth:`layer` returned.

        Args:
            layers: Each layer's result, in order.
            inputs: What :meth:`embed` returned.
            num_local: How many leading nodes are local, as given to
                :meth:`layer`. ``None`` means every node.
        """
        local = slice(num_local)
        return NodeFeatures(
            layers=tuple(layers),
            node_attrs=inputs.node_attrs[local],
            element_index=inputs.element_index[local],
            embedding=inputs.embedding[local],
        )

    def _edge_inputs(
        self, graph: Mapping[str, Tensor], sender: Tensor, receiver: Tensor
    ) -> EdgeInputs:
        """The edge vectors, with what every layer derives from them."""
        return EdgeInputs(
            edge_vectors(graph, sender, receiver),
            graph["node_atomic_numbers"],
            graph["edge_index"],
            self.spherical_harmonics,
            self.radial_embedding,
        )

    # ------------------------------------------------------------------
    # Atomic descriptors
    # ------------------------------------------------------------------

    def atomic_descriptors(
        self,
        features: NodeFeatures,
        num_layers: int = -1,
        invariants_only: bool = True,
    ) -> Tensor:
        """The atomic descriptors, from the layers' node features.

        Args:
            features: What :meth:`forward` returned.
            num_layers: How many layers to keep, from the first. ``-1`` keeps
                every one.
            invariants_only: Keep only each layer's scalar channels. A layer
                without scalars, such as a dipole model's last, gives none.

        Returns:
            ``[n_nodes, width]``, the kept layers side by side. With
            ``invariants_only`` the width is ``num_channels`` per layer that
            has scalars.
        """
        count = len(features.layers) if num_layers == -1 else num_layers
        if not 1 <= count <= len(features.layers):
            raise ValueError(
                f"num_layers={num_layers} is not a layer count of this backbone; "
                f"it is -1 or between 1 and {len(features.layers)}."
            )
        pieces = []
        for layer, irreps in zip(
            features.layers[:count], self.layer_irreps, strict=False
        ):
            if not invariants_only:
                pieces.append(layer)
                continue
            multiplicity, irrep = Irreps.parse(irreps).terms[0]
            if irrep.degree == 0 and irrep.parity == 1:
                pieces.append(layer[:, :multiplicity])
        if not pieces:
            raise ValueError(
                f"none of the first {count} layer(s) carries scalars, "
                f"{list(self.layer_irreps[:count])}; ask for more layers or "
                f"for invariants_only=False."
            )
        return torch.cat(pieces, dim=-1)
