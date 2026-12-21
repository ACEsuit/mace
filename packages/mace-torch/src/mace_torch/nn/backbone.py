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

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from mace_core.clebsch_gordan.irreps import Irreps
from mace_core.kernels.precision import Precision
from torch import Tensor, nn

from mace_torch.nn.edges import EdgeInputs
from mace_torch.nn.embedding import EdgeEmbedding, ElementEmbedding
from mace_torch.nn.feature_embedding import JointFeatureEmbedding
from mace_torch.nn.interaction import Interaction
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
    embedding: Tensor
    num_nodes: int


@dataclass(frozen=True, eq=False)
class NodeFeatures:
    """Every layer's node features, the backbone's whole output.

    Attributes:
        layers: One ``[n_nodes, dim_layer]`` tensor per interaction, grouped
            by irrep in the canonical ``mul_ir``. The last layer carries the
            irreps the declared observables have, scalars for an energy.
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


class MACEBackbone(nn.Module):
    """The equivariant message-passing backbone, a learned descriptor.

    It builds nothing. It takes its parts built, checks that they fit, holds
    them and runs them: :meth:`forward` is :meth:`embed`, :meth:`layer` once
    per layer and :meth:`collect`. What makes the parts from a configuration
    is :mod:`mace_torch.models.build`.

    * **Edges.** The spherical harmonics and the radial embedding of every
      edge vector, computed once and read by every layer.
    * **Nodes.** The element embedding: each node's column of the element
      table, its one-hot, and the learned scalars the first layer reads,
      with the feature embedding added when there is one.
    * **Layers.** Pairs of an interaction block and a product basis block,
      by index. Every layer's features are kept: they are the descriptors.

    Args:
        element_embedding: The element table and each element's embedding.
        edge_embedding: The harmonics and the radial embedding.
        interactions: One interaction block per layer.
        products: One product basis block per layer, paired with
            ``interactions`` by index.
        feature_embedding: The joint embedding of the model's embedding
            features, or ``None`` for a model without any.

    Raises:
        ValueError: If the parts do not fit, naming both sides: the two lists
            differ in length; a part reads something other than what the part
            before it returns; an interaction reads other harmonics or
            another radial width than the edge embedding gives; the feature
            embedding and the element embedding differ in width; or the
            parts were built in different precisions.
    """

    def __init__(
        self,
        element_embedding: ElementEmbedding,
        edge_embedding: EdgeEmbedding,
        interactions: Sequence[Interaction],
        products: Sequence[EquivariantProductBasisBlock],
        feature_embedding: JointFeatureEmbedding | None = None,
    ) -> None:
        super().__init__()
        _check_parts_fit(
            element_embedding, edge_embedding, interactions, products, feature_embedding
        )
        #: The dtype name every part was built in.
        self.precision: Precision = element_embedding.precision
        self.element_embedding = element_embedding
        self.edge_embedding = edge_embedding
        self.feature_embedding = feature_embedding
        self.interactions = nn.ModuleList(interactions)
        self.products = nn.ModuleList(products)
        #: The channel count of the element embedding, and of every layer.
        self.num_features = element_embedding.weight.shape[1]
        #: Each layer's output declaration, grouped. The last is what the
        #: heads read, and each head checks what it reads against it.
        self.layer_irreps = tuple(str(product.irreps_out) for product in products)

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
            edges=self.edge_embedding(graph, sender, receiver),
            sender=sender,
            receiver=receiver,
            node_attrs=element.one_hot,
            element_index=element.index,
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
            inputs.element_index[local],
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


def _check_parts_fit(
    element_embedding: ElementEmbedding,
    edge_embedding: EdgeEmbedding,
    interactions: Sequence[Interaction],
    products: Sequence[EquivariantProductBasisBlock],
    feature_embedding: JointFeatureEmbedding | None,
) -> None:
    """Refuse parts that do not make one backbone, naming both sides.

    It reads what each part says about itself, ``irreps_in``, ``irreps_out``,
    ``edge_attribute_irreps``, ``num_radial`` and ``precision``, and never an
    op inside a block, so it is the same check for every kind of block.
    """
    if len(interactions) != len(products) or not interactions:
        raise ValueError(
            f"a backbone pairs each interaction with a product basis, in at "
            f"least one layer, and it was given {len(interactions)} "
            f"interaction(s) and {len(products)} product basis block(s)."
        )
    named = {"the element embedding": element_embedding}
    if feature_embedding is not None:
        named["the feature embedding"] = feature_embedding
        if feature_embedding.irreps_out != element_embedding.irreps_out:
            raise ValueError(
                f"the feature embedding is added to the element embedding, and "
                f"it returns '{feature_embedding.irreps_out}' while the element "
                f"embedding returns '{element_embedding.irreps_out}'."
            )
    named["the edge embedding"] = edge_embedding

    previous, features = "the element embedding", element_embedding.irreps_out
    for index, (interaction, product) in enumerate(
        zip(interactions, products, strict=True)
    ):
        named[f"interaction {index}"] = interaction
        named[f"product basis {index}"] = product
        if interaction.irreps_in != features:
            raise ValueError(
                f"interaction {index} reads '{interaction.irreps_in}', and "
                f"{previous} returns '{features}'."
            )
        if product.irreps_in != interaction.irreps_out:
            raise ValueError(
                f"product basis {index} reads '{product.irreps_in}', and "
                f"interaction {index} returns '{interaction.irreps_out}'."
            )
        if interaction.edge_attribute_irreps != edge_embedding.edge_attribute_irreps:
            raise ValueError(
                f"interaction {index} reads the edge attributes "
                f"'{interaction.edge_attribute_irreps}', and the edge embedding "
                f"gives '{edge_embedding.edge_attribute_irreps}'."
            )
        if interaction.num_radial != edge_embedding.num_radial:
            raise ValueError(
                f"interaction {index} reads {interaction.num_radial} radial "
                f"feature(s), and the edge embedding gives "
                f"{edge_embedding.num_radial}."
            )
        previous, features = f"product basis {index}", product.irreps_out

    precisions = {name: part.precision for name, part in named.items()}
    if len(set(precisions.values())) > 1:
        raise ValueError(
            f"every part of a backbone is built in one precision, and these "
            f"were built in several: {precisions}."
        )
