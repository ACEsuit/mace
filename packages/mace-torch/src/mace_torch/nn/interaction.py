"""Message passing: the interaction blocks, on the kernel backend's ops.

Every equivariant operation is an op the backend built from a kernel
specification when the block was constructed: the linears, the convolution,
the skip connection, the radial networks and the reduction.

Two standard blocks and one nonlinear block, each a different function:

* :class:`InteractionBlock` applies its skip connection **to the message**,
  which replaces it.
* :class:`ResidualInteractionBlock` takes its skip from the **input** and
  hands it onward, for the product basis to add after its contraction.
* :class:`NonLinearInteractionBlock` is a convolution conditioned on both
  elements, normalized by a learned density and two trained scalars, and
  gated.

The two standard blocks hold one :class:`Convolution`, which divides its
message by the normalization it is built with, one of
:mod:`mace_torch.nn.normalization`'s two.

**The cutoff envelope** is multiplied in once per radial network, where that
network's specification places it (:func:`~mace_torch.nn.edges.envelope_of`):
into the basis the network reads, or into what is computed from its output.

**Conventions of the standard blocks.** The linears mix channels: they map
between declarations that carry multiplicity. The convolution keeps its paths
apart, and the linear after it mixes them with independent weights. The
normalization comes after that linear.

Features are grouped by irrep between ops, the canonical ``mul_ir`` over the
declaration expanded to the channel count.

**What every block says about itself**, for the backbone to check that its
parts fit: ``irreps_in``, the node features it reads, and ``irreps_out``, the
message it returns, both whole :class:`~mace_core.clebsch_gordan.irreps.Irreps`
with their channel count; ``edge_attribute_irreps`` and ``num_radial``, the
harmonics and the radial embedding it reads off the edges; ``irreps_carried``,
the skip it hands to the product basis, or ``None``; and ``precision``.
"""

from __future__ import annotations

import torch
from mace_core.clebsch_gordan.irreps import Irrep, Irreps
from mace_core.kernels.precision import Precision
from mace_core.kernels.protocol import KernelBackend
from mace_core.kernels.specs import (
    ChannelwiseTPConvSpec,
    EnvelopePlacement,
    FullyConnectedTPSpec,
    KernelSpec,
    LayerNormSiluMLPSpec,
    LinearSpec,
    NormalizedSiluMLPSpec,
    SegmentReduceSpec,
)
from torch import Tensor, nn

from mace_torch.backends import require_built
from mace_torch.kernels.dtypes import TORCH_DTYPES
from mace_torch.kernels.initialization import uniform_like
from mace_torch.nn.edges import EdgeInputs, envelope_of
from mace_torch.nn.gate import Gate, gate_input_irreps
from mace_torch.nn.normalization import Normalization

__all__ = [
    "Convolution",
    "Interaction",
    "InteractionBlock",
    "NonLinearInteractionBlock",
    "ResidualInteractionBlock",
]

#: The hidden width of the nonlinear block's density network. Fixed: it is
#: the shape of saved weights.
_NONLINEAR_DENSITY_HIDDEN = (64,)

#: The initial ``alpha`` of the nonlinear block's normalization
#: ``alpha + beta * density``.
_INITIAL_ALPHA = 20.0

#: The initial element embeddings of the nonlinear block are uniform on
#: plus or minus this bound.
_ELEMENT_EMBEDDING_BOUND = 1e-3


def _ask_for_span(
    backend: KernelBackend, members: tuple[KernelSpec, ...]
) -> object | None:
    """The backend's answer for a whole edge convolution, asked once at build.

    ``None`` builds the block op by op. An accepted span must hold no state,
    so that a block's checkpoint is the same whatever the backend answered.

    Raises:
        ValueError: If the span holds state.
    """
    span = backend.make_interaction_layer(members)
    if isinstance(span, nn.Module) and (held := list(span.state_dict())):
        raise ValueError(
            f"the span {type(span).__name__} holds {held}. A span is handed "
            f"what it computes with on every call and holds nothing, so that a "
            f"block's checkpoint does not depend on whether it was fused."
        )
    return span


class Convolution(nn.Module):
    """What the standard blocks share: up, convolve, mix, normalize.

    Args:
        backend: The kernel backend.
        irreps_node: One channel's node features.
        irreps_edge: The edge attributes, the spherical harmonics.
        irreps_target: One channel's message, the irreps the convolution keeps.
        num_radial: The radial embedding's width.
        num_features: The channel count.
        radial_hidden: The radial network's hidden widths.
        envelope: Where the cutoff envelope is multiplied in: ``"basis"``,
            into the radial basis the radial network reads, or ``"output"``,
            into what it returns. Recorded on the radial network's
            specification, where a fused span reads it.
        normalization: What divides the message.
        edge_members: The kernel specifications of the radial basis, the
            harmonics and the distance transform the convolution starts from.
        precision: The dtype name every op is built at.

    Raises:
        ValueError: If ``normalization`` was built in another precision, or
            its density network places the envelope elsewhere.
    """

    def __init__(
        self,
        backend: KernelBackend,
        *,
        irreps_node: str,
        irreps_edge: str,
        irreps_target: str,
        num_radial: int,
        num_features: int,
        radial_hidden: tuple[int, ...],
        envelope: EnvelopePlacement,
        normalization: Normalization,
        edge_members: tuple[KernelSpec, ...],
        precision: Precision,
    ) -> None:
        super().__init__()
        if normalization.precision != precision:
            raise ValueError(
                f"the convolution is built in {precision!r} and its "
                f"normalization in {normalization.precision!r}."
            )
        convolution = ChannelwiseTPConvSpec(
            irreps_node=irreps_node,
            irreps_edge=irreps_edge,
            irreps_out=irreps_target,
            num_features=num_features,
            precision=precision,
        )
        elsewhere = [
            spec.envelope
            for spec in normalization.kernel_specs
            if isinstance(spec, NormalizedSiluMLPSpec) and spec.envelope != envelope
        ]
        if elsewhere:
            raise ValueError(
                f"the convolution places the envelope on the {envelope} and its "
                f"normalization's density network on the {elsewhere[0]}; an "
                f"interaction has one placement."
            )
        self.precision: Precision = precision
        self.num_features = num_features
        self.num_paths = len(convolution.paths)
        self.irreps_in = Irreps.parse(irreps_node).with_channels(num_features)
        self.irreps_out = Irreps.parse(irreps_target).with_channels(num_features)
        self.edge_attribute_irreps = Irreps.parse(irreps_edge)
        self.num_radial = num_radial

        node_flat = str(self.irreps_in)
        self.linear_up = backend.make_linear(
            LinearSpec(irreps_in=node_flat, irreps_out=node_flat, precision=precision)
        )
        self.convolution = backend.make_channelwise_tp_conv(convolution)
        weights = NormalizedSiluMLPSpec(
            channels=(num_radial, *radial_hidden, self.num_paths * num_features),
            envelope=envelope,
            precision=precision,
        )
        self.radial_mlp = require_built(backend, weights)
        self.envelope = envelope_of(weights.envelope)
        self.linear = backend.make_linear(
            LinearSpec(
                irreps_in=str(
                    Irreps.parse(convolution.irreps_paths).with_channels(num_features)
                ),
                irreps_out=str(self.irreps_out),
                precision=precision,
            )
        )
        self.normalization = normalization
        self.span_members = (
            *edge_members,
            weights,
            convolution,
            *normalization.kernel_specs,
        )
        #: The backend's fused op for the whole convolution, or ``None``. Held
        #: for the backend; the forward here runs op by op.
        self.span = _ask_for_span(backend, self.span_members)

    def forward(
        self,
        node_features: Tensor,
        edges: EdgeInputs,
        sender: Tensor,
        receiver: Tensor,
        num_nodes: int,
    ) -> Tensor:
        """Grouped node features in, the grouped normalized message out."""
        mapped = self.linear_up(node_features)
        weights = self.envelope.cut(
            self.radial_mlp(self.envelope.network_input(edges)), edges
        )
        message = self.convolution(
            mapped,
            edges.attributes,
            weights.reshape(-1, self.num_paths, self.num_features),
            sender,
            receiver,
            num_nodes,
        )
        return self.normalization(self.linear(message), edges, receiver, num_nodes)


class InteractionBlock(nn.Module):
    """The plain block: the skip is applied to the message and replaces it.

    Args:
        backend: The kernel backend.
        convolution: The convolution, built for this block. Saved as ``body``.
        num_elements: How many elements, the skip's second input.
    """

    #: It carries no skip to the product basis.
    irreps_carried: None = None

    def __init__(
        self, backend: KernelBackend, convolution: Convolution, *, num_elements: int
    ) -> None:
        super().__init__()
        self.body = convolution
        self.precision: Precision = convolution.precision
        self.irreps_in = convolution.irreps_in
        self.irreps_out = convolution.irreps_out
        self.edge_attribute_irreps = convolution.edge_attribute_irreps
        self.num_radial = convolution.num_radial
        message_irreps = str(convolution.irreps_out)
        self.skip = backend.make_fully_connected_tp(
            FullyConnectedTPSpec(
                irreps_in1=message_irreps,
                irreps_in2=f"{num_elements}x0e",
                irreps_out=message_irreps,
                precision=convolution.precision,
            )
        )

    def forward(
        self,
        node_features: Tensor,
        edges: EdgeInputs,
        node_attrs: Tensor,
        sender: Tensor,
        receiver: Tensor,
        num_nodes: int,
    ) -> tuple[Tensor, Tensor | None]:
        """The message, grouped, and no skip to carry."""
        message = self.body(node_features, edges, sender, receiver, num_nodes)
        return self.skip(message, node_attrs), None


class ResidualInteractionBlock(nn.Module):
    """The residual block: the skip is taken from the input and carried onward.

    The product basis adds it after its contraction, so the skip's output
    declaration is the product basis's.

    Args:
        backend: The kernel backend.
        convolution: The convolution, built for this block. Saved as ``body``.
        irreps_skip_out: One channel's declaration of what the skip produces,
            the product basis's output.
        num_elements: How many elements, the skip's second input.
    """

    def __init__(
        self,
        backend: KernelBackend,
        convolution: Convolution,
        *,
        irreps_skip_out: str,
        num_elements: int,
    ) -> None:
        super().__init__()
        self.body = convolution
        self.precision: Precision = convolution.precision
        self.irreps_in = convolution.irreps_in
        self.irreps_out = convolution.irreps_out
        self.edge_attribute_irreps = convolution.edge_attribute_irreps
        self.num_radial = convolution.num_radial
        #: What the skip carries to the product basis, with its channel count.
        self.irreps_carried = Irreps.parse(irreps_skip_out).with_channels(
            convolution.num_features
        )
        self.skip = backend.make_fully_connected_tp(
            FullyConnectedTPSpec(
                irreps_in1=str(convolution.irreps_in),
                irreps_in2=f"{num_elements}x0e",
                irreps_out=str(self.irreps_carried),
                precision=convolution.precision,
            )
        )

    def forward(
        self,
        node_features: Tensor,
        edges: EdgeInputs,
        node_attrs: Tensor,
        sender: Tensor,
        receiver: Tensor,
        num_nodes: int,
    ) -> tuple[Tensor, Tensor]:
        """The message and the carried skip, both grouped."""
        carried = self.skip(node_features, node_attrs)
        message = self.body(node_features, edges, sender, receiver, num_nodes)
        return message, carried


class NonLinearInteractionBlock(nn.Module):
    """A convolution conditioned on both elements, with a gated output.

    Four things set it apart from the standard blocks:

    * **It convolves at its own width.** The node features are mapped to
      ``irreps_up`` at ``num_up_features`` channels, convolved there, and the
      linear after the convolution maps back.
    * **Its radial networks see both elements.** Their input is the radial
      embedding with an embedding of the sender's element and one of the
      receiver's appended, and they are layer-normalized networks. The
      cutoff envelope multiplies what they return: the element embeddings
      they read do not vanish at the cutoff.
    * **Its normalization is learned**: the message is divided by
      ``alpha + beta * density``, the density learned per atom as in the
      density blocks and ``alpha``, ``beta`` two trained scalars.
    * **It ends in a nonlinearity**: a residual from the up-projection is
      added, the gate applied, and a last linear taken.

    The skip is a linear map of the input, carried to the product basis.

    Args:
        backend: The kernel backend.
        irreps_node: One channel's node features.
        irreps_up: One channel's declaration of what is convolved.
        irreps_edge: The edge attributes.
        irreps_target: One channel's message.
        irreps_skip_out: One channel's skip output, the product basis's.
        num_radial: The radial embedding's width.
        num_features: The node features' channel count.
        num_up_features: The channel count of what is convolved.
        num_elements: How many elements.
        radial_hidden: The radial network's hidden widths.
        edge_members: As :class:`Convolution`'s.
        precision: The dtype name every op is built at.
    """

    alpha: nn.Parameter
    beta: nn.Parameter

    def __init__(
        self,
        backend: KernelBackend,
        *,
        irreps_node: str,
        irreps_up: str,
        irreps_edge: str,
        irreps_target: str,
        irreps_skip_out: str,
        num_radial: int,
        num_features: int,
        num_up_features: int,
        num_elements: int,
        radial_hidden: tuple[int, ...],
        edge_members: tuple[KernelSpec, ...],
        precision: Precision,
    ) -> None:
        super().__init__()
        node_flat = str(Irreps.parse(irreps_node).with_channels(num_features))
        up_flat = str(Irreps.parse(irreps_up).with_channels(num_up_features))
        target_flat = str(Irreps.parse(irreps_target).with_channels(num_features))
        nonlinear_flat = gate_input_irreps(target_flat)
        element_scalars = Irreps.parse(node_flat).multiplicity(Irrep(0, 1))
        convolution = ChannelwiseTPConvSpec(
            irreps_node=irreps_up,
            irreps_edge=irreps_edge,
            irreps_out=irreps_target,
            num_features=num_up_features,
            precision=precision,
        )
        self.precision: Precision = precision
        self.num_up_features = num_up_features
        self.num_paths = len(convolution.paths)
        self.irreps_in = Irreps.parse(node_flat)
        self.irreps_out = Irreps.parse(target_flat)
        self.edge_attribute_irreps = Irreps.parse(irreps_edge)
        self.num_radial = num_radial

        def linear(irreps_in: str, irreps_out: str) -> LinearSpec:
            return LinearSpec(
                irreps_in=irreps_in, irreps_out=irreps_out, precision=precision
            )

        embedding = linear(f"{num_elements}x0e", f"{element_scalars}x0e")
        #: What the skip carries to the product basis, with its channel count.
        self.irreps_carried = Irreps.parse(irreps_skip_out).with_channels(num_features)
        self.skip = backend.make_linear(linear(node_flat, str(self.irreps_carried)))
        self.linear_up = backend.make_linear(linear(node_flat, up_flat))
        self.linear_residual = backend.make_linear(linear(up_flat, nonlinear_flat))
        self.sender_embedding = backend.make_linear(embedding)
        self.receiver_embedding = backend.make_linear(embedding)
        self.convolution = backend.make_channelwise_tp_conv(convolution)
        conditioned = num_radial + 2 * element_scalars
        # The element embeddings the networks read do not vanish at the
        # cutoff, so the envelope multiplies what the networks return.
        weights = LayerNormSiluMLPSpec(
            channels=(conditioned, *radial_hidden, self.num_paths * num_up_features),
            precision=precision,
        )
        density = LayerNormSiluMLPSpec(
            channels=(conditioned, *_NONLINEAR_DENSITY_HIDDEN, 1),
            precision=precision,
        )
        self.radial_mlp = require_built(backend, weights)
        self.density_mlp = require_built(backend, density)
        self.reduce = backend.make_segment_reduce(
            SegmentReduceSpec(reduction="sum", num_features=1, precision=precision)
        )
        self.linear_mix = backend.make_linear(
            linear(
                str(
                    Irreps.parse(convolution.irreps_paths).with_channels(
                        num_up_features
                    )
                ),
                nonlinear_flat,
            )
        )
        self.gate = Gate(target_flat)
        self.linear_out = backend.make_linear(linear(target_flat, target_flat))
        dtype = TORCH_DTYPES[precision]
        self.alpha = nn.Parameter(torch.tensor(_INITIAL_ALPHA, dtype=dtype))
        self.beta = nn.Parameter(torch.tensor(0.0, dtype=dtype))
        self.span_members = (
            *edge_members,
            embedding,
            embedding,
            weights,
            density,
            convolution,
        )
        #: The backend's fused op for the whole convolution, or ``None``. Held
        #: for the backend; the forward here runs op by op.
        self.span = _ask_for_span(backend, self.span_members)

    def forward(
        self,
        node_features: Tensor,
        edges: EdgeInputs,
        node_attrs: Tensor,
        sender: Tensor,
        receiver: Tensor,
        num_nodes: int,
    ) -> tuple[Tensor, Tensor]:
        """The message and the carried skip, both grouped."""
        carried = self.skip(node_features)
        up = self.linear_up(node_features)
        residual = self.linear_residual(up)
        conditioned = torch.cat(
            [
                edges.radial,
                self.sender_embedding(node_attrs).index_select(0, sender),
                self.receiver_embedding(node_attrs).index_select(0, receiver),
            ],
            dim=-1,
        )
        weights = self.radial_mlp(conditioned) * edges.envelope
        edge_density = torch.tanh(self.density_mlp(conditioned) ** 2) * edges.envelope
        density = self.reduce(edge_density, receiver, num_nodes)
        message = self.convolution(
            up,
            edges.attributes,
            weights.reshape(-1, self.num_paths, self.num_up_features),
            sender,
            receiver,
            num_nodes,
        )
        message = self.linear_mix(message) / (density * self.beta + self.alpha)
        return self.linear_out(self.gate(message + residual)), carried

    def initialize_weights(self, seed: int) -> None:
        """``alpha`` at 20, ``beta`` at 0, and the two element embeddings
        uniform on ``[-1e-3, 1e-3]``. Called after the ops have drawn their
        weights, and overrides them for the embeddings."""
        with torch.no_grad():
            self.alpha.fill_(_INITIAL_ALPHA)
            self.beta.zero_()
        for offset, embedding in enumerate(
            (self.sender_embedding, self.receiver_embedding)
        ):
            state = dict(embedding.to_canonical())
            weight = state["weight"]
            generator = torch.Generator().manual_seed(seed + offset)
            state["weight"] = uniform_like(weight, _ELEMENT_EMBEDDING_BOUND, generator)
            embedding.load_canonical(state)

    def to_canonical(self) -> dict[str, Tensor]:
        """The two normalization scalars. The ops hold their own weights."""
        return {"alpha": self.alpha.detach(), "beta": self.beta.detach()}

    def load_canonical(self, state: dict[str, Tensor]) -> None:
        with torch.no_grad():
            self.alpha.copy_(state["alpha"])
            self.beta.copy_(state["beta"])


#: Any interaction block. They share one forward signature and the
#: properties the module docstring lists.
Interaction = InteractionBlock | ResidualInteractionBlock | NonLinearInteractionBlock
