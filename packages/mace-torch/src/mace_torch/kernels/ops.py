"""The dispatched ops, as torch custom operators.

Each is a ``torch.library.custom_op`` with a meta implementation and a
registered autograd rule. That shape buys three things the frozen tree does not
have:

* ``torch.compile(fullgraph=True)`` sees one opaque node per op instead of
  tracing into it, so a backend can swap its body without the compiler
  noticing and without a graph break.
* The node count enters as a symbolic dimension. The meta implementations below
  build their outputs from ``num_nodes`` as an ``int``, never by reading a
  device tensor and never from ``edge_index.max()``, so one compiled frame
  serves every batch size.
* The backward is registered rather than inferred, and is written in ordinary
  differentiable torch, so differentiating it again works. Training on forces
  needs that second derivative, and a backward that is not itself
  differentiable produces wrong forces rather than an error.

No data-dependent host reads anywhere in a body: a `.item()` or a `bool()` on a
device tensor would break CUDA-graph capture under `reduce-overhead`.
"""

from __future__ import annotations

import torch
from torch import Tensor

__all__ = [
    "channelwise_tp_conv",
    "segment_sum",
    "symmetric_contraction",
]


# ---------------------------------------------------------------------------
# segment_sum
# ---------------------------------------------------------------------------


def segment_sum_aten(values: Tensor, index: Tensor, num_segments: int) -> Tensor:
    """Sum ``values`` into ``num_segments`` segments given by ``index``.

    No irreps semantics. The same op reduces messages onto nodes, site energies
    onto graphs, and pair-repulsion terms onto whichever of the two.

    Args:
        values: ``[n, ...]``. The leading axis is what gets reduced.
        index: ``[n]``, int64, the segment each row belongs to.
        num_segments: How many segments, as a plain int so it can be symbolic.
    """
    out = values.new_zeros((num_segments, *values.shape[1:]))
    return out.index_add(0, index, values)


segment_sum = torch.library.custom_op("mace::segment_sum", mutates_args=())(
    segment_sum_aten
)


@segment_sum.register_fake
def _(values: Tensor, index: Tensor, num_segments: int) -> Tensor:
    return values.new_empty((num_segments, *values.shape[1:]))


def _segment_sum_setup(ctx, inputs, output) -> None:
    _, index, _ = inputs
    ctx.save_for_backward(index)


def _segment_sum_backward(ctx, grad):
    (index,) = ctx.saved_tensors
    # Gathering is differentiable, so this backward can itself be
    # differentiated, which is what force training needs.
    return grad.index_select(0, index), None, None


segment_sum.register_autograd(_segment_sum_backward, setup_context=_segment_sum_setup)


# ---------------------------------------------------------------------------
# symmetric_contraction
# ---------------------------------------------------------------------------


def _outer_power(features: Tensor, order: int) -> Tensor:
    """``features`` raised to the ``order``-fold outer power, flattened.

    Shape ``[n, mul, dim]`` in, ``[n, mul, dim ** order]`` out. Written as
    repeated multiplication rather than an einsum over a variable number of
    axes, because the rank is a build-time constant and this keeps one code
    path for every body order.
    """
    power = features
    for _ in range(order - 1):
        power = (power.unsqueeze(-1) * features.unsqueeze(-2)).flatten(-2)
    return power


def symmetric_contraction_aten(
    features: Tensor,
    weights: list[Tensor],
    bases: list[Tensor],
    element: Tensor,
) -> Tensor:
    """The many-body contraction over the reduced Clebsch-Gordan basis.

    Args:
        features: ``[n_nodes, num_features, dim_in]``.
        weights: One ``[num_elements, n_paths, num_features]`` array per body
            order, ascending. Canonical ``[Z, A, mul]``, over the basis order
            :mod:`mace_core.clebsch_gordan` pins.
        bases: One ``[n_paths, dim_out, dim_in ** order]`` array per body
            order, ascending. Constant model state, never learned.
        element: ``[n_nodes]``, int64, which element each node is.

    Returns:
        ``[n_nodes, num_features, dim_out]``, the sum over body orders.

    The sum is written out rather than accumulated by a Horner cascade. Both
    compute the same thing; this one keeps each body order's contribution an
    independent term, which is what lets an unreachable order contribute
    nothing instead of needing its weights forced to zero.
    """
    total: Tensor | None = None
    for order, (weight, basis) in enumerate(zip(weights, bases, strict=True), start=1):
        if basis.shape[0] == 0:
            continue
        power = _outer_power(features, order)
        projected = torch.einsum("aof,nmf->nmao", basis, power)
        per_node = weight.index_select(0, element)
        term = torch.einsum("nmao,nam->nmo", projected, per_node)
        total = term if total is None else total + term
    if total is None:
        return features.new_zeros(
            (features.shape[0], features.shape[1], bases[0].shape[1])
        )
    return total


symmetric_contraction = torch.library.custom_op(
    "mace::symmetric_contraction", mutates_args=()
)(symmetric_contraction_aten)


@symmetric_contraction.register_fake
def _(
    features: Tensor, weights: list[Tensor], bases: list[Tensor], element: Tensor
) -> Tensor:
    return features.new_empty((features.shape[0], features.shape[1], bases[0].shape[1]))


def _symmetric_contraction_setup(ctx, inputs, output) -> None:
    features, weights, bases, element = inputs
    ctx.save_for_backward(features, element, *weights, *bases)
    ctx.order_count = len(weights)


def _symmetric_contraction_backward(ctx, grad):
    saved = list(ctx.saved_tensors)
    features, element = saved[0], saved[1]
    count = ctx.order_count
    weights = saved[2 : 2 + count]
    bases = saved[2 + count :]

    # Recomputed rather than saved: the outer powers are the large intermediate
    # and recomputing them is cheaper than holding dim**order per node through
    # the whole backward. Every operation here is differentiable, which is what
    # makes the second derivative work.
    grad_features = torch.zeros_like(features)
    grad_weights = []
    for order, (weight, basis) in enumerate(zip(weights, bases, strict=True), start=1):
        if basis.shape[0] == 0:
            grad_weights.append(torch.zeros_like(weight))
            continue
        power = _outer_power(features, order)
        projected = torch.einsum("aof,nmf->nmao", basis, power)
        per_node = weight.index_select(0, element)

        grad_per_node = torch.einsum("nmo,nmao->nam", grad, projected)
        grad_weight = torch.zeros_like(weight).index_add(0, element, grad_per_node)
        grad_weights.append(grad_weight)

        grad_projected = torch.einsum("nmo,nam->nmao", grad, per_node)
        grad_power = torch.einsum("nmao,aof->nmf", grad_projected, basis)
        grad_features = grad_features + _outer_power_backward(
            features, grad_power, order
        )
    # The structure has to mirror the inputs exactly, lists included: a bare
    # None where the signature has a list is rejected by the autograd shim.
    return grad_features, grad_weights, [None] * len(bases), None


def _outer_power_backward(features: Tensor, grad_power: Tensor, order: int) -> Tensor:
    """The derivative of the outer power, by the product rule.

    The ``order``-fold outer power differentiates into ``order`` terms, each
    contracting the gradient against the power of one degree less on every axis
    but one. Written with einsum over an explicitly reshaped gradient, so it is
    itself differentiable.
    """
    if order == 1:
        return grad_power
    dim = features.shape[-1]
    shaped = grad_power.reshape(*grad_power.shape[:-1], *([dim] * order))
    lower = _outer_power(features, order - 1).reshape(
        *features.shape[:-1], *([dim] * (order - 1))
    )
    total = torch.zeros_like(features)
    letters = "abcdefgh"[: order - 1]
    for axis in range(order):
        held = letters[:axis] + "z" + letters[axis:]
        total = total + torch.einsum(f"nm{held},nm{letters}->nmz", shaped, lower)
    return total


symmetric_contraction.register_autograd(
    _symmetric_contraction_backward, setup_context=_symmetric_contraction_setup
)


# ---------------------------------------------------------------------------
# channelwise_tp_conv
# ---------------------------------------------------------------------------


def channelwise_tp_conv_aten(
    node_features: Tensor,
    edge_attributes: Tensor,
    radial_weights: Tensor,
    coefficients: Tensor,
    sender: Tensor,
    receiver: Tensor,
    num_nodes: int,
) -> Tensor:
    """The message-passing tensor product, reduced onto the nodes.

    Args:
        node_features: ``[n_nodes, num_features, dim_in]``.
        edge_attributes: ``[n_edges, dim_edge]``, normally spherical harmonics
            of the edge direction.
        radial_weights: ``[n_edges, n_paths, num_features]``, from the radial
            MLP, which is external to this op.
        coefficients: ``[n_paths, dim_out, dim_in, dim_edge]``, the
            Clebsch-Gordan coefficients. Constant model state.
        sender: ``[n_edges]``, int64.
        receiver: ``[n_edges]``, int64.
        num_nodes: The node count, as a plain int so it stays symbolic under
            compile. Never ``edge_index.max()``, which would be a
            data-dependent host read and a recompile on every batch.

    Returns:
        ``[n_nodes, num_features, dim_out]``. **Always node-level.** Whether
        the reduction is fused into the kernel is a backend's business, which
        is what removes the six ``conv_fusion`` branches the frozen tree
        carries inside its interaction blocks.
    """
    gathered = node_features.index_select(0, sender)
    radial_by_feature = radial_weights.transpose(1, 2).contiguous()
    weighted = _weighted_features(radial_by_feature, gathered)
    messages = torch.bmm(weighted, _edge_coupling(coefficients, edge_attributes))
    out = node_features.new_zeros(
        (num_nodes, node_features.shape[1], coefficients.shape[1])
    )
    return out.index_add(0, receiver, messages)


channelwise_tp_conv = torch.library.custom_op(
    "mace::channelwise_tp_conv", mutates_args=()
)(channelwise_tp_conv_aten)


@channelwise_tp_conv.register_fake
def _(
    node_features: Tensor,
    edge_attributes: Tensor,
    radial_weights: Tensor,
    coefficients: Tensor,
    sender: Tensor,
    receiver: Tensor,
    num_nodes: int,
) -> Tensor:
    return node_features.new_empty(
        (num_nodes, node_features.shape[1], coefficients.shape[1])
    )


# The contractions of this op are batched matrix products over a fixed axis
# order, never one einsum over three or more operands. torch.einsum plans such
# an einsum with opt_einsum when that is installed, which reads every size as a
# Python int and so pins the edge count of the traced backward under
# torch.compile. Without opt_einsum it contracts left to right, through a
# [n_paths, dim_out, dim_edge, n_edges, num_features] intermediate. The
# per-edge intermediates below keep the contracted pair (n_paths, dim_in)
# adjacent and contiguous, so each batched product reads them in place.


def _coefficient_matrix(coefficients: Tensor) -> Tensor:
    """The coefficients as ``[n_paths * dim_in * dim_out, dim_edge]``."""
    n_paths, dim_out, dim_in, dim_edge = coefficients.shape
    return coefficients.permute(0, 2, 1, 3).reshape(
        n_paths * dim_in * dim_out, dim_edge
    )


def _edge_coupling(coefficients: Tensor, edge_attributes: Tensor) -> Tensor:
    """The coefficients contracted with each edge's attributes.

    ``[n_edges, n_paths * dim_in, dim_out]``.
    """
    n_paths, dim_out, dim_in, _ = coefficients.shape
    coupling = edge_attributes @ _coefficient_matrix(coefficients).T
    return coupling.view(edge_attributes.shape[0], n_paths * dim_in, dim_out)


def _weighted_features(radial_by_feature: Tensor, gathered: Tensor) -> Tensor:
    """Each gathered feature scaled by its radial weight on every path.

    Takes the radial weights as a contiguous ``[n_edges, num_features,
    n_paths]`` and returns ``[n_edges, num_features, n_paths * dim_in]``.
    """
    n_edges, num_features, n_paths = radial_by_feature.shape
    weighted = radial_by_feature.unsqueeze(-1) * gathered.unsqueeze(2)
    return weighted.view(n_edges, num_features, n_paths * gathered.shape[2])


def _conv_setup(ctx, inputs, output) -> None:
    (
        node_features,
        edge_attributes,
        radial_weights,
        coefficients,
        sender,
        receiver,
        _,
    ) = inputs
    ctx.save_for_backward(
        node_features, edge_attributes, radial_weights, coefficients, sender, receiver
    )


def _conv_backward(ctx, grad):
    (
        node_features,
        edge_attributes,
        radial_weights,
        coefficients,
        sender,
        receiver,
    ) = ctx.saved_tensors
    grad_messages = grad.index_select(0, receiver)
    gathered = node_features.index_select(0, sender)
    n_edges, n_paths, num_features = radial_weights.shape
    dim_in = gathered.shape[2]
    radial_by_feature = radial_weights.transpose(1, 2).contiguous()

    coupling = _edge_coupling(coefficients, edge_attributes)
    projected = torch.bmm(grad_messages, coupling.transpose(1, 2))
    projected = projected.view(n_edges, num_features, n_paths, dim_in)
    # Two sums over one short axis each. As batched products they would be one
    # tiny matrix per edge and feature.
    grad_gathered = (projected * radial_by_feature.unsqueeze(-1)).sum(2)
    grad_nodes = torch.zeros_like(node_features).index_add(0, sender, grad_gathered)
    grad_radial = (projected * gathered.unsqueeze(2)).sum(-1).transpose(1, 2)
    del coupling, projected

    weighted = _weighted_features(radial_by_feature, gathered)
    paired = torch.bmm(weighted.transpose(1, 2), grad_messages)
    grad_edges = paired.flatten(1) @ _coefficient_matrix(coefficients)
    return grad_nodes, grad_edges, grad_radial, None, None, None, None


channelwise_tp_conv.register_autograd(_conv_backward, setup_context=_conv_setup)


# ---------------------------------------------------------------------------
# equivariant_linear
# ---------------------------------------------------------------------------


def equivariant_linear_aten(
    features: Tensor,
    weights: Tensor,
    row: Tensor,
    column: Tensor,
    source: Tensor,
    bias: Tensor,
    bias_row: Tensor,
    dim_out: int,
) -> Tensor:
    """An equivariant linear map, plus a bias on the scalar outputs.

    Args:
        features: ``[n, dim_in]``.
        weights: ``[n_weights]``, flat and canonical.
        row: ``[n_entries]``, the output component each entry writes to.
        column: ``[n_entries]``, the input component it reads from.
        source: ``[n_entries]``, which weight it uses. One weight appears
            ``2l+1`` times, once per component of its irrep, which is what
            makes the map equivariant rather than a free matrix.
        bias: ``[n_bias]``, added to the scalar outputs. Only ``0e`` may carry
            one without breaking equivariance.
        bias_row: ``[n_bias]``, which output component each bias adds to.
        dim_out: The output width, as a plain int.

    The structure travels as index tensors rather than as Python constants.
    That is what lets one registered operator serve every irreps declaration in
    a model: an op body cannot read a build-time table, and reading one from a
    device tensor would be a host read on the hot path.
    """
    dense = features.new_zeros((dim_out, features.shape[-1]))
    dense = dense.index_put((row, column), weights.index_select(0, source))
    out = features @ dense.transpose(0, 1)
    if bias.numel():
        addition = out.new_zeros((dim_out,)).index_add(0, bias_row, bias)
        out = out + addition
    return out


equivariant_linear = torch.library.custom_op(
    "mace::equivariant_linear", mutates_args=()
)(equivariant_linear_aten)


@equivariant_linear.register_fake
def _(
    features: Tensor,
    weights: Tensor,
    row: Tensor,
    column: Tensor,
    source: Tensor,
    bias: Tensor,
    bias_row: Tensor,
    dim_out: int,
) -> Tensor:
    return features.new_empty((*features.shape[:-1], dim_out))


def _linear_setup(ctx, inputs, output) -> None:
    features, weights, row, column, source, bias, bias_row, _ = inputs
    ctx.save_for_backward(features, weights, row, column, source, bias, bias_row)


def _linear_backward(ctx, grad):
    features, weights, row, column, source, bias, bias_row = ctx.saved_tensors
    dense = features.new_zeros((grad.shape[-1], features.shape[-1]))
    dense = dense.index_put((row, column), weights.index_select(0, source))

    grad_features = grad @ dense
    outer = grad.reshape(-1, grad.shape[-1]).transpose(0, 1) @ features.reshape(
        -1, features.shape[-1]
    )
    per_entry = outer[row, column]
    grad_weights = torch.zeros_like(weights).index_add(0, source, per_entry)
    grad_bias = (
        grad.reshape(-1, grad.shape[-1]).sum(0).index_select(0, bias_row)
        if bias.numel()
        else torch.zeros_like(bias)
    )
    return grad_features, grad_weights, None, None, None, grad_bias, None, None


equivariant_linear.register_autograd(_linear_backward, setup_context=_linear_setup)
