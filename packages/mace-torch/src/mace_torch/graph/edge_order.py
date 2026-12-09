"""The torch builder of the ``edge_order`` requirement kind.

Registered in ``mace.batch_requirements.torch``, for edges a device search
left on the device, and imported by kind only. It computes on the edges'
device what :mod:`mace_core.edges.builder` computes in numpy, and reads
nothing back to the host.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
from mace_core.batch import EDGE_PERMUTATION
from mace_core.edges import SIDE_ROWS, EdgeOrder
from mace_core.graph import GraphInfo

__all__ = ["build"]


def build(
    requirement: EdgeOrder,
    graph: Mapping[str, torch.Tensor],
    info: GraphInfo,
    budgets: Mapping[str, int] | None,
) -> dict[str, torch.Tensor]:
    """The runs the plan builds and, for a plan that sorts, the stable
    permutation that sorts the edges by sender, on the edges' device."""
    edge_index = graph["edge_index"]
    built: dict[str, torch.Tensor] = {}
    if "sort_by_sender" in requirement.plan:
        permutation = torch.argsort(edge_index[0], stable=True)
        built[EDGE_PERMUTATION] = permutation
        edge_index = edge_index[:, permutation]
    for side in requirement.sides():
        nodes = edge_index[SIDE_ROWS[side]]
        built[EdgeOrder.order_field(side)] = (
            torch.arange(nodes.shape[0], device=nodes.device)
            if side == "sender"
            else torch.argsort(nodes, stable=True)
        )
        # Sized by the layout: bincount sizes its output by the largest
        # index, which on a device is a read back to the host.
        counts = torch.zeros(info.num_nodes, dtype=torch.int64, device=nodes.device)
        built[EdgeOrder.counts_field(side)] = counts.scatter_add_(
            0, nodes, torch.ones_like(nodes, dtype=torch.int64)
        )
    return built
