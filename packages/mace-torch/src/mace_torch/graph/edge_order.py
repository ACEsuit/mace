"""The torch builder of the ``edge_order`` requirement kind.

Registered in ``mace.batch_requirements.torch``, for edges a device search
left on the device, and imported by kind only. It computes on the edges'
device what :meth:`mace_core.edges.EdgeOrder.build` computes in numpy, and reads
nothing back to the host.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
from mace_core.edges import SIDE_ROWS, EdgeOrder
from mace_core.graph import GraphInfo

__all__ = ["build"]


def build(
    requirement: EdgeOrder, graph: Mapping[str, torch.Tensor], info: GraphInfo
) -> dict[str, torch.Tensor]:
    """The runs of each side, on the edges' device: the stable argsort of its
    row of ``edge_index`` and the counts per node."""
    built: dict[str, torch.Tensor] = {}
    for side in requirement.sides:
        nodes = graph["edge_index"][SIDE_ROWS[side]]
        built[EdgeOrder.order_field(side)] = torch.argsort(nodes, stable=True)
        # Sized by the layout: bincount sizes its output by the largest
        # index, which on a device is a read back to the host.
        counts = torch.zeros(info.num_nodes, dtype=torch.int64, device=nodes.device)
        built[EdgeOrder.counts_field(side)] = counts.scatter_add_(
            0, nodes, torch.ones_like(nodes, dtype=torch.int64)
        )
    return built
