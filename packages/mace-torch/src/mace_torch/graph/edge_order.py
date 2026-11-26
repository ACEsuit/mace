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
from mace_core.edges import EdgeOrder
from mace_core.graph import GraphInfo

__all__ = ["build"]

_ROW = {"sender": 0, "receiver": 1}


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
        nodes = edge_index[_ROW[side]]
        built[f"edge_runs_{side}_order"] = (
            torch.arange(nodes.shape[0], device=nodes.device)
            if side == "sender"
            else torch.argsort(nodes, stable=True)
        )
        built[f"edge_runs_{side}_counts"] = torch.bincount(
            nodes, minlength=info.num_nodes
        )
    return built
