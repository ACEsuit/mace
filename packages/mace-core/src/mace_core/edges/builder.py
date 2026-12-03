"""The numpy builder of the ``edge_order`` requirement kind.

Registered in ``mace.batch_requirements`` and imported by kind, so a batch
without an :class:`~mace_core.edges.EdgeOrder` never imports it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from mace_core.batch import (
    EDGE_PERMUTATION,
    BatchHostView,
    BatchRequirementError,
    RequirementBuilder,
    StructureHostView,
)
from mace_core.edges import SIDE_ROWS, EdgeOrder
from mace_core.graph import GraphInfo, host_array

__all__ = ["EDGE_ORDER"]


def build(
    requirement: EdgeOrder,
    view: BatchHostView,
    budgets: Mapping[str, int] | None,
) -> dict[str, np.ndarray]:
    """The runs the plan builds and, for a plan that sorts, the stable
    permutation that sorts the edges by sender."""
    edge_index = view["edge_index"]
    built: dict[str, np.ndarray] = {}
    if "sort_by_sender" in requirement.plan:
        permutation = np.argsort(edge_index[0], kind="stable")
        built[EDGE_PERMUTATION] = permutation
        edge_index = edge_index[:, permutation]
    for side in requirement.sides():
        nodes = edge_index[SIDE_ROWS[side]]
        order = (
            np.arange(len(nodes), dtype=np.int64)
            if side == "sender"
            else np.argsort(nodes, kind="stable").astype(np.int64)
        )
        built[EdgeOrder.order_field(side)] = order
        built[EdgeOrder.counts_field(side)] = np.bincount(
            nodes, minlength=view.info.num_nodes
        ).astype(np.int64)
    return built


def measure(requirement: EdgeOrder, view: BatchHostView) -> dict[str, int]:
    """Edge order has no own dimension."""
    return {}


def validate(requirement: EdgeOrder, structure: StructureHostView) -> None:
    """Every structure can have its edges ordered."""


def check_fields(
    requirement: EdgeOrder, graph: Mapping[str, Any], info: GraphInfo
) -> None:
    """Each side's runs are a stable argsort of its row of ``edge_index`` and
    its counts per node, and a plan that sorts left the senders sorted.

    Raises:
        BatchRequirementError: naming the field that disagrees.
    """
    edge_index = host_array(graph["edge_index"])
    if "sort_by_sender" in requirement.plan and np.any(np.diff(edge_index[0]) < 0):
        raise BatchRequirementError(
            f"{requirement!r} sorts the edges by sender, and 'edge_index' row 0 "
            f"decreases."
        )
    for side in requirement.sides():
        nodes = edge_index[SIDE_ROWS[side]]
        order = host_array(graph[EdgeOrder.order_field(side)])
        counts = host_array(graph[EdgeOrder.counts_field(side)])
        if not np.array_equal(order, np.argsort(nodes, kind="stable")):
            raise BatchRequirementError(
                f"{EdgeOrder.order_field(side)!r} is not the stable permutation that "
                f"groups the edges by {side}."
            )
        if counts.shape != (info.num_nodes,) or not np.array_equal(
            counts, np.bincount(nodes, minlength=info.num_nodes)
        ):
            raise BatchRequirementError(
                f"{EdgeOrder.counts_field(side)!r} is not the number of edges of each "
                f"{side}; it sums to {int(counts.sum())} over {len(counts)} "
                f"nodes for {len(nodes)} edges and {info.num_nodes} nodes."
            )


#: The entry point ``edge_order`` in ``mace.batch_requirements``.
EDGE_ORDER = RequirementBuilder(
    requirement_type=EdgeOrder,
    build=build,
    measure=measure,
    validate=validate,
    check_fields=check_fields,
)
