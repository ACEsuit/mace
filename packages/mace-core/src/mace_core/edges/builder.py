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

__all__ = ["EDGE_ORDER", "stable_node_order"]


def build(
    requirement: EdgeOrder,
    view: BatchHostView,
    budgets: Mapping[str, int] | None,
) -> dict[str, np.ndarray]:
    """The runs the plan builds and, for a plan that sorts, the stable
    permutation that sorts the edges by sender. Every side's order is the
    stable argsort of its row, whatever the provider declares."""
    edge_index = view["edge_index"]
    num_nodes = view.info.num_nodes
    built: dict[str, np.ndarray] = {}
    if requirement.permutes_edges():
        permutation = stable_node_order(edge_index[0], num_nodes)
        built[EDGE_PERMUTATION] = permutation
        edge_index = edge_index[:, permutation]
    for side in requirement.sides():
        nodes = edge_index[SIDE_ROWS[side]]
        built[EdgeOrder.order_field(side)] = stable_node_order(nodes, num_nodes)
        built[EdgeOrder.counts_field(side)] = np.bincount(
            nodes, minlength=num_nodes
        ).astype(np.int64)
    return built


def stable_node_order(nodes: np.ndarray, num_nodes: int) -> np.ndarray:
    """``np.argsort(nodes, kind="stable")`` for node indices below
    ``num_nodes``, in linear time.

    numpy sorts keys of 16 bits or fewer by radix and wider ones by merge sort,
    so the indices are sorted as two 16-bit digits, the low one first: a
    stable sort by the high digit keeps the order of the low one. At 1.7
    million edges over 32 thousand nodes that is 6 ms against 180 ms for an
    unsorted row.
    """
    if num_nodes <= 1 << 16:
        return np.argsort(nodes.astype(np.uint16), kind="stable").astype(np.int64)
    if num_nodes > 1 << 32:
        return np.argsort(nodes, kind="stable").astype(np.int64)
    low = np.argsort((nodes & 0xFFFF).astype(np.uint16), kind="stable")
    high = np.argsort((nodes[low] >> 16).astype(np.uint16), kind="stable")
    return low[high].astype(np.int64)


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
    if requirement.permutes_edges() and np.any(np.diff(edge_index[0]) < 0):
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
        if not np.array_equal(counts, np.bincount(nodes, minlength=info.num_nodes)):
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
