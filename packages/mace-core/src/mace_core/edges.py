"""The edge runs a kernel backend reads.

A kernel that works node by node wants the edges grouped by receiver or by
sender. Rather than sort inside the forward, where sorting costs most and
breaks compiled shapes, the backend declares the :data:`EdgeFeature` values
its ops read, as
:attr:`~mace_core.kernels.BackendCapabilities.edge_features`, and
:func:`edge_order_for` turns them into the batch requirement
:class:`EdgeOrder`. It builds itself once per padded batch, in numpy or
through a framework builder on a device.

The edges stay in the order the neighbour list gave them: the runs are index
arrays over that order, so they change no number, and any provider's list
serves any backend.

The vocabulary is closed; a new feature is a minor bump of
:data:`~mace_core.kernels.KERNEL_SPEC_VERSION`. It is defined beside
:class:`~mace_core.kernels.BackendCapabilities`, which declares it, so a
kernel backend imports none of the batch machinery, and re-exported here.
Nothing here imports a framework.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any, Literal, get_args

import numpy as np
from pydantic import field_validator

from mace_core.batch import (
    BatchHostView,
    BatchRequirement,
    BatchRequirementError,
)
from mace_core.graph.info import GraphInfo
from mace_core.graph.schema import EDGE_LEVEL, NODE_LEVEL, FieldSpec
from mace_core.kernels.capabilities import EdgeFeature

__all__ = [
    "SIDE_ROWS",
    "EdgeFeature",
    "EdgeOrder",
    "Side",
    "edge_order_for",
    "stable_node_order",
]

#: The two sides of an edge, in the order an :class:`EdgeOrder` builds runs.
Side = Literal["receiver", "sender"]

#: The row of ``edge_index`` each side of an edge is in.
SIDE_ROWS: Mapping[Side, int] = {"receiver": 1, "sender": 0}
assert tuple(SIDE_ROWS) == get_args(Side)

#: The side each feature groups the edges by.
_FEATURE_SIDES: Mapping[EdgeFeature, Side] = {
    "receiver_runs": "receiver",
    "sender_runs": "sender",
}
assert tuple(_FEATURE_SIDES) == get_args(EdgeFeature)


class EdgeOrder(BatchRequirement):
    """The batch requirement that groups the edges by node.

    Its fields are the runs of each side: ``edge_runs_<side>_order``, the
    stable permutation that groups the edges by that node, and
    ``edge_runs_<side>_counts``, the edges of every node.

    Attributes:
        sides: The sides whose runs it builds, at least one, held once each,
            receiver first. The same sides in another order are the same
            requirement.
    """

    kind = "edge_order"
    field_prefix = "edge_runs"

    sides: tuple[Side, ...]

    @field_validator("sides")
    @classmethod
    def _canonical_sides(cls, sides: tuple[Side, ...]) -> tuple[Side, ...]:
        if not sides:
            raise ValueError(
                "an edge order without sides is no requirement; name at least "
                f"one of {list(get_args(Side))}."
            )
        return tuple(side for side in get_args(Side) if side in sides)

    @classmethod
    def order_field(cls, side: Side) -> str:
        """The field holding the stable permutation that groups by ``side``."""
        return f"{cls.field_prefix}_{side}_order"

    @classmethod
    def counts_field(cls, side: Side) -> str:
        """The field holding the edge count of every node on ``side``."""
        return f"{cls.field_prefix}_{side}_counts"

    def batch_fields(self) -> Mapping[str, FieldSpec]:
        specs: dict[str, FieldSpec] = {}
        for side in self.sides:
            specs[self.order_field(side)] = FieldSpec(
                shape=(EDGE_LEVEL,), dtype="int64"
            )
            specs[self.counts_field(side)] = FieldSpec(
                shape=(NODE_LEVEL,), dtype="int64"
            )
        return specs

    def reads(self) -> frozenset[str]:
        return frozenset({"edge_index"})

    def build(self, view: BatchHostView) -> dict[str, np.ndarray]:
        """The runs of each side: the stable argsort of its row of
        ``edge_index`` and the counts per node."""
        num_nodes = view.info.num_nodes
        built: dict[str, np.ndarray] = {}
        for side in self.sides:
            nodes = view["edge_index"][SIDE_ROWS[side]]
            built[self.order_field(side)] = stable_node_order(nodes, num_nodes)
            built[self.counts_field(side)] = np.bincount(
                nodes, minlength=num_nodes
            ).astype(np.int64)
        return built

    def check_fields(self, graph: Mapping[str, Any], info: GraphInfo) -> None:
        """Each side's runs are a stable argsort of its row of ``edge_index``
        and its counts per node.

        Raises:
            BatchRequirementError: naming the field that disagrees.
        """
        for side in self.sides:
            nodes = graph["edge_index"][SIDE_ROWS[side]]
            order = graph[self.order_field(side)]
            counts = graph[self.counts_field(side)]
            if not np.array_equal(order, np.argsort(nodes, kind="stable")):
                raise BatchRequirementError(
                    f"{self.order_field(side)!r} is not the stable permutation "
                    f"that groups the edges by {side}."
                )
            if not np.array_equal(counts, np.bincount(nodes, minlength=info.num_nodes)):
                raise BatchRequirementError(
                    f"{self.counts_field(side)!r} is not the number of edges of "
                    f"each {side}; it sums to {int(counts.sum())} over "
                    f"{len(counts)} nodes for {len(nodes)} edges and "
                    f"{info.num_nodes} nodes."
                )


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


def edge_order_for(features: Collection[EdgeFeature]) -> EdgeOrder | None:
    """The edge order that gives a kernel backend its ``edge_features``, or
    ``None`` for a backend that reads none. Called once, at resolution."""
    sides = tuple(side for name, side in _FEATURE_SIDES.items() if name in features)
    return EdgeOrder(sides=sides) if sides else None
