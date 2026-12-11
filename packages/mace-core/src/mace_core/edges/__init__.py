"""The edge-order contract between kernel backends and neighbour lists.

A kernel that works node by node wants the edges grouped by receiver or by
sender. Rather than sort inside the forward, where sorting costs most and
breaks compiled shapes, each side declares what it has and what it needs, and
the difference is filled once, when the batch is built:

* a kernel backend declares the :data:`EdgeFeature` values its ops read, as
  :attr:`~mace_core.kernels.BackendCapabilities.edge_features`;
* a neighbour-list provider declares what its edge list guarantees, as
  :class:`~mace_core.neighbors.NeighborListCapabilities`;
* :func:`plan_edges` finds the cheapest sequence of :class:`EdgeAdapter`
  steps that completes the second into the first, and the plan becomes the
  batch requirement :class:`EdgeOrder`, which the builders apply on the padded
  batch (``mace_core.edges.builder`` in numpy, a framework builder on a
  device).

An order is a permutation of the edge set and the runs are index arrays over
it, so no plan changes a number. Sorting is stable and padding edges are self
loops on the last node, so they stay last and padding keeps
``sorted_by_sender``.

The vocabulary is closed; a new feature is a minor bump of
:data:`~mace_core.kernels.KERNEL_SPEC_VERSION`. It is defined beside
:class:`~mace_core.kernels.BackendCapabilities`, which declares it, so a
kernel backend imports none of the batch machinery, and re-exported here.
Nothing here imports a framework.
"""

from __future__ import annotations

import heapq
import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import ClassVar, Literal, get_args

from mace_core.batch import BatchRequirement, BatchRequirementError
from mace_core.graph.schema import EDGE_LEVEL, NODE_LEVEL, FieldSpec
from mace_core.kernels.capabilities import (
    EDGE_FEATURES,
    EdgeFeature,
    EdgeRequirementError,
    checked_edge_features,
)
from mace_core.neighbors.capabilities import NeighborListCapabilities

__all__ = [
    "EDGE_ADAPTERS",
    "EDGE_FEATURES",
    "SIDE_ROWS",
    "AdapterName",
    "EdgeAdapter",
    "EdgeFeature",
    "EdgeOrder",
    "EdgePlan",
    "EdgeRequirementError",
    "Side",
    "checked_edge_features",
    "edge_order_for",
    "plan_edges",
]

logger = logging.getLogger(__name__)

#: The two sides of an edge, in the order an :class:`EdgeOrder` builds runs.
Side = Literal["receiver", "sender"]

#: The row of ``edge_index`` each side of an edge is in.
SIDE_ROWS: Mapping[Side, int] = {"receiver": 1, "sender": 0}
assert tuple(SIDE_ROWS) == get_args(Side)


#: The name of an adapter of :data:`EDGE_ADAPTERS`.
AdapterName = Literal["sort_by_sender", "receiver_runs", "sender_runs"]


@dataclass(frozen=True)
class EdgeAdapter:
    """One completion step a builder applies to the edges of a batch.

    Attributes:
        name: The name an :data:`EdgePlan` lists.
        requires: Features that must hold before it.
        provides: Features that hold after it.
        cost: Its relative cost; :func:`plan_edges` minimises the sum.
    """

    name: AdapterName
    requires: frozenset[str]
    provides: frozenset[str]
    cost: int


#: The built-in adapters: sorting by sender, and building receiver or sender
#: runs, each the stable argsort of its row and the counts per node. Sender
#: runs are planned on a sender-sorted list, where their order is the identity,
#: and built the same way on any list, so a provider that misdeclares its order
#: changes no field. Builders apply them in this order: sorting before the runs
#: that read the sorted order.
EDGE_ADAPTERS: tuple[EdgeAdapter, ...] = (
    EdgeAdapter("sort_by_sender", frozenset(), frozenset({"sorted_by_sender"}), 2),
    EdgeAdapter("receiver_runs", frozenset(), frozenset({"receiver_runs"}), 2),
    EdgeAdapter(
        "sender_runs", frozenset({"sorted_by_sender"}), frozenset({"sender_runs"}), 1
    ),
)

assert get_args(AdapterName) == tuple(adapter.name for adapter in EDGE_ADAPTERS)

#: The adapter names to apply, in order.
EdgePlan = tuple[AdapterName, ...]


def plan_edges(required: Iterable[str], guaranteed: Iterable[str]) -> EdgePlan:
    """The cheapest adapter sequence turning ``guaranteed`` into a superset of
    ``required``; equal costs are broken by the names in order. A pure
    function over eight feature sets. Every feature of the vocabulary has an
    adapter that supplies it from any start, so a plan always exists.

    Raises:
        EdgeRequirementError: naming the features outside the vocabulary.
    """
    required = checked_edge_features(required)
    guaranteed = checked_edge_features(guaranteed)
    frontier: list[tuple[int, EdgePlan, frozenset[str]]] = [(0, (), guaranteed)]
    settled: set[frozenset[str]] = set()
    while frontier:
        cost, plan, features = heapq.heappop(frontier)
        if features in settled:
            continue
        settled.add(features)
        if required <= features:
            return plan
        for adapter in EDGE_ADAPTERS:
            completed = features | adapter.provides
            if adapter.requires <= features and completed != features:
                heapq.heappush(
                    frontier, (cost + adapter.cost, (*plan, adapter.name), completed)
                )
    raise AssertionError(f"no adapter sequence reaches {sorted(required)}")


@dataclass(frozen=True)
class EdgeOrder(BatchRequirement):
    """The batch requirement that applies an :data:`EdgePlan`.

    Its fields are the runs its plan builds: ``edge_runs_<side>_order`` and
    ``edge_runs_<side>_counts`` for each side whose runs adapter it lists. A
    plan that sorts permutes the edge axis of the core keys instead, which is
    why it is built before every other requirement.

    Attributes:
        plan: The adapter names, at least one. A set: the builders apply them
            in the order of :data:`EDGE_ADAPTERS`, so two plans of the same
            adapters are one requirement.
    """

    kind: ClassVar[str] = "edge_order"
    field_prefix: ClassVar[str] = "edge_runs"

    plan: frozenset[AdapterName]

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.plan:
            raise BatchRequirementError(
                "EdgeOrder has an empty plan, which is no requirement; name at "
                f"least one of {list(get_args(AdapterName))}."
            )

    def permutes_edges(self) -> bool:
        return "sort_by_sender" in self.plan

    def sides(self) -> tuple[Side, ...]:
        """The sides whose runs it builds, receiver first."""
        return tuple(side for side in get_args(Side) if f"{side}_runs" in self.plan)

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
        for side in self.sides():
            specs[self.order_field(side)] = FieldSpec(
                shape=(EDGE_LEVEL,), dtype="int64"
            )
            specs[self.counts_field(side)] = FieldSpec(
                shape=(NODE_LEVEL,), dtype="int64"
            )
        return specs

    def reads(self) -> frozenset[str]:
        return frozenset({"edge_index"})


def edge_order_for(
    required: Iterable[str],
    provider_name: str,
    provider_capabilities: NeighborListCapabilities,
    *,
    named: bool,
) -> EdgeOrder | None:
    """The edge order a kernel backend needs on a provider's edges, or
    ``None`` when the provider already gives it. Called once, at resolution.

    Args:
        required: The backend's ``edge_features``.
        provider_name: The name the provider is registered under.
        provider_capabilities: What it declares.
        named: Whether the user named the provider. A section that names no
            provider never warns.

    Raises:
        EdgeRequirementError: naming the provider, for a required feature
            outside the vocabulary.
    """
    try:
        plan = plan_edges(required, provider_capabilities.features)
    except EdgeRequirementError as error:
        raise EdgeRequirementError(
            f"the neighbour-list provider {provider_name!r} cannot serve the "
            f"kernel backend: {error}"
        ) from error
    if not plan:
        return None
    if named:
        logger.warning(
            "the neighbour-list provider %r does not give the edge order the "
            "kernel backend reads; each batch adds the adapters %s",
            provider_name,
            list(plan),
        )
    return EdgeOrder(frozenset(plan))
