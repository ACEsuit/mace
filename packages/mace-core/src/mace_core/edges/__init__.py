"""The edge-order contract between kernel backends and neighbour lists.

A kernel that works node by node wants the edges grouped by receiver or by
sender. Rather than sort inside the forward, where sorting costs most and
breaks compiled shapes, each side declares what it has and what it needs, and
the difference is filled once, when the batch is built:

* a kernel backend declares the :data:`EdgeFeature` values its ops read, as
  :attr:`~mace_core.kernels.BackendCapabilities.edge_features`;
* a neighbour-list provider declares what its edge list guarantees, as
  :class:`NeighborListCapabilities`;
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
from dataclasses import dataclass, field
from typing import Any, ClassVar

from mace_core.batch import BatchRequirement, BatchRequirementError
from mace_core.graph.schema import EDGE_LEVEL, NODE_LEVEL, FieldSpec
from mace_core.kernels.capabilities import (
    EDGE_FEATURES,
    EdgeFeature,
    EdgeRequirementError,
    edge_features,
)

__all__ = [
    "EDGE_ADAPTERS",
    "EDGE_FEATURES",
    "SIDE_ROWS",
    "EdgeAdapter",
    "EdgeFeature",
    "EdgeOrder",
    "EdgePlan",
    "EdgeRequirementError",
    "NeighborListCapabilities",
    "edge_features",
    "edge_order_for",
    "neighbor_capabilities",
    "plan_edges",
]

logger = logging.getLogger(__name__)

#: The row of ``edge_index`` each side of an edge is in.
SIDE_ROWS: Mapping[str, int] = {"sender": 0, "receiver": 1}

#: The features an edge list can carry by itself. Runs are fields an
#: :class:`EdgeOrder` builds on the batch, not a property of a list.
_LIST_FEATURES: frozenset[str] = EDGE_FEATURES - {f"{side}_runs" for side in SIDE_ROWS}


@dataclass(frozen=True)
class NeighborListCapabilities:
    """What a neighbour-list provider declares about its output.

    A provider declares it as its ``capabilities`` attribute; one that
    declares none is :func:`neighbor_capabilities`' default: the host, no
    feature, no edge budget.

    Attributes:
        name: The registered name.
        devices: Device kinds its output can live on (``"cpu"``,
            ``"cuda"``).
        features: What its edge list guarantees before any adapter. Only
            ``sorted_by_sender`` is a property of a list; the runs are fields
            built on the batch.
        edge_budget: Whether it writes into an edge budget, returning the real
            count and an overflow flag on its device.
    """

    name: str
    devices: frozenset[str] = field(default_factory=lambda: frozenset({"cpu"}))
    features: frozenset[str] = field(default_factory=frozenset)
    edge_budget: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "features", edge_features(self.features))
        object.__setattr__(self, "devices", frozenset(self.devices))
        if not self.name.strip() or not self.devices:
            raise ValueError(
                f"neighbour-list capabilities {self!r} need a name and at least "
                f"one device."
            )
        beyond = sorted(self.features - _LIST_FEATURES)
        if beyond:
            raise EdgeRequirementError(
                f"the neighbour-list provider {self.name!r} declares {beyond}. "
                f"Runs are fields an EdgeOrder builds on the batch, so a list "
                f"guarantees only {sorted(_LIST_FEATURES)}."
            )


def neighbor_capabilities(backend: Any, name: str) -> NeighborListCapabilities:
    """What ``backend`` declares as its ``capabilities``, or the default.

    Raises:
        EdgeRequirementError: if it declares something that is not a
            :class:`NeighborListCapabilities`, or another name than ``name``.
    """
    declared = getattr(backend, "capabilities", None)
    if declared is None:
        return NeighborListCapabilities(name)
    if not isinstance(declared, NeighborListCapabilities):
        raise EdgeRequirementError(
            f"the neighbour-list provider {name!r} declares capabilities "
            f"{declared!r}, which is not a NeighborListCapabilities."
        )
    if declared.name != name:
        raise EdgeRequirementError(
            f"the neighbour-list provider registered as {name!r} declares the "
            f"name {declared.name!r} in its capabilities. A provider has one "
            f"name; declare the one it is registered under."
        )
    return declared


@dataclass(frozen=True)
class EdgeAdapter:
    """One completion step a builder applies to the edges of a batch.

    Attributes:
        name: The name an :data:`EdgePlan` lists.
        requires: Features that must hold before it.
        provides: Features that hold after it.
        cost: Its relative cost; :func:`plan_edges` minimises the sum.
    """

    name: str
    requires: frozenset[str]
    provides: frozenset[str]
    cost: int


#: The built-in adapters: sorting by sender, building receiver runs from any
#: order (a stable argsort), and building sender runs from a sender-sorted list
#: (counts only, the order is the identity).
EDGE_ADAPTERS: tuple[EdgeAdapter, ...] = (
    EdgeAdapter("sort_by_sender", frozenset(), frozenset({"sorted_by_sender"}), 2),
    EdgeAdapter("receiver_runs", frozenset(), frozenset({"receiver_runs"}), 2),
    EdgeAdapter(
        "sender_runs", frozenset({"sorted_by_sender"}), frozenset({"sender_runs"}), 1
    ),
)

_ADAPTERS_BY_NAME: Mapping[str, EdgeAdapter] = {a.name: a for a in EDGE_ADAPTERS}

#: The adapter names to apply, in order.
EdgePlan = tuple[str, ...]


def plan_edges(required: Iterable[str], guaranteed: Iterable[str]) -> EdgePlan:
    """The cheapest adapter sequence turning ``guaranteed`` into a superset of
    ``required``; equal costs are broken by the names in order. A pure
    function over eight feature sets.

    Raises:
        EdgeRequirementError: naming the features no sequence supplies.
    """
    required, guaranteed = edge_features(required), edge_features(guaranteed)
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
    reachable = frozenset().union(*settled)
    raise EdgeRequirementError(
        f"no adapter supplies the edge features {sorted(required - reachable)} "
        f"from {sorted(guaranteed)}."
    )


@dataclass(frozen=True)
class EdgeOrder(BatchRequirement):
    """The batch requirement that applies an :data:`EdgePlan`.

    Its fields are the runs its plan builds: ``edge_runs_<side>_order`` and
    ``edge_runs_<side>_counts`` for each side whose runs adapter it lists. A
    plan that sorts permutes the edge axis of the core keys instead, which is
    why it is built before every other requirement.

    Attributes:
        plan: The adapter names, kept in the order of :data:`EDGE_ADAPTERS`,
            which is the order they apply in: sorting before the runs that
            read the sorted order. Two plans of the same adapters are equal.
    """

    kind: ClassVar[str] = "edge_order"
    field_prefix: ClassVar[str] = "edge_runs"

    plan: tuple[str, ...]

    def __post_init__(self) -> None:
        super().__post_init__()
        unknown = sorted(set(self.plan) - set(_ADAPTERS_BY_NAME))
        if unknown or not self.plan or len(set(self.plan)) != len(self.plan):
            raise BatchRequirementError(
                f"EdgeOrder{self.plan!r} lists {list(self.plan)}; a plan names "
                f"each of {sorted(_ADAPTERS_BY_NAME)} at most once, and an empty "
                f"plan is no requirement."
            )
        order = list(_ADAPTERS_BY_NAME)
        object.__setattr__(self, "plan", tuple(sorted(self.plan, key=order.index)))

    def permutes_edges(self) -> bool:
        return "sort_by_sender" in self.plan

    def sides(self) -> tuple[str, ...]:
        """The sides whose runs it builds."""
        return tuple(
            side for side in ("receiver", "sender") if f"{side}_runs" in self.plan
        )

    @classmethod
    def order_field(cls, side: str) -> str:
        """The field holding the stable permutation that groups by ``side``."""
        return f"{cls.field_prefix}_{side}_order"

    @classmethod
    def counts_field(cls, side: str) -> str:
        """The field holding the edge count of every node on ``side``."""
        return f"{cls.field_prefix}_{side}_counts"

    def fields(self) -> Mapping[str, FieldSpec]:
        fields: dict[str, FieldSpec] = {}
        for side in self.sides():
            fields[self.order_field(side)] = FieldSpec(
                shape=(EDGE_LEVEL,), dtype="int64"
            )
            fields[self.counts_field(side)] = FieldSpec(
                shape=(NODE_LEVEL,), dtype="int64"
            )
        return fields

    def reads(self) -> frozenset[str]:
        return frozenset({"edge_index"})


def edge_order_for(
    required: Iterable[str],
    provider: NeighborListCapabilities,
    *,
    named: bool,
) -> EdgeOrder | None:
    """The edge order a kernel backend needs on a provider's edges, or
    ``None`` when the provider already gives it. Called once, at resolution.

    Args:
        required: The backend's ``edge_features``.
        provider: The resolved provider's capabilities.
        named: Whether the user named the provider. The framework's default
            never warns.

    Raises:
        EdgeRequirementError: naming the provider and the missing feature,
            when no plan exists.
    """
    try:
        plan = plan_edges(required, provider.features)
    except EdgeRequirementError as error:
        raise EdgeRequirementError(
            f"the neighbour-list provider {provider.name!r} cannot serve the "
            f"kernel backend: {error}"
        ) from error
    if not plan:
        return None
    if named:
        logger.warning(
            "the neighbour-list provider %r does not give the edge order the "
            "kernel backend reads; each batch adds the adapters %s",
            provider.name,
            list(plan),
        )
    return EdgeOrder(plan)
