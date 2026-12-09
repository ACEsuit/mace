"""The edge-order contract: vocabulary, plans, and the numpy EdgeOrder builder."""

from __future__ import annotations

import dataclasses
import itertools
import logging
from typing import ClassVar

import numpy as np
import pytest
from mace_core.batch import BatchRequirementError, build_requirements
from mace_core.batch import registry as batch_registry
from mace_core.data import Configuration
from mace_core.edges import (
    EDGE_ADAPTERS,
    EDGE_FEATURES,
    EdgeOrder,
    EdgeRequirementError,
    NeighborListCapabilities,
    edge_features,
    edge_order_for,
    neighbor_capabilities,
    plan_edges,
)
from mace_core.edges.builder import EDGE_ORDER
from mace_core.graph import (
    FixedPadding,
    NoPadding,
    check_batch_invariants,
    check_layout,
    graph_layout,
)
from mace_core.kernels import BackendCapabilities
from mace_core.neighbors import AllPairsBackend
from mace_core_batches import padded_batch

FEATURE_SETS = [
    frozenset(chosen)
    for size in range(len(EDGE_FEATURES) + 1)
    for chosen in itertools.combinations(sorted(EDGE_FEATURES), size)
]
BY_NAME = {adapter.name: adapter for adapter in EDGE_ADAPTERS}


def _apply(plan, guaranteed):
    """The features after ``plan``, or ``None`` if an adapter's requirement
    does not hold when it runs."""
    features = set(guaranteed)
    for name in plan:
        if not BY_NAME[name].requires <= features:
            return None
        features |= BY_NAME[name].provides
    return features


def _cheapest_cost(required, guaranteed):
    """Every ordered selection of the adapters, tried."""
    costs = [
        sum(BY_NAME[name].cost for name in plan)
        for size in range(len(BY_NAME) + 1)
        for plan in itertools.permutations(BY_NAME, size)
        if (after := _apply(plan, guaranteed)) is not None and required <= after
    ]
    return min(costs)


# --- the vocabulary and the plan --------------------------------------------------


def test_an_unknown_feature_is_refused_by_name():
    with pytest.raises(EdgeRequirementError, match="'receiver_order'"):
        edge_features({"receiver_runs", "receiver_order"})
    with pytest.raises(EdgeRequirementError, match="'receiver_order'"):
        plan_edges({"receiver_order"}, set())
    with pytest.raises(EdgeRequirementError, match="'receiver_order'"):
        BackendCapabilities(edge_features=frozenset({"receiver_order"}))


@pytest.mark.parametrize("guaranteed", FEATURE_SETS, ids=sorted)
@pytest.mark.parametrize("required", FEATURE_SETS, ids=sorted)
def test_the_plan_is_the_cheapest_completion_for_every_pair(required, guaranteed):
    plan = plan_edges(required, guaranteed)
    after = _apply(plan, guaranteed)
    assert after is not None and required <= after
    assert sum(BY_NAME[name].cost for name in plan) == _cheapest_cost(
        required, guaranteed
    )
    if required <= guaranteed:
        assert plan == ()


def test_the_plans_a_backend_meets_most_often():
    assert plan_edges({"receiver_runs"}, set()) == ("receiver_runs",)
    assert plan_edges({"sender_runs"}, set()) == ("sort_by_sender", "sender_runs")
    assert plan_edges({"sender_runs"}, {"sorted_by_sender"}) == ("sender_runs",)
    assert plan_edges(set(), {"sorted_by_sender"}) == ()


def test_a_list_guarantees_an_order_and_never_runs():
    assert neighbor_capabilities(object(), "plain") == NeighborListCapabilities("plain")
    with pytest.raises(EdgeRequirementError, match="Runs are fields"):
        NeighborListCapabilities("lying", features=frozenset({"receiver_runs"}))


def test_a_provider_named_by_the_user_warns_once_naming_the_adapters(caplog):
    provider = NeighborListCapabilities("unsorted")
    with caplog.at_level(logging.WARNING, logger="mace_core.edges"):
        order = edge_order_for({"sender_runs"}, provider, named=True)
    assert order == EdgeOrder(("sort_by_sender", "sender_runs"))
    assert len(caplog.records) == 1
    assert "'unsorted'" in caplog.text and "sort_by_sender" in caplog.text


def test_the_default_provider_never_warns_and_a_complete_one_needs_no_order(caplog):
    with caplog.at_level(logging.WARNING, logger="mace_core.edges"):
        assert edge_order_for(
            {"receiver_runs"}, NeighborListCapabilities("d"), named=False
        )
        sorted_list = NeighborListCapabilities(
            "s", features=frozenset({"sorted_by_sender"})
        )
        assert edge_order_for({"sorted_by_sender"}, sorted_list, named=True) is None
    assert not caplog.records


def test_no_plan_names_the_provider_and_the_feature():
    with pytest.raises(EdgeRequirementError, match=r"'matscipy'.*'receiver_order'"):
        edge_order_for(
            {"receiver_order"}, NeighborListCapabilities("matscipy"), named=True
        )


# --- the EdgeOrder requirement --------------------------------------------------------


@pytest.mark.parametrize("plan", [(), ("sort",), ("receiver_runs", "receiver_runs")])
def test_an_edge_order_with_a_bad_plan_is_refused(plan):
    with pytest.raises(BatchRequirementError, match="a plan names"):
        EdgeOrder(plan)


def test_an_edge_order_declares_the_runs_its_plan_builds():
    assert set(EdgeOrder(("sort_by_sender",)).fields()) == set()
    assert set(EdgeOrder(("receiver_runs",)).fields()) == {
        "edge_runs_receiver_order",
        "edge_runs_receiver_counts",
    }
    both = EdgeOrder(("receiver_runs", "sort_by_sender", "sender_runs"))
    assert len(both.fields()) == 4
    assert both.reads() == frozenset({"edge_index"})


CUTOFF = 2.5
STRUCTURES = [
    Configuration(
        atomic_numbers=np.ones(n, dtype=np.int64),
        positions=np.random.default_rng(seed).uniform(0.0, 2.0, size=(n, 3)),
        cell=np.eye(3) * 3.0 if periodic else None,
        pbc=(True, True, True) if periodic else None,
    )
    for n, seed, periodic in ((4, 0, False), (3, 1, True), (5, 2, False))
]


class _Unsorted(AllPairsBackend):
    """The all-pairs edges, reversed, so no order is given away."""

    def search(self, positions, cutoff, geometry):
        edge_index, unit_shifts = super().search(positions, cutoff, geometry)
        return edge_index[:, ::-1], unit_shifts[::-1]


def _padded(layout, policy):
    return padded_batch(STRUCTURES, layout, policy, _Unsorted())


ORDERS = [
    EdgeOrder(("receiver_runs",)),
    EdgeOrder(("sort_by_sender", "sender_runs")),
    EdgeOrder(("receiver_runs", "sort_by_sender", "sender_runs")),
]
POLICIES = [
    NoPadding(),
    FixedPadding(nodes_budget=16, edges_budget=96, graphs_budget=5),
]


@pytest.mark.parametrize("policy", POLICIES, ids=["unpadded", "fixed"])
@pytest.mark.parametrize("order", ORDERS, ids=lambda o: "+".join(o.plan))
def test_built_runs_are_a_stable_argsort_and_the_edge_set_is_unchanged(order, policy):
    layout = graph_layout([1], cutoff=CUTOFF, requirements=[order])
    graph, info = _padded(layout, policy)
    built = build_requirements(graph, info, layout.requirements, policy)
    check_layout(built, layout, info)
    check_batch_invariants(built, info)
    EDGE_ORDER.check_fields(order, built, info)
    for side, row in (("receiver", 1), ("sender", 0)):
        if f"{side}_runs" in order.plan:
            nodes = built["edge_index"][row]
            assert np.array_equal(
                built[f"edge_runs_{side}_order"], np.argsort(nodes, kind="stable")
            )
            assert np.all(np.diff(nodes[built[f"edge_runs_{side}_order"]]) >= 0)

    def rows(batch):
        keys = (batch["edge_index"].T, batch["unit_shifts"], batch["shifts"])
        return sorted(map(tuple, np.concatenate(keys, axis=1).tolist()))

    assert rows(built) == rows(graph)


def test_sorting_a_padded_batch_keeps_its_padding_edges_last():
    order = EdgeOrder(("sort_by_sender",))
    policy = POLICIES[1]
    layout = graph_layout([1], cutoff=CUTOFF, requirements=[order])
    graph, info = _padded(layout, policy)
    built = build_requirements(graph, info, layout.requirements, policy)
    real = info.padding.n_real_edges
    assert np.all(np.diff(built["edge_index"][0]) >= 0)
    assert np.all(built["edge_index"][:, real:] == info.num_nodes - 1)
    assert np.all(built["edge_index"][:, :real] < info.padding.n_real_nodes)
    permutation = np.argsort(graph["edge_index"][0], kind="stable")
    for key in ("unit_shifts", "shifts"):
        assert np.array_equal(built[key], graph[key][permutation])


def test_check_fields_rejects_inconsistent_runs():
    order = ORDERS[2]
    layout = graph_layout([1], cutoff=CUTOFF, requirements=[order])
    graph, info = _padded(layout, NoPadding())
    built = build_requirements(graph, info, layout.requirements, NoPadding())
    for key, broken in (
        ("edge_runs_receiver_order", built["edge_runs_receiver_order"][::-1]),
        ("edge_runs_sender_counts", built["edge_runs_sender_counts"] + 1),
        ("edge_index", built["edge_index"][:, ::-1]),
    ):
        with pytest.raises(BatchRequirementError):
            EDGE_ORDER.check_fields(order, {**built, key: broken}, info)


def test_building_never_runs_the_value_checks(monkeypatch):
    """check_fields belongs to the batch-level checks, never to a build."""
    order = ORDERS[0]
    layout = graph_layout([1], cutoff=CUTOFF, requirements=[order])
    graph, info = _padded(layout, NoPadding())

    def refuse(*args):
        raise AssertionError("check_fields ran during a build")

    broken = dataclasses.replace(EDGE_ORDER, check_fields=refuse)
    monkeypatch.setitem(
        batch_registry._RESOLVED, ("mace.batch_requirements", "edge_order"), broken
    )
    build_requirements(graph, info, layout.requirements, NoPadding())


def test_two_plans_of_the_same_adapters_are_one_requirement():
    assert EdgeOrder(("sender_runs", "sort_by_sender")) == EdgeOrder(
        ("sort_by_sender", "sender_runs")
    )
    assert EdgeOrder(("receiver_runs",)).permutes_edges() is False
    assert EdgeOrder(("sort_by_sender",)).permutes_edges() is True


def test_validate_runs_the_value_checks_and_catches_a_wrong_guarantee():
    """Sender runs from a list said to be sorted, on edges that are not: the
    build trusts the guarantee, and only the value checks see through it."""
    order = EdgeOrder(("sender_runs",))
    layout = graph_layout([1], cutoff=CUTOFF, requirements=[order])
    graph, info = _padded(layout, NoPadding())
    build_requirements(graph, info, layout.requirements, NoPadding())
    with pytest.raises(BatchRequirementError, match="edge_runs_sender_order"):
        build_requirements(graph, info, layout.requirements, NoPadding(), validate=True)


def test_capabilities_are_refused_unless_they_name_the_registered_provider():
    with pytest.raises(ValueError, match="a name and at least one device"):
        NeighborListCapabilities(" ")
    with pytest.raises(ValueError, match="a name and at least one device"):
        NeighborListCapabilities("cpu_less", devices=frozenset())

    class Declaring:
        capabilities = NeighborListCapabilities("some_other_name")

    with pytest.raises(EdgeRequirementError, match="registered as 'registered'"):
        neighbor_capabilities(Declaring(), "registered")

    class Wrong:
        capabilities: ClassVar = {"name": "registered"}

    with pytest.raises(EdgeRequirementError, match="not a NeighborListCapabilities"):
        neighbor_capabilities(Wrong(), "registered")
