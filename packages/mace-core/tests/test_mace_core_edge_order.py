"""The edge-order contract: vocabulary, plans, and the numpy EdgeOrder builder."""

from __future__ import annotations

import dataclasses
import itertools
import logging
from typing import ClassVar

import numpy as np
import pytest
from mace_core.batch import (
    BatchRequirement,
    BatchRequirementError,
    RequirementBuilder,
    batch_host_view,
    build_requirements,
)
from mace_core.data import Configuration
from mace_core.edges import (
    EDGE_ADAPTERS,
    EDGE_FEATURES,
    EdgeOrder,
    EdgeRequirementError,
    checked_edge_features,
    edge_order_for,
    plan_edges,
)
from mace_core.edges.builder import EDGE_ORDER, stable_node_order
from mace_core.graph import (
    FixedPadding,
    NoPadding,
    check_batch_invariants,
    check_layout,
    graph_layout,
    requirement_registry,
)
from mace_core.graph.schema import EDGE_LEVEL, FieldSpec
from mace_core.kernels import BackendCapabilities
from mace_core.neighbors import (
    AllPairsBackend,
    NeighborListCapabilities,
    neighbor_capabilities,
)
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
        checked_edge_features({"receiver_runs", "receiver_order"})
    with pytest.raises(EdgeRequirementError, match="'receiver_order'"):
        plan_edges({"receiver_order"}, set())
    with pytest.raises(ValueError, match="'receiver_order'"):
        BackendCapabilities(
            edge_features=frozenset({"receiver_order"})  # ty: ignore[invalid-argument-type]
        )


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
    assert neighbor_capabilities(object(), "plain") == NeighborListCapabilities()
    with pytest.raises(ValueError, match="Runs are fields"):
        NeighborListCapabilities(features=frozenset({"receiver_runs"}))


def test_a_provider_named_by_the_user_warns_once_naming_the_adapters(caplog):
    with caplog.at_level(logging.WARNING, logger="mace_core.edges"):
        order = edge_order_for(
            {"sender_runs"}, "unsorted", NeighborListCapabilities(), named=True
        )
    assert order == EdgeOrder(frozenset({"sort_by_sender", "sender_runs"}))
    assert len(caplog.records) == 1
    assert "'unsorted'" in caplog.text and "sort_by_sender" in caplog.text


def test_the_default_provider_never_warns_and_a_complete_one_needs_no_order(caplog):
    with caplog.at_level(logging.WARNING, logger="mace_core.edges"):
        assert edge_order_for(
            {"receiver_runs"}, "d", NeighborListCapabilities(), named=False
        )
        sorted_list = NeighborListCapabilities(features=frozenset({"sorted_by_sender"}))
        assert (
            edge_order_for({"sorted_by_sender"}, "s", sorted_list, named=True) is None
        )
    assert not caplog.records


def test_an_unknown_feature_names_the_provider():
    with pytest.raises(EdgeRequirementError, match=r"'matscipy'.*'receiver_order'"):
        edge_order_for(
            {"receiver_order"}, "matscipy", NeighborListCapabilities(), named=True
        )


# --- the EdgeOrder requirement --------------------------------------------------------


@pytest.mark.parametrize(
    ("plan", "message"),
    [((), "empty plan"), (("sort",), "EdgeOrder.plan is .*'sort_by_sender'")],
)
def test_an_edge_order_with_a_bad_plan_is_refused(plan, message):
    with pytest.raises(BatchRequirementError, match=message):
        EdgeOrder(plan)


@pytest.mark.parametrize(
    "plan",
    [
        ("sort_by_sender", "sender_runs"),
        ["sender_runs", "sort_by_sender", "sender_runs"],
        {"sender_runs", "sort_by_sender"},
        frozenset({"sort_by_sender", "sender_runs"}),
    ],
    ids=["tuple", "list", "set", "frozenset"],
)
def test_a_plan_given_as_any_collection_is_held_as_a_frozenset(plan):
    order = EdgeOrder(plan)
    assert order.plan == frozenset({"sort_by_sender", "sender_runs"})
    assert hash(order) == hash(EdgeOrder(frozenset(order.plan)))


def test_an_edge_order_declares_the_runs_its_plan_builds():
    assert set(EdgeOrder(frozenset({"sort_by_sender"})).batch_fields()) == set()
    assert set(EdgeOrder(frozenset({"receiver_runs"})).batch_fields()) == {
        "edge_runs_receiver_order",
        "edge_runs_receiver_counts",
    }
    both = EdgeOrder(frozenset({"receiver_runs", "sort_by_sender", "sender_runs"}))
    assert len(both.batch_fields()) == 4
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
    EdgeOrder(frozenset({"receiver_runs"})),
    EdgeOrder(frozenset({"sort_by_sender", "sender_runs"})),
    EdgeOrder(frozenset({"receiver_runs", "sort_by_sender", "sender_runs"})),
]
POLICIES = [
    NoPadding(),
    FixedPadding(nodes_budget=16, edges_budget=96, graphs_budget=5),
]


@pytest.mark.parametrize("policy", POLICIES, ids=["unpadded", "fixed"])
@pytest.mark.parametrize("order", ORDERS, ids=lambda o: "+".join(sorted(o.plan)))
def test_built_runs_are_a_stable_argsort_and_the_edge_set_is_unchanged(order, policy):
    layout = graph_layout([1], cutoff=CUTOFF, requirements=[order])
    graph, info = _padded(layout, policy)
    built = build_requirements(
        graph,
        info,
        layout.requirements,
    )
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
    order = EdgeOrder(frozenset({"sort_by_sender"}))
    policy = POLICIES[1]
    layout = graph_layout([1], cutoff=CUTOFF, requirements=[order])
    graph, info = _padded(layout, policy)
    built = build_requirements(
        graph,
        info,
        layout.requirements,
    )
    real = info.padding.n_real_edges
    assert np.all(np.diff(built["edge_index"][0]) >= 0)
    assert np.all(built["edge_index"][:, real:] == info.num_nodes - 1)
    assert np.all(built["edge_index"][:, :real] < info.padding.n_real_nodes)
    permutation = np.argsort(graph["edge_index"][0], kind="stable")
    for key in ("unit_shifts", "shifts"):
        assert np.array_equal(built[key], graph[key][permutation])


def _with_runs_of(edge_index, order, info):
    """``edge_index`` with the runs of ``order`` built on it as it is, so
    only the sortedness ``order`` promises is broken."""
    runs = EdgeOrder(order.plan - {"sort_by_sender"})
    view = batch_host_view({"edge_index": edge_index}, info, runs)
    return {"edge_index": edge_index, **EDGE_ORDER.build(runs, view, None)}


#: Two atoms farther apart than the cutoff: a batch with no edge.
ISOLATED = Configuration(
    atomic_numbers=np.ones(2, dtype=np.int64),
    positions=np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]),
)


@pytest.mark.parametrize(
    "order", ORDERS, ids=lambda order: "-".join(sorted(order.plan))
)
def test_a_batch_without_edges_gets_empty_runs(order):
    layout = graph_layout([1], cutoff=CUTOFF, requirements=[order])
    graph, info = padded_batch([ISOLATED], layout, NoPadding(), _Unsorted())
    assert info.num_edges == 0
    built = build_requirements(graph, info, layout.requirements, validate=True)
    for side in order.sides():
        assert built[EdgeOrder.order_field(side)].shape == (0,)
        assert built[EdgeOrder.counts_field(side)].tolist() == [0, 0]


@pytest.mark.parametrize(
    ("key", "message"),
    [
        ("edge_runs_receiver_order", "is not the stable permutation that groups"),
        ("edge_runs_sender_counts", "is not the number of edges of each sender"),
        ("edge_index", "row 0 decreases"),
    ],
)
def test_check_fields_names_the_field_that_disagrees(key, message):
    order = ORDERS[2]
    layout = graph_layout([1], cutoff=CUTOFF, requirements=[order])
    graph, info = _padded(layout, NoPadding())
    built = build_requirements(graph, info, layout.requirements)
    if key == "edge_index":
        broken = _with_runs_of(built["edge_index"][:, ::-1].copy(), order, info)
    elif key.endswith("_counts"):
        broken = {**built, key: built[key] + 1}
    else:
        broken = {**built, key: built[key][::-1]}
    with pytest.raises(BatchRequirementError, match=message):
        EDGE_ORDER.check_fields(order, broken, info)


def test_building_never_runs_the_value_checks(monkeypatch):
    """check_fields belongs to the batch-level checks, never to a build."""
    order = ORDERS[0]
    layout = graph_layout([1], cutoff=CUTOFF, requirements=[order])
    graph, info = _padded(layout, NoPadding())

    def refuse(*args):
        raise AssertionError("check_fields ran during a build")

    broken = dataclasses.replace(EDGE_ORDER, check_fields=refuse)
    monkeypatch.setitem(
        requirement_registry._RESOLVED,
        ("mace.batch_requirements", "edge_order"),
        broken,
    )
    build_requirements(
        graph,
        info,
        layout.requirements,
    )


@pytest.mark.parametrize(
    ("permutation", "message"),
    [
        (lambda n, real: np.arange(n)[:-1], "permutation of shape"),
        (lambda n, real: np.arange(n).astype(np.float64), "permutation of shape"),
        (lambda n, real: np.zeros(n, dtype=np.int64), "among themselves"),
        (lambda n, real: np.arange(n)[::-1].copy(), "among themselves"),
    ],
    ids=["short", "float", "repeated", "padding_first"],
)
def test_a_permutation_that_is_not_one_of_the_real_edges_is_refused(
    monkeypatch, permutation, message
):
    """A permutation is ``n_edges`` integers; with ``validate`` it is also a
    bijection that keeps the padding edges after the real ones."""
    order = EdgeOrder(frozenset({"sort_by_sender"}))
    layout = graph_layout([1], cutoff=CUTOFF, requirements=[order])
    graph, info = _padded(
        layout, FixedPadding(nodes_budget=40, edges_budget=400, graphs_budget=8)
    )
    assert info.padding is not None and info.padding.n_real_edges < info.num_edges

    def build(requirement, view, budgets):
        built = EDGE_ORDER.build(requirement, view, budgets)
        n, real = view.info.num_edges, view.info.padding.n_real_edges
        return {**built, "edge_permutation": permutation(n, real)}

    monkeypatch.setitem(
        requirement_registry._RESOLVED,
        ("mace.batch_requirements", "edge_order"),
        dataclasses.replace(EDGE_ORDER, build=build),
    )
    with pytest.raises(BatchRequirementError, match=message):
        build_requirements(graph, info, layout.requirements, validate=True)


@dataclasses.dataclass(frozen=True)
class EdgeSenders(BatchRequirement):
    """The sender of every edge: a field that is only right when it is built
    after the edges are sorted, and a kind named to sort before it."""

    kind: ClassVar[str] = "aa_edge_senders"
    field_prefix: ClassVar[str] = "edge_senders"

    def batch_fields(self):
        return {"edge_senders_row": FieldSpec(shape=(EDGE_LEVEL,), dtype="int64")}

    def reads(self):
        return frozenset({"edge_index"})


def _build_senders(requirement, view, budgets):
    return {"edge_senders_row": view["edge_index"][0].copy()}


EDGE_SENDERS = RequirementBuilder(
    EdgeSenders,
    _build_senders,
    lambda *args: {},
    lambda *args: None,
    lambda *args: None,
)


def test_the_kind_that_permutes_edges_is_built_before_every_other(monkeypatch):
    monkeypatch.setitem(
        requirement_registry._RESOLVED,
        ("mace.batch_requirements", "aa_edge_senders"),
        EDGE_SENDERS,
    )
    order = EdgeOrder(frozenset({"sort_by_sender"}))
    layout = graph_layout([1], cutoff=CUTOFF, requirements=[EdgeSenders(), order])
    graph, info = _padded(layout, NoPadding())
    assert np.any(np.diff(graph["edge_index"][0]) < 0)
    built = build_requirements(graph, info, layout.requirements)
    assert np.array_equal(built["edge_senders_row"], built["edge_index"][0])


def test_validation_runs_once_per_requirement_given_as_a_generator(monkeypatch):
    """The requirements are read once, so a generator is built and checked."""
    order = ORDERS[0]
    layout = graph_layout([1], cutoff=CUTOFF, requirements=[order])
    graph, info = _padded(layout, NoPadding())
    checked = []
    counting = dataclasses.replace(
        EDGE_ORDER, check_fields=lambda *args: checked.append(args[0])
    )
    monkeypatch.setitem(
        requirement_registry._RESOLVED,
        ("mace.batch_requirements", "edge_order"),
        counting,
    )
    built = build_requirements(
        graph, info, (r for r in layout.requirements), validate=True
    )
    assert checked == [order]
    assert order.batch_fields().keys() <= built.keys()


def test_two_plans_of_the_same_adapters_are_one_requirement():
    assert EdgeOrder(frozenset({"sender_runs", "sort_by_sender"})) == EdgeOrder(
        frozenset({"sort_by_sender", "sender_runs"})
    )
    assert EdgeOrder(frozenset({"receiver_runs"})).permutes_edges() is False
    assert EdgeOrder(frozenset({"sort_by_sender"})).permutes_edges() is True


def test_sender_runs_group_the_senders_of_a_list_that_is_not_sorted():
    """A provider that declares sorted senders and gives unsorted ones: the
    runs are the stable argsort of the row all the same, so they pass the
    value checks."""
    order = EdgeOrder(frozenset({"sender_runs"}))
    layout = graph_layout([1], cutoff=CUTOFF, requirements=[order])
    graph, info = _padded(layout, NoPadding())
    assert np.any(np.diff(graph["edge_index"][0]) < 0)
    built = build_requirements(graph, info, layout.requirements, validate=True)
    assert np.array_equal(
        built["edge_runs_sender_order"],
        np.argsort(graph["edge_index"][0], kind="stable"),
    )


@pytest.mark.parametrize("num_nodes", [7, 1 << 16, (1 << 16) + 1, 1 << 20])
def test_the_stable_node_order_is_the_stable_argsort(num_nodes):
    rng = np.random.default_rng(num_nodes)
    nodes = rng.integers(0, num_nodes, 5000)
    nodes[:3] = num_nodes - 1
    expected = np.argsort(nodes, kind="stable")
    found = stable_node_order(nodes, num_nodes)
    assert found.dtype == np.int64
    assert np.array_equal(found, expected)


@pytest.mark.parametrize(
    "devices", [frozenset(), "cuda"], ids=["no device", "a string"]
)
def test_capabilities_without_a_set_of_devices_are_refused(devices):
    with pytest.raises(ValueError, match="devices"):
        NeighborListCapabilities(devices=devices)


def test_capabilities_that_are_not_the_record_are_refused():
    class Wrong:
        capabilities: ClassVar = {"devices": ["cpu"]}

    with pytest.raises(ValueError, match="not a NeighborListCapabilities"):
        neighbor_capabilities(Wrong(), "registered")
