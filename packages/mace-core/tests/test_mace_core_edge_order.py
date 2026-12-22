"""The edge-order contract: the vocabulary, and EdgeOrder built in numpy."""

from __future__ import annotations

import numpy as np
import pytest
from mace_core.batch import (
    BatchRequirementError,
    build_requirements,
    requirement_from_record,
    requirement_record,
)
from mace_core.data import Configuration
from mace_core.edges import (
    EdgeOrder,
    edge_order_for,
    stable_node_order,
)
from mace_core.graph import (
    FixedPadding,
    NoPadding,
    check_batch_invariants,
    check_layout,
    graph_layout,
)
from mace_core.kernels import BackendCapabilities
from mace_core.neighbors import (
    AllPairsBackend,
)
from mace_core_batches import padded_batch
from pydantic import ValidationError

# --- the vocabulary -----------------------------------------------------------------


def test_an_unknown_feature_is_refused_by_the_backend_declaring_it():
    with pytest.raises(ValueError, match="'receiver_order'"):
        BackendCapabilities(
            edge_features=frozenset({"receiver_order"})  # ty: ignore[invalid-argument-type]
        )


@pytest.mark.parametrize(
    ("features", "order"),
    [
        ((), None),
        (("receiver_runs",), EdgeOrder(sides=("receiver",))),
        (("sender_runs",), EdgeOrder(sides=("sender",))),
        (("sender_runs", "receiver_runs"), EdgeOrder(sides=("receiver", "sender"))),
    ],
    ids=["none", "receiver", "sender", "both"],
)
def test_the_edge_order_is_what_the_backend_reads(features, order):
    capabilities = BackendCapabilities(edge_features=frozenset(features))
    assert edge_order_for(capabilities.edge_features) == order


# --- the EdgeOrder requirement --------------------------------------------------------


@pytest.mark.parametrize(
    ("sides", "message"),
    [
        ((), "without sides"),
        (("left",), "sides.0\n.*'receiver'"),
        (["receiver"], "sides\n.*tuple"),
        ({"receiver"}, "sides\n.*tuple"),
    ],
    ids=["empty", "unknown", "list", "set"],
)
def test_an_edge_order_with_bad_sides_is_refused(sides, message):
    with pytest.raises(ValidationError, match=message):
        EdgeOrder(sides=sides)


@pytest.mark.parametrize(
    "sides",
    [("receiver", "sender"), ("sender", "receiver"), ("sender", "receiver", "sender")],
    ids=["canonical", "reversed", "repeated"],
)
def test_the_sides_are_held_once_each_receiver_first(sides):
    order = EdgeOrder(sides=sides)
    assert order.sides == ("receiver", "sender")
    assert hash(order) == hash(EdgeOrder(sides=order.sides))
    assert requirement_from_record(requirement_record(order)) == order


def test_an_edge_order_declares_the_runs_of_its_sides():
    assert set(EdgeOrder(sides=("receiver",)).batch_fields()) == {
        "edge_runs_receiver_order",
        "edge_runs_receiver_counts",
    }
    both = EdgeOrder(sides=("receiver", "sender"))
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
    EdgeOrder(sides=("receiver",)),
    EdgeOrder(sides=("sender",)),
    EdgeOrder(sides=("receiver", "sender")),
]
POLICIES = [
    NoPadding(),
    FixedPadding(nodes_budget=16, edges_budget=96, graphs_budget=5),
]


@pytest.mark.parametrize("policy", POLICIES, ids=["unpadded", "fixed"])
@pytest.mark.parametrize("order", ORDERS, ids=lambda order: "+".join(order.sides))
def test_built_runs_are_a_stable_argsort_and_the_edges_keep_their_order(order, policy):
    layout = graph_layout([1], cutoff=CUTOFF, requirements=[order])
    graph, info = _padded(layout, policy)
    built = build_requirements(
        graph,
        info,
        layout.requirements,
    )
    check_layout(built, layout, info)
    check_batch_invariants(built, info)
    order.check_fields(built, info)
    for side, row in (("receiver", 1), ("sender", 0)):
        assert (f"edge_runs_{side}_order" in built) is (side in order.sides)
        if side in order.sides:
            nodes = built["edge_index"][row]
            assert np.array_equal(
                built[f"edge_runs_{side}_order"], np.argsort(nodes, kind="stable")
            )
            assert np.all(np.diff(nodes[built[f"edge_runs_{side}_order"]]) >= 0)
    for key, value in graph.items():
        assert np.array_equal(built[key], value), key


#: Two atoms farther apart than the cutoff: a batch with no edge.
ISOLATED = Configuration(
    atomic_numbers=np.ones(2, dtype=np.int64),
    positions=np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]),
)


@pytest.mark.parametrize("order", ORDERS, ids=lambda order: "+".join(order.sides))
def test_a_batch_without_edges_gets_empty_runs(order):
    layout = graph_layout([1], cutoff=CUTOFF, requirements=[order])
    graph, info = padded_batch([ISOLATED], layout, NoPadding(), _Unsorted())
    assert info.num_edges == 0
    built = build_requirements(graph, info, layout.requirements, validate=True)
    for side in order.sides:
        assert built[EdgeOrder.order_field(side)].shape == (0,)
        assert built[EdgeOrder.counts_field(side)].tolist() == [0, 0]


@pytest.mark.parametrize(
    ("key", "message"),
    [
        ("edge_runs_receiver_order", "is not the stable permutation that groups"),
        ("edge_runs_sender_counts", "is not the number of edges of each sender"),
    ],
)
def test_check_fields_names_the_field_that_disagrees(key, message):
    order = ORDERS[2]
    layout = graph_layout([1], cutoff=CUTOFF, requirements=[order])
    graph, info = _padded(layout, NoPadding())
    built = build_requirements(graph, info, layout.requirements)
    if key.endswith("_counts"):
        broken = {**built, key: built[key] + 1}
    else:
        broken = {**built, key: built[key][::-1]}
    with pytest.raises(BatchRequirementError, match=message):
        order.check_fields(broken, info)


def test_building_never_runs_the_value_checks(monkeypatch):
    """check_fields belongs to the batch-level checks, never to a build."""
    order = ORDERS[0]
    layout = graph_layout([1], cutoff=CUTOFF, requirements=[order])
    graph, info = _padded(layout, NoPadding())

    def refuse(*args):
        raise AssertionError("check_fields ran during a build")

    monkeypatch.setattr(EdgeOrder, "check_fields", refuse)
    build_requirements(
        graph,
        info,
        layout.requirements,
    )


def test_validation_runs_once_per_requirement_given_as_a_generator(monkeypatch):
    """The requirements are read once, so a generator is built and checked."""
    order = ORDERS[0]
    layout = graph_layout([1], cutoff=CUTOFF, requirements=[order])
    graph, info = _padded(layout, NoPadding())
    checked = []
    monkeypatch.setattr(
        EdgeOrder, "check_fields", lambda self, graph, info: checked.append(self)
    )
    built = build_requirements(
        graph, info, (r for r in layout.requirements), validate=True
    )
    assert checked == [order]
    assert order.batch_fields().keys() <= built.keys()


@pytest.mark.parametrize("num_nodes", [7, 1 << 16, (1 << 16) + 1, 1 << 20])
def test_the_stable_node_order_is_the_stable_argsort(num_nodes):
    rng = np.random.default_rng(num_nodes)
    nodes = rng.integers(0, num_nodes, 5000)
    nodes[:3] = num_nodes - 1
    expected = np.argsort(nodes, kind="stable")
    found = stable_node_order(nodes, num_nodes)
    assert found.dtype == np.int64
    assert np.array_equal(found, expected)
