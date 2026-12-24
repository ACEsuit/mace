"""Edge order on torch batches: the builders and the forward."""

from __future__ import annotations

import contextlib

import numpy as np
import pytest
import torch
from conftest import RESIDUAL, layers
from mace_core import batch as batch_module
from mace_core.batch import BatchRequirementError
from mace_core.config import ModelConfig
from mace_core.data import Configuration
from mace_core.edges import EdgeOrder
from mace_core.graph import (
    FixedPadding,
    NoPadding,
    check_layout,
    graph_layout,
    requirement_registry,
)
from mace_core.kernels import Precision
from mace_core.neighbors import AllPairsBackend
from mace_torch.backends.reference import ReferenceBackend
from mace_torch.graph import apply_batch_requirements, build_batch, pad_batch
from mace_torch.graph import edge_order as torch_builder
from mace_torch.kernels import initialize_model_weights
from mace_torch.models.build import build_backbone
from torch._subclasses.fake_tensor import FakeTensorMode

CUTOFF = 3.0
ELEMENTS = (1, 8)


def _structures():
    rng = np.random.default_rng(7)
    return [
        Configuration(
            atomic_numbers=rng.choice(ELEMENTS, size=n),
            positions=rng.uniform(0.0, 2.5, size=(n, 3)),
            cell=np.eye(3) * 4.0 if periodic else None,
            pbc=(True, True, True) if periodic else None,
        )
        for n, periodic in ((4, False), (3, True), (5, False), (2, True))
    ]


class _Reversed(AllPairsBackend):
    """The all-pairs edges in reverse, so no order comes for free."""

    def search(self, positions, cutoff, geometry):
        edge_index, unit_shifts = super().search(positions, cutoff, geometry)
        return edge_index[:, ::-1], unit_shifts[::-1]


def _padded(order, policy, structures=None):
    layout = graph_layout(ELEMENTS, cutoff=CUTOFF, requirements=[order])
    graph, _, info = build_batch(
        structures or _structures(), layout, neighbor_backend=_Reversed(), check=False
    )
    return (*pad_batch(graph, info, policy, layout), layout)


def sides_id(order):
    """A test id naming the sides of ``order``."""
    return "+".join(order.sides)


ORDERS = [
    EdgeOrder(sides=("receiver",)),
    EdgeOrder(sides=("sender",)),
    EdgeOrder(sides=("receiver", "sender")),
]
POLICIES = [
    NoPadding(),
    FixedPadding(nodes_budget=20, edges_budget=160, graphs_budget=6),
]


@pytest.mark.parametrize("policy", POLICIES, ids=["unpadded", "fixed"])
@pytest.mark.parametrize("order", ORDERS, ids=sides_id)
def test_every_required_feature_holds_once_the_order_is_applied(order, policy):
    graph, info, layout = _padded(order, policy)
    built = apply_batch_requirements(graph, info, layout.requirements, validate=True)
    check_layout(built, layout, info)
    for side, row in (("receiver", 1), ("sender", 0)):
        if side in order.sides:
            order_of_side = built[EdgeOrder.order_field(side)]
            counts = built[EdgeOrder.counts_field(side)]
            nodes = built["edge_index"][row]
            assert torch.equal(order_of_side, torch.argsort(nodes, stable=True))
            offsets = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
            for node in range(info.num_nodes):
                edges = order_of_side[offsets[node] : offsets[node + 1]]
                assert torch.all(nodes[edges] == node)
            assert int(offsets[-1]) == info.num_edges


def _isolated():
    """Two atoms too far apart for an edge."""
    return Configuration(
        atomic_numbers=np.ones(2, dtype=np.int64),
        positions=np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]),
    )


@pytest.mark.parametrize("edges", [True, False], ids=["edges", "no_edges"])
@pytest.mark.parametrize("order", ORDERS, ids=sides_id)
def test_the_torch_builder_gives_what_the_numpy_builder_gives(order, edges):
    """Only edges on a device reach the torch builder through a batch, so this
    is where its values are checked without one."""
    structures = _structures() if edges else [_isolated()]
    graph, info, _ = _padded(order, NoPadding(), structures)
    assert bool(info.num_edges) is edges
    device = torch_builder.build(order, graph, info)
    host = order.build(batch_module.batch_host_view(graph, info, order))
    assert set(device) == set(host)
    for key in device:
        assert np.array_equal(device[key].numpy(), host[key]), key


def test_validate_runs_the_value_checks_on_a_torch_batch(monkeypatch):
    """A builder whose runs are wrong passes a plain build and is refused
    with ``validate``, whose checks read the torch fields on the host."""
    order = ORDERS[0]
    graph, info, layout = _padded(order, POLICIES[1])

    build = EdgeOrder.build

    def reversed_runs(self, view):
        built = build(self, view)
        return {
            key: value[::-1].copy() if key.endswith("_order") else value
            for key, value in built.items()
        }

    monkeypatch.setattr(EdgeOrder, "build", reversed_runs)
    apply_batch_requirements(graph, info, layout.requirements)
    with pytest.raises(BatchRequirementError, match="edge_runs_receiver_order"):
        apply_batch_requirements(graph, info, layout.requirements, validate=True)


@pytest.mark.parametrize("order", ORDERS, ids=sides_id)
def test_the_torch_builder_sizes_nothing_by_the_data(order):
    """Fake tensors carry no values, so an op whose output size depends on
    them (and on a device reads them back to the host) raises here."""
    graph, info, _ = _padded(order, POLICIES[1])
    with FakeTensorMode() as mode:
        fake = {key: mode.from_tensor(value) for key, value in graph.items()}
        built = torch_builder.build(order, fake, info)
    for side in order.sides:
        assert built[EdgeOrder.counts_field(side)].shape == (info.num_nodes,)


# --- the forward ----------------------------------------------------------------------


@contextlib.contextmanager
def _no_sorting_building_or_host_reads(monkeypatch):
    def refuse(name):
        def raiser(*args, **kwargs):
            raise AssertionError(f"the forward called {name}")

        return raiser

    for target, name in (
        (torch, "argsort"),
        (torch, "sort"),
        (torch.Tensor, "argsort"),
        (torch.Tensor, "sort"),
        (torch.Tensor, "item"),
        (torch.Tensor, "tolist"),
        (torch.Tensor, "numpy"),
        (torch.Tensor, "cpu"),
        # Every lookup of a kind or a framework builder goes through here.
        (requirement_registry, "_resolve"),
        (EdgeOrder, "build"),
    ):
        monkeypatch.setattr(
            target, name, refuse(f"{getattr(target, '__name__', target)}.{name}")
        )
    yield
    monkeypatch.undo()


def test_nothing_in_a_forward_sorts_builds_a_requirement_or_reads_the_host(monkeypatch):
    order = ORDERS[2]
    graph, info, layout = _padded(order, POLICIES[1])
    built = apply_batch_requirements(
        graph,
        info,
        layout.requirements,
    )
    precision: Precision = (
        "float64" if torch.get_default_dtype() == torch.float64 else "float32"
    )
    model = build_backbone(
        ModelConfig(
            r_max=CUTOFF,
            layers=layers(RESIDUAL, RESIDUAL, correlation=2),
            num_channels=4,
            max_L=1,
            max_ell=2,
            radial_mlp=(8,),
        ),
        ELEMENTS,
        avg_num_neighbors=3.0,
        backend=ReferenceBackend(),
        precision=precision,
    )
    initialize_model_weights(model, 0)
    batch = {
        key: value.to(torch.get_default_dtype()) if value.is_floating_point() else value
        for key, value in built.items()
    }
    expected = model(batch)
    with _no_sorting_building_or_host_reads(monkeypatch):
        features = model(batch)
    assert torch.equal(features.layers[-1], expected.layers[-1])
