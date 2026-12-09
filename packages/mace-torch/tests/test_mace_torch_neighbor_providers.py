"""Neighbour-list providers of both groups, and edges joined from a device.

Three dummy providers are registered through entry points pointing back at
this module: a torch provider, one that writes into an edge budget, and a
stateful host provider that reuses a search while atoms move less than half
its skin. Each must pass the conformance harness of its group, and a batch
whose edges a device search joined must be the batch host edges give.
"""

from __future__ import annotations

import dataclasses
import pickle
import sys
from typing import ClassVar

import numpy as np
import pytest
import torch
from conftest import install_distribution
from mace_core import batch as batch_module
from mace_core.batch import BatchRequirement, BatchRequirementError, RequirementBuilder
from mace_core.data import Configuration
from mace_core.edges import EdgeOrder, NeighborListCapabilities
from mace_core.graph import (
    AutoPadding,
    FixedPadding,
    NoPadding,
    PaddingOverflowError,
    graph_layout,
    graph_sample,
)
from mace_core.graph.schema import FieldSpec
from mace_core.kernels import BackendCapabilities
from mace_core.neighbors import (
    AllPairsBackend,
    DuplicateNeighborBackendError,
    NeighborBackendNotAvailableError,
    NeighborList,
    NeighborListConfig,
    available_neighbor_backends,
    get_neighbor_backend,
    neighbor_backend_group,
    registered_neighbor_backends,
    search_geometry,
)
from mace_core.neighbors.conformance import check_neighbor_backend
from mace_torch.graph import (
    EdgeBudgetExceededError,
    apply_batch_requirements,
    build_batch,
    collate,
    join_device_edges,
    pad_batch,
)
from mace_torch.neighbors import BudgetedNeighborList, resolve_neighbor_provider
from mace_torch.neighbors.conformance import check_torch_neighbor_backend
from mace_torch.neighbors.protocols import on_device

CUTOFF = 3.0


def _all_pairs(positions: np.ndarray, cutoff: float, geometry):
    edge_index, unit_shifts = AllPairsBackend().search(positions, cutoff, geometry)
    keep = ~((edge_index[0] == edge_index[1]) & ~unit_shifts.any(axis=1))
    return edge_index[:, keep], unit_shifts[keep]


class TorchPairs:
    """A torch provider: the all-pairs edges, on the positions' device."""

    capabilities: ClassVar = NeighborListCapabilities(
        "test_torch_pairs",
        devices=frozenset({"cpu", "meta"}),
        features=frozenset({"sorted_by_sender"}),
    )

    def search(self, positions, cutoff, geometry):
        edge_index, unit_shifts = _all_pairs(positions.cpu().numpy(), cutoff, geometry)
        device = positions.device
        unit_shifts = torch.as_tensor(unit_shifts, device=device)
        return NeighborList(
            edge_index=torch.as_tensor(edge_index, device=device),
            unit_shifts=unit_shifts,
            shifts=unit_shifts.to(torch.float64)
            @ torch.tensor(geometry.search_cell, device=device),
            cutoff=cutoff,
        )

    def search_batch(self, positions, cutoff, geometries):
        return [
            self.search(p, cutoff, g)
            for p, g in zip(positions, geometries, strict=True)
        ]


class BudgetedPairs(TorchPairs):
    """A torch provider that writes a whole batch into an edge budget."""

    capabilities: ClassVar = NeighborListCapabilities(
        "test_budgeted_pairs",
        features=frozenset({"sorted_by_sender"}),
        edge_budget=True,
    )

    def search_into(
        self, positions, cutoff, geometries, structure_offsets, edges_budget
    ):
        found = [
            self.search(positions[start:stop], cutoff, geometry)
            for start, stop, geometry in zip(
                structure_offsets[:-1], structure_offsets[1:], geometries, strict=True
            )
        ]
        edge_index = torch.cat(
            [
                n.edge_index + start
                for n, start in zip(found, structure_offsets, strict=False)
            ],
            dim=1,
        )
        unit_shifts = torch.cat([n.unit_shifts for n in found])
        n_edges = edge_index.shape[1]
        kept = min(n_edges, edges_budget)
        device = positions.device
        out_index = torch.zeros((2, edges_budget), dtype=torch.int64, device=device)
        out_units = torch.zeros((edges_budget, 3), dtype=torch.int64, device=device)
        out_index[:, :kept] = edge_index[:, :kept]
        out_units[:kept] = unit_shifts[:kept]
        return BudgetedNeighborList(
            edge_index=out_index,
            unit_shifts=out_units,
            n_edges=torch.tensor(n_edges, device=device),
            overflow=torch.tensor(n_edges > edges_budget, device=device),
        )


class VerletPairs:
    """A stateful host provider: it searches at ``cutoff + skin`` and reuses
    the candidates while no atom has moved half the skin since. It belongs to
    one system, so it offers no batched search."""

    skin: ClassVar[float] = 0.3

    def __init__(self):
        self._key, self._origin, self._candidates = None, None, None

    def search(self, positions, cutoff, geometry):
        key = (len(positions), cutoff, geometry.pbc, geometry.search_cell.tobytes())
        if (
            self._key != key
            or self._origin is None
            or self._candidates is None
            or np.abs(positions - self._origin).max() >= self.skin / 2
        ):
            self._key, self._origin = key, positions.copy()
            self._candidates = _all_pairs(positions, cutoff + self.skin, geometry)
        edge_index, unit_shifts = self._candidates
        vectors = (
            positions[edge_index[1]]
            - positions[edge_index[0]]
            + unit_shifts @ geometry.search_cell
        )
        keep = np.sum(vectors * vectors, axis=1) < cutoff * cutoff
        return edge_index[:, keep], unit_shifts[keep]


@dataclasses.dataclass(frozen=True)
class EdgeDegree(BatchRequirement):
    """A kind that reads the edges and registers no torch builder."""

    kind: ClassVar[str] = "test_edge_degree"
    field_prefix: ClassVar[str] = "edge_degree"

    def fields(self):
        return {"edge_degree_counts": FieldSpec(shape=("n_nodes",), dtype="int64")}

    def reads(self):
        return frozenset({"edge_index"})


def _degree(requirement, view, budgets):
    return {
        "edge_degree_counts": np.bincount(
            view["edge_index"][1], minlength=view.info.num_nodes
        )
    }


EDGE_DEGREE = RequirementBuilder(
    EdgeDegree, _degree, lambda r, v: {}, lambda r, s: None, lambda r, g, i: None
)


class _Searchless:
    """Registered among the torch providers, and searching nothing."""


ENTRY_POINTS = {
    "mace.neighbor_backends.torch": [
        f"test_torch_pairs = {__name__}:TorchPairs",
        f"test_budgeted_pairs = {__name__}:BudgetedPairs",
    ],
    "mace.neighbor_backends": [f"test_verlet_pairs = {__name__}:VerletPairs"],
    "mace.batch_requirements": [f"test_edge_degree = {__name__}:EDGE_DEGREE"],
}


@pytest.fixture(autouse=True)
def _registered(tmp_path, monkeypatch):
    monkeypatch.setattr(batch_module, "_RESOLVED", {})
    install_distribution(tmp_path, monkeypatch, "test_providers", ENTRY_POINTS)


TORCH_GROUP = neighbor_backend_group("torch")
READS_RUNS = BackendCapabilities(edge_features=frozenset({"receiver_runs"}))


# --- conformance over both groups --------------------------------------------------


def test_every_framework_free_provider_passes_conformance():
    names = [found.name for found in available_neighbor_backends() if found.loaded]
    assert {"all_pairs", "vesin", "test_verlet_pairs"} <= set(names)
    for name in names:
        check_neighbor_backend(name)


def test_every_torch_provider_passes_conformance():
    groups = registered_neighbor_backends("torch")
    names = [
        found.name
        for found in available_neighbor_backends("torch")
        if found.loaded and groups[found.name] == TORCH_GROUP
    ]
    assert {"test_torch_pairs", "test_budgeted_pairs"} <= set(names)
    for name in names:
        check_torch_neighbor_backend(name)


def test_a_torch_provider_is_found_in_its_group_and_resolved_on_the_device():
    assert "test_torch_pairs" not in {
        found.name for found in available_neighbor_backends()
    }
    provider = resolve_neighbor_provider(
        NeighborListConfig(kind="test_torch_pairs"), backend_capabilities=READS_RUNS
    )
    assert provider.on_device and isinstance(provider.backend, TorchPairs)
    assert provider.edge_order == EdgeOrder(("receiver_runs",))
    found = provider.backend.search(
        torch.zeros((2, 3), dtype=torch.float64),
        CUTOFF,
        search_geometry(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), CUTOFF),
    )
    assert "cell" not in {field.name for field in dataclasses.fields(found)}


def test_a_provider_whose_device_is_not_the_batchs_is_refused():
    with pytest.raises(NeighborBackendNotAvailableError, match="'cuda'"):
        resolve_neighbor_provider(
            NeighborListConfig(kind="test_torch_pairs"),
            backend_capabilities=BackendCapabilities(),
            device="cuda",
        )


def test_a_name_registered_in_both_groups_is_refused(tmp_path, monkeypatch):
    (tmp_path / "twin").mkdir()
    install_distribution(
        tmp_path / "twin",
        monkeypatch,
        "twin",
        {"mace.neighbor_backends": [f"test_torch_pairs = {__name__}:VerletPairs"]},
    )
    with pytest.raises(DuplicateNeighborBackendError, match="test_torch_pairs"):
        get_neighbor_backend("all_pairs", framework="torch")


def test_a_device_provider_refuses_a_kind_reading_edges_without_a_torch_builder():
    """Only where the edges leave the host: on the CPU the host builder reads a
    torch provider's edges as well as any other."""
    config = NeighborListConfig(kind="test_torch_pairs")
    resolve_neighbor_provider(
        config,
        backend_capabilities=READS_RUNS,
        requirements=[EdgeOrder(("receiver_runs",))],
        device="meta",
    )
    with pytest.raises(BatchRequirementError, match="'test_edge_degree'"):
        resolve_neighbor_provider(
            config,
            backend_capabilities=BackendCapabilities(),
            requirements=[EdgeDegree()],
            device="meta",
        )
    resolve_neighbor_provider(
        config, backend_capabilities=BackendCapabilities(), requirements=[EdgeDegree()]
    )


def test_a_kind_without_a_torch_builder_reads_cpu_edges_from_a_torch_provider():
    layout = graph_layout([1], cutoff=CUTOFF, requirements=[EdgeDegree()])
    graph, info = _edgeless(layout, FIXED)
    joined, join = join_device_edges(
        graph, info, layout, FIXED, _provider("test_torch_pairs"), _geometries()
    )
    built = apply_batch_requirements(joined, join.resolve(), layout.requirements, FIXED)
    assert torch.equal(
        built["edge_degree_counts"],
        torch.bincount(joined["edge_index"][1], minlength=info.num_nodes),
    )


# --- joining device edges -------------------------------------------------------------


def _structures():
    rng = np.random.default_rng(3)
    return [
        Configuration(
            atomic_numbers=np.ones(n, dtype=np.int64),
            positions=rng.uniform(0.0, 2.5, size=(n, 3)),
            cell=np.eye(3) * 4.0 if periodic else None,
            pbc=(True, True, True) if periodic else None,
        )
        for n, periodic in ((4, False), (3, True), (1, True), (5, False))
    ]


def _host(layout, policy):
    graph, _, info = build_batch(
        _structures(), layout, neighbor_backend=AllPairsBackend(), check=False
    )
    return pad_batch(graph, info, policy, layout)


def _edgeless(layout, policy):
    samples = [graph_sample(c, None, layout)[0] for c in _structures()]
    return pad_batch(*collate(samples, layout, check=False), policy, layout)


def _geometries():
    return [search_geometry(c.positions, CUTOFF, c.pbc, c.cell) for c in _structures()]


def _provider(name):
    return resolve_neighbor_provider(
        NeighborListConfig(kind=name), backend_capabilities=BackendCapabilities()
    )


LAYOUT = graph_layout([1], cutoff=CUTOFF)
FIXED = FixedPadding(nodes_budget=16, edges_budget=200, graphs_budget=6)
POLICIES = [NoPadding(), AutoPadding(edge_multiple=16), FIXED]


@pytest.mark.parametrize("policy", POLICIES, ids=["none", "auto", "fixed"])
def test_device_edges_give_the_batch_host_edges_give_in_the_scalar_read_mode(policy):
    host, host_info = _host(LAYOUT, policy)
    graph, info = _edgeless(LAYOUT, policy)
    joined, join = join_device_edges(
        graph, info, LAYOUT, policy, _provider("test_torch_pairs"), _geometries()
    )
    assert join.resolve() == host_info
    assert joined.keys() == host.keys()
    for key in host:
        assert torch.equal(joined[key], host[key]), key


def test_device_edges_give_the_batch_host_edges_give_in_the_edge_budget_mode():
    policy = FIXED
    host, host_info = _host(LAYOUT, policy)
    graph, info = _edgeless(LAYOUT, policy)
    joined, join = join_device_edges(
        graph,
        info,
        LAYOUT,
        policy,
        _provider("test_budgeted_pairs"),
        _geometries(),
        edges_budget=policy.edges_budget,
    )
    assert join.resolve() == host_info
    for key in host:
        assert torch.equal(joined[key], host[key]), key


_HOST_READS = (
    "item",
    "tolist",
    "numpy",
    "cpu",
    "__bool__",
    "__int__",
    "__float__",
    "__index__",
)


@pytest.fixture(name="no_host_reads_in_the_join")
def fixture_no_host_reads_in_the_join(monkeypatch):
    """Refuse a host read from the join itself or from the layout check it
    runs; the provider's own code is its own."""
    watched = {"mace_torch.graph.device_edges", "mace_core.graph.validation"}
    for name in _HOST_READS:
        original = getattr(torch.Tensor, name)

        def guarded(self, *args, _original=original, _name=name, **kwargs):
            caller = sys._getframe(1).f_globals.get("__name__")
            if caller in watched:
                raise AssertionError(f"{caller} read the host through Tensor.{_name}")
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, name, guarded)


def test_an_overflow_is_flagged_without_a_synchronous_read(no_host_reads_in_the_join):
    del no_host_reads_in_the_join
    policy = FixedPadding(nodes_budget=16, edges_budget=8, graphs_budget=6)
    graph, info = _edgeless(LAYOUT, policy)
    joined, join = join_device_edges(
        graph,
        info,
        LAYOUT,
        policy,
        _provider("test_budgeted_pairs"),
        _geometries(),
        edges_budget=policy.edges_budget,
    )
    assert joined["edge_index"].shape == (2, 8)
    assert bool(join.overflow.clone())


def test_an_overflow_grows_the_budget_and_the_redone_step_fits():
    policy = FixedPadding(nodes_budget=16, edges_budget=8, graphs_budget=6)
    graph, info = _edgeless(LAYOUT, policy)
    provider = _provider("test_budgeted_pairs")
    _, join = join_device_edges(
        graph, info, LAYOUT, policy, provider, _geometries(), edges_budget=8
    )
    with pytest.raises(EdgeBudgetExceededError) as raised:
        join.resolve()
    _, host_info = _host(LAYOUT, NoPadding())
    assert raised.value.edges_budget == host_info.num_edges
    back = pickle.loads(pickle.dumps(raised.value))
    assert vars(back) == vars(raised.value) and str(back) == str(raised.value)
    _, join = join_device_edges(
        graph,
        info,
        LAYOUT,
        policy,
        provider,
        _geometries(),
        edges_budget=raised.value.edges_budget,
    )
    padding = join.resolve().padding
    assert padding is not None and padding.n_real_edges == host_info.num_edges


def test_an_overflow_under_error_raises_naming_the_edges():
    policy = FixedPadding(
        nodes_budget=16, edges_budget=8, graphs_budget=6, on_overflow="error"
    )
    graph, info = _edgeless(LAYOUT, policy)
    _, join = join_device_edges(
        graph,
        info,
        LAYOUT,
        policy,
        _provider("test_budgeted_pairs"),
        _geometries(),
        edges_budget=8,
    )
    with pytest.raises(PaddingOverflowError, match="edges, over its fixed budget of 8"):
        join.resolve()
    with pytest.raises(PaddingOverflowError, match="edges"):
        join_device_edges(
            graph, info, LAYOUT, policy, _provider("test_torch_pairs"), _geometries()
        )


def test_a_provider_without_an_edge_budget_or_a_policy_without_padding_reads_a_scalar():
    graph, info = _edgeless(LAYOUT, POLICIES[2])
    with pytest.raises(ValueError, match="does not write into an edge budget"):
        join_device_edges(
            graph,
            info,
            LAYOUT,
            POLICIES[2],
            _provider("test_torch_pairs"),
            _geometries(),
            edges_budget=200,
        )
    graph, info = _edgeless(LAYOUT, NoPadding())
    with pytest.raises(ValueError, match="NoPadding"):
        join_device_edges(
            graph,
            info,
            LAYOUT,
            NoPadding(),
            _provider("test_budgeted_pairs"),
            _geometries(),
            edges_budget=200,
        )


def test_the_joined_batch_keeps_the_parsed_cell_and_builds_its_edge_order():
    order = EdgeOrder(("receiver_runs", "sort_by_sender", "sender_runs"))
    layout = graph_layout([1], cutoff=CUTOFF, requirements=[order])
    policy = POLICIES[2]
    graph, info = _edgeless(layout, policy)
    joined, join = join_device_edges(
        graph, info, layout, policy, _provider("test_torch_pairs"), _geometries()
    )
    assert torch.equal(joined["cell"], graph["cell"])
    built = apply_batch_requirements(
        joined, join.resolve(), layout.requirements, policy
    )
    host, host_info = _host(layout, policy)
    reference = apply_batch_requirements(host, host_info, layout.requirements, policy)
    for key in reference:
        assert torch.equal(built[key], reference[key]), key


def test_padding_shifts_do_not_follow_the_process_default_dtype():
    """A padding length that float32 cannot hold: the joined batch still
    carries the float64 shift the host batch does."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        layout = graph_layout([1], cutoff=2.6)
        policy = FixedPadding(nodes_budget=16, edges_budget=200, graphs_budget=6)
        host, host_info = _host(layout, policy)
        graph, info = _edgeless(layout, policy)
        joined, join = join_device_edges(
            graph,
            info,
            layout,
            policy,
            _provider("test_torch_pairs"),
            [search_geometry(c.positions, 2.6, c.pbc, c.cell) for c in _structures()],
        )
    finally:
        torch.set_default_dtype(previous)
    assert join.resolve() == host_info
    assert torch.equal(joined["shifts"], host["shifts"])


class _Malformed(TorchPairs):
    """A torch provider that breaks one part of the contract, as asked."""

    def __init__(self, broken):
        self.broken = broken

    def search(self, positions, cutoff, geometry):
        found = super().search(positions, cutoff, geometry)
        if self.broken == "transposed":
            return dataclasses.replace(
                found, edge_index=found.edge_index.T.contiguous()
            )
        if self.broken == "float_edges":
            return dataclasses.replace(found, edge_index=found.edge_index.double())
        if self.broken == "cutoff":
            return dataclasses.replace(found, cutoff=99.0)
        return (found.edge_index, found.unit_shifts)


@pytest.mark.parametrize(
    ("broken", "message"),
    [
        ("transposed", "edge_index as torch.int64 of shape"),
        ("float_edges", "edge_index as torch.float64"),
        ("cutoff", "cutoff 99.0"),
        ("tuple", "not a NeighborList"),
    ],
)
def test_a_malformed_device_list_is_refused_by_the_join(broken, message):
    graph, info = _edgeless(LAYOUT, FIXED)
    provider = dataclasses.replace(
        _provider("test_torch_pairs"), backend=_Malformed(broken)
    )
    with pytest.raises(ValueError, match=message):
        join_device_edges(graph, info, LAYOUT, FIXED, provider, _geometries())


def test_the_join_refuses_what_it_cannot_join():
    graph, info = _edgeless(LAYOUT, FIXED)
    torch_pairs = _provider("test_torch_pairs")
    host, host_info = _host(LAYOUT, FIXED)
    with pytest.raises(ValueError, match="built without edges"):
        join_device_edges(host, host_info, LAYOUT, FIXED, torch_pairs, _geometries())
    with pytest.raises(ValueError, match="host provider"):
        join_device_edges(
            graph, info, LAYOUT, FIXED, _provider("all_pairs"), _geometries()
        )
    with pytest.raises(ValueError, match="search geometries for 4 real"):
        join_device_edges(graph, info, LAYOUT, FIXED, torch_pairs, _geometries()[:3])
    with pytest.raises(ValueError, match="fixed budget of 200"):
        join_device_edges(
            graph,
            info,
            LAYOUT,
            FIXED,
            _provider("test_budgeted_pairs"),
            _geometries(),
            edges_budget=150,
        )
    unpadded, unpadded_info = _edgeless(LAYOUT, NoPadding())
    with pytest.raises(ValueError, match="no padding atom"):
        join_device_edges(
            unpadded, unpadded_info, LAYOUT, FIXED, torch_pairs, _geometries()
        )


class _ElsewhereBudgeted(BudgetedPairs):
    """Writes its budget on another device than the batch's."""

    def search_into(
        self, positions, cutoff, geometries, structure_offsets, edges_budget
    ):
        written = super().search_into(
            positions, cutoff, geometries, structure_offsets, edges_budget
        )
        return dataclasses.replace(
            written,
            edge_index=written.edge_index.to("meta"),
            unit_shifts=written.unit_shifts.to("meta"),
        )


def test_a_budget_written_on_another_device_is_refused():
    graph, info = _edgeless(LAYOUT, FIXED)
    provider = dataclasses.replace(
        _provider("test_budgeted_pairs"), backend=_ElsewhereBudgeted()
    )
    with pytest.raises(
        ValueError, match=r"search_into, returned edge_index .* on meta"
    ):
        join_device_edges(
            graph, info, LAYOUT, FIXED, provider, _geometries(), edges_budget=200
        )


def test_the_scalar_read_count_stays_on_the_host_whatever_the_default_device():
    graph, info = _edgeless(LAYOUT, FIXED)
    provider = _provider("test_torch_pairs")
    previous = torch.get_default_device()
    torch.set_default_device("meta")
    try:
        _, join = join_device_edges(graph, info, LAYOUT, FIXED, provider, _geometries())
    finally:
        torch.set_default_device(previous)
    assert join.count.device.type == join.overflow.device.type == "cpu"
    assert join.resolve().padding is not None


class _MisShifted(TorchPairs):
    """Measures its shifts in a cell of its own."""

    def search(self, positions, cutoff, geometry):
        found = super().search(positions, cutoff, geometry)
        return dataclasses.replace(found, shifts=torch.zeros_like(found.shifts))


def test_the_join_measures_the_shifts_in_the_parsed_cell_whatever_the_provider_did():
    host, host_info = _host(LAYOUT, FIXED)
    graph, info = _edgeless(LAYOUT, FIXED)
    provider = dataclasses.replace(_provider("test_torch_pairs"), backend=_MisShifted())
    joined, join = join_device_edges(
        graph, info, LAYOUT, FIXED, provider, _geometries()
    )
    assert join.resolve() == host_info
    assert torch.equal(joined["shifts"], host["shifts"])


class _Short(TorchPairs):
    def search_batch(self, positions, cutoff, geometries):
        return super().search_batch(positions, cutoff, geometries)[:-1]


class _Untyped(BudgetedPairs):
    def search_into(
        self, positions, cutoff, geometries, structure_offsets, edges_budget
    ):
        written = super().search_into(
            positions, cutoff, geometries, structure_offsets, edges_budget
        )
        return dataclasses.asdict(written)


def test_a_provider_returning_the_wrong_number_or_kind_of_lists_is_refused():
    graph, info = _edgeless(LAYOUT, FIXED)
    short = dataclasses.replace(_provider("test_torch_pairs"), backend=_Short())
    with pytest.raises(ValueError, match="3 neighbour lists for 4 structures"):
        join_device_edges(graph, info, LAYOUT, FIXED, short, _geometries())
    untyped = dataclasses.replace(_provider("test_budgeted_pairs"), backend=_Untyped())
    with pytest.raises(ValueError, match="from search_into, returned dict"):
        join_device_edges(
            graph, info, LAYOUT, FIXED, untyped, _geometries(), edges_budget=200
        )


def test_a_torch_entry_point_that_cannot_search_is_refused(tmp_path, monkeypatch):
    (tmp_path / "searchless").mkdir()
    install_distribution(
        tmp_path / "searchless",
        monkeypatch,
        "searchless",
        {"mace.neighbor_backends.torch": [f"test_searchless = {__name__}:_Searchless"]},
    )
    with pytest.raises(NeighborBackendNotAvailableError, match="no search"):
        resolve_neighbor_provider(
            NeighborListConfig(kind="test_searchless"),
            backend_capabilities=BackendCapabilities(),
        )


def test_a_grown_budget_is_redone_with_no_edge_budget_to_start_from():
    """Nodes at their budget and no edge budget: the batch built without edges
    still keeps a padding atom, so the redone step at the grown budget joins."""
    _, real = _host(LAYOUT, NoPadding())
    policy = FixedPadding(
        nodes_budget=real.num_nodes, edges_budget=0, graphs_budget=real.num_graphs
    )
    graph, info = _edgeless(LAYOUT, policy)
    assert info.padding is not None and info.padding.n_real_nodes < info.num_nodes
    provider = _provider("test_budgeted_pairs")
    _, join = join_device_edges(
        graph, info, LAYOUT, policy, provider, _geometries(), edges_budget=0
    )
    with pytest.raises(EdgeBudgetExceededError) as raised:
        join.resolve()
    _, join = join_device_edges(
        graph,
        info,
        LAYOUT,
        policy,
        provider,
        _geometries(),
        edges_budget=raised.value.edges_budget,
    )
    padding = join.resolve().padding
    assert padding is not None and padding.n_real_edges == real.num_edges


def test_a_device_without_an_index_takes_any_index_of_its_kind():
    cuda = torch.device("cuda")
    assert on_device(torch.device("cuda", 1), cuda)
    assert on_device(torch.device("cuda", 0), torch.device("cuda", 0))
    assert not on_device(torch.device("cuda", 1), torch.device("cuda", 0))
    assert not on_device(torch.device("cpu"), cuda)


def test_joined_shifts_equal_the_host_shifts_in_a_float32_triclinic_batch(
    monkeypatch,
):
    """Both paths measure shifts in a float64 cell, so they agree bit for bit
    even though the batch's own cell is rounded to float32."""
    triclinic = np.array([[3.1, 0.2, 0.1], [0.9, 2.8, -0.2], [0.4, -0.3, 3.3]])
    rng = np.random.default_rng(11)
    structures = [
        Configuration(
            atomic_numbers=np.ones(n, dtype=np.int64),
            positions=rng.uniform(0.0, 2.5, size=(n, 3)),
            cell=triclinic * scale,
            pbc=(True, True, True),
        )
        for n, scale in ((4, 1.0), (3, 1.37), (5, 0.91))
    ]
    monkeypatch.setattr(sys.modules[__name__], "_structures", lambda: structures)
    layout = graph_layout([1], cutoff=CUTOFF, float_dtype="float32")
    host, host_info = _host(layout, FIXED)
    graph, info = _edgeless(layout, FIXED)
    joined, join = join_device_edges(
        graph, info, layout, FIXED, _provider("test_torch_pairs"), _geometries()
    )
    assert join.resolve() == host_info
    assert torch.equal(joined["edge_index"], host["edge_index"])
    assert torch.equal(joined["shifts"], host["shifts"])
