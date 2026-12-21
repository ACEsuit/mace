"""Neighbour-list providers of both groups, and edges joined from a device.

Two dummy providers are registered through entry points pointing back at
this module: a torch provider, and a stateful host provider that reuses a
search while atoms move less than half its skin. Each must pass the
conformance harness of its group, and a batch whose edges a device search
joined must be the batch host edges give.
"""

from __future__ import annotations

import dataclasses
import sys
from typing import ClassVar

import numpy as np
import pytest
import torch
from mace_core.batch import BatchRequirement, BatchRequirementError
from mace_core.data import Configuration
from mace_core.edges import EdgeOrder
from mace_core.entry_points import plugin_group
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
    NEIGHBOR_BACKEND_GROUP,
    AllPairsBackend,
    DuplicateNeighborBackendError,
    NeighborBackendNotAvailableError,
    NeighborListCapabilities,
    SearchedNeighborListConfig,
    StructureSearchError,
    available_neighbor_backends,
    find_neighbor_backend,
    get_neighbor_backend,
    get_neighborhood,
    neighbor_capabilities,
)
from mace_core.neighbors.conformance import check_neighbor_backend
from mace_torch.graph import (
    apply_batch_requirements,
    build_batch,
    collate,
    join_device_edges,
    pad_batch,
)
from mace_torch.graph.device_edges import device_matches
from mace_torch.neighbors import resolve_neighbor_provider
from mace_torch.neighbors.conformance import check_torch_neighbor_backend

CUTOFF = 3.0


def _all_pairs(positions: np.ndarray, cutoff: float, geometry):
    edge_index, unit_shifts = AllPairsBackend().search(positions, cutoff, geometry)
    keep = ~((edge_index[0] == edge_index[1]) & ~unit_shifts.any(axis=1))
    return edge_index[:, keep], unit_shifts[keep]


class TorchPairsOneByOne:
    """A torch provider: the all-pairs edges, on the positions' device, one
    structure per call."""

    capabilities: ClassVar = NeighborListCapabilities(
        devices=frozenset({"cpu", "meta"}),
        features=frozenset({"sorted_by_sender"}),
    )

    def search(self, positions, cutoff, geometry):
        edge_index, unit_shifts = _all_pairs(positions.cpu().numpy(), cutoff, geometry)
        device = positions.device
        return (
            torch.as_tensor(edge_index, device=device),
            torch.as_tensor(unit_shifts, device=device),
        )


class TorchPairs(TorchPairsOneByOne):
    """:class:`TorchPairsOneByOne`, searching several structures per call."""

    def search_batch(self, positions, cutoff, geometries):
        return [
            self.search(p, cutoff, g)
            for p, g in zip(positions, geometries, strict=True)
        ]


class VerletPairs:
    """A stateful host provider: it searches at ``cutoff + skin`` and reuses
    the candidates while the same structure has no atom moved half the skin
    since, by Euclidean distance. It searches one structure per call."""

    skin: ClassVar[float] = 0.3

    def __init__(self):
        self._key, self._origin, self._candidates = None, None, None

    def search(self, positions, cutoff, geometry):
        key = (len(positions), cutoff, geometry.pbc, geometry.search_cell.tobytes())
        if (
            self._key != key
            or self._origin is None
            or self._candidates is None
            or np.linalg.norm(positions - self._origin, axis=1).max(initial=0.0)
            >= self.skin / 2
        ):
            candidates = _all_pairs(positions, cutoff + self.skin, geometry)
            self._key, self._origin = key, positions.copy()
            self._candidates = candidates
        edge_index, unit_shifts = self._candidates
        vectors = (
            positions[edge_index[1]]
            - positions[edge_index[0]]
            + unit_shifts @ geometry.search_cell
        )
        keep = np.sum(vectors * vectors, axis=1) < cutoff * cutoff
        return edge_index[:, keep], unit_shifts[keep]


class EdgeDegree(BatchRequirement):
    """A kind that reads the edges and registers no torch builder."""

    kind = "test_edge_degree"
    field_prefix = "edge_degree"

    def batch_fields(self):
        return {"edge_degree_counts": FieldSpec(shape=("n_nodes",), dtype="int64")}

    def reads(self):
        return frozenset({"edge_index"})

    def build(self, view, budgets):
        del budgets
        return {
            "edge_degree_counts": np.bincount(
                view["edge_index"][1], minlength=view.info.num_nodes
            )
        }


class _Searchless:
    """Registered among the torch providers, and searching nothing."""


ENTRY_POINTS = {
    "mace.neighbor_backends.torch": [
        f"test_torch_pairs = {__name__}:TorchPairs",
    ],
    "mace.neighbor_backends": [f"test_verlet_pairs = {__name__}:VerletPairs"],
    "mace.batch_requirements": [f"test_edge_degree = {__name__}:EdgeDegree"],
}


@pytest.fixture(autouse=True)
def _registered(fresh_requirement_registry, install_distribution):
    install_distribution("test_providers", ENTRY_POINTS)


TORCH_GROUP = plugin_group(NEIGHBOR_BACKEND_GROUP, "torch")
READS_RUNS = BackendCapabilities(edge_features=frozenset({"receiver_runs"}))


# --- conformance over both groups --------------------------------------------------


def test_the_verlet_provider_searches_again_once_an_atom_moves_half_its_skin():
    """Each atom moves 0.125 Angstrom along every axis: 0.217 Angstrom, past
    half the skin while no component is. The pair closes from beyond the
    candidate radius to inside the cutoff, in a cell that stays the same."""
    cutoff, cell, pbc = 3.0, np.eye(3) * 20.0, (True, True, True)
    diagonal = np.ones(3) / np.sqrt(3)
    start = np.array([[5.0, 5.0, 5.0], [5.0, 5.0, 5.0] + (cutoff + 0.35) * diagonal])
    moved = start + np.array([[0.125] * 3, [-0.125] * 3])
    verlet = VerletPairs()
    before = get_neighborhood(start, cutoff, pbc, cell, backend=verlet)
    assert before.edge_index.size == 0
    found = get_neighborhood(moved, cutoff, pbc, cell, backend=verlet)
    assert found.edge_index.tolist() == [[0, 1], [1, 0]]


def test_a_stateful_provider_passes_conformance():
    check_neighbor_backend("test_verlet_pairs")


def _devices_to_check(capabilities: NeighborListCapabilities) -> list[torch.device]:
    """The devices a provider declares that this host can run and read back:
    the host always, an accelerator when one is present, never ``meta``."""
    present = {
        "cpu": True,
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
    }
    return [
        torch.device(kind)
        for kind in sorted(capabilities.devices)
        if present.get(kind, False)
    ]


def test_conformance_runs_on_the_declared_devices_this_host_has():
    host_and_meta = NeighborListCapabilities(devices=frozenset({"cpu", "meta"}))
    assert _devices_to_check(host_and_meta) == [torch.device("cpu")]
    cuda_only = NeighborListCapabilities(devices=frozenset({"cuda"}))
    expected = [torch.device("cuda")] if torch.cuda.is_available() else []
    assert _devices_to_check(cuda_only) == expected


def test_every_torch_provider_passes_conformance():
    """Each provider on every device it declares that this host has; one
    declaring only devices this host lacks is checked where they are."""
    names = [
        found.name
        for found in available_neighbor_backends("torch")
        if found.loaded
        and find_neighbor_backend(found.name, framework="torch")[1] == TORCH_GROUP
    ]
    assert "test_torch_pairs" in names
    checked = set()
    for name in names:
        backend = get_neighbor_backend(name, framework="torch")
        for device in _devices_to_check(neighbor_capabilities(backend, name)):
            check_torch_neighbor_backend(name, device=device)
            checked.add(name)
    assert "test_torch_pairs" in checked


class _ShortIndices(TorchPairsOneByOne):
    def search(self, positions, cutoff, geometry):
        edge_index, unit_shifts = super().search(positions, cutoff, geometry)
        return edge_index.to(torch.int32), unit_shifts


class _ScalarIndices(TorchPairsOneByOne):
    def search(self, positions, cutoff, geometry):
        _, unit_shifts = super().search(positions, cutoff, geometry)
        return torch.tensor(0), unit_shifts


class _OnAnotherDevice(TorchPairsOneByOne):
    def search(self, positions, cutoff, geometry):
        edge_index, unit_shifts = super().search(positions, cutoff, geometry)
        return edge_index.to("meta"), unit_shifts.to("meta")


class _DropsAnEdgeOfAView(TorchPairsOneByOne):
    """Passes the search checks and drops an edge in the join, which hands
    each structure a slice of one positions tensor."""

    def search(self, positions, cutoff, geometry):
        edge_index, unit_shifts = super().search(positions, cutoff, geometry)
        if positions._base is None or not edge_index.shape[1]:
            return edge_index, unit_shifts
        return edge_index[:, 1:], unit_shifts[1:]


class _KeepsSelfPairs(TorchPairsOneByOne):
    """The all-pairs edges with the zero-shift self pairs, which only a host
    provider may return."""

    def search(self, positions, cutoff, geometry):
        edge_index, unit_shifts = AllPairsBackend().search(
            positions.cpu().numpy(), cutoff, geometry
        )
        return torch.as_tensor(edge_index), torch.as_tensor(unit_shifts)


class _RefillsOneBuffer(TorchPairsOneByOne):
    """Returns views of one pair of tensors that every search fills again."""

    def __init__(self):
        self.edge_index = torch.empty((2, 256), dtype=torch.int64)
        self.unit_shifts = torch.empty((256, 3), dtype=torch.int64)

    def search(self, positions, cutoff, geometry):
        edge_index, unit_shifts = super().search(positions, cutoff, geometry)
        n_edges = edge_index.shape[1]
        self.edge_index[:, :n_edges] = edge_index
        self.unit_shifts[:n_edges] = unit_shifts
        return self.edge_index[:, :n_edges], self.unit_shifts[:n_edges]


@pytest.mark.parametrize(
    ("broken", "message"),
    [
        ("_ShortIndices", "int64"),
        ("_ScalarIndices", r"edge_index as torch.int64 of shape \(\)"),
        ("_RefillsOneBuffer", "changed when it searched other structures"),
        ("_KeepsSelfPairs", "zero-shift self pair of atom"),
        ("_OnAnotherDevice", "meta"),
        ("_DropsAnEdgeOfAView", "real edges, the host search finds"),
    ],
)
def test_the_torch_contract_check_catches_each_broken_part(
    install_distribution, broken, message
):
    install_distribution(
        "broken_torch", {TORCH_GROUP: [f"broken = {__name__}:{broken}"]}
    )
    with pytest.raises(AssertionError, match=message):
        check_torch_neighbor_backend("broken")


def test_a_torch_provider_is_found_in_its_group_and_resolved_on_the_device():
    assert "test_torch_pairs" not in {
        found.name for found in available_neighbor_backends()
    }
    provider = resolve_neighbor_provider(
        SearchedNeighborListConfig(backend="test_torch_pairs"),
        backend_capabilities=READS_RUNS,
    )
    assert provider.on_device and isinstance(provider.backend, TorchPairs)
    assert provider.edge_order == EdgeOrder(plan=("receiver_runs",))


def test_a_provider_whose_device_is_not_the_batchs_is_refused():
    with pytest.raises(NeighborBackendNotAvailableError, match="'cuda'"):
        resolve_neighbor_provider(
            SearchedNeighborListConfig(backend="test_torch_pairs"),
            backend_capabilities=BackendCapabilities(),
            device="cuda",
        )


def test_a_name_registered_in_both_groups_is_refused(install_distribution):
    install_distribution(
        "twin",
        {"mace.neighbor_backends": [f"test_torch_pairs = {__name__}:VerletPairs"]},
    )
    with pytest.raises(DuplicateNeighborBackendError, match="test_torch_pairs"):
        get_neighbor_backend("all_pairs", framework="torch")


def test_one_object_in_both_groups_is_refused_as_one_name_in_two_groups(
    install_distribution,
):
    """One distribution, one object: nothing follows install order, so the
    refusal names the two groups and not two distributions."""
    target = "twin_pairs = mace_core.neighbors.all_pairs:AllPairsBackend"
    install_distribution(
        "twin",
        {"mace.neighbor_backends": [target], TORCH_GROUP: [target]},
    )
    get_neighbor_backend("twin_pairs")
    with pytest.raises(DuplicateNeighborBackendError, match="a name lives in one"):
        get_neighbor_backend("twin_pairs", framework="torch")


def test_a_device_provider_refuses_a_kind_reading_edges_without_a_torch_builder():
    """Only where the edges leave the host: on the CPU the host builder reads a
    torch provider's edges as well as any other."""
    config = SearchedNeighborListConfig(backend="test_torch_pairs")
    resolve_neighbor_provider(
        config,
        backend_capabilities=READS_RUNS,
        requirements=[EdgeOrder(plan=("receiver_runs",))],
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


class EdgeCounts(EdgeDegree):
    """An edge-reading kind with an own dimension, sized from the edges."""

    kind = "test_edge_counts"
    field_prefix = "edge_counts"

    def batch_fields(self):
        return {
            "edge_counts_rows": FieldSpec(shape=("edge_counts:rows",), dtype="int64")
        }

    def own_dims(self):
        return {"edge_counts:rows": 1}


def test_an_edge_kind_with_an_own_dimension_is_refused_for_device_edges():
    """Its sizes are measured on the host, which would copy the device edges
    back every batch; on the CPU the edges are on the host already."""
    config = SearchedNeighborListConfig(backend="test_torch_pairs")
    with pytest.raises(BatchRequirementError, match="own dimensions"):
        resolve_neighbor_provider(
            config,
            backend_capabilities=BackendCapabilities(),
            requirements=[EdgeCounts()],
            device="meta",
        )
    resolve_neighbor_provider(
        config, backend_capabilities=BackendCapabilities(), requirements=[EdgeCounts()]
    )


def test_a_device_without_float64_is_refused_for_a_torch_provider():
    with pytest.raises(
        NeighborBackendNotAvailableError, match="'mps' holds no float64"
    ):
        resolve_neighbor_provider(
            SearchedNeighborListConfig(backend="test_torch_pairs"),
            backend_capabilities=BackendCapabilities(),
            device="mps",
        )


def test_a_kind_without_a_torch_builder_reads_cpu_edges_from_a_torch_provider():
    layout = graph_layout([1], cutoff=CUTOFF, requirements=[EdgeDegree()])
    graph, info = _edgeless(layout, FIXED)
    joined, joined_info = _join(graph, info, layout, _provider("test_torch_pairs"))
    built = apply_batch_requirements(
        joined,
        joined_info,
        layout.requirements,
    )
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


def _join(graph, info, layout, provider):
    return join_device_edges(graph, info, layout, provider.backend, name=provider.name)


def _provider(name):
    return resolve_neighbor_provider(
        SearchedNeighborListConfig(backend=name),
        backend_capabilities=BackendCapabilities(),
    )


LAYOUT = graph_layout([1], cutoff=CUTOFF)
FIXED = FixedPadding(nodes_budget=16, edges_budget=200, graphs_budget=6)
POLICIES = [NoPadding(), AutoPadding(edge_multiple=16), FIXED]


@pytest.mark.parametrize("searches", [TorchPairs, TorchPairsOneByOne])
@pytest.mark.parametrize("policy", POLICIES, ids=["none", "auto", "fixed"])
def test_device_edges_give_the_batch_host_edges_give(policy, searches):
    """With ``search_batch`` and without it, one structure per call."""
    host, host_info = _host(LAYOUT, policy)
    graph, info = _edgeless(LAYOUT, policy)
    provider = dataclasses.replace(_provider("test_torch_pairs"), backend=searches())
    joined, joined_info = _join(graph, info, LAYOUT, provider)
    assert joined_info == host_info
    assert joined.keys() == host.keys()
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


def test_edges_over_a_fixed_budget_under_error_raise_naming_the_edges():
    policy = FixedPadding(
        nodes_budget=16, edges_budget=8, graphs_budget=6, on_overflow="error"
    )
    graph, info = _edgeless(LAYOUT, policy)
    with pytest.raises(PaddingOverflowError, match="edges"):
        _join(graph, info, LAYOUT, _provider("test_torch_pairs"))


def test_the_joined_batch_keeps_the_parsed_cell_and_builds_its_edge_order():
    order = EdgeOrder(plan=("receiver_runs", "sort_by_sender", "sender_runs"))
    layout = graph_layout([1], cutoff=CUTOFF, requirements=[order])
    policy = POLICIES[2]
    graph, info = _edgeless(layout, policy)
    joined, joined_info = _join(graph, info, layout, _provider("test_torch_pairs"))
    assert torch.equal(joined["cell"], graph["cell"])
    built = apply_batch_requirements(
        joined,
        joined_info,
        layout.requirements,
    )
    host, host_info = _host(layout, policy)
    reference = apply_batch_requirements(
        host,
        host_info,
        layout.requirements,
    )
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
        joined, joined_info = _join(
            graph,
            info,
            layout,
            _provider("test_torch_pairs"),
        )
    finally:
        torch.set_default_dtype(previous)
    assert joined_info == host_info
    assert torch.equal(joined["shifts"], host["shifts"])


class _Malformed(TorchPairsOneByOne):
    """A torch provider that breaks one part of the contract, as asked."""

    def __init__(self, broken):
        self.broken = broken

    def search(self, positions, cutoff, geometry):
        edge_index, unit_shifts = super().search(positions, cutoff, geometry)
        if self.broken == "transposed":
            return edge_index.T.contiguous(), unit_shifts
        if self.broken == "float_edges":
            return edge_index.double(), unit_shifts
        if self.broken == "float_shifts":
            return edge_index, unit_shifts.double()
        if self.broken == "refused" and len(positions) == 3:
            raise ValueError("cell too small for my bins")
        if self.broken == "triple":
            return edge_index, unit_shifts, None
        if self.broken == "elsewhere":
            return edge_index.to("meta"), unit_shifts.to("meta")
        return edge_index, unit_shifts


@pytest.mark.parametrize(
    ("broken", "message"),
    [
        ("transposed", "structure 0: .*edge_index as torch.int64 of shape"),
        ("float_edges", "structure 0: .*edge_index as torch.float64"),
        ("float_shifts", "structure 0: .*unit_shifts as torch.float64"),
        ("refused", "structure 1: cell too small for my bins"),
        ("triple", "structure 0: too many values to unpack"),
        ("elsewhere", "structure 0: .*meta"),
    ],
)
def test_a_malformed_device_list_is_refused_by_the_join_naming_the_structure(
    broken, message
):
    """As the host search names the structure a provider refuses, so does the
    join, for a refused search and for edges of the wrong shape alike."""
    graph, info = _edgeless(LAYOUT, FIXED)
    provider = dataclasses.replace(
        _provider("test_torch_pairs"), backend=_Malformed(broken)
    )
    with pytest.raises(StructureSearchError, match=message) as raised:
        _join(graph, info, LAYOUT, provider)
    assert raised.value.index == (1 if broken == "refused" else 0)
    assert raised.value.__cause__ is not None


def test_the_join_refuses_what_it_cannot_join():
    graph, info = _edgeless(LAYOUT, FIXED)
    torch_pairs = _provider("test_torch_pairs")
    host, host_info = _host(LAYOUT, FIXED)
    with pytest.raises(ValueError, match="already has edges"):
        _join(host, host_info, LAYOUT, torch_pairs)
    unpadded = dataclasses.replace(info, padding=None)
    with pytest.raises(ValueError, match="is not padded"):
        _join(graph, unpadded, LAYOUT, torch_pairs)
    with pytest.raises(StructureSearchError, match="a torch provider returns"):
        _join(graph, info, LAYOUT, _provider("all_pairs"))
    with pytest.raises(ValueError, match="no search inputs"):
        _join(graph, dataclasses.replace(info, search=None), LAYOUT, torch_pairs)


def test_the_join_pads_the_edges_under_the_policy_the_batch_was_padded_under():
    torch_pairs = _provider("test_torch_pairs")
    for policy in (NoPadding(), FIXED):
        graph, info = _edgeless(LAYOUT, policy)
        _, joined_info = _join(graph, info, LAYOUT, torch_pairs)
        assert joined_info.padding is not None
        assert joined_info.padding.policy == policy
        expected = (
            joined_info.padding.n_real_edges
            if isinstance(policy, NoPadding)
            else max(FIXED.edges_budget, joined_info.padding.n_real_edges)
        )
        assert joined_info.num_edges == expected


def test_the_join_builds_its_host_tensors_on_the_host_whatever_the_default_device():
    host, host_info = _host(LAYOUT, FIXED)
    graph, info = _edgeless(LAYOUT, FIXED)
    provider = _provider("test_torch_pairs")
    previous = torch.get_default_device()
    torch.set_default_device("meta")
    try:
        joined, joined_info = _join(graph, info, LAYOUT, provider)
    finally:
        torch.set_default_device(previous)
    assert joined_info == host_info
    assert torch.equal(joined["shifts"], host["shifts"])


def test_the_join_reads_no_value_from_the_device(no_host_reads_in_the_join):
    del no_host_reads_in_the_join
    graph, info = _edgeless(LAYOUT, FIXED)
    joined, _ = _join(graph, info, LAYOUT, _provider("test_torch_pairs"))
    assert joined["edge_index"].shape == (2, FIXED.edges_budget)


class _Short(TorchPairs):
    def search_batch(self, positions, cutoff, geometries):
        return super().search_batch(positions, cutoff, geometries)[:-1]


def test_a_provider_returning_the_wrong_number_of_lists_is_refused():
    graph, info = _edgeless(LAYOUT, FIXED)
    short = dataclasses.replace(_provider("test_torch_pairs"), backend=_Short())
    with pytest.raises(
        StructureSearchError, match="returned 3 results for 4 structures"
    ):
        _join(graph, info, LAYOUT, short)


def test_a_torch_entry_point_that_cannot_search_is_refused(install_distribution):
    install_distribution(
        "searchless",
        {"mace.neighbor_backends.torch": [f"test_searchless = {__name__}:_Searchless"]},
    )
    with pytest.raises(NeighborBackendNotAvailableError, match="no search"):
        resolve_neighbor_provider(
            SearchedNeighborListConfig(backend="test_searchless"),
            backend_capabilities=BackendCapabilities(),
        )


def test_a_batch_whose_real_nodes_fill_the_budget_keeps_an_atom_to_pad_edges_on():
    """Nodes at their budget: the batch built without edges still keeps a
    padding atom, so the padding edges the join counts have one to loop on."""
    _, real = _host(LAYOUT, NoPadding())
    policy = FixedPadding(
        nodes_budget=real.num_nodes,
        edges_budget=real.num_edges + 4,
        graphs_budget=real.num_graphs,
    )
    graph, info = _edgeless(LAYOUT, policy)
    assert info.padding is not None and info.padding.n_real_nodes < info.num_nodes
    joined, joined_info = _join(graph, info, LAYOUT, _provider("test_torch_pairs"))
    padding = joined_info.padding
    assert padding is not None and padding.n_real_edges == real.num_edges
    assert joined["edge_index"].shape == (2, real.num_edges + 4)


def test_a_zero_edge_budget_joins_with_real_nodes_filling_the_node_budget():
    """A fixed edge budget of zero adds no padding edge, so no padding atom is
    kept for one and the join takes exactly the real edges."""
    _, real = _host(LAYOUT, NoPadding())
    policy = FixedPadding(
        nodes_budget=real.num_nodes,
        edges_budget=0,
        graphs_budget=real.num_graphs,
        on_overflow="grow",
    )
    graph, info = _edgeless(LAYOUT, policy)
    assert info.num_nodes == real.num_nodes
    joined, joined_info = _join(graph, info, LAYOUT, _provider("test_torch_pairs"))
    assert joined_info.num_edges == real.num_edges
    assert joined["edge_index"].shape == (2, real.num_edges)


def test_a_device_without_an_index_takes_any_index_of_its_kind():
    cuda = torch.device("cuda")
    assert device_matches(torch.device("cuda", 1), cuda)
    assert device_matches(torch.device("cuda", 0), torch.device("cuda", 0))
    assert not device_matches(torch.device("cuda", 1), torch.device("cuda", 0))
    assert not device_matches(torch.device("cpu"), cuda)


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
    joined, joined_info = _join(graph, info, layout, _provider("test_torch_pairs"))
    assert joined_info == host_info
    assert torch.equal(joined["edge_index"], host["edge_index"])
    assert torch.equal(joined["shifts"], host["shifts"])


def test_a_float32_join_finds_a_pair_just_inside_the_cutoff_as_the_host_does(
    monkeypatch,
):
    """The provider searches the float64 positions the host searches, not the
    batch's float32 ones, which round this pair onto the cutoff."""
    separation = float(np.sqrt(CUTOFF**2 - 1.5e-7))
    assert np.float32(separation) ** 2 >= np.float32(CUTOFF) ** 2
    pair = Configuration(
        atomic_numbers=np.ones(2, dtype=np.int64),
        positions=np.array([[0.1, 0.2, 0.3], [0.1 + separation, 0.2, 0.3]]),
    )
    monkeypatch.setattr(sys.modules[__name__], "_structures", lambda: [pair])
    layout = graph_layout([1], cutoff=CUTOFF, float_dtype="float32")
    host, host_info = _host(layout, FIXED)
    graph, info = _edgeless(layout, FIXED)
    joined, joined_info = _join(graph, info, layout, _provider("test_torch_pairs"))
    assert host_info.padding is not None and host_info.padding.n_real_edges == 2
    assert joined_info == host_info
    assert torch.equal(joined["edge_index"], host["edge_index"])


class _InPlace(TorchPairs):
    """Moves the positions it is handed, in place, before searching."""

    def search(self, positions, cutoff, geometry):
        found = super().search(positions, cutoff, geometry)
        positions.sub_(1.0)
        return found


@pytest.mark.parametrize("float_dtype", ["float64", "float32"])
def test_a_provider_editing_its_positions_leaves_the_batch_as_it_was(float_dtype):
    layout = graph_layout([1], cutoff=CUTOFF, float_dtype=float_dtype)
    graph, info = _edgeless(layout, FIXED)
    before = graph["positions"].clone()
    provider = dataclasses.replace(_provider("test_torch_pairs"), backend=_InPlace())
    joined, _ = _join(graph, info, layout, provider)
    assert torch.equal(graph["positions"], before)
    assert torch.equal(joined["positions"], before)
    assert info.search is not None
    assert np.array_equal(
        info.search.positions, np.concatenate([c.positions for c in _structures()])
    )
