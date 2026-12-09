"""The edge-budget join on CUDA: pinned copies, the event, and no host wait.

Every test needs CUDA and is skipped without it; the two-device test needs two
GPUs. The providers and batch helpers are test_mace_torch_neighbor_providers.py's.
``test_cuda_pairs`` searches on the device with no host read, so a wait the
join makes is the join's own.
"""

from __future__ import annotations

import itertools
import time
from typing import ClassVar

import numpy as np
import pytest
import test_mace_torch_edge_plan as edge_plan
import test_mace_torch_neighbor_providers as base
import torch
from conftest import install_distribution
from mace_core import batch as batch_module
from mace_core.edges import NeighborListCapabilities
from mace_core.graph import FixedPadding
from mace_core.kernels import BackendCapabilities
from mace_core.neighbors import NeighborList, NeighborListConfig
from mace_core.neighbors.conformance import canonical_edges
from mace_torch.graph import EdgeBudgetExceededError, join_device_edges
from mace_torch.graph import edge_order as torch_edge_order
from mace_torch.neighbors import BudgetedNeighborList, resolve_neighbor_provider
from mace_torch.neighbors.conformance import check_torch_neighbor_backend

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

LAYOUT, CUTOFF = base.LAYOUT, base.CUTOFF
FIXED = base.FIXED


def _candidates(positions, cutoff, geometry, start):
    """Every (sender, shift, receiver) of one structure, sender-major, and
    whether it is an edge. Host data reaches the device without blocking."""
    device = positions.device
    n_atoms = positions.shape[0]
    cell = np.asarray(geometry.search_cell, dtype=np.float64)
    inverse = np.linalg.inv(cell)
    reach = [
        int(np.ceil(cutoff * np.linalg.norm(inverse[:, axis])))
        if geometry.pbc[axis]
        else 0
        for axis in range(3)
    ]
    grid = np.array(
        list(itertools.product(*(range(-k, k + 1) for k in reach))), dtype=np.int64
    )
    shift_grid = torch.from_numpy(grid).pin_memory().to(device, non_blocking=True)
    device_cell = torch.from_numpy(cell).pin_memory().to(device, non_blocking=True)
    n_shifts = grid.shape[0]
    offsets = shift_grid.to(torch.float64) @ device_cell
    vectors = (
        positions[None, None, :, :]
        - positions[:, None, None, :]
        + offsets[None, :, None, :]
    )
    squared_lengths = (vectors * vectors).sum(-1)
    atoms = torch.arange(n_atoms, device=device)
    same = (atoms[:, None, None] == atoms[None, None, :]) & (shift_grid == 0).all(1)[
        None, :, None
    ]
    mask = (squared_lengths < cutoff * cutoff) & ~same
    senders = atoms[:, None, None].expand(n_atoms, n_shifts, n_atoms) + start
    receivers = atoms[None, None, :].expand(n_atoms, n_shifts, n_atoms) + start
    units = shift_grid[None, :, None, :].expand(n_atoms, n_shifts, n_atoms, 3)
    return (
        mask.reshape(-1),
        torch.stack((senders.reshape(-1), receivers.reshape(-1))),
        units.reshape(-1, 3),
        device_cell,
    )


class CudaPairs:
    """All pairs searched on the device, written into a budget with no host
    read: positions by a cumulative sum, the rows past the budget scattered
    into one discarded row."""

    capabilities: ClassVar = NeighborListCapabilities(
        "test_cuda_pairs",
        devices=frozenset({"cpu", "cuda"}),
        features=frozenset({"sorted_by_sender"}),
        edge_budget=True,
    )

    def search(self, positions, cutoff, geometry):
        mask, index, units, cell = _candidates(positions, cutoff, geometry, 0)
        index, units = index[:, mask], units[mask]
        return NeighborList(
            edge_index=index,
            unit_shifts=units,
            shifts=units.to(torch.float64) @ cell,
            cutoff=cutoff,
        )

    def search_into(
        self, positions, cutoff, geometries, structure_offsets, edges_budget
    ):
        parts = [
            _candidates(positions[start:stop], cutoff, geometry, start)
            for start, stop, geometry in zip(
                structure_offsets[:-1], structure_offsets[1:], geometries, strict=True
            )
        ]
        mask = torch.cat([p[0] for p in parts])
        index = torch.cat([p[1] for p in parts], dim=1)
        units = torch.cat([p[2] for p in parts])
        row = torch.cumsum(mask.to(torch.int64), 0) - 1
        target = torch.where(mask & (row < edges_budget), row, edges_budget)
        device = positions.device
        out_index = torch.zeros((2, edges_budget + 1), dtype=torch.int64, device=device)
        out_units = torch.zeros((edges_budget + 1, 3), dtype=torch.int64, device=device)
        out_index.scatter_(1, target[None, :].expand(2, -1), index)
        out_units.scatter_(0, target[:, None].expand(-1, 3), units)
        n_edges = mask.sum()
        return BudgetedNeighborList(
            edge_index=out_index[:, :edges_budget],
            unit_shifts=out_units[:edges_budget],
            n_edges=n_edges,
            overflow=n_edges > edges_budget,
        )


class HostBudgetedPairs(base.BudgetedPairs):
    """The module's budgeted provider, declared on CUDA."""

    capabilities: ClassVar = NeighborListCapabilities(
        "test_host_budgeted_pairs",
        devices=frozenset({"cpu", "cuda"}),
        features=frozenset({"sorted_by_sender"}),
        edge_budget=True,
    )


ENTRY_POINTS = {
    **base.ENTRY_POINTS,
    "mace.neighbor_backends.torch": [
        *base.ENTRY_POINTS["mace.neighbor_backends.torch"],
        f"test_cuda_pairs = {__name__}:CudaPairs",
        f"test_host_budgeted_pairs = {__name__}:HostBudgetedPairs",
    ],
}


@pytest.fixture(autouse=True)
def _registered(tmp_path, monkeypatch):
    monkeypatch.setattr(batch_module, "_RESOLVED", {})
    install_distribution(tmp_path, monkeypatch, "test_cuda_providers", ENTRY_POINTS)


def _provider(name, device="cuda"):
    return resolve_neighbor_provider(
        NeighborListConfig(kind=name),
        backend_capabilities=BackendCapabilities(),
        device=device,
    )


def _moved(graph, device):
    return {key: value.to(device) for key, value in graph.items()}


def _prepared(name, device, policy=FIXED):
    """The join's inputs, on the device, with nothing left in flight."""
    graph, info = base._edgeless(LAYOUT, policy)
    prepared = (
        _moved(graph, device),
        info,
        LAYOUT,
        policy,
        _provider(name, device),
        base._geometries(),
    )
    torch.cuda.synchronize(device)
    return prepared


def _join(name, device, policy=FIXED, budget=None, prepared=None):
    prepared = prepared or _prepared(name, device, policy)
    return join_device_edges(
        *prepared,
        edges_budget=policy.edges_budget if budget is None else budget,
    )


def _cycles_per_second():
    torch.cuda.synchronize()
    torch.cuda._sleep(1_000_000)
    torch.cuda.synchronize()
    start = time.perf_counter()
    torch.cuda._sleep(50_000_000)
    torch.cuda.synchronize()
    return 50_000_000 / (time.perf_counter() - start)


# --- conformance on the device -------------------------------------------------------


@pytest.mark.parametrize("name", ["test_host_budgeted_pairs", "test_cuda_pairs"])
def test_conformance_on_cuda(name):
    check_torch_neighbor_backend(name, device="cuda")


# --- the budget join on the device ----------------------------------------------------


def test_the_budget_join_on_cuda_gives_the_host_batch():
    host, host_info = base._host(LAYOUT, FIXED)
    joined, join = _join("test_host_budgeted_pairs", "cuda")
    assert join.count.is_pinned() and join.overflow.is_pinned()
    assert isinstance(join.event, torch.cuda.Event)
    assert join.resolve() == host_info
    assert joined.keys() == host.keys()
    for key in host:
        assert joined[key].device.type == "cuda", key
        assert torch.equal(joined[key].cpu(), host[key]), key


def test_the_budget_join_keeps_its_host_buffers_on_the_host_under_a_cuda_default():
    """torch.set_default_device("cuda") must not move the pinned count and
    overflow flag the join reads back, nor any other host buffer it builds."""
    _, host_info = base._host(LAYOUT, FIXED)
    prepared = _prepared("test_cuda_pairs", "cuda")
    previous = torch.get_default_device()
    torch.set_default_device("cuda")
    try:
        _, join = _join("test_cuda_pairs", "cuda", prepared=prepared)
    finally:
        torch.set_default_device(previous)
    assert join.count.device.type == join.overflow.device.type == "cpu"
    assert join.count.is_pinned() and join.overflow.is_pinned()
    assert join.resolve() == host_info


def test_the_device_search_gives_the_host_edges_and_the_same_batch_otherwise():
    host, host_info = base._host(LAYOUT, FIXED)
    joined, join = _join("test_cuda_pairs", "cuda")
    info = join.resolve()
    assert info == host_info
    n_real = info.padding.n_real_edges
    assert canonical_edges(
        joined["edge_index"][:, :n_real].cpu().numpy(),
        joined["unit_shifts"][:n_real].cpu().numpy(),
    ) == canonical_edges(
        host["edge_index"][:, :n_real].numpy(), host["unit_shifts"][:n_real].numpy()
    )
    assert torch.equal(
        joined["edge_index"][:, n_real:].cpu(), host["edge_index"][:, n_real:]
    )
    assert torch.equal(
        joined["unit_shifts"][n_real:].cpu(), host["unit_shifts"][n_real:]
    )
    for key in host.keys() - {"edge_index", "unit_shifts", "shifts"}:
        assert torch.equal(joined[key].cpu(), host[key]), key


def test_the_budget_join_does_not_wait_for_the_device():
    _join("test_cuda_pairs", "cuda")[1].resolve()  # warm up
    rate = _cycles_per_second()
    busy_seconds = 1.0
    _, host_info = base._host(LAYOUT, FIXED)
    prepared = _prepared("test_cuda_pairs", "cuda")
    torch.cuda._sleep(int(rate * busy_seconds))
    start = time.perf_counter()
    _, join = _join("test_cuda_pairs", "cuda", prepared=prepared)
    joined_after = time.perf_counter() - start
    pending = not join.event.query()
    info = join.resolve()
    resolved_after = time.perf_counter() - start
    print(
        f"\njoin returned after {joined_after * 1e3:.1f} ms, the device busy "
        f"{busy_seconds * 1e3:.0f} ms; event pending {pending}; resolved after "
        f"{resolved_after * 1e3:.1f} ms"
    )
    assert info == host_info
    assert resolved_after > 0.8 * busy_seconds, "resolve did not wait for the copies"
    assert pending, "the event had completed when the join returned"
    assert joined_after < 0.2 * busy_seconds, "the join waited for the device"


def test_the_budget_join_makes_no_synchronizing_call():
    """torch's sync debug mode names any call that waits for the device."""
    _join("test_cuda_pairs", "cuda")[1].resolve()  # warm up
    prepared = _prepared("test_cuda_pairs", "cuda")
    torch.cuda.set_sync_debug_mode("error")
    try:
        _, join = _join("test_cuda_pairs", "cuda", prepared=prepared)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    join.resolve()


@pytest.mark.parametrize(
    "order", edge_plan.ORDERS, ids=lambda order: "+".join(order.plan)
)
def test_the_edge_order_builder_makes_no_synchronizing_call(order):
    graph, info, _ = edge_plan._padded(order, edge_plan.POLICIES[1])
    graph = _moved(graph, "cuda")
    torch_edge_order.build(order, graph, info, {})  # warm up
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        torch_edge_order.build(order, graph, info, {})
    finally:
        torch.cuda.set_sync_debug_mode("default")


def test_repeated_budget_joins_resolve_their_own_counts():
    """Pinned buffers come back from the caching allocator: each join must
    read its own count, under a device kept busy between them."""
    rate = _cycles_per_second()
    _, host_info = base._host(LAYOUT, FIXED)
    tight = FixedPadding(nodes_budget=16, edges_budget=8, graphs_budget=6)
    inputs = {
        8: _prepared("test_cuda_pairs", "cuda", tight),
        FIXED.edges_budget: _prepared("test_cuda_pairs", "cuda"),
    }
    joins = []
    for step in range(64):
        budget = FIXED.edges_budget if step % 2 else 8
        policy = FIXED if step % 2 else tight
        torch.cuda._sleep(int(rate * 0.005))
        joins.append(
            (
                budget,
                _join("test_cuda_pairs", "cuda", policy, budget, inputs[budget])[1],
            )
        )
    for budget, join in joins:
        if budget == 8:
            with pytest.raises(EdgeBudgetExceededError) as raised:
                join.resolve()
            assert raised.value.n_edges == host_info.padding.n_real_edges
        else:
            assert join.resolve() == host_info


def test_an_overflow_on_cuda_grows_the_budget_and_the_redone_step_fits():
    policy = FixedPadding(nodes_budget=16, edges_budget=8, graphs_budget=6)
    _, join = _join("test_cuda_pairs", "cuda", policy=policy, budget=8)
    with pytest.raises(EdgeBudgetExceededError) as raised:
        join.resolve()
    _, host_info = base._host(LAYOUT, base.NoPadding())
    assert raised.value.edges_budget == host_info.num_edges
    _, join = _join(
        "test_cuda_pairs", "cuda", policy=policy, budget=raised.value.edges_budget
    )
    assert join.resolve().padding.n_real_edges == host_info.num_edges


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
@pytest.mark.parametrize("name", ["test_host_budgeted_pairs", "test_cuda_pairs"])
def test_the_copies_follow_the_edges_device_not_the_current_one(name):
    """The batch on cuda:1 while cuda:0 is current, and cuda:1 kept busy: an
    event recorded on cuda:0's stream would complete before the copies run."""
    rate = _cycles_per_second()
    _, host_info = base._host(LAYOUT, FIXED)
    other = torch.device("cuda", 1)
    with torch.cuda.device(0):
        for _ in range(8):
            prepared = _prepared(name, other)
            with torch.cuda.device(other):
                torch.cuda._sleep(int(rate * 0.2))
            joined, join = _join(name, other, prepared=prepared)
            assert join.resolve() == host_info
            assert joined["edge_index"].device == other
