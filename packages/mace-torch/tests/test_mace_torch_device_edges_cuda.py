"""The device join on CUDA: the joined batch, and no wait on the device.

Every test needs CUDA and is skipped without it; the two-device test needs two
GPUs. The batch helpers are test_mace_torch_neighbor_providers.py's.
``test_cuda_pairs`` searches on the device. Its output is sized by the data,
so its own search waits for the device; the tests of the join's waits replay
lists searched beforehand, so a wait left is the join's own.
"""

from __future__ import annotations

import dataclasses
import itertools
import time
from typing import ClassVar

import numpy as np
import pytest
import test_mace_torch_edge_plan as edge_plan
import test_mace_torch_neighbor_providers as base
import torch
from mace_core.data import Configuration
from mace_core.graph import AutoPadding, graph_layout
from mace_core.kernels import BackendCapabilities
from mace_core.neighbors import (
    NeighborListCapabilities,
    SearchedNeighborListConfig,
)
from mace_core.neighbors.conformance import canonical_edges
from mace_torch.graph import edge_order as torch_edge_order
from mace_torch.neighbors import resolve_neighbor_provider
from mace_torch.neighbors.conformance import check_torch_neighbor_backend

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]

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
    """All pairs searched on the device. Host data reaches it without
    blocking; selecting the pairs within the cutoff waits for it."""

    capabilities: ClassVar = NeighborListCapabilities(
        devices=frozenset({"cpu", "cuda"}),
        features=frozenset({"sorted_by_sender"}),
    )

    def search(self, positions, cutoff, geometry):
        mask, index, units, _ = _candidates(positions, cutoff, geometry, 0)
        index, units = index[:, mask], units[mask]
        return index, units


class _Replay(CudaPairs):
    """Returns the lists it was given, one per call, without searching."""

    def __init__(self, found):
        self.found = iter(found)

    def search(self, positions, cutoff, geometry):
        return next(self.found)


ENTRY_POINTS = {
    **base.ENTRY_POINTS,
    "mace.neighbor_backends.torch": [
        *base.ENTRY_POINTS["mace.neighbor_backends.torch"],
        f"test_cuda_pairs = {__name__}:CudaPairs",
    ],
}


@pytest.fixture(autouse=True)
def _registered(fresh_requirement_registry, install_distribution):
    install_distribution("test_cuda_providers", ENTRY_POINTS)


def _provider(device="cuda"):
    return resolve_neighbor_provider(
        SearchedNeighborListConfig(backend="test_cuda_pairs"),
        backend_capabilities=BackendCapabilities(),
        device=device,
    )


def _moved(graph, device):
    return {key: value.to(device) for key, value in graph.items()}


def _prepared(device, provider=None):
    """The join's inputs, on the device, with nothing left in flight."""
    graph, info = base._edgeless(LAYOUT, FIXED)
    prepared = (
        _moved(graph, device),
        info,
        LAYOUT,
        provider or _provider(device),
    )
    torch.cuda.synchronize(device)
    return prepared


def _replayed(device):
    """The join's inputs with a provider replaying this batch's search."""
    graph, info, layout, provider = _prepared(device)
    search = info.search
    assert search is not None
    positions = torch.from_numpy(np.array(search.positions)).to(device)
    sizes = info.structure_sizes[: len(search.geometries)]
    offsets = itertools.pairwise(itertools.accumulate(sizes, initial=0))
    found = [
        provider.backend.search(positions[start:stop], CUTOFF, geometry)
        for (start, stop), geometry in zip(offsets, search.geometries, strict=True)
    ]
    replay = dataclasses.replace(provider, backend=_Replay(found))
    torch.cuda.synchronize(device)
    return graph, info, layout, replay


#: The float64 row of the package tolerances: shifts the device computes
#: agree with the host's to rounding, not bit for bit.
SHIFT_ATOL = SHIFT_RTOL = 1e-12


def _by_edge(graph, n_real):
    """The shifts of every edge, the real ones ordered by sender, receiver and
    unit shift, so two searches that order their edges differently compare."""
    keys = torch.cat(
        (graph["edge_index"][:, :n_real].T, graph["unit_shifts"][:n_real].long()),
        dim=1,
    ).cpu()
    order = torch.from_numpy(np.lexsort(keys.numpy().T[::-1]).copy())
    real = graph["shifts"][:n_real][order.to(graph["shifts"].device)]
    return torch.cat((real, graph["shifts"][n_real:]))


def _cycles_per_second():
    torch.cuda.synchronize()
    torch.cuda._sleep(1_000_000)
    torch.cuda.synchronize()
    start = time.perf_counter()
    torch.cuda._sleep(50_000_000)
    torch.cuda.synchronize()
    return 50_000_000 / (time.perf_counter() - start)


# --- the join on the device -----------------------------------------------------------


def test_conformance_on_cuda():
    check_torch_neighbor_backend("test_cuda_pairs", device="cuda")


def test_the_device_search_gives_the_host_edges_and_the_same_batch_otherwise():
    host, host_info = base._host(LAYOUT, FIXED)
    joined, info = base._join(*_prepared("cuda"))
    assert info == host_info and info.padding is not None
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
    torch.testing.assert_close(
        _by_edge(joined, n_real).cpu(),
        _by_edge(host, n_real),
        atol=SHIFT_ATOL,
        rtol=SHIFT_RTOL,
    )
    for key in host.keys() - {"edge_index", "unit_shifts", "shifts"}:
        assert joined[key].device.type == "cuda", key
        assert torch.equal(joined[key].cpu(), host[key]), key


def test_device_shifts_of_a_small_triclinic_cell_agree_with_the_host(monkeypatch):
    """Unit shifts of 3 and more in a skewed cell: each shift component is a
    sum of several products, which a fused multiply-add on the device rounds
    differently from numpy, so the shifts agree to float64 rounding."""
    cell = np.array([[1.1, 0.13, 0.07], [0.31, 0.97, -0.11], [0.17, -0.23, 1.21]])
    rng = np.random.default_rng(5)
    structures = [
        Configuration(
            atomic_numbers=np.ones(3, dtype=np.int64),
            positions=rng.uniform(0.0, 1.0, size=(3, 3)),
            cell=cell,
            pbc=(True, True, True),
        )
    ]
    monkeypatch.setattr(base, "_structures", lambda: structures)
    layout = graph_layout([1], cutoff=3.3)
    policy = AutoPadding(edge_multiple=16)
    host, host_info = base._host(layout, policy)
    assert int(host["unit_shifts"].abs().max()) >= 3
    graph, info = base._edgeless(layout, policy)
    joined, joined_info = base._join(_moved(graph, "cuda"), info, layout, _provider())
    assert joined_info == host_info and joined_info.padding is not None
    n_real = joined_info.padding.n_real_edges
    torch.testing.assert_close(
        _by_edge(joined, n_real).cpu(),
        _by_edge(host, n_real),
        atol=SHIFT_ATOL,
        rtol=SHIFT_RTOL,
    )


def test_the_join_builds_its_host_tensors_on_the_host_under_a_cuda_default():
    _, host_info = base._host(LAYOUT, FIXED)
    prepared = _prepared("cuda")
    previous = torch.get_default_device()
    torch.set_default_device("cuda")
    try:
        _, info = base._join(*prepared)
    finally:
        torch.set_default_device(previous)
    assert info == host_info


def test_the_join_does_not_wait_for_the_device():
    base._join(*_replayed("cuda"))  # warm up
    rate = _cycles_per_second()
    busy_seconds = 1.0
    prepared = _replayed("cuda")
    torch.cuda._sleep(int(rate * busy_seconds))
    start = time.perf_counter()
    base._join(*prepared)
    joined_after = time.perf_counter() - start
    print(
        f"\njoin returned after {joined_after * 1e3:.1f} ms, the device busy "
        f"{busy_seconds * 1e3:.0f} ms"
    )
    assert joined_after < 0.2 * busy_seconds, "the join waited for the device"
    torch.cuda.synchronize()


def test_the_join_makes_no_synchronizing_call():
    """torch's sync debug mode names any call that waits for the device."""
    base._join(*_replayed("cuda"))  # warm up
    prepared = _replayed("cuda")
    torch.cuda.set_sync_debug_mode("error")
    try:
        base._join(*prepared)
    finally:
        torch.cuda.set_sync_debug_mode("default")


@pytest.mark.parametrize("order", edge_plan.ORDERS, ids=edge_plan.plan_id)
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


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_the_join_follows_the_edges_device_not_the_current_one():
    _, host_info = base._host(LAYOUT, FIXED)
    other = torch.device("cuda", 1)
    with torch.cuda.device(0):
        joined, info = base._join(*_prepared(other, _provider(other)))
    assert info == host_info
    assert all(value.device == other for value in joined.values())
