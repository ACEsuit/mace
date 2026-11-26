"""The checks every torch neighbour-list provider has to pass.

:func:`check_torch_neighbor_backend` is
:func:`mace_core.neighbors.conformance.check_neighbor_backend` for a provider
of ``mace.neighbor_backends.torch``, on the cases and against the reference
stated there, plus what only a device provider can get wrong: its tensors
live on its device with the declared dtypes, it returns no cell, and the batch
its edges are joined into passes the batch checks, takes every edge order,
and carries the host batch's edges. A provider declaring ``edge_budget`` must
give the scalar-read batch when it writes into the same budget, and flag an
overflow.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from mace_core.data.configuration import Configuration
from mace_core.edges import EdgeOrder, neighbor_capabilities
from mace_core.graph import (
    FixedPadding,
    check_batch_invariants,
    check_layout,
    graph_layout,
    graph_sample,
)
from mace_core.neighbors import (
    AllPairsBackend,
    NeighborList,
    get_neighbor_backend,
    get_neighborhood,
    graph_cell,
    search_geometry,
)
from mace_core.neighbors.conformance import (
    CONFORMANCE_CASES,
    canonical_edges,
    displaced_positions,
)

from mace_torch.graph.collate import build_batch, collate
from mace_torch.graph.device_edges import (
    EdgeBudgetExceededError,
    join_device_edges,
)
from mace_torch.graph.padding import pad_batch
from mace_torch.graph.requirements import apply_batch_requirements
from mace_torch.neighbors.protocols import BatchedTorchNeighborListBackend
from mace_torch.neighbors.providers import NeighborProvider

__all__ = ["check_torch_neighbor_backend"]

#: The cutoff the joined batch is searched at, Angstrom.
_JOIN_CUTOFF = 3.0


def check_torch_neighbor_backend(
    name: str,
    settings: Mapping[str, Any] | None = None,
    device: torch.device | str = "cpu",
) -> None:
    """Assert that the torch provider registered as ``name`` keeps the
    neighbour-list contract on ``device``.

    Raises:
        AssertionError: naming the case and the part of the contract broken.
    """
    device = torch.device(device)
    reference = AllPairsBackend()
    for case, (positions, cutoff, pbc, cell) in CONFORMANCE_CASES.items():
        backend: Any = get_neighbor_backend(name, settings, framework="torch")
        capabilities = neighbor_capabilities(backend, name)
        for step, moved in enumerate([positions, *displaced_positions(positions)]):
            where = f"{name!r} on {case!r}, step {step}"
            found = backend.search(
                torch.as_tensor(moved, dtype=torch.float64, device=device),
                cutoff,
                search_geometry(moved, cutoff, pbc, cell),
            )
            _check_tensors(found, device, cutoff, where)
            edge_index = found.edge_index.cpu().numpy()
            unit_shifts = found.unit_shifts.cpu().numpy()
            expected = get_neighborhood(moved, cutoff, pbc, cell, backend=reference)
            assert canonical_edges(edge_index, unit_shifts) == canonical_edges(
                expected.edge_index, expected.unit_shifts
            ), f"{where}: not the all-pairs edge set"
            assert np.allclose(
                found.shifts.cpu().numpy(),
                unit_shifts @ graph_cell(pbc, cell),
                rtol=0.0,
                atol=1e-12,
            ), f"{where}: shifts are not unit_shifts @ the parsed cell"
            if "sorted_by_sender" in capabilities.features:
                assert np.all(np.diff(edge_index[0]) >= 0), (
                    f"{where}: declares sorted_by_sender and its senders decrease"
                )
    backend = get_neighbor_backend(name, settings, framework="torch")
    if isinstance(backend, BatchedTorchNeighborListBackend):
        _check_search_batch(name, backend, device)
    _check_joined_batch(name, backend, device)


def _check_tensors(found: Any, device: torch.device, cutoff: float, where: str) -> None:
    assert isinstance(found, NeighborList), (
        f"{where}: returned {type(found).__name__}, not a NeighborList"
    )
    for key, dtype in (
        ("edge_index", torch.int64),
        ("unit_shifts", torch.int64),
        ("shifts", torch.float64),
    ):
        value = getattr(found, key)
        assert isinstance(value, torch.Tensor) and value.device.type == device.type, (
            f"{where}: {key} is not a tensor on {device}"
        )
        assert value.dtype == dtype, f"{where}: {key} is {value.dtype}, not {dtype}"
    assert float(found.cutoff) == cutoff, f"{where}: records cutoff {found.cutoff}"
    self_pairs = (found.edge_index[0] == found.edge_index[1]) & (
        found.unit_shifts == 0
    ).all(dim=1)
    assert not bool(self_pairs.any()), f"{where}: returns a zero-shift self pair"


def _check_search_batch(name: str, backend: Any, device: torch.device) -> None:
    by_cutoff: dict[float, list[tuple]] = {}
    for positions, cutoff, pbc, cell in CONFORMANCE_CASES.values():
        by_cutoff.setdefault(cutoff, []).append((positions, pbc, cell))
    for cutoff, structures in by_cutoff.items():
        tensors = [
            torch.as_tensor(p, dtype=torch.float64, device=device)
            for p, _, _ in structures
        ]
        geometries = [
            search_geometry(p, cutoff, pbc, cell) for p, pbc, cell in structures
        ]
        batched = list(backend.search_batch(tensors, cutoff, geometries))
        for index, (tensor, geometry) in enumerate(
            zip(tensors, geometries, strict=True)
        ):
            single = backend.search(tensor, cutoff, geometry)
            assert torch.equal(batched[index].edge_index, single.edge_index) and (
                torch.equal(batched[index].unit_shifts, single.unit_shifts)
            ), (
                f"{name!r}: search_batch gives structure {index} at cutoff {cutoff} "
                f"other edges, or another order, than search"
            )


def _configurations() -> list[Configuration]:
    return [
        Configuration(
            atomic_numbers=np.ones(len(positions), dtype=np.int64),
            positions=positions,
            cell=cell,
            pbc=pbc,
        )
        for positions, _, pbc, cell in CONFORMANCE_CASES.values()
    ]


def _check_joined_batch(name: str, backend: Any, device: torch.device) -> None:
    configurations = _configurations()
    layout = graph_layout([1], cutoff=_JOIN_CUTOFF)
    host, _, host_info = build_batch(
        configurations, layout, neighbor_backend=AllPairsBackend(), check=False
    )
    policy = FixedPadding(
        nodes_budget=host_info.num_nodes + 2,
        edges_budget=host_info.num_edges + 8,
        graphs_budget=host_info.num_graphs + 1,
    )
    samples = [graph_sample(c, None, layout)[0] for c in configurations]
    edgeless, info = pad_batch(*collate(samples, layout, check=False), policy, layout)
    edgeless = {key: value.to(device) for key, value in edgeless.items()}
    geometries = [
        search_geometry(c.positions, _JOIN_CUTOFF, c.pbc, c.cell)
        for c in configurations
    ]
    provider = NeighborProvider(
        name, backend, True, neighbor_capabilities(backend, name), None
    )
    joined, join = join_device_edges(
        edgeless, info, layout, policy, provider, geometries
    )
    joined_info = join.resolve()
    check_layout(joined, layout, joined_info)
    check_batch_invariants(joined, joined_info)
    every_order = EdgeOrder(("receiver_runs", "sort_by_sender", "sender_runs"))
    apply_batch_requirements(joined, joined_info, [every_order], policy, validate=True)
    assert torch.equal(
        joined["cell"].cpu(), pad_batch(host, host_info, policy, layout)[0]["cell"]
    ), f"{name!r}: the joined batch does not carry the parsed cells"
    real = joined_info.padding
    assert real is not None and real.n_real_edges == host_info.num_edges, (
        f"{name!r}: joined {real} real edges, the host search finds "
        f"{host_info.num_edges}"
    )
    assert canonical_edges(
        joined["edge_index"][:, : real.n_real_edges].cpu().numpy(),
        joined["unit_shifts"][: real.n_real_edges].cpu().numpy(),
    ) == canonical_edges(host["edge_index"].numpy(), host["unit_shifts"].numpy()), (
        f"{name!r}: the joined batch does not carry the host batch's edges"
    )
    if not neighbor_capabilities(backend, name).edge_budget:
        return
    budgeted, budget_join = join_device_edges(
        edgeless,
        info,
        layout,
        policy,
        provider,
        geometries,
        edges_budget=policy.edges_budget,
    )
    assert budget_join.resolve() == joined_info and all(
        torch.equal(budgeted[key], joined[key]) for key in joined
    ), f"{name!r}: the edge-budget mode gives another batch than the scalar read"
    _, short = join_device_edges(
        edgeless,
        info,
        layout,
        policy.model_copy(update={"edges_budget": real.n_real_edges - 1}),
        provider,
        geometries,
        edges_budget=real.n_real_edges - 1,
    )
    try:
        short.resolve()
    except EdgeBudgetExceededError as error:
        assert error.n_edges == real.n_real_edges <= error.edges_budget, (
            f"{name!r}: an overflow counts {error.n_edges} edges and grows the "
            f"budget to {error.edges_budget}, for {real.n_real_edges} real edges"
        )
    else:
        raise AssertionError(f"{name!r}: a budget one edge short sets no overflow")
