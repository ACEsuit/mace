"""The checks every torch neighbour-list provider has to pass.

:func:`check_torch_neighbor_backend` runs
:func:`mace_core.neighbors.conformance.check_neighbor_search` on a provider of
``mace.neighbor_backends.torch``, seen through the host protocol, plus what
only a device provider can get wrong: its tensors
live on its device with the declared dtypes, it returns no cell, the tensors
of a call are unchanged once it has searched other structures, and the batch
its edges are joined into passes the batch checks, takes every edge order,
and carries the host batch's edges.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from mace_core.data.configuration import Configuration
from mace_core.edges import EdgeOrder
from mace_core.graph import (
    FixedPadding,
    FloatDtype,
    check_batch_invariants,
    check_layout,
    graph_layout,
    graph_sample,
)
from mace_core.neighbors import (
    AllPairsBackend,
    BatchedNeighborListBackend,
    get_neighbor_backend,
    neighbor_capabilities,
)
from mace_core.neighbors.conformance import (
    CONFORMANCE_CASES,
    canonical_edges,
    check_neighbor_search,
    check_returned_edges_kept,
)

from mace_torch.graph.collate import build_batch, collate
from mace_torch.graph.device_edges import check_edge_tensors, join_device_edges
from mace_torch.graph.padding import pad_batch
from mace_torch.graph.requirements import apply_batch_requirements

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
    # With its index: a tensor on "cuda" says it is on "cuda:0".
    device = torch.empty(0, device=device).device

    def seen_on_host() -> _OnHost:
        backend = get_neighbor_backend(name, settings, framework="torch")
        wrapper = (
            _OnHostBatched
            if isinstance(backend, BatchedNeighborListBackend)
            else _OnHost
        )
        return wrapper(backend, name, device)

    check_neighbor_search(name, seen_on_host)
    check_returned_edges_kept(
        name,
        get_neighbor_backend(name, settings, framework="torch"),
        as_input=lambda positions: torch.tensor(
            positions, dtype=torch.float64, device=device
        ),
        as_host=lambda tensor: tensor.detach().cpu().numpy().copy(),
    )
    _check_joined_batch(
        name, get_neighbor_backend(name, settings, framework="torch"), device
    )


class _OnHost:
    """A torch provider seen through the host protocol. Each pair it returns
    is checked on the way, as the join checks it, then copied to the host: a
    copy on every device, so what the provider writes later never reaches the
    host checks, which see on a CPU what they see on a GPU."""

    def __init__(self, backend: Any, name: str, device: torch.device) -> None:
        self.backend, self.name, self.device = backend, name, device
        self.capabilities = neighbor_capabilities(backend, name)

    def _host(self, found: Any) -> tuple:
        try:
            edge_index, unit_shifts = found
            edge_index, unit_shifts = check_edge_tensors(
                edge_index, unit_shifts, self.device, f"{self.name!r}"
            )
        except (TypeError, ValueError) as error:
            raise AssertionError(str(error)) from error
        edge_index = edge_index.cpu().numpy().copy()
        unit_shifts = unit_shifts.cpu().numpy().copy()
        self_pairs = (edge_index[0] == edge_index[1]) & ~unit_shifts.any(axis=1)
        if self_pairs.any():
            atom = int(edge_index[0, np.argmax(self_pairs)])
            raise AssertionError(
                f"{self.name!r} returned the zero-shift self pair of atom {atom}. "
                "A provider of mace.neighbor_backends.torch never returns it: "
                "the join keeps every edge it is given."
            )
        return edge_index, unit_shifts

    def search(self, positions: np.ndarray, cutoff: float, geometry: Any) -> tuple:
        tensor = torch.tensor(positions, dtype=torch.float64, device=self.device)
        return self._host(self.backend.search(tensor, cutoff, geometry))


class _OnHostBatched(_OnHost):
    def search_batch(self, positions: Any, cutoff: float, geometries: Any) -> list:
        tensors = [
            torch.tensor(p, dtype=torch.float64, device=self.device) for p in positions
        ]
        return [
            self._host(f)
            for f in self.backend.search_batch(tensors, cutoff, geometries)
        ]


#: The floating dtypes the joined batch is checked in.
_JOIN_DTYPES: tuple[FloatDtype, ...] = ("float64", "float32")

#: Two atoms whose float64 squared distance is 1.5e-7 inside the squared join
#: cutoff: one edge each way in float64, none once the positions are rounded
#: to float32, whichever dtype the distance is then taken in.
_JUST_INSIDE = np.array(
    [[0.7, 0.2, 0.3], [0.7 + float(np.sqrt(_JOIN_CUTOFF**2 - 1.5e-7)), 0.2, 0.3]]
)


def _configurations() -> list[Configuration]:
    cases = [
        (positions, pbc, cell) for positions, _, pbc, cell in CONFORMANCE_CASES.values()
    ]
    return [
        Configuration(
            atomic_numbers=np.ones(len(positions), dtype=np.int64),
            positions=positions,
            cell=cell,
            pbc=pbc,
        )
        for positions, pbc, cell in [*cases, (_JUST_INSIDE, None, None)]
    ]


def _check_joined_batch(name: str, backend: Any, device: torch.device) -> None:
    """Join a device search into a batch of every conformance case and compare
    it with the host batch, in each floating dtype a layout takes: the device
    search reads the float64 positions the host reads, so a pair just inside
    the cutoff is an edge in a float32 batch too."""
    for float_dtype in _JOIN_DTYPES:
        _check_joined_batch_in(name, backend, device, float_dtype)


def _check_joined_batch_in(
    name: str, backend: Any, device: torch.device, float_dtype: FloatDtype
) -> None:
    configurations = _configurations()
    layout = graph_layout([1], cutoff=_JOIN_CUTOFF, float_dtype=float_dtype)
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
    joined, joined_info = join_device_edges(edgeless, info, layout, backend, name=name)
    check_layout(joined, layout, joined_info)
    check_batch_invariants(joined, joined_info)
    every_order = EdgeOrder(plan=("sort_by_sender", "receiver_runs", "sender_runs"))
    apply_batch_requirements(joined, joined_info, [every_order], validate=True)
    assert torch.equal(
        joined["cell"].cpu(), pad_batch(host, host_info, policy, layout)[0]["cell"]
    ), f"{name!r}: the joined batch does not carry the parsed cells"
    padding_info = joined_info.padding
    assert padding_info is not None
    assert padding_info.n_real_edges == host_info.num_edges, (
        f"{name!r}: joined {padding_info.n_real_edges} real edges, the host "
        f"search finds {host_info.num_edges}"
    )
    assert canonical_edges(
        joined["edge_index"][:, : padding_info.n_real_edges].cpu().numpy(),
        joined["unit_shifts"][: padding_info.n_real_edges].cpu().numpy(),
    ) == canonical_edges(host["edge_index"].numpy(), host["unit_shifts"].numpy()), (
        f"{name!r}: the joined batch does not carry the host batch's edges"
    )
