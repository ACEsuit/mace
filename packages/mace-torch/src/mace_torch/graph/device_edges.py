"""Joining the edges of a device search into a batch built without them.

A caller with a torch neighbour-list provider builds its samples with
``graph_sample(config, None, layout)``, collates and pads the host part
without edges (``pad_batch`` reserves the padding atom the padding edges loop
on), builds the requirements that do not read edges in the worker, transfers
the batch, and then calls :func:`join_device_edges`. The provider returns its
edges at their real size, so their count is a shape and the join reads no
value to learn it. The padding edges are sized from it under the padding
policy and follow the real ones, as the rows ``padding_sample`` would write:
self loops on the last padding atom, ``unit_shifts = (1, 0, 0)``. The join
computes ``shifts`` from the unit shifts and the cell of each edge's
structure, as the host path recomputes them from the parsed cell. The cell is
not touched, so the graph keeps the parsed cell whatever provider searched.

The joined batch is the one host edges give under the same budgets, provided
the host batch has a padding atom too. A batch built without edges always
reserves one under a padding policy, because its padding edges are only
counted after the search; a host batch whose real edges fill the budget
exactly has none.

The provider's lists are checked as cheaply as the host path checks a search:
shapes, dtypes, device and the recorded cutoff, all read without touching a
value (:func:`~mace_torch.neighbors.protocols.check_neighbor_tensors`). Their
values are the conformance harness's to check.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
from mace_core.graph import (
    AutoPadding,
    FixedPadding,
    GraphInfo,
    GraphLayout,
    NoPadding,
    check_layout,
    padded_edge_count,
)
from mace_core.graph.padding import PADDING_UNIT_SHIFT, padding_atom, padding_length
from mace_core.neighbors import NeighborList, SearchGeometry

from mace_torch.neighbors.protocols import (
    BatchedTorchNeighborListBackend,
    check_neighbor_tensors,
)

if TYPE_CHECKING:
    from mace_torch.neighbors.providers import NeighborProvider

__all__ = ["join_device_edges"]

#: Where the join builds what it copies to the device: the host, whatever
#: device a process sets as its default.
_HOST = torch.device("cpu")


def join_device_edges(
    graph: Mapping[str, torch.Tensor],
    info: GraphInfo,
    layout: GraphLayout,
    policy: NoPadding | FixedPadding | AutoPadding,
    provider: NeighborProvider,
    geometries: Sequence[SearchGeometry],
) -> tuple[dict[str, torch.Tensor], GraphInfo]:
    """``graph`` with the edges of a device search joined, and its info.

    Args:
        graph: A padded batch without edge keys, on the provider's device.
            Not modified.
        info: Its ``GraphInfo``, as ``pad_batch`` returned it.
        layout: What the run batches; its cutoff is searched.
        policy: The padding policy the batch was padded under; it sizes the
            padding edges.
        provider: A resolved torch provider.
        geometries: One per real structure, computed on the host from its
            positions, pbc and cell.

    Returns:
        The batch with its edges, checked against the layout, and its
        ``GraphInfo`` with the edge count and the real edges set.

    Raises:
        ValueError: for a batch that has edges or is not padded, a provider
            that is not a torch one, a geometry count that is not the real
            structures', or padding edges without a padding atom.
        PaddingOverflowError: for edges over a fixed budget under
            ``on_overflow="error"``.
    """
    padding = info.padding
    if "edge_index" in graph:
        raise ValueError(
            "the batch already has edges; join_device_edges takes one built "
            "without them, from graph_sample(config, None, layout)."
        )
    if padding is None:
        raise ValueError(
            "the batch is not padded; join_device_edges takes one padded with "
            "pad_batch, which records where the padding edges go."
        )
    if not provider.on_device:
        raise ValueError(
            f"the neighbour-list provider {provider.name!r} is a host provider; "
            f"its edges go into the samples through graph_sample."
        )
    if len(geometries) != padding.n_real_graphs:
        raise ValueError(
            f"{len(geometries)} search geometries for {padding.n_real_graphs} real "
            f"structures."
        )
    offsets = list(
        itertools.accumulate(info.structure_sizes[: padding.n_real_graphs], initial=0)
    )
    positions = graph["positions"]
    found = _search(provider, positions, layout.cutoff, geometries, offsets)
    edge_index = torch.cat(
        [
            neighbors.edge_index + offset
            for neighbors, offset in zip(found, offsets, strict=False)
        ]
        or [positions.new_zeros((2, 0), dtype=torch.int64)],
        dim=1,
    )
    unit_shifts = torch.cat(
        [n.unit_shifts for n in found]
        or [positions.new_zeros((0, 3), dtype=torch.int64)]
    )
    n_real = int(edge_index.shape[1])
    budget = padded_edge_count(policy, n_real)
    joined = _with_edges(
        graph, info, layout, geometries, edge_index, unit_shifts, budget - n_real
    )
    joined_info = dataclasses.replace(
        info,
        num_edges=budget,
        padding=dataclasses.replace(padding, n_real_edges=n_real),
    )
    check_layout(joined, layout, joined_info)
    return joined, joined_info


def _padding_node(info: GraphInfo, n_padding_edges: int) -> int:
    atom = padding_atom(info)
    if atom is None and n_padding_edges:
        raise ValueError(
            f"{n_padding_edges} padding edges and no padding atom to loop on. Pad "
            f"the batch with pad_batch, which reserves one for a batch without "
            f"edges."
        )
    return 0 if atom is None else atom


def _search(
    provider: NeighborProvider,
    positions: torch.Tensor,
    cutoff: float,
    geometries: Sequence[SearchGeometry],
    offsets: Sequence[int],
) -> list[NeighborList[torch.Tensor]]:
    slices = [
        positions[start:stop].to(torch.float64)
        for start, stop in itertools.pairwise(offsets)
    ]
    if isinstance(provider.backend, BatchedTorchNeighborListBackend):
        found = list(provider.backend.search_batch(slices, cutoff, geometries))
    else:
        found = [
            provider.backend.search(p, cutoff, g)
            for p, g in zip(slices, geometries, strict=True)
        ]
    if len(found) != len(slices):
        raise ValueError(
            f"the neighbour-list provider {provider.name!r} returned {len(found)} "
            f"neighbour lists for {len(slices)} structures."
        )
    for index, neighbors in enumerate(found):
        where = f"the neighbour-list provider {provider.name!r}, on structure {index},"
        check_neighbor_tensors(neighbors, cutoff, positions.device, where)
    return found


def _structure_cells(
    info: GraphInfo,
    layout: GraphLayout,
    geometries: Sequence[SearchGeometry],
    device: torch.device,
) -> torch.Tensor:
    """``[n_graphs, 3, 3]`` float64: the cell each structure's shifts are
    measured in. A real structure's search box equals its parsed cell along
    every periodic axis, and its unit shifts are zero along the others, so the
    shifts come out in the parsed cell; a padding structure has the padding
    cell. Built on the host from host data and copied over by
    :func:`_to_device`. Not the batch's ``cell``, which a float32 layout has
    already rounded: the host measures shifts in the float64 cell."""
    padding = padding_length(layout.cutoff)
    cells = np.tile(np.eye(3) * padding, (info.num_graphs, 1, 1))
    for index, geometry in enumerate(geometries):
        cells[index] = geometry.search_cell
    host = torch.as_tensor(cells, dtype=torch.float64, device=_HOST)
    return _to_device(host, device)


def _to_device(host: torch.Tensor, device: torch.device) -> torch.Tensor:
    """``host`` copied to ``device`` without the host waiting for the device.
    A copy to CUDA leaves from pinned memory: from pageable memory, or without
    ``non_blocking``, it synchronizes the stream, and the join would wait for
    the step still running on it."""
    if device.type == "cuda":
        return host.pin_memory().to(device, non_blocking=True)
    return host.to(device, non_blocking=True)


def _with_edges(
    graph: Mapping[str, torch.Tensor],
    info: GraphInfo,
    layout: GraphLayout,
    geometries: Sequence[SearchGeometry],
    edge_index: torch.Tensor,
    unit_shifts: torch.Tensor,
    n_padding_edges: int,
) -> dict[str, torch.Tensor]:
    """The batch with the real edges and ``n_padding_edges`` padding edges
    after them, self loops on the padding atom with unit shift ``(1, 0, 0)``;
    and ``shifts`` computed here, from the unit shifts and the cell of each
    edge's structure, whatever the provider measured."""
    device = edge_index.device
    node = _padding_node(info, n_padding_edges)
    padding_shift = _to_device(
        torch.tensor(PADDING_UNIT_SHIFT, dtype=torch.int64, device=_HOST), device
    )
    edge_index = torch.cat(
        (edge_index, edge_index.new_full((2, n_padding_edges), node)), dim=1
    )
    unit_shifts = torch.cat((unit_shifts, padding_shift.expand(n_padding_edges, 3)))
    cells = _structure_cells(info, layout, geometries, device)
    structure = graph["batch"][edge_index[0]]
    shifts = torch.einsum("ei,eij->ej", unit_shifts.to(torch.float64), cells[structure])
    dtype = graph["positions"].dtype
    return {
        **graph,
        "edge_index": edge_index,
        "unit_shifts": unit_shifts.to(dtype),
        "shifts": shifts.to(dtype),
    }
