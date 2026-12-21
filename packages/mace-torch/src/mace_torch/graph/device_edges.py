"""Joining the edges of a device search into a batch built without them.

A caller with a torch neighbour-list provider builds its samples with
``graph_sample(config, None, layout)``, collates and pads the host part
without edges (``pad_batch`` reserves the padding atom the padding edges loop
on), builds the requirements that do not read edges in the worker, transfers
the batch, and then calls :func:`join_device_edges`. Every host fact the
search needs comes from the batch's :class:`~mace_core.graph.SearchInputs`,
which :func:`~mace_torch.graph.collate` records for samples without edges: the
provider searches the float64 positions a host search would, copied to the
device once, with the same search geometries. The provider returns its edges
at their real size and without the zero-shift self pair, which the host search
drops and the join could only drop by reading the edges. Their count is a
shape, so the join reads no value to learn it. The padding edges are sized
from it under the padding policy and follow the real ones, as the rows
``padding_sample`` would write: self loops on the last padding atom,
``unit_shifts = (1, 0, 0)``. The join computes ``shifts`` from the unit shifts
and the float64 cell each edge's structure carries, as the host path computes
them. The cell is not touched, so the graph keeps the parsed cell whatever
provider searched.

The joined batch is the one host edges give under the same budgets, provided
the host batch has a padding atom too: the same edge set, padding rows, budgets
and every field but ``shifts``, which agree to float64 rounding, since the
device computes the product of unit shifts and cell with its own kernel. A
batch built without edges reserves a padding atom under any policy that pads
edges, because its padding edges are only counted after the search; a host
batch whose real edges fill the budget exactly has none.

The provider's edges are checked as cheaply as the host path checks a search:
shapes, dtypes and device, read without touching a value
(:func:`check_edge_tensors`). Their values are the conformance harness's to
check. The search goes through :func:`~mace_core.neighbors.search_all`, as the
host search does, so a structure a provider refuses is named the same way.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Mapping, Sequence
from typing import cast

import numpy as np
import torch
from mace_core.graph import (
    GraphInfo,
    GraphLayout,
    SearchInputs,
    padded_edge_count,
)
from mace_core.graph.padding import (
    PADDING_UNIT_SHIFT,
    padding_atom,
    padding_cell,
)
from mace_core.neighbors import NeighborListBackend, search_all

from mace_torch.graph.collate import HOST_DEVICE

__all__ = ["check_edge_tensors", "device_matches", "join_device_edges"]

#: Where the join builds what it copies to the device: the host, whatever
#: device a process sets as its default.


def join_device_edges(
    graph: Mapping[str, torch.Tensor],
    info: GraphInfo,
    layout: GraphLayout,
    backend: NeighborListBackend,
    *,
    name: str,
) -> tuple[dict[str, torch.Tensor], GraphInfo]:
    """``graph`` with the edges of a device search joined, and its info.

    Args:
        graph: A padded batch without edge keys, on the provider's device.
            Not modified.
        info: Its ``GraphInfo``, as ``pad_batch`` returned it. Its ``search``
            holds the float64 positions, cells and search geometries
            :func:`~mace_torch.graph.collate` recorded on the host.
        layout: What the run batches; its cutoff is searched.
        backend: A torch provider, :attr:`NeighborProvider.backend
            <mace_torch.neighbors.NeighborProvider.backend>` of one resolved
            with its edges on the device.
        name: Its registered name, for the messages.

    Returns:
        The batch with its edges and its ``GraphInfo`` with the edge count
        and the real edges set. The rest of the batch was checked when it was
        padded, and the edges are checked as the module says.

    Raises:
        ValueError: for a batch that has edges, is not padded or was not
            collated without edges.
        StructureSearchError: naming the structure, for a search that raises
            ``ValueError`` or edges :func:`check_edge_tensors` refuses: a host
            provider's numpy arrays among them; without an index, for a
            ``search_batch`` that raises or returns another count.
        PaddingOverflowError: for edges over a fixed budget under
            ``on_overflow="error"``, under the policy ``info`` records.
    """
    padding, search = info.padding, info.search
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
    if search is None:
        raise ValueError(
            "the batch's GraphInfo has no search inputs; join_device_edges takes "
            "the info collate returned for samples built without edges."
        )
    device = graph["positions"].device
    offsets = list(
        itertools.accumulate(info.structure_sizes[: padding.n_real_graphs], initial=0)
    )
    found = _search(backend, name, search, layout.cutoff, offsets, device)
    edge_index = torch.cat(
        [edges + offset for (edges, _), offset in zip(found, offsets, strict=False)]
        or [torch.zeros((2, 0), dtype=torch.int64, device=device)],
        dim=1,
    )
    unit_shifts = torch.cat(
        [shifts for _, shifts in found]
        or [torch.zeros((0, 3), dtype=torch.int64, device=device)]
    )
    n_real = int(edge_index.shape[1])
    budget = padded_edge_count(padding, n_real)
    joined = _with_edges(
        graph, info, layout, search, edge_index, unit_shifts, budget - n_real
    )
    joined_info = dataclasses.replace(
        info,
        num_edges=budget,
        padding=dataclasses.replace(padding, n_real_edges=n_real),
    )
    return joined, joined_info


def _padding_node(info: GraphInfo, n_padding_edges: int) -> int:
    """The node padding edges loop on. ``pad_batch`` reserves a padding atom
    for a batch without edges under any policy that pads edges, and the edges
    are padded under that same policy, so padding edges always have one."""
    atom = padding_atom(info)
    assert atom is not None or not n_padding_edges, "padding edges, no padding atom"
    return 0 if atom is None else atom


def _search(
    backend: NeighborListBackend,
    name: str,
    search: SearchInputs,
    cutoff: float,
    offsets: Sequence[int],
    device: torch.device,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Search the float64 positions the host would search, copied to the
    device once; each structure's slice is the provider's own, never a view of
    the batch."""
    positions = _to_device(torch.from_numpy(np.array(search.positions)), device)
    slices = [positions[start:stop] for start, stop in itertools.pairwise(offsets)]
    where = f"the neighbour-list provider {name!r}"

    def check(
        edge_index: object, unit_shifts: object, index: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del index
        return check_edge_tensors(edge_index, unit_shifts, device, where)

    structures = zip(slices, search.geometries, strict=True)
    return list(search_all(backend, structures, cutoff, check))


def check_edge_tensors(
    edge_index: object,
    unit_shifts: object,
    device: torch.device,
    where: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """A torch provider's edges of one structure, checked without reading a
    value: ``[2, n_edges]`` ``edge_index`` and ``[n_edges, 3]``
    ``unit_shifts``, both int64 on ``device``.

    Raises:
        ValueError: naming ``where`` and the first array that differs.
    """
    n_edges = (
        edge_index.shape[-1]
        if isinstance(edge_index, torch.Tensor) and edge_index.ndim
        else -1
    )
    for key, value, shape in (
        ("edge_index", edge_index, (2, n_edges)),
        ("unit_shifts", unit_shifts, (n_edges, 3)),
    ):
        if (
            not isinstance(value, torch.Tensor)
            or not device_matches(value.device, device)
            or value.dtype != torch.int64
            or tuple(value.shape) != shape
        ):
            raise ValueError(
                f"{where} returned {key} as {getattr(value, 'dtype', type(value))} "
                f"of shape {tuple(getattr(value, 'shape', ()))} on "
                f"{getattr(value, 'device', None)}; a torch provider returns "
                f"int64 of shape {list(shape)} on {device}."
            )
    return cast("torch.Tensor", edge_index), cast("torch.Tensor", unit_shifts)


def device_matches(actual: torch.device, requested: torch.device) -> bool:
    """Whether a tensor on ``actual`` is on ``requested``: the same kind, and
    the same index when ``requested`` names one, so ``cuda`` takes ``cuda:0``."""
    return actual.type == requested.type and (
        requested.index is None or actual.index == requested.index
    )


def _structure_cells(
    info: GraphInfo,
    layout: GraphLayout,
    search: SearchInputs,
    device: torch.device,
) -> torch.Tensor:
    """``[n_graphs, 3, 3]`` float64: the cell each structure's shifts are
    measured in. A real structure's is the float64 cell its graph carries,
    from the host record; a padding structure has the padding cell. Not the
    batch's ``cell``, which a float32 layout has already rounded: the host
    measures shifts in the float64 cell."""
    cells = np.tile(padding_cell(layout.cutoff), (info.num_graphs, 1, 1))
    cells[: len(search.cells)] = search.cells
    host = torch.as_tensor(cells, dtype=torch.float64, device=HOST_DEVICE)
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
    search: SearchInputs,
    edge_index: torch.Tensor,
    unit_shifts: torch.Tensor,
    n_padding_edges: int,
) -> dict[str, torch.Tensor]:
    """The batch with the real edges and ``n_padding_edges`` padding edges
    after them, self loops on the padding atom with unit shift ``(1, 0, 0)``;
    and ``shifts`` computed here, from the unit shifts and the cell of each
    edge's structure."""
    device = edge_index.device
    node = _padding_node(info, n_padding_edges)
    padding_shift = _to_device(
        torch.tensor(PADDING_UNIT_SHIFT, dtype=torch.int64, device=HOST_DEVICE), device
    )
    edge_index = torch.cat(
        (edge_index, edge_index.new_full((2, n_padding_edges), node)), dim=1
    )
    unit_shifts = torch.cat((unit_shifts, padding_shift.expand(n_padding_edges, 3)))
    cells = _structure_cells(info, layout, search, device)
    structure = graph["batch"][edge_index[0]]
    shifts = torch.einsum("ei,eij->ej", unit_shifts.to(torch.float64), cells[structure])
    dtype = graph["positions"].dtype
    return {
        **graph,
        "edge_index": edge_index,
        "unit_shifts": unit_shifts.to(dtype),
        "shifts": shifts.to(dtype),
    }
