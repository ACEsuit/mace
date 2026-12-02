"""Graph samples to a batched torch graph dict, with no torch_geometric.

:func:`collate` implements :func:`mace_core.graph.collate` in torch and binds
the layout's floating dtype: every floating array takes it, indices stay
``int64`` and flags ``bool``. ``ptr``, ``batch`` and ``shifts`` are bit for bit
what the frozen legacy collater produces on the same structures, and ``cell``
is the parsed cells stacked as ``[n_graphs, 3, 3]`` rather than concatenated as
``[3 * n_graphs, 3]``. The sizes come back beside the dict, in a
:class:`~mace_core.graph.GraphInfo`.

:func:`collate_targets` batches the targets of the same structures, and
:func:`build_batch` is the whole path from parsed structures. A device
neighbour provider searches on the device instead: the samples are built
without edges, collated on the host, moved, and
:func:`join_neighborhoods` joins the device lists without a host copy.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from mace_core.data.configuration import Configuration
from mace_core.graph import (
    GraphInfo,
    GraphLayout,
    SampleError,
    check_batch_invariants,
    check_layout,
    graph_sample,
)
from mace_core.graph.collate import sample_keys
from mace_core.graph.schema import EDGE_KEYS, EDGE_LEVEL, FLOAT, NODE_LEVEL, FieldSpec
from mace_core.neighbors import (
    NeighborList,
    NeighborListBackend,
    get_neighborhood,
    search_geometry,
)

from mace_torch.neighbors.providers import ResolvedNeighborProvider

__all__ = ["build_batch", "collate", "collate_targets", "join_neighborhoods"]


def _float_dtype(layout: GraphLayout) -> torch.dtype:
    """The torch dtype the layout's floating fields take."""
    return getattr(torch, layout.float_dtype)


#: Where a batch is assembled and checked, named on every tensor created
#: here so that a process default device set with ``torch.set_default_device``
#: cannot move part of it.
_HOST = torch.device("cpu")


#: The torch dtype of each fixed dtype name a field can declare.
_FIXED_DTYPES = {"int64": torch.int64, "bool": torch.bool}


def _as_tensor(value: Any, spec: FieldSpec, float_dtype: torch.dtype) -> torch.Tensor:
    """A host tensor in the dtype ``spec`` declares, as the numpy reference
    casts it. A value that is not a tensor goes through numpy first, so a
    Python float is read as float64, never at the process default dtype."""
    if not isinstance(value, torch.Tensor):
        value = np.asarray(value)
    tensor = torch.as_tensor(value, device=_HOST)
    return tensor.to(float_dtype if spec.dtype == FLOAT else _FIXED_DTYPES[spec.dtype])


def _join(tensors: list[torch.Tensor], spec: FieldSpec) -> torch.Tensor:
    if spec.level() in (NODE_LEVEL, EDGE_LEVEL):
        return torch.cat(tensors, dim=0)
    return torch.stack(tensors)


def _to(batch: dict[str, torch.Tensor], device: torch.device | str | None) -> dict:
    if device is None:
        return batch
    return {key: value.to(device) for key, value in batch.items()}


def collate(
    samples: Sequence[Mapping[str, Any]],
    layout: GraphLayout,
    *,
    device: torch.device | str | None = None,
    check: bool = True,
    validate: bool = False,
) -> tuple[dict[str, torch.Tensor], GraphInfo]:
    """Batch graph samples into one torch graph dict and its ``GraphInfo``.

    Floating arrays take the layout's floating dtype, never
    ``torch.get_default_dtype()``, so a process default cannot change the
    batch.

    Args:
        samples: One graph per structure, as
            :func:`~mace_core.graph.graph_sample` returns it; arrays may be
            numpy or torch, on any device. Not modified.
        layout: What the run batches.
        device: Where the tensors go. The batch is assembled and checked on
            the host first; ``None`` leaves it there.
        check: Run :func:`~mace_core.graph.check_layout`. A caller that goes
            on to extend the batch (padding) turns it off and checks the
            result once.
        validate: Also run :func:`~mace_core.graph.check_batch_invariants`,
            which reads the index arrays.

    Raises:
        ValueError: as :func:`mace_core.graph.collate` does.
    """
    fields = layout.graph_fields()
    keys = sample_keys(samples, fields, layout.requirement_fields)
    dtype = _float_dtype(layout)
    node_counts = [len(sample["positions"]) for sample in samples]
    batch: dict[str, torch.Tensor] = {}
    for key in keys:
        tensors = [_as_tensor(sample[key], fields[key], dtype) for sample in samples]
        if key == "edge_index":
            offset, shifted = 0, []
            for tensor, count in zip(tensors, node_counts, strict=True):
                shifted.append(tensor + offset)
                offset += count
            batch[key] = torch.cat(shifted, dim=1)
        else:
            batch[key] = _join(tensors, fields[key])
    counts = torch.tensor(node_counts, dtype=torch.int64, device=_HOST)
    graph_ids = torch.arange(len(samples), device=_HOST)
    batch["batch"] = torch.repeat_interleave(graph_ids, counts)
    batch["ptr"] = torch.tensor(
        [0, *np.cumsum(node_counts).tolist()], dtype=torch.int64, device=_HOST
    )
    n_edges = int(batch["edge_index"].shape[1]) if "edge_index" in batch else 0
    info = GraphInfo(
        num_graphs=len(samples),
        num_nodes=sum(node_counts),
        num_edges=n_edges,
        structure_sizes=tuple(node_counts),
    )
    if check:
        check_layout(batch, layout, info)
    if validate:
        check_batch_invariants(batch, info)
    return _to(batch, device), info


def collate_targets(
    samples: Sequence[Mapping[str, Any]],
    layout: GraphLayout,
    *,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    """Batch the targets of the same structures, in the same order, floats in
    the layout's floating dtype.

    Raises:
        ValueError: as :func:`mace_core.graph.collate_targets` does.
    """
    fields = layout.target_fields()
    keys = sample_keys(samples, fields)
    dtype = _float_dtype(layout)
    batch = {
        key: _join(
            [_as_tensor(sample[key], fields[key], dtype) for sample in samples],
            fields[key],
        )
        for key in keys
    }
    return _to(batch, device)


def build_batch(
    configurations: Sequence[Configuration],
    layout: GraphLayout,
    *,
    neighbor_backend: NeighborListBackend | ResolvedNeighborProvider,
    device: torch.device | str | None = None,
    check: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], GraphInfo]:
    """Parsed structures to one batched graph dict, its targets and its info.

    ``neighbor_backend`` searches every structure at the layout's cutoff. The
    caller resolves it once, with
    :func:`~mace_torch.neighbors.resolve_neighbor_backend` from its
    ``neighbor_list`` section, or as a device provider with
    :func:`~mace_torch.neighbors.resolve_neighbor_provider`, and passes the
    same object to every batch. A device provider searches on its own device,
    which is where the batch goes. ``check`` is :func:`collate`'s: a caller
    that pads next turns it off.

    Raises:
        SampleError: as :func:`~mace_core.graph.graph_sample` does, or naming
            the structure the neighbour search refuses.
        ValueError: as :func:`collate` does, or for a ``device`` other than
            the provider's.
    """
    if isinstance(neighbor_backend, ResolvedNeighborProvider):
        return _build_on_device(configurations, layout, neighbor_backend, device, check)
    pairs = []
    for index, configuration in enumerate(configurations):
        source = f"batch position {index}"
        neighbors = _search(configuration, source, layout, neighbor_backend)
        pairs.append(graph_sample(configuration, neighbors, layout, source=source))
    graph, info = collate(
        [graph for graph, _ in pairs], layout, device=device, check=check
    )
    targets = collate_targets([targets for _, targets in pairs], layout, device=device)
    return graph, targets, info


def _build_on_device(
    configurations: Sequence[Configuration],
    layout: GraphLayout,
    provider: ResolvedNeighborProvider,
    device: torch.device | str | None,
    check: bool,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], GraphInfo]:
    if device is not None:
        requested = torch.device(device)
        if requested.type != provider.device.type or (
            requested.index is not None and requested.index != provider.device.index
        ):
            raise ValueError(
                f"batch device {requested} differs from provider device "
                f"{provider.device}."
            )
    geometries = [
        search_geometry(c.positions, layout.cutoff, c.pbc, c.cell)
        for c in configurations
    ]
    points = [
        torch.tensor(c.positions, dtype=torch.float64, device=provider.device)
        for c in configurations
    ]
    neighborhoods = provider.search_batch(points, layout.cutoff, geometries)
    pairs = [
        graph_sample(configuration, None, layout, source=f"batch position {index}")
        for index, configuration in enumerate(configurations)
    ]
    graph, info = collate(
        [graph for graph, _ in pairs], layout, device=provider.device, check=False
    )
    graph, info = join_neighborhoods(graph, info, neighborhoods, layout)
    if check:
        check_layout(graph, layout, info)
    targets = collate_targets(
        [targets for _, targets in pairs], layout, device=provider.device
    )
    return graph, targets, info


def join_neighborhoods(
    graph: Mapping[str, torch.Tensor],
    info: GraphInfo,
    neighborhoods: Sequence[NeighborList[torch.Tensor]],
    layout: GraphLayout,
) -> tuple[dict[str, torch.Tensor], GraphInfo]:
    """Join device-resident neighbour lists to a collated batch without edges.

    The node offsets come from ``info``'s structure sizes, so no edge tensor
    is read back to the host. Every list must have been searched at the
    layout's cutoff, and every structure is a real one: join before padding.

    Raises:
        ValueError: if the batch has edges or is padded already, the lists do
            not match its structures one to one, or a list is malformed, on
            another device, or searched at another cutoff.
    """
    if EDGE_KEYS & graph.keys() or info.padding is not None:
        raise ValueError(
            "join_neighborhoods needs an unpadded batch without edges; join "
            "before padding."
        )
    if len(neighborhoods) != info.num_graphs:
        raise ValueError(
            f"{len(neighborhoods)} neighbour lists for {info.num_graphs} structures."
        )
    positions = graph["positions"]
    float_dtype = _float_dtype(layout)
    shifted, shifts, unit_shifts = [], [], []
    offset = 0
    for index, (neighbors, count) in enumerate(
        zip(neighborhoods, info.structure_sizes, strict=True)
    ):
        edges = neighbors.edge_index
        if (
            edges.device != positions.device
            or edges.dtype != torch.int64
            or edges.ndim != 2
            or edges.shape[0] != 2
        ):
            raise ValueError(
                f"neighbour list {index}: edge_index must be [2, n_edges] int64 "
                f"on the graph's device."
            )
        if float(neighbors.cutoff) != layout.cutoff:
            raise ValueError(
                f"neighbour list {index} was searched at cutoff "
                f"{neighbors.cutoff} A; the layout's cutoff is {layout.cutoff} A."
            )
        for key in ("shifts", "unit_shifts"):
            value = getattr(neighbors, key)
            if value.device != positions.device or value.shape != (edges.shape[1], 3):
                raise ValueError(
                    f"neighbour list {index}: {key} must be [n_edges, 3] on the "
                    f"graph's device."
                )
        shifted.append(edges + offset)
        shifts.append(neighbors.shifts.to(float_dtype))
        unit_shifts.append(neighbors.unit_shifts.to(float_dtype))
        offset += count
    edge_index = torch.cat(shifted, dim=1)
    joined = {
        **graph,
        "edge_index": edge_index,
        "shifts": torch.cat(shifts),
        "unit_shifts": torch.cat(unit_shifts),
    }
    return joined, dataclasses.replace(info, num_edges=int(edge_index.shape[1]))


def _search(
    configuration: Configuration,
    source: str,
    layout: GraphLayout,
    backend: NeighborListBackend,
) -> NeighborList:
    try:
        return get_neighborhood(
            configuration.positions,
            layout.cutoff,
            pbc=configuration.pbc,
            cell=configuration.cell,
            backend=backend,
        )
    except ValueError as error:
        raise SampleError(f"the structure from {source}: {error}") from None
