"""Graph samples to a batched torch graph dict, with no torch_geometric.

:func:`collate` implements :func:`mace_core.graph.collate` in torch and binds
the layout's floating dtype: every floating array takes it, indices stay
``int64`` and flags ``bool``. ``ptr``, ``batch`` and ``shifts`` are bit for bit
what the frozen legacy collater produces on the same structures, and ``cell``
is the parsed cells stacked as ``[n_graphs, 3, 3]`` rather than concatenated as
``[3 * n_graphs, 3]``. The sizes come back beside the dict, in a
:class:`~mace_core.graph.GraphInfo`.

:func:`collate_targets` batches the targets of the same structures, and
:func:`build_batch` is the whole path from parsed structures.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from mace_core.data.configuration import Configuration
from mace_core.graph import (
    GraphInfo,
    GraphLayout,
    SampleError,
    SearchInputs,
    check_batch_invariants,
    check_layout,
    graph_sample,
)
from mace_core.graph.collate import sample_keys
from mace_core.graph.schema import EDGE_LEVEL, FLOAT, NODE_LEVEL, FieldSpec
from mace_core.graph.validation import host_array
from mace_core.neighbors import (
    NeighborListBackend,
    StructureSearchError,
    get_neighborhoods,
    search_geometry,
)

__all__ = ["build_batch", "collate", "collate_targets"]


def _float_dtype(layout: GraphLayout) -> torch.dtype:
    """The torch dtype the layout's floating fields take."""
    return getattr(torch, layout.float_dtype)


#: Where a batch is assembled and checked, named on every tensor created
#: here so that a process default device set with ``torch.set_default_device``
#: cannot move part of it.
HOST_DEVICE = torch.device("cpu")


#: The torch dtype of each fixed dtype name a field can declare.
_FIXED_DTYPES = {"int64": torch.int64, "bool": torch.bool}


def as_tensor(
    value: Any,
    spec: FieldSpec,
    float_dtype: torch.dtype,
    device: torch.device = HOST_DEVICE,
) -> torch.Tensor:
    """A tensor on ``device`` in the dtype ``spec`` declares, as the numpy
    reference casts it. A value that is not a tensor goes through numpy first,
    so a Python float is read as float64, never at the process default dtype.
    Collation builds on the host; requirement fields go to the batch's device.

    The value is cast on the host whichever way it crosses, before moving to a
    device and after coming from one: a device without float64, such as MPS,
    can neither take a float64 array nor cast to one.
    """
    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(np.asarray(value), device=HOST_DEVICE)
    dtype = float_dtype if spec.dtype == FLOAT else _FIXED_DTYPES[spec.dtype]
    if device.type == "cpu":
        return value.to(device=device).to(dtype=dtype)
    return value.to(dtype=dtype).to(device=device)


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
    keys = sample_keys(samples, fields, layout.requirement_fields())
    dtype = _float_dtype(layout)
    node_counts = [len(sample["positions"]) for sample in samples]
    batch: dict[str, torch.Tensor] = {}
    for key in keys:
        tensors = [as_tensor(sample[key], fields[key], dtype) for sample in samples]
        if key == "edge_index":
            offset, shifted = 0, []
            for tensor, count in zip(tensors, node_counts, strict=True):
                shifted.append(tensor + offset)
                offset += count
            batch[key] = torch.cat(shifted, dim=1)
        else:
            batch[key] = _join(tensors, fields[key])
    counts = torch.tensor(node_counts, dtype=torch.int64, device=HOST_DEVICE)
    graph_ids = torch.arange(len(samples), device=HOST_DEVICE)
    batch["batch"] = torch.repeat_interleave(graph_ids, counts)
    batch["ptr"] = torch.tensor(
        [0, *np.cumsum(node_counts).tolist()], dtype=torch.int64, device=HOST_DEVICE
    )
    with_edges = "edge_index" in batch
    info = GraphInfo(
        num_graphs=len(samples),
        num_nodes=sum(node_counts),
        num_edges=int(batch["edge_index"].shape[1]) if with_edges else 0,
        structure_sizes=tuple(node_counts),
        search=None if with_edges else _search_inputs(samples, layout.cutoff),
    )
    if check:
        check_layout(batch, layout, info)
    if validate:
        check_batch_invariants(batch, info)
    return _to(batch, device), info


def _search_inputs(samples: Sequence[Mapping[str, Any]], cutoff: float) -> SearchInputs:
    """The float64 positions, cells and search geometries of samples built
    without edges, read from the samples, which hold them in float64."""
    positions = [np.array(host_array(s["positions"]), np.float64) for s in samples]
    cells = [np.array(host_array(s["cell"]), np.float64) for s in samples]
    geometries = tuple(
        search_geometry(p, cutoff, tuple(bool(f) for f in host_array(s["pbc"])), c)
        for p, c, s in zip(positions, cells, samples, strict=True)
    )
    joined = np.concatenate(positions or [np.zeros((0, 3))])
    stacked = np.stack(cells) if cells else np.zeros((0, 3, 3))
    for array in (joined, stacked):
        array.setflags(write=False)
    return SearchInputs(positions=joined, cells=stacked, geometries=geometries)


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
            [as_tensor(sample[key], fields[key], dtype) for sample in samples],
            fields[key],
        )
        for key in keys
    }
    return _to(batch, device)


def build_batch(
    configurations: Sequence[Configuration],
    layout: GraphLayout,
    *,
    neighbor_backend: NeighborListBackend,
    device: torch.device | str | None = None,
    check: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], GraphInfo]:
    """Parsed structures to one batched graph dict, its targets and its info.

    ``neighbor_backend`` searches every structure at the layout's cutoff, in
    one ``search_batch`` call when it has one. Each structure's sample is built
    from its neighbour list as the search yields it, so a backend searching one
    structure per call holds one list at a time. The caller resolves it once, with
    :func:`~mace_torch.neighbors.resolve_neighbor_provider` from its
    ``neighbor_list`` section, and passes the same host provider to every
    batch; a provider whose edges stay on its device goes through
    :func:`~mace_torch.graph.join_device_edges` instead.
    ``check`` is :func:`collate`'s: a caller that pads next turns it off.

    Raises:
        SampleError: for the first structure that cannot be built, as
            :func:`~mace_core.graph.graph_sample` does or naming the structure
            the neighbour search refuses; for the batch, when a
            ``search_batch`` fails. A backend with ``search_batch`` reads
            every structure before searching, so an invalid input stops the
            batch before any search.
        ValueError: as :func:`collate` does.
    """
    searched = get_neighborhoods(
        [(c.positions, c.pbc, c.cell) for c in configurations],
        layout.cutoff,
        backend=neighbor_backend,
    )
    pairs = []
    try:
        for index, (configuration, neighbors) in enumerate(
            zip(configurations, searched, strict=True)
        ):
            source = f"batch position {index}"
            pairs.append(graph_sample(configuration, neighbors, layout, source=source))
    except StructureSearchError as error:
        where = (
            "the batch's neighbour search"
            if error.index is None
            else f"the structure from batch position {error.index}"
        )
        raise SampleError(f"{where}: {error.reason}") from error
    graph, info = collate(
        [graph for graph, _ in pairs], layout, device=device, check=check
    )
    targets = collate_targets([targets for _, targets in pairs], layout, device=device)
    return graph, targets, info
