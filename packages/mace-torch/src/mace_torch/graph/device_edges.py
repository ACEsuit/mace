"""Joining the edges of a device search into a batch built without them.

A caller with a torch neighbour-list provider builds its samples with
``graph_sample(config, None, layout)``, collates and pads the host part
without edges (``pad_batch`` reserves the padding atom the padding edges loop
on), builds the requirements that do not read edges in the worker, transfers
the batch, and then calls :func:`join_device_edges`. The real edges come
first and the padding edges after them, as the rows ``padding_sample`` would
write: self loops on the last padding atom, ``unit_shifts = (1, 0, 0)``. The
cell is not touched, so the graph keeps the parsed cell whatever provider
searched.

The real edge count is known only after the search, in one of two modes:

* **Scalar read.** The provider returns tensors of the real size, so the count
  is their shape, and the padding edges are sized from it under the padding
  policy. Every provider supports it, and under ``NoPadding`` it is the only
  mode.
* **Edge budget.** A provider declaring ``edge_budget`` writes into
  ``edges_budget`` rows and returns the count and an overflow flag on its
  device. They are copied to the host without blocking and read by
  :meth:`EdgeJoin.resolve`, which the caller calls before it uses the step's
  outputs. Nothing is read synchronously in between, so in steady state the
  search is capturable in a CUDA graph.

Both modes give the batch host edges give under the same budgets, provided
the host batch has a padding atom too. An edgeless batch always reserves one
under ``AutoPadding``, and under ``FixedPadding`` whenever ``edges_budget`` is
positive, because its padding edges are only counted after the search; a host
batch whose real edges fill the budget exactly has none.

The provider's lists are checked as cheaply as the host path checks a search:
shapes, dtypes, device and the recorded cutoff, all read without touching a
value. Their values are the conformance harness's to check.
"""

from __future__ import annotations

import dataclasses
import itertools
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from mace_core.graph import (
    AutoPadding,
    FixedPadding,
    GraphInfo,
    GraphLayout,
    NoPadding,
    PaddingOverflowError,
    check_layout,
    padded_edge_count,
)
from mace_core.graph.padding import padding_atom, padding_length
from mace_core.neighbors import NeighborList, SearchGeometry

from mace_torch.neighbors.protocols import (
    BatchedTorchNeighborListBackend,
    BudgetedNeighborList,
    BudgetedNeighborListBackend,
)

if TYPE_CHECKING:
    from mace_torch.neighbors.providers import NeighborProvider

__all__ = ["EdgeBudgetExceededError", "EdgeJoin", "join_device_edges"]

#: Where the scalar-read mode keeps its count: on the host, whatever device a
#: process sets as its default.
_HOST = torch.device("cpu")

logger = logging.getLogger(__name__)


class EdgeBudgetExceededError(PaddingOverflowError):
    """The edges of a batch did not fit the budget a provider wrote into, and
    the policy grows: redo the step with :attr:`edges_budget`.

    Attributes:
        n_edges: The real edges of the batch.
        edges_budget: The grown budget to search into.
    """

    def __init__(self, n_edges: int, edges_budget: int, old_budget: int) -> None:
        super().__init__(
            f"the batch has {n_edges} edges, over the budget of {old_budget} it "
            f"was searched into; redo the step at {edges_budget}."
        )
        self.n_edges = n_edges
        self.edges_budget = edges_budget


@dataclass(frozen=True)
class EdgeJoin:
    """The real edge count of a joined batch, read when the caller needs it.

    Attributes:
        info: The batch's info with every size but ``n_real_edges``, which
            :meth:`resolve` sets.
        policy: The padding policy.
        edges_budget: The edge rows of the batch.
        count: The real edge count, a host tensor once copied.
        overflow: Whether the edges overflowed the budget, likewise.
        event: The CUDA event the copies were recorded on, or ``None``.
    """

    info: GraphInfo
    policy: NoPadding | FixedPadding | AutoPadding
    edges_budget: int
    count: torch.Tensor
    overflow: torch.Tensor
    event: Any = None

    def resolve(self) -> GraphInfo:
        """The batch's ``GraphInfo``, its real edge count set. Read before the
        step's outputs are used.

        Raises:
            PaddingOverflowError: naming the edges, on overflow under a fixed
                policy with ``on_overflow="error"``.
            EdgeBudgetExceededError: on overflow otherwise, with the grown
                budget to redo the step at.
        """
        if self.event is not None:
            self.event.synchronize()
        n_edges = int(self.count)
        if bool(self.overflow):
            raise EdgeBudgetExceededError(
                n_edges, padded_edge_count(self.policy, n_edges), self.edges_budget
            )
        padding = self.info.padding
        assert padding is not None
        return dataclasses.replace(
            self.info, padding=dataclasses.replace(padding, n_real_edges=n_edges)
        )


def _offsets(info: GraphInfo, n_graphs: int) -> list[int]:
    return list(itertools.accumulate(info.structure_sizes[:n_graphs], initial=0))


def join_device_edges(
    graph: Mapping[str, torch.Tensor],
    info: GraphInfo,
    layout: GraphLayout,
    policy: NoPadding | FixedPadding | AutoPadding,
    provider: NeighborProvider,
    geometries: Sequence[SearchGeometry],
    *,
    edges_budget: int | None = None,
) -> tuple[dict[str, torch.Tensor], EdgeJoin]:
    """``graph`` with the edges of a device search joined, and their count.

    Args:
        graph: A padded batch without edge keys, on the provider's device.
            Not modified.
        info: Its ``GraphInfo``, as ``pad_batch`` returned it.
        layout: What the run batches; its cutoff is searched.
        policy: The padding policy the batch was padded under.
        provider: A resolved torch provider.
        geometries: One per real structure, computed on the host from its
            positions, pbc and cell.
        edges_budget: The rows to search into, for a provider declaring
            ``edge_budget``; ``None`` reads the count from the result.

    Returns:
        The batch with its edges, checked against the layout, and the
        :class:`EdgeJoin` whose ``resolve`` gives the final ``GraphInfo``. In
        the scalar-read mode it reads nothing more.

    Raises:
        ValueError: for a batch that has edges or is not padded, a provider
            that is not a torch one, a geometry count that is not the real
            structures', a budget the provider does not write into or one
            under ``NoPadding``, or padding edges without a padding atom.
        PaddingOverflowError: in the scalar-read mode, for edges over a fixed
            budget under ``on_overflow="error"``.
    """
    padding = info.padding
    if "edge_index" in graph or padding is None:
        raise ValueError(
            "join_device_edges takes a batch padded with pad_batch and built "
            "without edges, from graph_sample(config, None, layout)."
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
    offsets = _offsets(info, padding.n_real_graphs)
    if edges_budget is None:
        return _join_scalar(graph, info, layout, policy, provider, geometries, offsets)
    return _join_budgeted(
        graph, info, layout, policy, provider, geometries, offsets, edges_budget
    )


def _padding_node(info: GraphInfo, n_padding_edges: int) -> int:
    atom = padding_atom(info)
    if atom is None and n_padding_edges:
        raise ValueError(
            f"{n_padding_edges} padding edges and no padding atom to loop on. Pad "
            f"the batch with pad_batch, which reserves one for a batch without "
            f"edges."
        )
    return 0 if atom is None else atom


def _check_list(
    neighbors: Any, n_atoms: int, cutoff: float, device: torch.device, where: str
) -> None:
    """Shapes, dtypes, device and recorded cutoff of a provider's list, read
    without a host read."""
    if not isinstance(neighbors, NeighborList):
        raise ValueError(
            f"{where} returned {type(neighbors).__name__}, not a NeighborList."
        )
    if float(neighbors.cutoff) != cutoff:
        raise ValueError(
            f"{where} returned a list searched at cutoff {neighbors.cutoff} Å; the "
            f"model's cutoff is {cutoff} Å."
        )
    edge_index = neighbors.edge_index
    n_edges = edge_index.shape[-1] if isinstance(edge_index, torch.Tensor) else -1
    for key, dtype, shape in (
        ("edge_index", torch.int64, (2, n_edges)),
        ("unit_shifts", torch.int64, (n_edges, 3)),
        ("shifts", torch.float64, (n_edges, 3)),
    ):
        value = getattr(neighbors, key)
        if (
            not isinstance(value, torch.Tensor)
            or value.device != device
            or value.dtype != dtype
            or tuple(value.shape) != shape
        ):
            raise ValueError(
                f"{where} returned {key} as {getattr(value, 'dtype', type(value))} "
                f"of shape {tuple(getattr(value, 'shape', ()))}; a torch provider "
                f"returns {dtype} of shape {list(shape)} on {device}."
            )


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
    for index, (neighbors, piece) in enumerate(zip(found, slices, strict=True)):
        where = f"the neighbour-list provider {provider.name!r}, on structure {index},"
        _check_list(neighbors, len(piece), cutoff, positions.device, where)
    return found


def _join_scalar(
    graph: Mapping[str, torch.Tensor],
    info: GraphInfo,
    layout: GraphLayout,
    policy: NoPadding | FixedPadding | AutoPadding,
    provider: NeighborProvider,
    geometries: Sequence[SearchGeometry],
    offsets: Sequence[int],
) -> tuple[dict[str, torch.Tensor], EdgeJoin]:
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
    shifts = torch.cat(
        [n.shifts for n in found] or [positions.new_zeros((0, 3), dtype=torch.float64)]
    )
    n_real = int(edge_index.shape[1])
    budget = padded_edge_count(policy, n_real)
    if isinstance(policy, FixedPadding) and budget > policy.edges_budget:
        logger.warning(
            "the batch has %d edges, over its budget of %d; batching it at %d, "
            "which recompiles a compiled model once",
            n_real,
            policy.edges_budget,
            budget,
        )
    n_padding = budget - n_real
    node = _padding_node(info, n_padding)
    padding_edges = torch.full(
        (2, n_padding), node, dtype=torch.int64, device=positions.device
    )
    padding_units = torch.zeros(
        (n_padding, 3), dtype=torch.int64, device=positions.device
    )
    padding_units[:, 0] = 1
    joined = _with_edges(
        graph,
        torch.cat((edge_index, padding_edges), dim=1),
        torch.cat((unit_shifts, padding_units)),
        torch.cat(
            (shifts, padding_units.to(torch.float64) * padding_length(layout.cutoff))
        ),
    )
    padding = info.padding
    assert padding is not None
    joined_info = dataclasses.replace(
        info,
        num_edges=budget,
        padding=dataclasses.replace(padding, n_real_edges=n_real),
    )
    check_layout(joined, layout, joined_info)
    count = torch.tensor(n_real, device=_HOST)
    overflow = torch.tensor(False, device=_HOST)
    return joined, EdgeJoin(joined_info, policy, budget, count, overflow)


def _join_budgeted(
    graph: Mapping[str, torch.Tensor],
    info: GraphInfo,
    layout: GraphLayout,
    policy: NoPadding | FixedPadding | AutoPadding,
    provider: NeighborProvider,
    geometries: Sequence[SearchGeometry],
    offsets: Sequence[int],
    edges_budget: int,
) -> tuple[dict[str, torch.Tensor], EdgeJoin]:
    if not provider.capabilities.edge_budget or not isinstance(
        provider.backend, BudgetedNeighborListBackend
    ):
        raise ValueError(
            f"the neighbour-list provider {provider.name!r} does not write into an "
            f"edge budget; join its edges with edges_budget=None."
        )
    if isinstance(policy, NoPadding):
        raise ValueError(
            "an edge budget pads the edges, and the policy is NoPadding; join "
            "with edges_budget=None."
        )
    if isinstance(policy, FixedPadding) and edges_budget < policy.edges_budget:
        raise ValueError(
            f"an edge budget of {edges_budget} under a fixed budget of "
            f"{policy.edges_budget} edges; search into the fixed budget, or a "
            f"budget an overflow grew."
        )
    positions = graph["positions"]
    node = _padding_node(info, edges_budget)
    written = provider.backend.search_into(
        positions.to(torch.float64),
        layout.cutoff,
        geometries,
        offsets,
        edges_budget,
        node,
        padding_length(layout.cutoff),
    )
    if not isinstance(written, BudgetedNeighborList):
        raise ValueError(
            f"the neighbour-list provider {provider.name!r} returned "
            f"{type(written).__name__} from search_into, not a BudgetedNeighborList."
        )
    _check_budgeted(written, edges_budget, positions.device, provider.name)
    joined = _with_edges(graph, written.edge_index, written.unit_shifts, written.shifts)
    pending = dataclasses.replace(info, num_edges=edges_budget)
    check_layout(joined, layout, pending)
    count, overflow, event = written.n_edges, written.overflow, None
    if positions.device.type == "cuda":
        count = torch.empty((), dtype=torch.int64, pin_memory=True)
        overflow = torch.empty((), dtype=torch.bool, pin_memory=True)
        count.copy_(written.n_edges, non_blocking=True)
        overflow.copy_(written.overflow, non_blocking=True)
        event = torch.cuda.Event()
        event.record()
    return joined, EdgeJoin(pending, policy, edges_budget, count, overflow, event)


def _check_budgeted(
    written: BudgetedNeighborList, budget: int, device: torch.device, name: str
) -> None:
    """Shapes, dtypes and device of what ``search_into`` wrote, read without
    a host read."""
    for key, dtype, shape in (
        ("edge_index", torch.int64, (2, budget)),
        ("unit_shifts", torch.int64, (budget, 3)),
        ("shifts", torch.float64, (budget, 3)),
        ("n_edges", torch.int64, ()),
        ("overflow", torch.bool, ()),
    ):
        value = getattr(written, key)
        if (
            not isinstance(value, torch.Tensor)
            or value.device != device
            or value.dtype != dtype
            or tuple(value.shape) != shape
        ):
            raise ValueError(
                f"the neighbour-list provider {name!r} wrote {key} as "
                f"{getattr(value, 'dtype', type(value))} of shape "
                f"{tuple(getattr(value, 'shape', ()))} on "
                f"{getattr(value, 'device', None)}; search_into writes {dtype} of "
                f"shape {list(shape)} on {device}."
            )


def _with_edges(
    graph: Mapping[str, torch.Tensor],
    edge_index: torch.Tensor,
    unit_shifts: torch.Tensor,
    shifts: torch.Tensor,
) -> dict[str, torch.Tensor]:
    dtype = graph["positions"].dtype
    return {
        **graph,
        "edge_index": edge_index.to(torch.int64),
        "unit_shifts": unit_shifts.to(dtype),
        "shifts": shifts.to(dtype),
    }
