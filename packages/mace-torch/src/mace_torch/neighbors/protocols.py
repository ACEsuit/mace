"""The protocols of ``mace.neighbor_backends.torch`` providers, and the check
of what they return.

Every provider implements :class:`TorchNeighborListBackend`. The other two are
optional: :class:`BatchedTorchNeighborListBackend` for a provider that searches
several structures in one call (a stateful provider, which holds one system,
offers none), and :class:`BudgetedNeighborListBackend` for one declaring
``edge_budget``. Callers test for them with ``isinstance``.

:func:`check_neighbor_tensors` checks a provider's list the way the device join
and the conformance harness both need: shapes, dtypes, device and the recorded
cutoff, none of which reads a value.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import torch
from mace_core.neighbors import NeighborList, SearchGeometry

__all__ = [
    "BatchedTorchNeighborListBackend",
    "BudgetedNeighborList",
    "BudgetedNeighborListBackend",
    "TorchNeighborListBackend",
    "check_neighbor_tensors",
    "check_tensors",
    "on_device",
]


@runtime_checkable
class TorchNeighborListBackend(Protocol):
    """A provider of ``mace.neighbor_backends.torch``."""

    def search(
        self, positions: torch.Tensor, cutoff: float, geometry: SearchGeometry
    ) -> NeighborList[torch.Tensor]:
        """The edges of one structure, as tensors on the device of
        ``positions``.

        Args:
            positions: ``[n_atoms, 3]`` float64 positions, Angstrom.
            cutoff: Strict bound on float64 squared lengths, as
                :meth:`mace_core.neighbors.NeighborListBackend.search` states.
            geometry: The periodicity and a search box computed on the
                host. Its ``search_positions`` are host arrays: ``positions``
                may lie outside ``search_cell``, so a provider that bins
                atoms in the box first moves them as ``search_positions``
                are moved.

        Returns:
            Its edges, without the zero-shift self pair, in an order of the
            provider's own unless it declares one: ``edge_index`` and
            ``unit_shifts`` int64, ``shifts`` float64, and the cutoff.
        """
        ...


@runtime_checkable
class BatchedTorchNeighborListBackend(Protocol):
    """A provider that searches several structures in one call."""

    def search_batch(
        self,
        positions: Sequence[torch.Tensor],
        cutoff: float,
        geometries: Sequence[SearchGeometry],
    ) -> Sequence[NeighborList[torch.Tensor]]:
        """One list per structure, each with the edges of ``search`` in the
        same order."""
        ...


@dataclass(frozen=True)
class BudgetedNeighborList:
    """A batch's real edges written into the first rows of a buffer of
    ``edges_budget`` rows. The rows past them are the join's to fill.

    Attributes:
        edge_index: ``[2, edges_budget]`` int64, global node indices.
        unit_shifts: ``[edges_budget, 3]`` int64.
        n_edges: Scalar int64 on the device: the real edges found, which is
            more than the budget on overflow.
        overflow: Scalar bool on the device: whether they did not fit.
    """

    edge_index: torch.Tensor
    unit_shifts: torch.Tensor
    n_edges: torch.Tensor
    overflow: torch.Tensor


@runtime_checkable
class BudgetedNeighborListBackend(Protocol):
    """A provider that declares ``edge_budget``."""

    def search_into(
        self,
        positions: torch.Tensor,
        cutoff: float,
        geometries: Sequence[SearchGeometry],
        structure_offsets: Sequence[int],
        edges_budget: int,
    ) -> BudgetedNeighborList:
        """Search the real structures of a padded batch into a buffer.

        Reads nothing back to the host, so in steady state it is capturable in
        a CUDA graph.

        Args:
            positions: ``[n_nodes, 3]`` the padded batch's positions.
            cutoff: As for ``search``.
            geometries: One per real structure, in order.
            structure_offsets: The first node of each real structure, and the
                end of the last one, ``len(geometries) + 1`` entries.
            edges_budget: The rows to write.
        """
        ...


def on_device(actual: torch.device, requested: torch.device) -> bool:
    """Whether a tensor on ``actual`` is on ``requested``: the same kind, and
    the same index when ``requested`` names one, so ``cuda`` takes ``cuda:0``."""
    return actual.type == requested.type and (
        requested.index is None or actual.index == requested.index
    )


def check_tensors(
    values: Any,
    contract: Sequence[tuple[str, torch.dtype, tuple[int, ...]]],
    device: torch.device,
    where: str,
) -> None:
    """Check each ``(attribute, dtype, shape)`` of ``values`` on ``device``.

    Raises:
        ValueError: naming ``where`` and the first attribute that differs.
    """
    for key, dtype, shape in contract:
        value = getattr(values, key)
        if (
            not isinstance(value, torch.Tensor)
            or not on_device(value.device, device)
            or value.dtype != dtype
            or tuple(value.shape) != shape
        ):
            raise ValueError(
                f"{where} returned {key} as {getattr(value, 'dtype', type(value))} "
                f"of shape {tuple(getattr(value, 'shape', ()))} on "
                f"{getattr(value, 'device', None)}; a torch provider returns "
                f"{dtype} of shape {list(shape)} on {device}."
            )


def check_neighbor_tensors(
    neighbors: Any, cutoff: float, device: torch.device, where: str
) -> None:
    """Check a provider's list: a ``NeighborList`` of int64 ``edge_index`` and
    ``unit_shifts`` and float64 ``shifts`` of matching lengths on ``device``,
    searched at ``cutoff``.

    Raises:
        ValueError: naming ``where`` and what differs.
    """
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
    check_tensors(
        neighbors,
        (
            ("edge_index", torch.int64, (2, n_edges)),
            ("unit_shifts", torch.int64, (n_edges, 3)),
            ("shifts", torch.float64, (n_edges, 3)),
        ),
        device,
        where,
    )
