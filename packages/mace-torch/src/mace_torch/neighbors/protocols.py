"""The protocols of ``mace.neighbor_backends.torch`` providers.

Every provider implements :class:`TorchNeighborListBackend`. The other two are
optional: :class:`BatchedTorchNeighborListBackend` for a provider that searches
several structures in one call (a stateful provider, which holds one system,
offers none), and :class:`BudgetedNeighborListBackend` for one declaring
``edge_budget``. Callers test for them with ``isinstance``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch
from mace_core.neighbors import NeighborList, SearchGeometry

__all__ = [
    "BatchedTorchNeighborListBackend",
    "BudgetedNeighborList",
    "BudgetedNeighborListBackend",
    "TorchNeighborListBackend",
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
            geometry: The periodicity and a search box computed on the host.

        Returns:
            Its edges, without the zero-shift self pair, in an order of the
            provider's own unless it declares one.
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
    """A batch's edges written into a buffer of ``edges_budget`` rows.

    Attributes:
        edge_index: ``[2, edges_budget]`` int64, global node indices; the
            rows past the real edges are padding edges.
        unit_shifts: ``[edges_budget, 3]`` int64.
        shifts: ``[edges_budget, 3]`` float64.
        n_edges: Scalar int64 on the device: the real edges found, which is
            more than the budget on overflow.
        overflow: Scalar bool on the device: whether they did not fit.
    """

    edge_index: torch.Tensor
    unit_shifts: torch.Tensor
    shifts: torch.Tensor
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
        padding_node: int,
        padding_length: float,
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
            padding_node: The node the padding edges loop on.
            padding_length: The x shift of a padding edge, Angstrom; its unit
                shift is ``(1, 0, 0)``.
        """
        ...
