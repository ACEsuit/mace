"""nvalchemi-toolkit-ops neighbour-list provider for torch.

Wraps :func:`nvalchemiops.torch.neighbors.neighbor_list` with explicit cell-list
methods (``"cell_list"`` for single structures and ``"batch_cell_list"`` for
batched search), so that a library upgrade cannot switch the algorithm. Edges
stay on the device of ``positions``. Runs on NVIDIA CUDA GPUs and on the CPU through
Warp; ROCm builds of PyTorch are refused at resolution time.

``nvalchemi`` writes into a fixed per-atom neighbour buffer and raises
:class:`~nvalchemiops.torch.neighbors.NeighborOverflowError` when the buffer is
too small. This provider catches the overflow and retries with the count the
error reports, so a truncated edge list is never returned.

Both :meth:`NvalchemiBackend.search` and :meth:`NvalchemiBackend.search_batch`
read the number of pairs on the host to size their compacted output, so a
search synchronises once or more. The join after it still reads nothing.
"""

from __future__ import annotations

import importlib
import itertools
from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np
import torch
from mace_core.config import ConfigSection
from mace_core.neighbors import (
    NeighborBackendNotAvailableError,
    NeighborListCapabilities,
)
from mace_core.neighbors.geometry import SearchGeometry
from pydantic import Field, StrictInt

from mace_torch.neighbors.search_cell import move_into_search_cell

__all__ = ["NvalchemiBackend", "NvalchemiSettings"]


class NvalchemiSettings(ConfigSection):
    """What the ``nvalchemi`` backend takes from ``neighbor_list.settings``.

    Attributes:
        max_neighbors: Initial per-atom neighbour buffer capacity. ``None`` lets
            ``nvalchemi-toolkit-ops`` estimate it from an assumed density. When
            the buffer is too small, the provider retries automatically with the
            count reported by ``NeighborOverflowError``; setting this avoids the
            second search in a long run.
    """

    max_neighbors: StrictInt | None = Field(default=None, ge=1)


def _canonical_order(
    edge_index: torch.Tensor, unit_shifts: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Order edges deterministically by ``(sender, receiver, s0, s1, s2)`` on
    device so ``search`` and ``search_batch`` always produce identical edge
    orders despite parallel atomic insertion in Warp's cell list."""
    order = torch.arange(edge_index.shape[1], device=edge_index.device)
    for key in (*unit_shifts.T.flip(0), edge_index[1], edge_index[0]):
        order = order[torch.argsort(key[order], stable=True)]
    return edge_index[:, order], unit_shifts[order]


def _import_nvalchemi() -> Any:
    """Import ``nvalchemiops.torch.neighbors`` and reject ROCm torch."""
    if torch.version.hip is not None:
        raise NeighborBackendNotAvailableError(
            "the neighbour-list provider 'nvalchemi' does not support ROCm "
            "builds of PyTorch (nvalchemi-toolkit-ops uses NVIDIA Warp, which "
            "runs on NVIDIA CUDA or CPU only). Use 'matscipy_gpu' built with "
            "HIP (pip install --force-reinstall --no-deps --no-cache-dir "
            "--no-binary matscipy-neighbours matscipy-neighbours "
            "-C cmake.define.ENABLE_HIP=ON) or a host provider such as 'vesin'."
        )
    try:
        nv_neighbors = importlib.import_module("nvalchemiops.torch.neighbors")
    except ImportError as failure:
        raise NeighborBackendNotAvailableError(
            "the neighbour-list provider 'nvalchemi' requires "
            "'nvalchemi-toolkit-ops', which is not installed. Install it with "
            '`pip install "mace-torch-v1[nvalchemi]"` (or '
            "`pip install nvalchemi-toolkit-ops`)."
        ) from failure
    return nv_neighbors


# Validate availability when the entry point is loaded so discovery
# (`available_neighbor_backends`) records unavailability rather than crashing
# when building an unavailable provider.
_NV = _import_nvalchemi()


class NvalchemiBackend:
    """Neighbour search through ``nvalchemi-toolkit-ops`` cell lists.

    Supports single-structure :meth:`search` and batched :meth:`search_batch`
    on CPU and NVIDIA CUDA devices. Both methods synchronise with the host to
    read pair counts when compacting the neighbour matrix into COO edge lists.

    Args:
        settings: Validated settings; the defaults when ``None``.
    """

    settings_section: ClassVar[type[NvalchemiSettings]] = NvalchemiSettings
    capabilities: ClassVar[NeighborListCapabilities] = NeighborListCapabilities(
        devices=frozenset({"cpu", "cuda"}),
    )

    def __init__(self, settings: NvalchemiSettings | None = None) -> None:
        self.settings = settings or NvalchemiSettings()

    @torch.no_grad()
    def search(
        self, positions: torch.Tensor, cutoff: float, geometry: SearchGeometry
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Find all directed pairs with float64 squared distance ``< cutoff**2``.

        Synchronises with the host when compacting the neighbour matrix to a
        COO edge list. Returned tensors are caller-owned ``int64`` tensors on
        ``positions.device``.
        """
        device = positions.device
        shifted = move_into_search_cell(positions, geometry)
        nl, _ptr, shifts = self._call_with_overflow_retry(
            shifted,
            cutoff,
            cell=torch.tensor(geometry.search_cell, device=device),
            pbc=torch.tensor(geometry.pbc, device=device),
            method="cell_list",
        )
        return _canonical_order(nl.to(torch.int64), shifts.to(torch.int64))

    @torch.no_grad()
    def search_batch(
        self,
        positions: Sequence[torch.Tensor],
        cutoff: float,
        geometries: Sequence[SearchGeometry],
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Search several structures in one ``batch_cell_list`` call.

        Returns per-structure ``(edge_index, unit_shifts)`` in the same order
        as :meth:`search`. Synchronises with the host to read pair counts and
        split the batched edge list per structure.
        """
        if not positions:
            return []
        device = positions[0].device
        counts = [int(p.shape[0]) for p in positions]
        cat_pos = torch.cat(
            [
                move_into_search_cell(p, g)
                for p, g in zip(positions, geometries, strict=True)
            ]
        )
        cells = torch.tensor(
            np.stack([g.search_cell for g in geometries]), device=device
        )
        pbcs = torch.tensor([g.pbc for g in geometries], device=device)
        offsets = list(itertools.accumulate(counts, initial=0))
        batch_ptr = torch.tensor(offsets, dtype=torch.int32, device=device)
        batch_idx = torch.repeat_interleave(
            torch.arange(len(counts), dtype=torch.int32, device=device),
            torch.tensor(counts, dtype=torch.int32, device=device),
        )
        nl, ptr, shifts = self._call_with_overflow_retry(
            cat_pos,
            cutoff,
            cell=cells,
            pbc=pbcs,
            method="batch_cell_list",
            batch_idx=batch_idx,
            batch_ptr=batch_ptr,
        )
        all_edges, all_shifts = _canonical_order(
            nl.to(torch.int64), shifts.to(torch.int64)
        )
        # From atom numbers in the batch back to atom numbers in each structure.
        all_edges = all_edges - batch_ptr[batch_idx[all_edges[0]]]
        cuts = ptr[batch_ptr].tolist()
        return [
            (all_edges[:, start:stop], all_shifts[start:stop])
            for start, stop in itertools.pairwise(cuts)
        ]

    def _call_with_overflow_retry(
        self,
        positions: torch.Tensor,
        cutoff: float,
        *,
        cell: torch.Tensor,
        pbc: torch.Tensor,
        method: str,
        batch_idx: torch.Tensor | None = None,
        batch_ptr: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run ``neighbor_list`` and retry with the reported count on overflow."""
        capacity = self.settings.max_neighbors
        while True:
            try:
                return _NV.neighbor_list(
                    positions,
                    float(cutoff),
                    cell=cell,
                    pbc=pbc,
                    batch_idx=batch_idx,
                    batch_ptr=batch_ptr,
                    max_neighbors=capacity,
                    method=method,
                    return_neighbor_list=True,
                )
            except _NV.NeighborOverflowError as overflow:
                if capacity is not None and overflow.num_neighbors <= capacity:
                    raise
                capacity = overflow.num_neighbors
