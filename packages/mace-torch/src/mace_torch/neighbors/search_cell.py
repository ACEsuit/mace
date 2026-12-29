"""The move into the search cell, shared by the device neighbour-list providers."""

from __future__ import annotations

import torch
from mace_core.neighbors.geometry import SearchGeometry

__all__ = ["move_into_search_cell"]


def move_into_search_cell(
    positions: torch.Tensor, geometry: SearchGeometry
) -> torch.Tensor:
    """Rigidly move ``positions`` into ``geometry.search_cell``, staying on
    ``positions.device`` in float64: the translation that takes the first atom to
    its place in ``geometry.search_positions``."""
    shifted = positions.detach().to(dtype=torch.float64)
    if shifted.shape[0] == 0 or all(geometry.pbc):
        return shifted.contiguous()
    first = torch.tensor(geometry.search_positions[0], device=shifted.device)
    return (shifted + (first - shifted[0])).contiguous()
