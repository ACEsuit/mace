"""Neighbour-list providers of the framework-free group.

A stateful host provider that reuses a search while atoms move less than half
its skin is registered through an entry point pointing back at this module,
and every provider of the group, that one included, must pass the conformance
harness.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pytest
from mace_core.neighbors import (
    AllPairsBackend,
    available_neighbor_backends,
    get_neighborhood,
)
from mace_core.neighbors.conformance import check_neighbor_backend


def _all_pairs(positions: np.ndarray, cutoff: float, geometry):
    edge_index, unit_shifts = AllPairsBackend().search(positions, cutoff, geometry)
    keep = ~((edge_index[0] == edge_index[1]) & ~unit_shifts.any(axis=1))
    return edge_index[:, keep], unit_shifts[keep]


class VerletPairs:
    """A stateful host provider: it searches at ``cutoff + skin`` and reuses
    the candidates while the same structure has no atom moved half the skin
    since, by Euclidean distance. It searches one structure per call."""

    skin: ClassVar[float] = 0.3

    def __init__(self):
        self._key, self._origin, self._candidates = None, None, None

    def search(self, positions, cutoff, geometry):
        key = (len(positions), cutoff, geometry.pbc, geometry.search_cell.tobytes())
        if (
            self._key != key
            or self._origin is None
            or self._candidates is None
            or np.linalg.norm(positions - self._origin, axis=1).max() >= self.skin / 2
        ):
            self._key, self._origin = key, positions.copy()
            self._candidates = _all_pairs(positions, cutoff + self.skin, geometry)
        edge_index, unit_shifts = self._candidates
        vectors = (
            positions[edge_index[1]]
            - positions[edge_index[0]]
            + unit_shifts @ geometry.search_cell
        )
        keep = np.sum(vectors * vectors, axis=1) < cutoff * cutoff
        return edge_index[:, keep], unit_shifts[keep]


ENTRY_POINTS = {
    "mace.neighbor_backends": [f"test_verlet_pairs = {__name__}:VerletPairs"],
}


@pytest.fixture(autouse=True)
def _registered(install_distribution):
    install_distribution("test_providers", ENTRY_POINTS)


def test_the_verlet_provider_searches_again_once_an_atom_moves_half_its_skin():
    """Each atom moves 0.125 Angstrom along every axis: 0.217 Angstrom, past
    half the skin while no component is. The pair closes from beyond the
    candidate radius to inside the cutoff, in a cell that stays the same."""
    cutoff, cell, pbc = 3.0, np.eye(3) * 20.0, (True, True, True)
    diagonal = np.ones(3) / np.sqrt(3)
    start = np.array([[5.0, 5.0, 5.0], [5.0, 5.0, 5.0] + (cutoff + 0.35) * diagonal])
    moved = start + np.array([[0.125] * 3, [-0.125] * 3])
    verlet = VerletPairs()
    before = get_neighborhood(start, cutoff, pbc, cell, backend=verlet)
    assert before.edge_index.size == 0
    found = get_neighborhood(moved, cutoff, pbc, cell, backend=verlet)
    assert found.edge_index.tolist() == [[0, 1], [1, 0]]


def test_every_framework_free_provider_passes_conformance():
    names = [found.name for found in available_neighbor_backends() if found.loaded]
    assert {"all_pairs", "vesin", "test_verlet_pairs"} <= set(names)
    for name in names:
        check_neighbor_backend(name)
