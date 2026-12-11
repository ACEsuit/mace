"""The checks every framework-free neighbour-list provider has to pass.

A provider in another distribution proves itself by calling
:func:`check_neighbor_backend` with its registered name. The reference is the
all-pairs backend, itself checked against an independent brute-force oracle
on the committed fixtures, so passing here means reproducing that oracle's
edge set on :data:`CONFORMANCE_CASES`: a triclinic cell, a cell smaller than
the cutoff, an aperiodic cluster, mixed periodicity with and without a zero
vacuum row, a single periodic axis, a structure with no edges, a unit cube
at ``cutoff = sqrt(2)``, and a molecule, a chain and a slab far from the
origin whose periodic vectors lean along an aperiodic axis.

**A pair at the cutoff** is decided by the reference's float64 comparison of
squared lengths, ``|r|^2 < cutoff^2``, which is also matscipy's and vesin's.
A square-rooted length can round onto the cutoff and drop a pair that is
inside, which the unit-cube case catches: its twelve face diagonals are
exactly ``sqrt(2)`` long in real arithmetic and inside in float64. A provider
that computes distances otherwise is responsible for meeting this rule, and
none calls another to break a tie.

Edges are compared as sets of integer ``(sender, receiver, n0, n1, n2)``
rows, since a provider's order is its own unless it declares one.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from mace_core.neighbors.all_pairs import AllPairsBackend
from mace_core.neighbors.backends import (
    BatchedNeighborListBackend,
    get_neighbor_backend,
)
from mace_core.neighbors.capabilities import neighbor_capabilities
from mace_core.neighbors.neighborhood import get_neighborhood, get_neighborhoods

__all__ = [
    "CONFORMANCE_CASES",
    "canonical_edges",
    "check_neighbor_backend",
    "check_neighbor_search",
    "displaced_positions",
]


def _cluster(n_atoms: int, spread: float, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(0.0, spread, size=(n_atoms, 3))


_TRICLINIC = np.array([[3.1, 0.2, 0.1], [0.9, 2.8, -0.2], [0.4, -0.3, 3.3]])

#: ``(positions, cutoff, pbc, cell)`` per case, Angstrom.
CONFORMANCE_CASES: Mapping[str, tuple[np.ndarray, float, Any, np.ndarray | None]] = {
    "triclinic": (_cluster(5, 2.5, 1), 3.2, (True, True, True), _TRICLINIC),
    "cell_smaller_than_cutoff": (
        np.zeros((1, 3)),
        3.0,
        (True, True, True),
        np.eye(3) * 1.5,
    ),
    "aperiodic_cluster": (_cluster(8, 1.8, 20260810), 2.0, (False, False, False), None),
    "mixed_pbc_with_vacuum": (
        _cluster(6, 2.0, 2),
        3.5,
        (True, True, False),
        np.array([[3.0, 0.0, 0.0], [1.5, 2.598, 0.0], [0.0, 0.0, 12.0]]),
    ),
    "mixed_pbc_zero_vacuum_row": (
        _cluster(6, 2.0, 3),
        3.5,
        (True, True, False),
        np.array([[3.0, 0.0, 0.0], [1.5, 2.598, 0.0], [0.0, 0.0, 0.0]]),
    ),
    "mixed_pbc_one_axis": (
        _cluster(4, 2.0, 4),
        3.0,
        (True, False, False),
        np.eye(3) * 2.7,
    ),
    "zero_edges": (np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]), 2.0, None, None),
    "unit_cube_at_sqrt_two": (
        np.zeros((1, 3)),
        float(np.sqrt(2)),
        (True, True, True),
        np.eye(3),
    ),
    # Far from the origin and, for the chain and the slab, with periodic
    # vectors that have a component along an aperiodic axis: matscipy < 1.3
    # wrapped these along that axis unless the search moved and tilted the box.
    "displaced_molecule": (
        _cluster(6, 2.0, 5) + np.array([40.0, -25.0, 60.0]),
        2.5,
        None,
        None,
    ),
    "tilted_chain_far_away": (
        _cluster(4, 2.0, 6) + np.array([20.0, -15.0, 30.0]),
        3.0,
        (True, False, False),
        np.array([[2.6, 0.8, 0.6], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    ),
    "tilted_slab_far_away": (
        _cluster(6, 2.0, 7) + np.array([0.0, 0.0, 40.0]),
        3.5,
        (True, True, False),
        np.array([[3.0, 0.0, 0.6], [1.5, 2.598, 0.4], [0.0, 0.0, 0.0]]),
    ),
}


def canonical_edges(edge_index: Any, unit_shifts: Any) -> list[tuple[int, ...]]:
    """The edge set as sorted integer ``(sender, receiver, n0, n1, n2)`` rows."""
    rows = np.concatenate(
        (np.asarray(edge_index).T, np.asarray(unit_shifts).astype(np.int64)), axis=1
    )
    return sorted(map(tuple, rows.astype(np.int64).tolist()))


def displaced_positions(positions: np.ndarray, steps: int = 4) -> list[np.ndarray]:
    """``positions`` moved by up to 0.02 Angstrom per atom and axis, ``steps``
    times in a row: what an MD step does to a system between two searches."""
    generator = np.random.default_rng(20261126)
    moved, sequence = np.array(positions, dtype=np.float64), []
    for _ in range(steps):
        moved = moved + generator.uniform(-0.02, 0.02, size=moved.shape)
        sequence.append(moved.copy())
    return sequence


def check_neighbor_backend(
    name: str, settings: Mapping[str, Any] | None = None
) -> None:
    """Assert that the framework-free provider registered as ``name`` keeps the
    neighbour-list contract, as :func:`check_neighbor_search` states it.

    Raises:
        AssertionError: naming the case and the part of the contract broken.
    """
    check_neighbor_search(name, lambda: get_neighbor_backend(name, settings))


def check_neighbor_search(name: str, make_backend: Callable[[], Any]) -> None:
    """Assert that the provider ``make_backend`` builds keeps the neighbour-list
    contract. A framework's harness passes its provider seen through the host
    protocol.

    Each case gets a fresh instance, since a provider that keeps state holds
    one system. On each: the all-pairs edge set; the features it declares hold
    on its output; and a sequence of small displacements on the same instance
    matches a fresh search at every step. A provider with ``search_batch``
    returns, per structure, the edges of ``search`` in the same order.

    Raises:
        AssertionError: naming the case and the part of the contract broken.
    """
    reference = AllPairsBackend()
    for case, (positions, cutoff, pbc, cell) in CONFORMANCE_CASES.items():
        backend = make_backend()
        capabilities = neighbor_capabilities(backend, name)
        for step, moved in enumerate([positions, *displaced_positions(positions)]):
            found = get_neighborhood(moved, cutoff, pbc, cell, backend=backend)
            expected = get_neighborhood(moved, cutoff, pbc, cell, backend=reference)
            assert canonical_edges(found.edge_index, found.unit_shifts) == (
                canonical_edges(expected.edge_index, expected.unit_shifts)
            ), f"{name!r} on {case!r}, step {step}: not the all-pairs edge set"
            if "sorted_by_sender" in capabilities.features:
                assert np.all(np.diff(found.edge_index[0]) >= 0), (
                    f"{name!r} declares sorted_by_sender and its senders decrease "
                    f"on {case!r}"
                )
    backend = make_backend()
    if isinstance(backend, BatchedNeighborListBackend):
        _check_search_batch(name, backend, list(CONFORMANCE_CASES.values()))


def _check_search_batch(name: str, backend: Any, cases: Sequence[tuple]) -> None:
    by_cutoff: dict[float, list[tuple]] = {}
    for positions, cutoff, pbc, cell in cases:
        by_cutoff.setdefault(cutoff, []).append((positions, pbc, cell))
    for cutoff, structures in by_cutoff.items():
        batched = get_neighborhoods(structures, cutoff, backend=backend)
        for index, (positions, pbc, cell) in enumerate(structures):
            single = get_neighborhood(positions, cutoff, pbc, cell, backend=backend)
            assert np.array_equal(batched[index].edge_index, single.edge_index) and (
                np.array_equal(batched[index].unit_shifts, single.unit_shifts)
            ), (
                f"{name!r}: search_batch gives structure {index} at cutoff {cutoff} "
                f"other edges, or another order, than search"
            )
