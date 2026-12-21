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

**One instance takes every case**, as a graph builder hands its one provider
every structure, so state a provider keeps between calls is checked across
structures as well as along each case's trajectory. The edges each call
returned are compared again once the instance has searched every other case,
which catches a provider that hands out views of a buffer it fills again.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from mace_core.neighbors.all_pairs import AllPairsBackend
from mace_core.neighbors.backends import (
    BatchedNeighborListBackend,
    get_neighbor_backend,
)
from mace_core.neighbors.capabilities import neighbor_capabilities
from mace_core.neighbors.geometry import search_geometry
from mace_core.neighbors.neighborhood import get_neighborhood, get_neighborhoods

__all__ = [
    "CONFORMANCE_CASES",
    "canonical_edges",
    "check_neighbor_backend",
    "check_neighbor_search",
    "check_returned_edges_kept",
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
    times in a row, as an MD step moves a system between two searches; then
    every atom moved 1 Angstrom in a random direction, past half the skin of
    any provider that reuses a search with a skin under 2 Angstrom, so such a
    provider searches again."""
    generator = np.random.default_rng(20261126)
    moved, sequence = np.array(positions, dtype=np.float64), []
    for _ in range(steps):
        moved = moved + generator.uniform(-0.02, 0.02, size=moved.shape)
        sequence.append(moved.copy())
    directions = generator.normal(size=moved.shape)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    sequence.append(moved + directions)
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

    One instance takes every case in turn, each along a sequence of
    displacements, and every search must give the all-pairs edge set and the
    features it declares. A provider with ``search_batch`` returns, per
    structure, the all-pairs edge set in the order ``search`` gives it on a
    fresh instance. What each call
    returned must be unchanged once the instance has searched the others, as
    :func:`check_returned_edges_kept` states it.

    Raises:
        AssertionError: naming the case and the part of the contract broken.
    """
    reference = AllPairsBackend()
    backend = make_backend()
    capabilities = neighbor_capabilities(backend, name)
    for case, (positions, cutoff, pbc, cell) in CONFORMANCE_CASES.items():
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
    if isinstance(backend, BatchedNeighborListBackend):
        _check_search_batch(name, make_backend)
    check_returned_edges_kept(name, make_backend())


def check_returned_edges_kept(
    name: str,
    backend: Any,
    *,
    as_input: Callable[[np.ndarray], Any] = lambda positions: positions,
    as_host: Callable[[Any], np.ndarray] = np.array,
) -> None:
    """Assert that the edges ``backend`` returned for each case are still what
    it returned once it has searched every case, through ``search`` and, when
    it has one, ``search_batch``: what a call returns is the caller's.

    Args:
        name: The provider's registered name, for the message.
        backend: The provider, called directly.
        as_input: A case's read-only float64 positions as the provider searches
            them; the positions themselves by default.
        as_host: One array it returned, as a numpy copy.

    Raises:
        AssertionError: naming the first case whose edges changed.
    """
    held: list[tuple[str, Any, tuple[np.ndarray, ...]]] = []

    def hold(case: str, found: Any) -> None:
        held.append((case, found, tuple(as_host(array) for array in found)))

    for cutoff, cases in _by_cutoff().items():
        inputs = [as_input(positions) for _, positions, _ in cases]
        geometries = [geometry for _, _, geometry in cases]
        for (case, _, _), positions, geometry in zip(
            cases, inputs, geometries, strict=True
        ):
            hold(repr(case), backend.search(positions, cutoff, geometry))
        if isinstance(backend, BatchedNeighborListBackend):
            batched = backend.search_batch(inputs, cutoff, geometries)
            for (case, _, _), found in zip(cases, batched, strict=True):
                hold(f"{case!r} through search_batch", found)
    for case, found, kept in held:
        assert all(
            np.array_equal(as_host(array), copy)
            for array, copy in zip(found, kept, strict=True)
        ), (
            f"{name!r}: the edges it returned for {case} changed when it searched "
            f"other structures. What a search returns is the caller's; a "
            f"provider never writes it again."
        )


def _by_cutoff() -> dict[float, list[tuple[str, np.ndarray, Any]]]:
    """The cases by cutoff, each as ``(name, positions, geometry)``: a
    ``search_batch`` call takes one cutoff."""
    grouped: dict[float, list[tuple[str, np.ndarray, Any]]] = {}
    for case, (positions, cutoff, pbc, cell) in CONFORMANCE_CASES.items():
        positions = np.array(positions, dtype=np.float64)
        positions.setflags(write=False)
        geometry = search_geometry(positions, cutoff, pbc, cell)
        grouped.setdefault(cutoff, []).append((case, positions, geometry))
    return grouped


def _check_search_batch(name: str, make_backend: Callable[[], Any]) -> None:
    """Assert that ``search_batch`` gives each structure its all-pairs edge
    set, in the order ``search`` gives it. Both run on fresh instances, so
    neither reads the other's state and no earlier call sets the order."""
    reference = AllPairsBackend()
    for cutoff, cases in _by_cutoff().items():
        structures = [
            (case, positions, *CONFORMANCE_CASES[case][2:])
            for case, positions, _ in cases
        ]
        batched = list(
            get_neighborhoods(
                [structure[1:] for structure in structures],
                cutoff,
                backend=make_backend(),
            )
        )
        for found, (case, positions, pbc, cell) in zip(
            batched, structures, strict=True
        ):
            expected = get_neighborhood(positions, cutoff, pbc, cell, backend=reference)
            assert canonical_edges(found.edge_index, found.unit_shifts) == (
                canonical_edges(expected.edge_index, expected.unit_shifts)
            ), f"{name!r}: search_batch on {case!r}: not the all-pairs edge set"
            single = get_neighborhood(
                positions, cutoff, pbc, cell, backend=make_backend()
            )
            assert np.array_equal(found.edge_index, single.edge_index) and (
                np.array_equal(found.unit_shifts, single.unit_shifts)
            ), (
                f"{name!r}: search_batch gives {case!r} at cutoff {cutoff} its "
                f"edges in another order than search on a fresh instance"
            )
