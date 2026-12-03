"""The neighbour list against the frozen legacy one, on the committed fixtures.

It must reproduce the legacy ``get_neighborhood`` exactly: the edges, their
order, the unit shifts and the shifts. The cell is the one recorded difference:
legacy returns a regime-dependent effective cell, an extended box for a fully
aperiodic structure and a patched row for a slab without vacuum, while v1
carries the parsed cell. The two agree wherever a structure has a periodic axis
and no all-zero row. Every registered backend must also reproduce the
independent brute-force oracle in ``tests/neighbour_oracle.py``, which the
package suites cannot reach.
"""

import json

import numpy as np
import pytest
from mace_core.neighbors import (
    available_neighbor_backends,
    get_neighbor_backend,
    get_neighborhood,
    graph_cell,
)

from mace.data.neighborhood import get_neighborhood as legacy_get_neighborhood
from tests.golden import harness
from tests.neighbour_oracle import (
    assert_neighbourhoods_match,
    brute_force_neighborhood,
    canonical_edges,
)


def _fixtures():
    with open(harness.MANIFEST_PATH, encoding="utf-8") as handle:
        r_max = json.load(handle)["r_max_hint"]
    return harness.load_fixtures(), r_max


FIXTURES, R_MAX = _fixtures()


def _geometry(atoms):
    return (
        atoms.get_positions(),
        tuple(bool(p) for p in atoms.get_pbc()),
        np.array(atoms.get_cell()),
    )


# Far from the origin, and periodic vectors with a component along an aperiodic
# axis: the shapes where the search box must be moved and tilted.
_RNG = np.random.default_rng(20261203)
SHAPES = {
    "displaced_molecule": (
        _RNG.uniform(0.0, 2.0, (6, 3)) + np.array([40.0, -25.0, 60.0]),
        (False, False, False),
        np.zeros((3, 3)),
    ),
    "tilted_chain_far_away": (
        _RNG.uniform(0.0, 2.0, (4, 3)) + np.array([20.0, -15.0, 30.0]),
        (True, False, False),
        np.array([[2.6, 0.8, 0.6], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    ),
    "tilted_slab_far_away": (
        _RNG.uniform(0.0, 2.0, (6, 3)) + np.array([0.0, 0.0, 40.0]),
        (True, True, False),
        np.array([[3.0, 0.0, 0.6], [1.5, 2.598, 0.4], [0.0, 0.0, 0.0]]),
    ),
}
CASES = {
    **{name: _geometry(atoms) for name, atoms in FIXTURES.items()},
    **SHAPES,
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_matscipy_neighbor_list_is_the_legacy_one_exactly(name):
    """Order included: legacy searches with matscipy too. Other backends are
    held to the edge set only, below."""
    positions, pbc, cell = CASES[name]
    edge_index, shifts, unit_shifts, returned = legacy_get_neighborhood(
        positions, cutoff=R_MAX, pbc=pbc, cell=cell
    )
    neighbors = get_neighborhood(
        positions, R_MAX, pbc, cell, backend=get_neighbor_backend("matscipy")
    )
    assert name not in SHAPES or edge_index.shape[1] > 0
    assert np.array_equal(neighbors.edge_index, edge_index)
    assert np.array_equal(neighbors.unit_shifts, unit_shifts)
    assert np.array_equal(neighbors.shifts, shifts)
    carried = graph_cell(pbc, cell)
    if any(pbc) and np.all(np.any(carried != 0, axis=1)):
        assert np.array_equal(carried, returned)


@pytest.mark.parametrize(
    "backend", sorted(b.name for b in available_neighbor_backends())
)
@pytest.mark.parametrize("name", sorted(CASES))
def test_neighbor_backend_reproduces_the_oracle(name, backend):
    positions, pbc, cell = CASES[name]
    neighbors = get_neighborhood(
        positions, R_MAX, pbc, cell, backend=get_neighbor_backend(backend)
    )
    reference_index, _, reference_unit_shifts = brute_force_neighborhood(
        positions, R_MAX, pbc, cell
    )
    assert_neighbourhoods_match(
        canonical_edges(neighbors.edge_index, neighbors.unit_shifts),
        canonical_edges(reference_index, reference_unit_shifts),
        context=f"{name}, {backend}",
    )


def test_a_length_that_rounds_onto_the_cutoff_is_the_legacy_decision():
    """Legacy compares squared lengths through matscipy; so do the oracle and
    every backend. A square-rooted length would drop the 12 face diagonals."""
    positions, pbc, cell, cutoff = np.zeros((1, 3)), (True,) * 3, np.eye(3), np.sqrt(2)
    legacy_index, _, legacy_unit_shifts, _ = legacy_get_neighborhood(
        positions, cutoff=cutoff, pbc=pbc, cell=cell
    )
    reference_index, _, reference_unit_shifts = brute_force_neighborhood(
        positions, cutoff, pbc, cell
    )
    expected = canonical_edges(legacy_index, legacy_unit_shifts)
    assert len(expected) == 18
    assert canonical_edges(reference_index, reference_unit_shifts) == expected
    for backend in sorted(b.name for b in available_neighbor_backends()):
        neighbors = get_neighborhood(
            positions, cutoff, pbc, cell, backend=get_neighbor_backend(backend)
        )
        assert canonical_edges(neighbors.edge_index, neighbors.unit_shifts) == expected
