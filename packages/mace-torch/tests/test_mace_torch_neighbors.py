"""mace-torch registers vesin and builds graphs with it unless told otherwise."""

import subprocess
import sys
from typing import Any

import numpy as np
import pytest
from mace_core.kernels import BackendCapabilities
from mace_core.neighbors import (
    AllPairsBackend,
    NeighborBackendNotAvailableError,
    NeighborListConfig,
    available_neighbor_backends,
    get_neighbor_backend,
    get_neighborhood,
)
from mace_core.neighbors.conformance import CONFORMANCE_CASES, canonical_edges
from mace_core.neighbors.matscipy_backend import MatscipyBackend
from mace_torch.neighbors import DEFAULT_NEIGHBOR_BACKEND, resolve_neighbor_provider
from mace_torch.neighbors.vesin_backend import VesinBackend

CASES = CONFORMANCE_CASES


def _edges(neighbors):
    return canonical_edges(neighbors.edge_index, neighbors.unit_shifts)


def _resolved(config=None):
    capabilities = BackendCapabilities()
    return resolve_neighbor_provider(config, backend_capabilities=capabilities).backend


def test_mace_torch_defaults_to_vesin():
    assert DEFAULT_NEIGHBOR_BACKEND == "vesin"
    assert isinstance(_resolved(), VesinBackend)


def test_a_backend_named_in_the_config_wins():
    config = NeighborListConfig(kind="matscipy")
    assert isinstance(_resolved(config), MatscipyBackend)


def test_vesin_is_registered_from_mace_torch():
    listed = {backend.name: backend for backend in available_neighbor_backends()}
    assert listed["vesin"].loaded
    assert listed["vesin"].factory is VesinBackend


@pytest.mark.parametrize("name", sorted(CASES))
def test_vesin_reproduces_the_all_pairs_edge_set(name):
    positions, cutoff, pbc, cell = CASES[name]
    vesin = get_neighborhood(positions, cutoff, pbc, cell, backend=VesinBackend())
    pairs = get_neighborhood(positions, cutoff, pbc, cell, backend=AllPairsBackend())
    assert _edges(vesin) == _edges(pairs)


def test_vesin_takes_its_thread_count_from_the_settings():
    """The thread count changes the speed and never the edges or their order."""
    positions, cutoff, pbc, cell = CASES["triclinic"]
    config = NeighborListConfig(kind="vesin", settings={"n_threads": 4})
    threaded: Any = _resolved(config)
    single: Any = get_neighbor_backend("vesin")
    assert (threaded.settings.n_threads, single.settings.n_threads) == (4, 1)
    many = get_neighborhood(positions, cutoff, pbc, cell, backend=threaded)
    one = get_neighborhood(positions, cutoff, pbc, cell, backend=single)
    assert np.array_equal(many.edge_index, one.edge_index)
    assert np.array_equal(many.unit_shifts, one.unit_shifts)


@pytest.mark.parametrize("n_threads", [-1, 1.5, True, "4"])
def test_vesin_refuses_a_thread_count_that_is_not_a_count(n_threads):
    with pytest.raises(NeighborBackendNotAvailableError, match="n_threads"):
        get_neighbor_backend("vesin", {"n_threads": n_threads})


def test_vesin_refuses_an_unknown_setting():
    with pytest.raises(NeighborBackendNotAvailableError, match="threads"):
        get_neighbor_backend("vesin", {"threads": 2})


def test_resolving_another_backend_does_not_import_vesin():
    probe = (
        "import sys; from mace_core.neighbors import get_neighbor_backend; "
        "get_neighbor_backend('matscipy'); print('vesin' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    assert result.stdout.split() == ["False"]
