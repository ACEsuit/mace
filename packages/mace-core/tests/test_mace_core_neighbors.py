"""The neighbour list: the pinned edge set, and the parsed cell its shifts use.

Every registered backend is held to the all-pairs backend's edge set on
:data:`mace_core.neighbors.conformance.CONFORMANCE_CASES`. The all-pairs
backend itself is checked against counts known from crystallography and
against an independent oracle on the committed fixtures in
``tests/parity/test_graph_parity.py``.
"""

from __future__ import annotations

import pickle
import sys
import textwrap
from typing import Any, ClassVar

import numpy as np
import pytest
from mace_core.config import ConfigSection
from mace_core.neighbors import (
    DEFAULT_NEIGHBOR_BACKEND,
    AllPairsBackend,
    DuplicateNeighborBackendError,
    NeighborBackendNotAvailableError,
    NeighborList,
    NeighborListCapabilities,
    SearchedNeighborListConfig,
    available_neighbor_backends,
    get_neighbor_backend,
    get_neighborhood,
    get_neighborhoods,
    graph_cell,
    neighbor_capabilities,
    resolve_neighbor_backend,
    search_geometry,
)
from mace_core.neighbors import geometry as geometry_module
from mace_core.neighbors.conformance import (
    CONFORMANCE_CASES,
    canonical_edges,
    check_neighbor_backend,
    check_neighbor_search,
)
from mace_core.neighbors.matscipy_backend import MatscipyBackend
from mace_core.neighbors.neighborhood import StructureSearchError
from pydantic import ValidationError

MATSCIPY = MatscipyBackend()


def _edges(neighbors):
    return canonical_edges(neighbors.edge_index, neighbors.unit_shifts)


def _physical(cell):
    """The case's cell, for the cases that have one."""
    assert cell is not None
    return cell


def _cluster(n_atoms=8, spread=1.8, seed=20260810):
    return np.random.default_rng(seed).uniform(0.0, spread, size=(n_atoms, 3))


TRICLINIC = CONFORMANCE_CASES["triclinic"][3]
HEXAGONAL_SLAB = CONFORMANCE_CASES["mixed_pbc_zero_vacuum_row"][3]
CASES = CONFORMANCE_CASES


@pytest.fixture(params=sorted(CASES), name="case")
def fixture_case(request):
    return CASES[request.param]


# --- the all-pairs backend is falsifiable ---------------------------------


@pytest.mark.parametrize(
    ("cell", "neighbours"),
    [
        # Simple cubic, a = 1, cutoff between the first and second shell: 6.
        (np.eye(3), 6),
        # Face-centred cubic primitive cell, nearest-neighbour distance 1: 12.
        (
            np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]) * np.sqrt(2),
            12,
        ),
    ],
)
def test_all_pairs_reproduces_known_coordination_numbers(cell, neighbours):
    neighbors = get_neighborhood(
        np.zeros((1, 3)), 1.2, (True, True, True), cell, backend=AllPairsBackend()
    )
    assert neighbors.edge_index.shape[1] == neighbours


def test_all_pairs_reaches_images_of_a_strongly_skewed_cell():
    """The image bound comes from the reciprocal vectors, so a cell whose
    second vector nearly lies along the first still finds every image."""
    cell = np.array([[1.0, 0.0, 0.0], [3.9, 0.3, 0.0], [0.0, 0.0, 1.0]])
    positions = np.array([[0.0, 0.0, 0.0], [0.5, 0.1, 0.5]])
    pairs = get_neighborhood(
        positions, 2.5, (True, True, True), cell, backend=AllPairsBackend()
    )
    matscipy = get_neighborhood(
        positions, 2.5, (True, True, True), cell, backend=MATSCIPY
    )
    assert _edges(pairs) == _edges(matscipy)
    assert pairs.edge_index.shape[1] > 0


# --- the pinned edge set ------------------------------------------------------


def test_the_list_is_full_and_directed(case):
    positions, cutoff, pbc, cell = case
    edges = _edges(get_neighborhood(positions, cutoff, pbc, cell, backend=MATSCIPY))
    reversed_edges = sorted((j, i, -a, -b, -c) for i, j, a, b, c in edges)
    assert edges == reversed_edges


def test_every_edge_is_strictly_shorter_than_the_cutoff(case):
    positions, cutoff, pbc, cell = case
    neighbors = get_neighborhood(positions, cutoff, pbc, cell, backend=MATSCIPY)
    sender, receiver = neighbors.edge_index
    vectors = positions[receiver] - positions[sender] + neighbors.shifts
    assert np.all(np.sum(vectors * vectors, axis=1) < cutoff * cutoff)


def test_a_length_that_rounds_onto_the_cutoff_is_inside_for_every_backend():
    """The face diagonals of a unit cube are shorter than ``np.sqrt(2)``, whose
    float64 value is above the exact root, but their norm rounds onto it."""
    positions, cell, cutoff = np.zeros((1, 3)), np.eye(3), np.sqrt(2)
    diagonal = np.array([1.0, 1.0, 0.0])
    assert not np.linalg.norm(diagonal) < cutoff
    for discovered in available_neighbor_backends():
        neighbors = get_neighborhood(
            positions,
            cutoff,
            (True, True, True),
            cell,
            backend=get_neighbor_backend(discovered.name),
        )
        assert neighbors.edge_index.shape[1] == 6 + 12, discovered.name


def test_shifts_are_unit_shifts_times_the_graph_cell(case):
    positions, cutoff, pbc, cell = case
    neighbors = get_neighborhood(positions, cutoff, pbc, cell, backend=MATSCIPY)
    assert np.array_equal(
        neighbors.shifts, np.dot(neighbors.unit_shifts, graph_cell(pbc, cell))
    )
    assert neighbors.edge_index.dtype == np.int64
    assert neighbors.unit_shifts.dtype == np.int64


def test_periodic_self_images_survive_and_the_zero_shift_self_pair_does_not():
    positions, cutoff, pbc, cell = CASES["cell_smaller_than_cutoff"]
    neighbors = get_neighborhood(positions, cutoff, pbc, cell, backend=MATSCIPY)
    assert neighbors.edge_index.shape[1] > 0
    assert np.all(neighbors.edge_index == 0)
    assert not np.any(np.all(neighbors.unit_shifts == 0, axis=1))


def test_a_structure_with_no_edges_is_legal():
    positions, cutoff, pbc, cell = CASES["zero_edges"]
    neighbors = get_neighborhood(positions, cutoff, pbc, cell, backend=MATSCIPY)
    assert neighbors.edge_index.shape == (2, 0)
    assert neighbors.unit_shifts.shape == (0, 3)
    assert neighbors.shifts.shape == (0, 3)


def test_a_single_aperiodic_atom_has_no_edges():
    neighbors = get_neighborhood(np.zeros((1, 3)), 5.0, backend=MATSCIPY)
    assert neighbors.edge_index.shape == (2, 0)


def test_nothing_passed_in_is_modified(case):
    positions, cutoff, pbc, cell = case
    positions_before = positions.copy()
    cell_before = None if cell is None else cell.copy()
    get_neighborhood(positions, cutoff, pbc, cell, backend=MATSCIPY)
    assert np.array_equal(positions, positions_before)
    if cell is not None:
        assert np.array_equal(cell, _physical(cell_before))


def test_a_list_built_from_edges_leaves_the_callers_arrays_writable():
    edge_index = np.array([[0, 1], [1, 0]])
    unit_shifts = np.zeros((2, 3), dtype=np.int32)
    neighbors = NeighborList.from_edges(
        edge_index,
        unit_shifts,
        n_atoms=2,
        pbc=(False, False, False),
        cell=None,
        cutoff=3.0,
    )
    assert edge_index.flags.writeable and unit_shifts.flags.writeable
    assert not np.shares_memory(neighbors.edge_index, edge_index)
    assert neighbors.unit_shifts.dtype == np.int64
    assert not neighbors.edge_index.flags.writeable


@pytest.mark.parametrize(
    ("edge_index", "unit_shifts", "message"),
    [
        ([[0], [1]], [[0.5, 0.0, 0.0]], "Expected integers"),
        ([[0], [2]], [[0, 0, 0]], "edge to atom 2"),
        ([[0], [1]], [[1, 0, 0]], "aperiodic axes"),
        ([[0, 1]], [[0, 0, 0]], r"Expected \[2, n_edges\]"),
    ],
)
def test_a_list_built_from_edges_is_checked(edge_index, unit_shifts, message):
    with pytest.raises(ValueError, match=f"the caller.*{message}"):
        NeighborList.from_edges(
            np.array(edge_index),
            np.array(unit_shifts),
            n_atoms=2,
            pbc=(False, False, False),
            cell=None,
            cutoff=3.0,
            origin="the caller",
        )


@pytest.mark.parametrize("cutoff", [-1.0, float("nan"), np.True_])
def test_a_list_built_from_edges_refuses_a_cutoff_that_is_no_distance(cutoff):
    with pytest.raises(ValueError, match="positive, finite distance"):
        NeighborList.from_edges(
            np.array([[0], [1]]),
            np.zeros((1, 3), dtype=np.int64),
            n_atoms=2,
            pbc=(False, False, False),
            cell=None,
            cutoff=cutoff,
        )


def test_the_returned_arrays_are_read_only_and_the_cutoff_is_recorded():
    positions, cutoff, pbc, cell = CASES["mixed_pbc_with_vacuum"]
    neighbors = get_neighborhood(positions, cutoff, pbc, cell, backend=MATSCIPY)
    assert neighbors.cutoff == cutoff
    for array in (neighbors.edge_index, neighbors.unit_shifts, neighbors.shifts):
        assert not array.flags.writeable
    carried = graph_cell(pbc, cell)
    assert not np.shares_memory(carried, cell)
    assert not carried.flags.writeable


# --- the cell the graph carries -------------------------------------------------


def test_a_fully_aperiodic_cluster_carries_its_parsed_cell():
    assert np.array_equal(graph_cell(None, None), np.zeros((3, 3)))
    given = np.diag([7.0, 8.0, 9.0])
    assert np.array_equal(graph_cell((False, False, False), given), given)


def test_the_graph_cell_never_depends_on_the_positions():
    positions = _cluster()
    near = get_neighborhood(positions, 2.0, backend=MATSCIPY)
    far = get_neighborhood(positions + 100.0, 2.0, backend=MATSCIPY)
    assert _edges(near) == _edges(far)


def test_a_periodic_structure_carries_its_physical_cell():
    _, _, pbc, cell = CASES["triclinic"]
    cell = _physical(cell)
    assert np.array_equal(graph_cell(pbc, cell), cell)


def test_a_slab_with_vacuum_carries_its_physical_cell():
    _, _, pbc, cell = CASES["mixed_pbc_with_vacuum"]
    cell = _physical(cell)
    assert np.array_equal(graph_cell(pbc, cell), cell)


def test_a_zero_vacuum_row_is_kept_and_never_patched():
    _, _, pbc, cell = CASES["mixed_pbc_zero_vacuum_row"]
    cell = _physical(cell)
    carried = graph_cell(pbc, cell)
    assert np.array_equal(carried, cell)
    assert np.linalg.det(carried) == 0


def test_the_search_box_is_wider_than_the_graph_cell_along_an_aperiodic_axis():
    positions, cutoff, pbc, cell = CASES["mixed_pbc_with_vacuum"]
    cell = _physical(cell)
    geometry = search_geometry(positions, cutoff, pbc, cell)
    extent = positions[:, 2].max() - positions[:, 2].min()
    assert np.array_equal(geometry.search_cell[:2], cell[:2])
    assert np.array_equal(geometry.search_cell[2], [0.0, 0.0, extent + 2 * cutoff + 1])
    assert not hasattr(geometry, "cell")


def test_the_search_box_is_orthogonal_to_the_periodic_rows_and_holds_every_atom(
    case,
):
    """Each aperiodic search row is orthogonal to every periodic one, and the
    atoms move only along those rows, to a cutoff clear of the box walls."""
    positions, cutoff, pbc, cell = case
    geometry = search_geometry(positions, cutoff, pbc, cell)
    periodic = [axis for axis in range(3) if geometry.pbc[axis]]
    # Positions reach 60 A, so rounding is ~1e-14 A; 1e-10 A leaves headroom.
    atol = 1e-10
    periodic_rows = geometry.search_cell[periodic]
    moved = geometry.search_positions - positions
    np.testing.assert_allclose(moved @ periodic_rows.T, 0.0, rtol=0, atol=atol)
    for axis in sorted(set(range(3)) - set(periodic)):
        row = geometry.search_cell[axis]
        length = float(np.linalg.norm(row))
        direction = row / length
        np.testing.assert_allclose(periodic_rows @ direction, 0.0, rtol=0, atol=atol)
        projection = geometry.search_positions @ direction
        assert projection.min() >= cutoff - atol
        assert projection.max() <= length - cutoff - 1 + atol


@pytest.mark.parametrize("cell", [None, np.zeros((3, 3))])
def test_a_periodic_axis_without_a_cell_is_refused_rather_than_given_one(cell):
    with pytest.raises(ValueError, match="axis 0 is periodic"):
        graph_cell((True, False, False), cell)
    with pytest.raises(ValueError, match="axis 0 is periodic"):
        search_geometry(np.zeros((1, 3)), 2.0, (True, False, False), cell)


def test_a_non_finite_cell_is_refused():
    with pytest.raises(ValueError, match="non-finite"):
        graph_cell((True, True, True), np.diag([1.0, np.nan, 1.0]))


def test_pbc_none_is_fully_aperiodic():
    assert search_geometry(np.zeros((2, 3)), 1.0).pbc == (False, False, False)


def test_a_periodic_axis_without_a_lattice_vector_is_refused():
    with pytest.raises(ValueError, match="axis 2 is periodic"):
        search_geometry(np.zeros((1, 3)), 1.0, (True, True, True), HEXAGONAL_SLAB)


@pytest.mark.parametrize("cutoff", [0.0, -1.0, float("inf"), float("nan"), True])
def test_a_cutoff_that_is_not_a_positive_distance_is_refused(cutoff):
    with pytest.raises(ValueError, match="cutoff"):
        search_geometry(np.zeros((1, 3)), cutoff)


def test_a_backend_returning_an_image_along_an_aperiodic_axis_is_refused():
    class Imaging:
        def search(self, positions, cutoff, geometry):
            return np.array([[0], [1]]), np.array([[0, 0, 1]])

    with pytest.raises(ValueError, match="aperiodic axes"):
        get_neighborhood(
            _cluster(2), 2.0, (True, True, False), TRICLINIC, backend=Imaging()
        )


def test_only_the_search_box_is_sized_from_the_extent():
    """No function but search_geometry sizes a box, and no box reaches the list."""
    import inspect

    from mace_core.neighbors import all_pairs, matscipy_backend, neighborhood

    assert "search_geometry(" in inspect.getsource(neighborhood._search_input)
    for module in (all_pairs, matscipy_backend, neighborhood):
        source = inspect.getsource(module)
        assert "2 * cutoff" not in source, module.__name__
        assert "search_cell" not in source or module is not neighborhood
    assert "2 * cutoff + 1" in inspect.getsource(geometry_module)
    assert "cell" not in neighborhood.NeighborList.__dataclass_fields__


# --- the registry and the config section ------------------------------------------


def test_matscipy_and_all_pairs_are_registered():
    names = {backend.name for backend in available_neighbor_backends()}
    assert {"matscipy", "all_pairs"} <= names


@pytest.mark.parametrize(
    "lookup",
    [
        lambda: available_neighbor_backends("trch"),
        lambda: get_neighbor_backend("all_pairs", framework="trch"),
    ],
    ids=["listing", "lookup"],
)
def test_a_framework_nothing_registers_for_is_refused(lookup):
    with pytest.raises(ValueError, match="'trch' is not a framework"):
        lookup()


def test_the_config_section_leaves_the_choice_to_the_framework_by_default():
    default = SearchedNeighborListConfig()
    assert default.kind == "searched"
    assert default.backend is None
    assert default.settings == {}
    with pytest.raises(ValueError, match=r"without neighbor_list\.backend"):
        SearchedNeighborListConfig(settings={"n_threads": 2})
    assert issubclass(SearchedNeighborListConfig, ConfigSection)
    with pytest.raises(ValueError, match="backend"):
        SearchedNeighborListConfig(backend=" ")
    for record in ({"cutoff": 5.0}, {"kind": "matscipy"}):
        with pytest.raises(ValidationError):
            SearchedNeighborListConfig.model_validate(record)


def test_an_unregistered_name_is_refused_with_the_registered_ones():
    with pytest.raises(NeighborBackendNotAvailableError, match="all_pairs"):
        get_neighbor_backend("cell_list_on_the_moon")


def _install(install_distribution, distribution, entry_point):
    """A distribution whose metadata declares one neighbour backend."""
    install_distribution(distribution, {"mace.neighbor_backends": [entry_point]})


def test_two_distributions_registering_different_backends_under_one_name_raise(
    install_distribution,
):
    _install(install_distribution, "first_neighbors", "duplicate = first:Backend")
    _install(install_distribution, "second_neighbors", "duplicate = second:Backend")
    with pytest.raises(DuplicateNeighborBackendError, match="duplicate"):
        available_neighbor_backends()
    with pytest.raises(DuplicateNeighborBackendError, match="duplicate"):
        get_neighbor_backend("matscipy")


def test_two_identical_registrations_are_one(install_distribution):
    target = "pairs = mace_core.neighbors.all_pairs:AllPairsBackend"
    _install(install_distribution, "first_neighbors", target)
    _install(install_distribution, "second_neighbors", target)
    names = [backend.name for backend in available_neighbor_backends()]
    assert names.count("pairs") == 1
    assert isinstance(get_neighbor_backend("pairs"), AllPairsBackend)


def test_a_backend_registered_through_an_entry_point_is_discovered(
    tmp_path, monkeypatch, install_distribution
):
    """A distribution installed beside this one, found through its metadata
    alone: nothing in mace_core names it."""
    (tmp_path / "dummy_neighbors.py").write_text(
        textwrap.dedent(
            """
            import numpy as np

            class DummyBackend:
                def search(self, positions, cutoff, geometry):
                    return np.zeros((2, 0), np.int64), np.zeros((0, 3), np.int64)
            """
        )
    )
    _install(
        install_distribution, "dummy_neighbors", "dummy = dummy_neighbors:DummyBackend"
    )
    monkeypatch.delitem(sys.modules, "dummy_neighbors", raising=False)

    assert "dummy" in {backend.name for backend in available_neighbor_backends()}
    backend = get_neighbor_backend("dummy")
    neighbors = get_neighborhood(_cluster(), 2.0, backend=backend)
    assert neighbors.edge_index.shape == (2, 0)


def test_a_backend_returning_malformed_edges_is_refused():
    class Broken:
        def search(self, positions, cutoff, geometry):
            return np.zeros((3, 1), np.int64), np.zeros((1, 3), np.int64)

    with pytest.raises(ValueError, match="edge_index of shape"):
        get_neighborhood(_cluster(), 2.0, backend=Broken())


def _register_module(install_distribution, path, monkeypatch, name, source):
    """A module and a distribution registering ``name`` as its ``Backend``."""
    (path / f"{name}_neighbors.py").write_text(textwrap.dedent(source))
    _install(
        install_distribution, f"{name}_neighbors", f"{name} = {name}_neighbors:Backend"
    )
    monkeypatch.delitem(sys.modules, f"{name}_neighbors", raising=False)


def test_resolving_a_name_imports_only_that_backend(
    tmp_path, monkeypatch, install_distribution
):
    """A backend that sets up a device when imported costs nothing to a run
    that resolves another one."""
    _register_module(
        install_distribution,
        tmp_path,
        monkeypatch,
        "heavy",
        """
        raise RuntimeError("importing this backend sets up a device")
        """,
    )
    assert isinstance(get_neighbor_backend("all_pairs"), AllPairsBackend)
    assert "heavy_neighbors" not in sys.modules
    listed = {backend.name: backend for backend in available_neighbor_backends()}
    assert not listed["heavy"].loaded
    assert "sets up a device" in listed["heavy"].reason


def test_the_settings_reach_the_backend_factory(
    tmp_path, monkeypatch, install_distribution
):
    _register_module(
        install_distribution,
        tmp_path,
        monkeypatch,
        "skinned",
        """
        import numpy as np
        from mace_core.config import ConfigSection
        from pydantic import Field

        class Settings(ConfigSection):
            skin: float = Field(default=0.0, ge=0)

        class Backend:
            settings_section = Settings

            def __init__(self, settings=None):
                self.settings = settings or Settings()

            def search(self, positions, cutoff, geometry):
                return np.zeros((2, 0), np.int64), np.zeros((0, 3), np.int64)
        """,
    )
    config = SearchedNeighborListConfig(backend="skinned", settings={"skin": 0.5})
    configured: Any = resolve_neighbor_backend(config)
    default: Any = get_neighbor_backend("skinned")
    assert configured.settings.skin == 0.5
    assert default.settings.skin == 0.0
    with pytest.raises(
        NeighborBackendNotAvailableError, match=r"skinned(.|\n)*rebuild"
    ):
        get_neighbor_backend("skinned", {"rebuild": 10})
    with pytest.raises(NeighborBackendNotAvailableError, match="did you mean 'skin'"):
        get_neighbor_backend("skinned", {"skn": 0.5})
    with pytest.raises(NeighborBackendNotAvailableError, match="greater than or equal"):
        get_neighbor_backend("skinned", {"skin": -1.0})


def test_a_settings_section_that_is_not_a_config_section_is_refused(
    tmp_path, monkeypatch, install_distribution
):
    _register_module(
        install_distribution,
        tmp_path,
        monkeypatch,
        "loose",
        """
        class Backend:
            settings_section = dict

            def __init__(self, settings=None):
                pass

            def search(self, positions, cutoff, geometry):
                raise AssertionError("never reached")
        """,
    )
    with pytest.raises(NeighborBackendNotAvailableError, match="not a ConfigSection"):
        get_neighbor_backend("loose")


def test_a_backend_without_settings_refuses_any():
    with pytest.raises(NeighborBackendNotAvailableError, match="matscipy"):
        get_neighbor_backend("matscipy", {"skin": 0.5})


# --- choosing a backend when the config names none ---------------------------


def test_with_no_backend_named_and_no_framework_all_pairs_is_used():
    assert DEFAULT_NEIGHBOR_BACKEND == "all_pairs"
    assert isinstance(resolve_neighbor_backend(), AllPairsBackend)


def test_with_no_backend_named_the_framework_default_is_used():
    assert isinstance(resolve_neighbor_backend(None, "matscipy"), MatscipyBackend)
    assert isinstance(
        resolve_neighbor_backend(SearchedNeighborListConfig(), "all_pairs"),
        AllPairsBackend,
    )


def test_a_named_backend_wins_over_the_default():
    config = SearchedNeighborListConfig(backend="matscipy")
    assert isinstance(resolve_neighbor_backend(config, "all_pairs"), MatscipyBackend)


def test_a_named_backend_that_cannot_be_built_is_not_replaced():
    config = SearchedNeighborListConfig(backend="cell_list_on_the_moon")
    with pytest.raises(NeighborBackendNotAvailableError, match="cell_list_on_the_moon"):
        resolve_neighbor_backend(config, "matscipy")


def test_a_default_that_did_not_import_is_an_error_not_a_fallback(
    tmp_path, monkeypatch, install_distribution
):
    _register_module(
        install_distribution,
        tmp_path,
        monkeypatch,
        "heavy",
        """
        raise RuntimeError("importing this backend sets up a device")
        """,
    )
    with pytest.raises(NeighborBackendNotAvailableError, match="sets up a device"):
        resolve_neighbor_backend(None, "heavy")


def test_a_missing_matscipy_names_the_extra_to_install(monkeypatch):
    import importlib

    monkeypatch.setitem(sys.modules, "matscipy.neighbours", None)
    monkeypatch.delitem(sys.modules, "mace_core.neighbors.matscipy_backend")
    with pytest.raises(ImportError, match=r"mace-core\[matscipy\]"):
        importlib.import_module("mace_core.neighbors.matscipy_backend")


class _FailsOnSecond(AllPairsBackend):
    """Refuses, or returns a malformed list for, the second structure, or the
    call numbered ``failing_call``."""

    def __init__(self, failure, failing_call=2):
        self.failure = failure
        self.failing_call = failing_call
        self.calls = 0

    def search(self, positions, cutoff, geometry):
        self.calls += 1
        edge_index, unit_shifts = super().search(positions, cutoff, geometry)
        if self.calls != self.failing_call:
            return edge_index, unit_shifts
        if self.failure == "refused":
            raise ValueError("the search refused this structure")
        if self.failure == "crashed":
            raise RuntimeError("the box matrix is not invertible")
        return edge_index + len(positions), unit_shifts


def test_each_structure_is_checked_before_the_next_search():
    """A list is searched and copied as it is consumed, so a caller holds one
    structure's search at a time, and a provider refilling one buffer does not
    reach a list already handed out."""
    structures = [
        (np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [4.0, 0.0, 0.0]]), None, None),
        (np.array([[0.0, 0.0, 0.0], [3.5, 0.0, 0.0], [4.0, 0.0, 0.0]]), None, None),
    ]
    counting = _FailsOnSecond("none")
    searched = get_neighborhoods(structures, 1.0, backend=counting)
    next(searched)
    assert counting.calls == 1
    reused = list(get_neighborhoods(structures, 1.0, backend=_ReusesItsBuffer()))
    assert [n.edge_index.tolist() for n in reused] == [
        [[0, 1], [1, 0]],
        [[1, 2], [2, 1]],
    ]


@pytest.mark.parametrize("failure", ["input", "refused", "crashed", "malformed"])
def test_a_failed_structure_is_named_and_the_error_crosses_processes(failure):
    second = (
        (_cluster(4), (True, True, True), None)
        if failure == "input"
        else (
            _cluster(4),
            None,
            None,
        )
    )
    structures = [(_cluster(3), None, None), second, (_cluster(2), None, None)]
    with pytest.raises(StructureSearchError) as raised:
        list(get_neighborhoods(structures, 2.0, backend=_FailsOnSecond(failure)))
    error = raised.value
    assert error.index == 1 and str(error).startswith("structure 1: ")
    expected = RuntimeError if failure == "crashed" else ValueError
    assert isinstance(error.__cause__, expected)
    back = pickle.loads(pickle.dumps(error))
    assert (type(back), back.index, str(back)) == (type(error), 1, str(error))


class _RefusesTheBatch(AllPairsBackend):
    def search_batch(self, positions, cutoff, geometries):
        raise ValueError("the batch is too large")


class _CrashesOnTheBatch(AllPairsBackend):
    def search_batch(self, positions, cutoff, geometries):
        raise RuntimeError("the kernel stopped")


class _ReturnsOneList(AllPairsBackend):
    def search_batch(self, positions, cutoff, geometries):
        return [self.search(positions[0], cutoff, geometries[0])]


@pytest.mark.parametrize(
    ("backend", "message"),
    [
        (_RefusesTheBatch, "search_batch: the batch is too large"),
        (_CrashesOnTheBatch, "search_batch: the kernel stopped"),
        (_ReturnsOneList, "1 results for 2 structures"),
    ],
)
def test_a_failed_batched_search_names_no_structure(backend, message):
    structures = [(_cluster(3), None, None), (_cluster(4), None, None)]
    with pytest.raises(StructureSearchError, match=message) as raised:
        list(get_neighborhoods(structures, 2.0, backend=backend()))
    assert raised.value.index is None
    found = list(get_neighborhoods(structures, 2.0, backend=AllPairsBackend()))
    assert [n.edge_index.shape[1] for n in found] == [
        get_neighborhood(p, 2.0, backend=AllPairsBackend()).edge_index.shape[1]
        for p, _, _ in structures
    ]


def test_the_first_structure_that_fails_is_the_one_named():
    """A structure the search refuses is reported before an invalid input
    that comes after it, as searching them one by one finds them."""
    invalid = (_cluster(4), (True, True, True), None)
    structures = [(_cluster(3), None, None), invalid]
    with pytest.raises(StructureSearchError) as raised:
        list(get_neighborhoods(structures, 2.0, backend=_FailsOnSecond("refused", 1)))
    assert raised.value.index == 0


# --- the neighbour contract check ---------------------------------------------------


class _DropsAnEdge(AllPairsBackend):
    def search(self, positions, cutoff, geometry):
        edge_index, unit_shifts = super().search(positions, cutoff, geometry)
        return edge_index[:, 1:], unit_shifts[1:]


class _KeepsItsFirstAnswer(AllPairsBackend):
    """A stateful provider that never refreshes its list."""

    def __init__(self):
        self.first = None

    def search(self, positions, cutoff, geometry):
        if self.first is None:
            self.first = super().search(positions, cutoff, geometry)
        return self.first


class _ReusesItsBuffer(AllPairsBackend):
    """Returns views of one buffer that every search fills again."""

    def __init__(self):
        self.edge_index = np.empty((2, 256), dtype=np.int64)
        self.unit_shifts = np.empty((256, 3), dtype=np.int64)

    def search(self, positions, cutoff, geometry):
        edge_index, unit_shifts = super().search(positions, cutoff, geometry)
        n_edges = edge_index.shape[1]
        self.edge_index[:, :n_edges] = edge_index
        self.unit_shifts[:n_edges] = unit_shifts
        return self.edge_index[:, :n_edges], self.unit_shifts[:n_edges]


class _BatchesInAnotherOrder(AllPairsBackend):
    def search_batch(self, positions, cutoff, geometries):
        return [
            tuple(
                array[..., ::-1] if array.shape[0] == 2 else array[::-1]
                for array in self.search(p, cutoff, g)
            )
            for p, g in zip(positions, geometries, strict=True)
        ]


class _BatchPoisonsSearch(AllPairsBackend):
    """Drops an edge in search_batch and serves the same wrong edges to every
    later search of a structure it batched."""

    def __init__(self):
        self.batched = {}

    def search(self, positions, cutoff, geometry):
        held = self.batched.get(np.asarray(positions).tobytes())
        return held if held is not None else super().search(positions, cutoff, geometry)

    def search_batch(self, positions, cutoff, geometries):
        found = []
        for p, g in zip(positions, geometries, strict=True):
            edge_index, unit_shifts = super().search(p, cutoff, g)
            self.batched[np.asarray(p).tobytes()] = (edge_index[:, 1:], unit_shifts[1:])
            found.append(self.batched[np.asarray(p).tobytes()])
        return found


class _OrderFollowsHistory(AllPairsBackend):
    """A stateful provider whose edge order depends on how many searches it
    has run; its search_batch gives what search gives on a fresh instance."""

    def __init__(self):
        self.calls = 0

    def search(self, positions, cutoff, geometry):
        edge_index, unit_shifts = super().search(positions, cutoff, geometry)
        self.calls += 1
        if self.calls % 2 == 0:
            return edge_index[:, ::-1], unit_shifts[::-1]
        return edge_index, unit_shifts

    def search_batch(self, positions, cutoff, geometries):
        return [
            AllPairsBackend.search(self, p, cutoff, g)
            for p, g in zip(positions, geometries, strict=True)
        ]


@pytest.mark.parametrize(
    ("broken", "message"),
    [
        (_DropsAnEdge, "not the all-pairs edge set"),
        (_KeepsItsFirstAnswer, "step [1-9]: not the all-pairs edge set"),
        (_BatchesInAnotherOrder, "search_batch gives .* in another order"),
        (_BatchPoisonsSearch, "search_batch .*not the all-pairs edge set"),
        (_ReusesItsBuffer, "changed when it searched other structures"),
    ],
    ids=[
        "drops_an_edge",
        "stale",
        "batch_order",
        "batch_poisons_search",
        "reuse",
    ],
)
def test_the_neighbour_contract_check_catches_each_broken_part(broken, message):
    with pytest.raises(AssertionError, match=message):
        check_neighbor_search("broken", broken)


def test_every_registered_backend_keeps_the_neighbour_contract():
    names = [backend.name for backend in available_neighbor_backends()]
    assert {"all_pairs", "matscipy"} <= set(names)
    for name in names:
        check_neighbor_backend(name)


def test_the_batch_order_is_compared_with_a_search_without_history():
    """search_batch matches search on a fresh instance; the order a stateful
    provider gives after other calls is its own."""
    check_neighbor_search("order_follows_history", _OrderFollowsHistory)


# --- what a provider declares ---------------------------------------------------------


def test_a_provider_that_declares_nothing_searches_on_the_host():
    assert neighbor_capabilities(object(), "plain").devices == {"cpu"}


@pytest.mark.parametrize(
    "devices", [frozenset(), "cuda"], ids=["no device", "a string"]
)
def test_capabilities_without_a_set_of_devices_are_refused(devices):
    with pytest.raises(ValueError, match="devices"):
        NeighborListCapabilities(devices=devices)


def test_capabilities_that_are_not_the_record_are_refused():
    class Wrong:
        capabilities: ClassVar = {"devices": ["cpu"]}

    with pytest.raises(ValueError, match="not a NeighborListCapabilities"):
        neighbor_capabilities(Wrong(), "registered")
