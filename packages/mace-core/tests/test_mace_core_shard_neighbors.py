"""Neighbour lists stored in v2 shards: written on request, read back as a
search returns them, absent otherwise, and never replaced by a search."""

from __future__ import annotations

import json

import h5py
import numpy as np
import pytest
from mace_core.data import (
    DataBackendError,
    InMemoryBackend,
    StoredNeighbors,
    open_dataset,
    structure_neighbors,
)
from mace_core.data_spec import MANIFEST_NAME, write_shards
from mace_core.neighbors import (
    STORED_NEIGHBOR_LIST,
    NeighborBackendNotAvailableError,
    NeighborListConfig,
    get_neighbor_backend,
    get_neighborhood,
    resolve_neighbor_backend,
    resolve_neighbor_search,
)
from mace_core_shard_fixtures import KEY_SPEC, configuration, configurations

CUTOFF = 3.0
ALL_PAIRS = get_neighbor_backend("all_pairs")


def _cases():
    """A cell smaller than the cutoff, an aperiodic cluster, a slab, a
    structure with no edge at all, a triclinic cell and a slab whose
    aperiodic cell row is zero, as ase writes one."""
    generator = np.random.default_rng(7)
    return [
        configuration(
            [8, 1],
            [[0.1, 0.2, 0.3], [0.9, 0.8, 0.7]],
            {"energy": -1.0},
            cell=np.eye(3) * 1.4,
            pbc=(True, True, True),
        ),
        configuration(
            [8, 1, 1, 6],
            generator.normal(scale=1.2, size=(4, 3)),
            {"energy": -2.0},
            cell=np.zeros((3, 3)),
            pbc=(False, False, False),
        ),
        configuration(
            [6, 6, 6],
            generator.uniform(0, 2.5, size=(3, 3)),
            {"energy": -3.0},
            cell=np.diag([2.5, 2.5, 10.0]),
            pbc=(True, True, False),
        ),
        configuration(
            [1, 1],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 9.0]],
            {"energy": -4.0},
        ),
        configuration(
            [14, 8],
            [[0.1, 0.2, 0.1], [1.0, 0.9, 1.1]],
            {"energy": -5.0},
            cell=np.array([[1.7, 0.0, 0.0], [0.5, 1.9, 0.0], [0.3, 0.2, 2.1]]),
            pbc=(True, True, True),
        ),
        configuration(
            [29, 29],
            [[0.2, 0.3, 0.0], [1.1, 1.2, 1.5]],
            {"energy": -6.0},
            cell=np.diag([2.0, 2.0, 0.0]),
            pbc=(True, True, False),
        ),
    ]


def _stored(tmp_path, cases=None, **options):
    directory = tmp_path / "stored"
    write_shards(
        cases or _cases(),
        directory,
        shard_size=2,
        key_spec=KEY_SPEC,
        neighbor_cutoff=CUTOFF,
        **options,
    )
    return directory


def _open(directory):
    return open_dataset(directory, format="hdf5", key_spec=KEY_SPEC)


def test_a_stored_list_is_the_search_at_its_cutoff(tmp_path):
    backend = _open(_stored(tmp_path))
    assert isinstance(backend, StoredNeighbors)
    for index, case in enumerate(_cases()):
        searched = get_neighborhood(
            case.positions, CUTOFF, pbc=case.pbc, cell=case.cell, backend=ALL_PAIRS
        )
        stored = backend.stored_neighbors(index)
        assert stored is not None
        assert stored.cutoff == CUTOFF
        for field in ("edge_index", "unit_shifts", "shifts"):
            assert np.array_equal(getattr(stored, field), getattr(searched, field)), (
                field
            )
            assert getattr(stored, field).dtype == getattr(searched, field).dtype, field
            assert not getattr(stored, field).flags.writeable
    assert backend.stored_neighbors(0).edge_index.shape[1] > 2, "no image was stored"
    assert backend.stored_neighbors(3).edge_index.shape == (2, 0)


def test_indices_are_int32_and_unit_shifts_int8_on_disk(tmp_path):
    directory = _stored(tmp_path)
    with h5py.File(directory / "shard_0.h5") as shard:
        stored = shard["configs/0/neighbors"]
        assert stored["edge_index"].dtype == np.int32
        assert stored["unit_shifts"].dtype == np.int8
        assert set(stored) == {"edge_index", "unit_shifts"}


def test_unit_shifts_widen_when_int8_cannot_hold_them(tmp_path):
    """A cell far smaller than the cutoff needs shifts past 127."""
    tiny = configuration(
        [1],
        [[0.0, 0.0, 0.0]],
        {"energy": -1.0},
        cell=np.diag([0.01, 1.0, 1.0]),
        pbc=(True, False, False),
    )
    directory = tmp_path / "tiny"
    write_shards(
        [tiny, tiny], directory, shard_size=2, key_spec=KEY_SPEC, neighbor_cutoff=2.0
    )
    with h5py.File(directory / "shard_0.h5") as shard:
        assert shard["configs/0/neighbors/unit_shifts"].dtype == np.int16
    stored = _open(directory).stored_neighbors(0)
    assert stored.unit_shifts[:, 0].max() == 199


def test_the_manifest_records_the_cutoff_and_backend_per_shard(tmp_path):
    directory = _stored(tmp_path, neighbor_list=NeighborListConfig(kind="all_pairs"))
    shards = json.loads((directory / MANIFEST_NAME).read_text())["shards"]
    assert [s["neighbors"] for s in shards] == [
        {"cutoff": CUTOFF, "backend": "all_pairs"}
    ] * len(shards)


def test_parallel_writers_store_the_same_lists_as_one_writer(tmp_path):
    """Each writer process resolves the backend by name and searches its own
    shards; the lists match the ones a single writer stores."""
    serial = _open(_stored(tmp_path / "serial"))
    parallel = _open(
        _stored(
            tmp_path / "parallel",
            processes=2,
            neighbor_list=NeighborListConfig(kind="all_pairs"),
        )
    )
    for index in range(len(_cases())):
        one, other = serial.stored_neighbors(index), parallel.stored_neighbors(index)
        for field in ("edge_index", "unit_shifts", "shifts"):
            assert np.array_equal(getattr(one, field), getattr(other, field)), field
    assert parallel.stored_neighbors(0).edge_index.shape[1] > 0


def test_without_a_cutoff_nothing_is_stored_and_the_manifest_says_null(tmp_path):
    directory = tmp_path / "plain"
    write_shards(_cases(), directory, shard_size=2, key_spec=KEY_SPEC)
    shards = json.loads((directory / MANIFEST_NAME).read_text())["shards"]
    assert [s["neighbors"] for s in shards] == [None] * len(shards)
    with h5py.File(directory / "shard_0.h5") as shard:
        assert "neighbors" not in shard["configs/0"]
    backend = _open(directory)
    assert backend.stored_neighbors(0) is None


def test_a_structure_reads_the_same_with_and_without_stored_lists(tmp_path):
    with_lists = _open(_stored(tmp_path))
    plain_directory = tmp_path / "plain"
    write_shards(_cases(), plain_directory, shard_size=2, key_spec=KEY_SPEC)
    plain = _open(plain_directory)
    for a, b in zip(with_lists.iter_range(), plain.iter_range(), strict=True):
        assert a.properties.keys() == b.properties.keys()
        assert np.array_equal(a.positions, b.positions)
        assert not any(name.startswith(("edge", "unit_shift")) for name in a.properties)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (
            {"neighbor_list": NeighborListConfig(kind="all_pairs")},
            "without neighbor_cutoff",
        ),
        ({"neighbor_cutoff": 0.0}, "neighbor_cutoff is 0.0"),
    ],
)
def test_the_writer_refuses_a_list_it_cannot_search(tmp_path, options, message):
    with pytest.raises(ValueError, match=message):
        write_shards(
            _cases(), tmp_path / "out", shard_size=2, key_spec=KEY_SPEC, **options
        )


# kind = "stored": read, never searched.


def test_the_stored_kind_reads_the_list_and_searches_nothing(tmp_path, monkeypatch):
    # A default that cannot be built shows the default is never consulted.
    search = resolve_neighbor_search(
        NeighborListConfig(kind=STORED_NEIGHBOR_LIST), default="no_such_backend"
    )
    assert search is None
    backend = _open(_stored(tmp_path))
    stored = backend.stored_neighbors(2)

    def refuse(*args, **kwargs):
        raise AssertionError("a search ran where the stored list was asked for")

    # The stored list equals a search at its cutoff, so only a search that
    # cannot run tells a read from a search.
    import mace_core.data.neighbor_lists as neighbor_lists

    monkeypatch.setattr(neighbor_lists, "get_neighborhood", refuse)
    neighbors = structure_neighbors(
        backend, 2, backend[2], cutoff=CUTOFF, search=search
    )
    assert np.array_equal(neighbors.edge_index, stored.edge_index)


def test_a_shard_without_lists_raises_under_the_stored_kind(tmp_path):
    directory = tmp_path / "plain"
    write_shards(_cases(), directory, shard_size=2, key_spec=KEY_SPEC)
    backend = _open(directory)
    with pytest.raises(DataBackendError, match="stores no neighbour list") as error:
        structure_neighbors(backend, 1, backend[1], cutoff=CUTOFF, search=None)
    assert error.value.index == 1


def test_a_list_at_another_cutoff_raises_under_the_stored_kind(tmp_path):
    backend = _open(_stored(tmp_path))
    with pytest.raises(DataBackendError, match=r"searched at 3.0 A.*cutoff is 4.0 A"):
        structure_neighbors(backend, 0, backend[0], cutoff=4.0, search=None)


def test_a_backend_that_stores_no_lists_raises_under_the_stored_kind():
    memory = InMemoryBackend(configurations())
    with pytest.raises(DataBackendError, match="stores no neighbour lists"):
        structure_neighbors(memory, 0, memory[0], cutoff=CUTOFF, search=None)


def test_a_search_backend_searches(tmp_path):
    backend = _open(_stored(tmp_path))
    searched = structure_neighbors(backend, 0, backend[0], cutoff=2.0, search=ALL_PAIRS)
    assert searched.cutoff == 2.0


def test_stored_is_not_a_search_backend():
    with pytest.raises(NeighborBackendNotAvailableError, match="not a search backend"):
        get_neighbor_backend(STORED_NEIGHBOR_LIST)
    with pytest.raises(NeighborBackendNotAvailableError, match="not a search backend"):
        resolve_neighbor_backend(NeighborListConfig(kind=STORED_NEIGHBOR_LIST))


def test_the_stored_kind_takes_no_settings():
    with pytest.raises(ValueError, match="takes no settings"):
        NeighborListConfig(kind=STORED_NEIGHBOR_LIST, settings={"n_threads": 2})


def test_any_other_kind_resolves_as_before():
    assert resolve_neighbor_search(NeighborListConfig(kind="all_pairs")) is not None
    assert resolve_neighbor_search(None) is not None


def _out_of_range(stored, n_atoms):
    edges = stored["edge_index"][()]
    edges[1, 0] = n_atoms
    return "edge_index", edges


def _aperiodic_image(stored, n_atoms):
    shifts = stored["unit_shifts"][()]
    shifts[0, 2] = 1
    return "unit_shifts", shifts


@pytest.mark.parametrize(
    ("index", "corrupt"),
    [
        (0, lambda stored, n: ("edge_index", stored["edge_index"][()].T)),
        (0, lambda stored, n: ("edge_index", stored["edge_index"][()] + 0.5)),
        (0, _out_of_range),
        # The slab is periodic in x and y only.
        (2, _aperiodic_image),
    ],
    ids=["transposed", "not-integer", "out-of-range", "aperiodic-image"],
)
def test_a_malformed_stored_list_raises_rather_than_reading_as_edges(
    tmp_path, index, corrupt
):
    directory = _stored(tmp_path)
    shard, local = divmod(index, 2)
    with h5py.File(directory / f"shard_{shard}.h5", "a") as handle:
        group = handle[f"configs/{local}"]
        name, replacement = corrupt(group["neighbors"], len(group["atomic_numbers"]))
        del group["neighbors"][name]
        group["neighbors"][name] = replacement
    with pytest.raises(DataBackendError, match="stored neighbour list") as error:
        _open(directory).stored_neighbors(index)
    assert error.value.index == index


def test_stored_is_a_name_no_search_backend_can_register(monkeypatch):
    from importlib.metadata import EntryPoint

    import mace_core.neighbors.backends as backends

    entry = EntryPoint(
        name=STORED_NEIGHBOR_LIST,
        value="mace_core.neighbors.all_pairs:AllPairsBackend",
        group=backends.NEIGHBOR_BACKEND_GROUP,
    )
    monkeypatch.setattr(backends, "entry_points", lambda group: [entry])
    (discovered,) = backends.available_neighbor_backends()
    assert not discovered.loaded
    assert "reserved for the lists" in discovered.reason


@pytest.mark.parametrize("kind", ["stored", "no_such_backend"])
def test_the_writer_refuses_a_backend_that_cannot_search_before_writing(tmp_path, kind):
    directory = tmp_path / "out"
    with pytest.raises(NeighborBackendNotAvailableError, match=kind):
        write_shards(
            _cases(),
            directory,
            shard_size=2,
            key_spec=KEY_SPEC,
            neighbor_cutoff=CUTOFF,
            neighbor_list=NeighborListConfig(kind=kind),
        )
    assert not directory.exists()


def test_a_shard_searched_at_another_cutoff_than_its_manifest_is_refused(tmp_path):
    """Shards put under another preparation's manifest: a list searched at a
    smaller cutoff lacks pairs the manifest's cutoff promises."""
    directory = _stored(tmp_path)
    manifest = json.loads((directory / MANIFEST_NAME).read_text())
    manifest["cutoff"] = CUTOFF + 1.0
    for shard in manifest["shards"]:
        shard["neighbors"]["cutoff"] = CUTOFF + 1.0
    (directory / MANIFEST_NAME).write_text(json.dumps(manifest))
    backend = _open(directory)
    with pytest.raises(DataBackendError, match="searched at"):
        backend.stored_neighbors(0)


def test_each_shard_records_the_cutoff_its_lists_were_searched_at(tmp_path):
    directory = _stored(tmp_path)
    with h5py.File(directory / "shard_0.h5", "r") as shard:
        assert shard.attrs["neighbor_cutoff"] == CUTOFF
    plain = tmp_path / "plain"
    write_shards(_cases(), plain, shard_size=2, key_spec=KEY_SPEC)
    with h5py.File(plain / "shard_0.h5", "r") as shard:
        assert "neighbor_cutoff" not in shard.attrs
