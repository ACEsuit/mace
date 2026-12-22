"""Neighbour lists stored in v2 shards: written on request, read back as a
search returns them, and absent otherwise."""

from __future__ import annotations

import json

import h5py
import numpy as np
import pytest
from mace_core.data import (
    DataBackendError,
    StoredNeighbors,
    open_dataset,
)
from mace_core.data.conformance import _same, _same_sequence
from mace_core.data_spec import MANIFEST_NAME
from mace_core.neighbors import (
    NeighborBackendNotAvailableError,
    SearchedNeighborListConfig,
    get_neighbor_backend,
    get_neighborhood,
)
from mace_core.neighbors.all_pairs import AllPairsBackend
from mace_core_shard_fixtures import KEY_SPEC, configuration, write_dataset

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
    options.setdefault("neighbor_list", SearchedNeighborListConfig())
    write_dataset(
        cases or _cases(),
        directory,
        shard_size=2,
        key_spec=KEY_SPEC,
        cutoff=CUTOFF,
        **options,
    )
    return directory


def _stored_list(backend, index):
    return backend.read_with_neighbors(index)[1]


def _open(directory):
    return open_dataset(directory, format="hdf5", key_spec=KEY_SPEC)


@pytest.mark.parametrize("processes", [1, 2])
def test_a_stored_list_is_the_search_at_its_cutoff(tmp_path, processes):
    backend = _open(_stored(tmp_path, processes=processes))
    assert isinstance(backend, StoredNeighbors)
    for index, case in enumerate(_cases()):
        searched = get_neighborhood(
            case.positions, CUTOFF, pbc=case.pbc, cell=case.cell, backend=ALL_PAIRS
        )
        stored = _stored_list(backend, index)
        assert stored is not None
        assert stored.cutoff == CUTOFF
        for field in ("edge_index", "unit_shifts", "shifts"):
            assert np.array_equal(getattr(stored, field), getattr(searched, field)), (
                field
            )
            assert getattr(stored, field).dtype == getattr(searched, field).dtype, field
            assert not getattr(stored, field).flags.writeable
    assert _stored_list(backend, 0).edge_index.shape[1] > 2, "no image was stored"
    assert _stored_list(backend, 3).edge_index.shape == (2, 0)


def test_indices_are_int32_and_unit_shifts_int8_on_disk(tmp_path):
    directory = _stored(tmp_path)
    with h5py.File(directory / "shard_0.h5") as shard:
        stored = shard["neighbors"]
        assert stored["edge_index"].dtype == np.int32
        assert stored["unit_shifts"].dtype == np.int8
        assert set(stored) == {"edge_offsets", "edge_index", "unit_shifts"}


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
    write_dataset(
        [tiny, tiny],
        directory,
        shard_size=2,
        key_spec=KEY_SPEC,
        cutoff=2.0,
        neighbor_list=SearchedNeighborListConfig(),
    )
    with h5py.File(directory / "shard_0.h5") as shard:
        assert shard["neighbors/unit_shifts"].dtype == np.int16
    stored = _stored_list(_open(directory), 0)
    assert stored.unit_shifts[:, 0].max() == 199


def test_the_manifest_records_the_cutoff_and_the_backend_once(tmp_path):
    directory = _stored(
        tmp_path, neighbor_list=SearchedNeighborListConfig(backend="all_pairs")
    )
    manifest = json.loads((directory / MANIFEST_NAME).read_text())
    assert manifest["cutoff"] == CUTOFF
    assert manifest["stored_neighbors_backend"] == "all_pairs"
    assert all(set(shard) == {"name", "n_structures"} for shard in manifest["shards"])


def test_parallel_writers_store_the_same_lists_as_one_writer(tmp_path):
    """Each writer process resolves the backend by name and searches its own
    shards; the lists match the ones a single writer stores."""
    serial = _open(_stored(tmp_path / "serial"))
    parallel = _open(
        _stored(
            tmp_path / "parallel",
            processes=2,
            neighbor_list=SearchedNeighborListConfig(backend="all_pairs"),
        )
    )
    for index in range(len(_cases())):
        one, other = _stored_list(serial, index), _stored_list(parallel, index)
        for field in ("edge_index", "unit_shifts", "shifts"):
            assert np.array_equal(getattr(one, field), getattr(other, field)), field
    assert _stored_list(parallel, 0).edge_index.shape[1] > 0


def test_without_a_list_section_nothing_is_stored_and_the_manifest_says_null(
    tmp_path,
):
    directory = tmp_path / "plain"
    write_dataset(_cases(), directory, shard_size=2, key_spec=KEY_SPEC, cutoff=CUTOFF)
    manifest = json.loads((directory / MANIFEST_NAME).read_text())
    assert manifest["stored_neighbors_backend"] is None
    with h5py.File(directory / "shard_0.h5") as shard:
        assert "neighbors" not in shard
    backend = _open(directory)
    assert _stored_list(backend, 0) is None


def test_a_structure_reads_the_same_with_and_without_stored_lists(tmp_path):
    with_lists = _open(_stored(tmp_path))
    plain_directory = tmp_path / "plain"
    write_dataset(_cases(), plain_directory, shard_size=2, key_spec=KEY_SPEC)
    plain = _open(plain_directory)
    assert _same_sequence(list(with_lists.iter_range()), list(plain.iter_range()))
    for index in range(len(plain)):
        read, _ = with_lists.read_with_neighbors(index)
        assert _same(read, plain[index])
        assert _same(plain.read_with_neighbors(index)[0], plain[index])


def test_the_writer_refuses_lists_without_a_cutoff_to_search_at(tmp_path):
    with pytest.raises(ValueError, match="none is given"):
        write_dataset(
            _cases(),
            tmp_path / "out",
            shard_size=2,
            key_spec=KEY_SPEC,
            neighbor_list=SearchedNeighborListConfig(backend="all_pairs"),
        )
    assert not (tmp_path / "out").exists()


def _not_integer(edges, shifts, start, stop, n_atoms):
    return edges + 0.5, shifts


def _out_of_range(edges, shifts, start, stop, n_atoms):
    edges[1, start] = n_atoms
    return edges, shifts


def _aperiodic_image(edges, shifts, start, stop, n_atoms):
    shifts[start, 2] = 1
    return edges, shifts


@pytest.mark.parametrize(
    ("index", "corrupt"),
    [
        (0, _not_integer),
        (0, _out_of_range),
        # The slab is periodic in x and y only.
        (2, _aperiodic_image),
    ],
    ids=["not-integer", "out-of-range", "aperiodic-image"],
)
def test_a_malformed_stored_list_raises_rather_than_reading_as_edges(
    tmp_path, index, corrupt
):
    directory = _stored(tmp_path)
    shard, local = divmod(index, 2)
    with h5py.File(directory / f"shard_{shard}.h5", "a") as handle:
        stored = handle["neighbors"]
        start, stop = stored["edge_offsets"][local : local + 2]
        atoms = handle["atom_offsets"][local : local + 2]
        edges, shifts = corrupt(
            stored["edge_index"][()],
            stored["unit_shifts"][()],
            start,
            stop,
            int(atoms[1] - atoms[0]),
        )
        del stored["edge_index"], stored["unit_shifts"]
        stored["edge_index"], stored["unit_shifts"] = edges, shifts
    with pytest.raises(DataBackendError, match="stored neighbour list") as error:
        _stored_list(_open(directory), index)
    assert error.value.index == index


@pytest.mark.parametrize(
    ("field", "resize", "message"),
    [
        ("edge_index", lambda edges: np.concatenate([edges, edges[:1]]), "edge_index"),
        ("unit_shifts", lambda shifts: shifts[:-1], "unit_shifts"),
        (
            "unit_shifts",
            lambda shifts: np.concatenate([shifts, shifts[:1]]),
            "unit_shifts",
        ),
    ],
    ids=["three-rows", "shifts-short", "shifts-long"],
)
def test_an_edge_column_of_the_wrong_shape_is_refused_before_any_list_is_read(
    tmp_path, field, resize, message
):
    directory = _stored(tmp_path)
    with h5py.File(directory / "shard_1.h5", "a") as handle:
        stored = handle["neighbors"]
        column = resize(stored[field][()])
        del stored[field]
        stored[field] = column
    # The first structure of the shard is as good as any: the open refuses.
    with pytest.raises(DataBackendError, match=f"{message} has shape") as error:
        _stored_list(_open(directory), 2)
    assert error.value.index == 2


def test_edge_offsets_that_do_not_partition_the_edges_are_refused(tmp_path):
    directory = _stored(tmp_path)
    with h5py.File(directory / "shard_0.h5", "a") as handle:
        offsets = handle["neighbors/edge_offsets"][()]
        offsets[-1] += 1
        del handle["neighbors/edge_offsets"]
        handle["neighbors/edge_offsets"] = offsets
    with pytest.raises(DataBackendError, match="edge_offsets does not partition"):
        _stored_list(_open(directory), 0)


def test_the_writer_refuses_a_backend_that_cannot_search_before_writing(tmp_path):
    backend = "no_such_backend"
    parent = tmp_path / "parent"
    with pytest.raises(NeighborBackendNotAvailableError, match=backend):
        write_dataset(
            _cases(),
            parent / "out",
            shard_size=2,
            key_spec=KEY_SPEC,
            cutoff=CUTOFF,
            neighbor_list=SearchedNeighborListConfig(backend=backend),
        )
    # The writer creates the parent before the first shard.
    assert not parent.exists()


def test_a_structure_whose_search_crashes_is_named(tmp_path, monkeypatch):
    class Crashes(AllPairsBackend):
        def search(self, positions, cutoff, geometry):
            if len(positions) == 3:
                raise RuntimeError("the box matrix is not invertible")
            return super().search(positions, cutoff, geometry)

    monkeypatch.setattr(
        "mace_core.data_spec.shard_writer.resolve_neighbor_backend",
        lambda config: Crashes(),
    )
    with pytest.raises(ValueError, match="structure 2: the box matrix"):
        write_dataset(
            _cases(),
            tmp_path / "out",
            shard_size=2,
            key_spec=KEY_SPEC,
            cutoff=CUTOFF,
            neighbor_list=SearchedNeighborListConfig(backend="all_pairs"),
        )


def test_a_shard_searched_at_another_cutoff_than_its_manifest_is_refused(tmp_path):
    """Shards put under another preparation's manifest: a list searched at a
    smaller cutoff lacks pairs the manifest's cutoff promises."""
    directory = _stored(tmp_path)
    manifest = json.loads((directory / MANIFEST_NAME).read_text())
    manifest["cutoff"] = CUTOFF + 1.0
    (directory / MANIFEST_NAME).write_text(json.dumps(manifest))
    backend = _open(directory)
    with pytest.raises(DataBackendError, match="searched at"):
        _stored_list(backend, 0)


def test_each_shard_records_the_cutoff_its_lists_were_searched_at(tmp_path):
    directory = _stored(tmp_path)
    with h5py.File(directory / "shard_0.h5", "r") as shard:
        assert shard.attrs["neighbor_cutoff"] == CUTOFF
    plain = tmp_path / "plain"
    write_dataset(_cases(), plain, shard_size=2, key_spec=KEY_SPEC, cutoff=CUTOFF)
    with h5py.File(plain / "shard_0.h5", "r") as shard:
        assert "neighbor_cutoff" not in shard.attrs
