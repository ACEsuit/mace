"""The v2 shard format: the writer, the manifest, and what each records.

The manifest is a file format, so its field set and its version are pinned
the way a checkpoint schema is: a field added or renamed shows up here.
"""

from __future__ import annotations

import ast
import errno
import json
import os
import pickle
import stat
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from mace_core.data import (
    DataBackendError,
    DataBackendNotAvailableError,
    KeySpecification,
    open_dataset,
)
from mace_core.data.backends import hdf5 as hdf5_module
from mace_core.data.backends.hdf5 import HDF5Backend
from mace_core.data.backends.hdf5 import _OpenFiles as OpenFiles
from mace_core.data_spec import (
    MANIFEST_NAME,
    SCHEMA_VERSION,
    ReadOptions,
    read_manifest,
    shard_format,
    write_shards,
)
from mace_core_shard_fixtures import (
    ISOLATED_ATOM_ENERGIES,
    KEY_SPEC,
    READ_OPTIONS,
    STATISTICS,
    configurations,
    write_prepared,
)

DATA_LAYER = Path(__file__).resolve().parents[1] / "src" / "mace_core"


def _manifest(directory: Path) -> dict:
    return json.loads((directory / MANIFEST_NAME).read_text())


def test_the_manifest_is_this_version_with_these_fields(tmp_path):
    """One snapshot of the file format, nested records included: a field
    added, renamed or removed at any level changes it, and so must the version
    beside it."""
    manifest = _manifest(write_prepared(tmp_path, neighbor_cutoff=5.0))
    assert manifest["schema_version"] == SCHEMA_VERSION == "1.0"
    assert {
        "manifest": set(manifest),
        "shard": set(manifest["shards"][0]),
        "neighbors": set(manifest["shards"][0]["neighbors"]),
        "key_spec": set(manifest["key_spec"]),
        "statistics": set(manifest["statistics"]),
        "read_options": set(manifest["read_options"]),
    } == {
        "manifest": {
            "schema_version",
            "shards",
            "key_spec",
            "atomic_numbers",
            "cutoff",
            "e0_provenance",
            "statistics",
            "label_counts",
            "isolated_atom_energies",
            "read_options",
        },
        "shard": {"name", "n_structures", "neighbors"},
        "neighbors": {"cutoff", "backend"},
        "key_spec": {"graph_keys", "atom_keys"},
        "statistics": {
            "cutoff",
            "atomic_energies",
            "e0_source",
            "n_edges",
            "n_receivers",
            "energy_mean",
            "energy_std",
            "rms_forces",
            "rms_dipoles",
        },
        "read_options": {"config_type_weights", "keep_isolated_atoms"},
    }


def test_uneven_shards_have_an_exact_length(tmp_path):
    """(2, 2, 1) structures are five, counted from the manifest."""
    prepared = write_prepared(tmp_path)
    assert [s["n_structures"] for s in _manifest(prepared)["shards"]] == [2, 2, 1]
    assert len(open_dataset(prepared, format="hdf5", key_spec=KEY_SPEC)) == 5


def test_the_shards_are_listed_in_reading_order_under_the_prefix(tmp_path):
    manifest = _manifest(write_prepared(tmp_path))
    assert [s["name"] for s in manifest["shards"]] == [
        "train_0.h5",
        "train_1.h5",
        "train_2.h5",
    ]


def test_the_statistics_round_trip_through_json_with_real_types(tmp_path):
    directory = write_prepared(tmp_path)
    stored = _manifest(directory)["statistics"]
    assert stored["atomic_energies"] == {"1": -13.6, "8": -2041.5}
    assert isinstance(stored["n_edges"], int)
    statistics = HDF5Backend.open(str(directory), key_spec=KEY_SPEC).statistics()
    assert statistics == STATISTICS
    assert statistics is not None
    assert statistics.atomic_energies == {1: -13.6, 8: -2041.5}


def test_the_manifest_records_what_the_dataset_was_prepared_with(tmp_path):
    backend = HDF5Backend.open(str(write_prepared(tmp_path)), key_spec=KEY_SPEC)
    manifest = backend.metadata()
    assert manifest.key_spec == KEY_SPEC
    assert manifest.atomic_numbers == [1, 8]
    assert manifest.cutoff == STATISTICS.cutoff
    assert manifest.e0_provenance == "isolated atoms in train.xyz"
    assert manifest.read_options == READ_OPTIONS
    assert backend.isolated_atom_energies() == ISOLATED_ATOM_ENERGIES


def test_the_writer_counts_the_labelled_structures_per_property(tmp_path):
    counts = _manifest(write_prepared(tmp_path))["label_counts"]
    assert set(counts) == set(KEY_SPEC.property_names())
    assert counts["energy"] == counts["forces"] == counts["label"] == 5
    assert counts["stress"] == 3
    assert counts["dipole"] == counts["magmom"] == 0


def test_a_manifest_without_statistics_records_none(tmp_path):
    directory = tmp_path / "valid"
    manifest = write_shards(
        configurations(), directory, shard_size=4, key_spec=KEY_SPEC
    )
    assert manifest.statistics is None and manifest.cutoff is None
    assert manifest.read_options == ReadOptions()
    assert HDF5Backend.open(str(directory), key_spec=KEY_SPEC).statistics() is None


def test_the_dataset_json_path_opens_the_dataset_too(tmp_path):
    directory = write_prepared(tmp_path)
    assert len(open_dataset(directory / MANIFEST_NAME, key_spec=KEY_SPEC)) == 5


def test_a_text_none_stays_text_and_a_missing_value_stays_missing(tmp_path):
    """The frozen tree's ``"None"`` sentinel would turn the first into the
    second."""
    backend = open_dataset(write_prepared(tmp_path), format="hdf5", key_spec=KEY_SPEC)
    assert backend[4].config_type == "None"
    assert backend[1].properties["stress"] is None
    assert backend[1].property_weights["stress"] == 0.0
    assert backend[3].cell is None and backend[3].pbc is None


def test_a_property_the_reader_does_not_declare_is_left_out(tmp_path):
    backend = open_dataset(
        write_prepared(tmp_path),
        format="hdf5",
        key_spec=KeySpecification.from_defaults(),
    )
    assert "label" not in backend[0].properties


def test_a_property_the_dataset_does_not_hold_reads_as_missing(tmp_path):
    spec = KEY_SPEC.copy().add_embedding_features({"spin_state": {"per": "graph"}})
    backend = open_dataset(write_prepared(tmp_path), format="hdf5", key_spec=spec)
    assert backend[0].properties["spin_state"] is None
    assert backend[0].property_weights["spin_state"] == 0.0


def test_parallel_writing_gives_the_same_dataset(tmp_path):
    serial = write_shards(
        configurations(), tmp_path / "s", shard_size=2, key_spec=KEY_SPEC
    )
    parallel = write_shards(
        configurations(), tmp_path / "p", shard_size=2, key_spec=KEY_SPEC, processes=3
    )
    assert serial == parallel
    one = open_dataset(tmp_path / "s", format="hdf5", key_spec=KEY_SPEC)
    two = open_dataset(tmp_path / "p", format="hdf5", key_spec=KEY_SPEC)
    for a, b in zip(one.iter_range(), two.iter_range(), strict=True):
        assert (a.positions == b.positions).all()


def test_an_opened_backend_is_a_source_for_the_writer(tmp_path):
    """A dataset is re-sharded straight from another backend, read by index."""
    source = open_dataset(write_prepared(tmp_path), format="hdf5", key_spec=KEY_SPEC)
    manifest = write_shards(source, tmp_path / "again", shard_size=3, key_spec=KEY_SPEC)
    assert [s.n_structures for s in manifest.shards] == [3, 2]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"shard_size": 0}, "shard_size"),
        ({"processes": 0}, "processes"),
        ({"prefix": "sub/train"}, "prefix"),
        ({"cutoff": 4.0, "statistics": STATISTICS}, "statistics were measured"),
        ({"neighbor_cutoff": 3.0, "statistics": STATISTICS}, "lists were searched"),
        ({"neighbor_cutoff": True}, "neighbor_cutoff is True"),
        ({"neighbor_cutoff": "3"}, "neighbor_cutoff is '3'"),
        ({"atomic_numbers": [8]}, r"elements \[1\]"),
    ],
)
def test_the_writer_refuses_what_it_cannot_record(
    tmp_path, arguments: dict[str, Any], message
):
    options: dict[str, Any] = {"shard_size": 2, "key_spec": KEY_SPEC, **arguments}
    with pytest.raises(ValueError, match=message):
        write_shards(configurations(), tmp_path / "out", **options)


def test_the_writer_refuses_a_structure_missing_a_declared_property(tmp_path):
    spec = KEY_SPEC.copy().add_embedding_features({"spin_state": {"per": "graph"}})
    with pytest.raises(ValueError, match=r"structure 0.*spin_state"):
        write_shards(configurations(), tmp_path / "out", shard_size=2, key_spec=spec)


def test_the_writer_refuses_nothing_to_write(tmp_path):
    with pytest.raises(ValueError, match="no structures"):
        write_shards([], tmp_path / "out", shard_size=2, key_spec=KEY_SPEC)


def test_the_writer_does_not_overwrite_a_dataset(tmp_path):
    directory = write_prepared(tmp_path)
    with pytest.raises(FileExistsError, match=MANIFEST_NAME):
        write_shards(configurations(), directory, shard_size=2, key_spec=KEY_SPEC)


# Reading the manifest: the version comes first, then the schema.


def _rewrite(directory: Path, **changes) -> None:
    manifest = _manifest(directory)
    manifest.update(changes)
    (directory / MANIFEST_NAME).write_text(json.dumps(manifest))


@pytest.mark.parametrize("version", ["1.1", "2.0", "0.9", "1", 1])
def test_a_manifest_of_another_version_is_refused_with_a_way_out(tmp_path, version):
    directory = write_prepared(tmp_path)
    _rewrite(directory, schema_version=version)
    with pytest.raises(DataBackendError, match="schema_version"):
        read_manifest(directory)


def test_a_newer_minor_is_refused_for_its_version_not_its_new_fields(tmp_path):
    directory = write_prepared(tmp_path)
    _rewrite(directory, schema_version="1.1", a_field_from_the_future=True)
    with pytest.raises(DataBackendError, match="Prepare the dataset again"):
        read_manifest(directory)


def test_a_manifest_without_a_version_is_refused(tmp_path):
    directory = write_prepared(tmp_path)
    manifest = _manifest(directory)
    del manifest["schema_version"]
    (directory / MANIFEST_NAME).write_text(json.dumps(manifest))
    with pytest.raises(DataBackendError, match="no schema_version"):
        read_manifest(directory)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"unknown_field": 1}, "unknown_field"),
        ({"atomic_numbers": [8, 1]}, "sorted"),
        ({"label_counts": {"energy": 5}}, "label_counts"),
        ({"cutoff": 4.0}, "statistics were measured"),
        ({"shards": []}, "shards"),
    ],
)
def test_a_manifest_that_breaks_the_schema_is_refused(tmp_path, changes, message):
    directory = write_prepared(tmp_path)
    _rewrite(directory, **changes)
    with pytest.raises(DataBackendError, match=message):
        read_manifest(directory)


def test_a_manifest_naming_a_shard_outside_the_directory_is_refused(tmp_path):
    directory = write_prepared(tmp_path)
    manifest = _manifest(directory)
    manifest["shards"][0]["name"] = "../elsewhere.h5"
    (directory / MANIFEST_NAME).write_text(json.dumps(manifest))
    with pytest.raises(DataBackendError, match="not a file name"):
        read_manifest(directory)


def test_the_data_layer_neither_imports_ast_nor_evaluates(tmp_path):
    for module in [
        *(DATA_LAYER / "data").rglob("*.py"),
        *(DATA_LAYER / "data_spec").rglob("*.py"),
    ]:
        tree = ast.parse(module.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import | ast.ImportFrom):
                names = [alias.name for alias in node.names]
                assert "ast" not in names and getattr(node, "module", None) != "ast", (
                    module
                )
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in ("eval", "exec"), module


# The v2 writer and reader: refusals, cleanup, open files, and directories.


def test_the_writer_refuses_a_bad_manifest_value_before_writing_a_shard(tmp_path):
    directory = tmp_path / "out"
    with pytest.raises(ValueError, match="isolated_atom_energies"):
        write_shards(
            configurations(),
            directory,
            shard_size=2,
            key_spec=KEY_SPEC,
            isolated_atom_energies={0: 1.0},
        )
    assert not directory.exists()


def test_the_writer_stores_only_the_declared_properties(tmp_path):
    directory = tmp_path / "defaults"
    write_shards(
        configurations(),
        directory,
        shard_size=5,
        key_spec=KeySpecification.from_defaults(),
    )
    with h5py.File(directory / "shard_0.h5") as shard:
        assert "label" not in shard["properties"]
        assert "label" not in set(shard.attrs["absent_properties"])


def test_a_recorded_property_neither_stored_nor_absent_raises(tmp_path):
    directory = write_prepared(tmp_path)
    with h5py.File(directory / "train_0.h5", "a") as shard:
        del shard["properties/stress"]
    backend = HDF5Backend.open(str(directory), key_spec=KEY_SPEC)
    with pytest.raises(
        DataBackendError, match=r"\['stress'\] are neither stored"
    ) as error:
        backend[1]
    assert error.value.index == 1


@pytest.mark.parametrize("change", ["drop-last", "unordered"])
def test_atom_offsets_that_do_not_partition_the_atoms_are_refused(tmp_path, change):
    """Offsets slice positions and atomic numbers alike, so a wrong one would
    read a consistent but wrong structure; the shard is refused on opening."""
    directory = write_prepared(tmp_path)
    with h5py.File(directory / "train_0.h5", "a") as shard:
        offsets = shard["atom_offsets"][()]
        if change == "drop-last":
            offsets[-1] -= 1
        else:
            offsets[1], offsets[2] = offsets[2], offsets[1]
        del shard["atom_offsets"]
        shard["atom_offsets"] = offsets
    backend = HDF5Backend.open(str(directory), key_spec=KEY_SPEC)
    with pytest.raises(DataBackendError, match="atom_offsets does not partition"):
        backend[0]


def test_a_shard_holding_another_count_than_the_manifest_raises(tmp_path):
    directory = write_prepared(tmp_path)
    _rewrite_shard_count(directory, 1, 3)
    backend = HDF5Backend.open(str(directory), key_spec=KEY_SPEC)
    with pytest.raises(
        DataBackendError, match="holds 2 structures and the manifest says 3"
    ):
        backend[2]


def _rewrite_shard_count(directory: Path, shard: int, count: int) -> None:
    manifest = _manifest(directory)
    manifest["shards"][shard]["n_structures"] = count
    (directory / MANIFEST_NAME).write_text(json.dumps(manifest))


def test_a_shard_of_another_schema_version_raises(tmp_path):
    directory = write_prepared(tmp_path)
    with h5py.File(directory / "train_0.h5", "a") as shard:
        shard.attrs["schema_version"] = "2.0"
    backend = HDF5Backend.open(str(directory), key_spec=KEY_SPEC)
    with pytest.raises(DataBackendError, match=r"schema_version '2\.0'"):
        backend[0]


def test_a_file_without_the_shard_marker_raises(tmp_path):
    directory = write_prepared(tmp_path)
    with h5py.File(directory / "train_0.h5", "a") as shard:
        del shard.attrs["format"]
    backend = HDF5Backend.open(str(directory), key_spec=KEY_SPEC)
    with pytest.raises(DataBackendError, match="not a v2 shard"):
        backend[0]


def test_a_property_a_shard_cannot_store_is_refused_naming_the_structure(tmp_path):
    items = configurations()
    items[2].properties["label"] = [object()]
    with pytest.raises(ValueError, match="structure 2: property 'label'"):
        write_shards(items, tmp_path / "out", shard_size=2, key_spec=KEY_SPEC)


def test_a_dataset_without_a_manifest_is_refused(tmp_path):
    with pytest.raises(DataBackendError, match="no manifest"):
        read_manifest(tmp_path)


@pytest.mark.parametrize("content", ["{not json", "[1, 2]"])
def test_a_manifest_that_is_not_a_json_object_is_refused(tmp_path, content):
    (tmp_path / MANIFEST_NAME).write_text(content)
    with pytest.raises(DataBackendError, match=r"unreadable|not a JSON object"):
        read_manifest(tmp_path)


def test_more_shards_than_writers_keeps_the_order(tmp_path):
    """Five shards through two writers: the writer waits for the oldest shard
    before it reads the next, and the manifest keeps the reading order."""
    manifest = write_shards(
        configurations(), tmp_path / "out", shard_size=1, key_spec=KEY_SPEC, processes=2
    )
    assert [s.name for s in manifest.shards] == [f"shard_{i}.h5" for i in range(5)]
    backend = HDF5Backend.open(str(tmp_path / "out"), key_spec=KEY_SPEC)
    assert [s.properties["energy"] for s in backend.iter_range()] == [
        -10.0,
        -11.0,
        -12.0,
        -13.0,
        -14.0,
    ]


def test_the_manifest_does_not_share_the_writers_key_specification(tmp_path):
    spec = KEY_SPEC.copy()
    manifest = write_shards(
        configurations(), tmp_path / "out", shard_size=5, key_spec=spec
    )
    spec.add_embedding_features({"later": {"per": "graph"}})
    assert "later" not in manifest.key_spec.graph_keys


def test_a_failed_write_leaves_no_shard_behind(tmp_path):
    """Shards without their manifest are files no backend can open."""
    items = configurations()
    items[3].properties["label"] = [object()]
    directory = tmp_path / "out"
    with pytest.raises(ValueError, match="structure 3"):
        write_shards(items, directory, shard_size=2, key_spec=KEY_SPEC)
    assert not list(directory.iterdir())


@pytest.mark.parametrize("processes", [1, 2])
def test_structures_of_two_heads_are_refused(tmp_path, processes):
    """A dataset stores no head, so two heads would read back as one."""
    import dataclasses

    items = [
        dataclasses.replace(item, head="other" if index == 3 else item.head)
        for index, item in enumerate(configurations())
    ]
    directory = tmp_path / "out"
    with pytest.raises(ValueError, match="structure 3: its head is 'other'"):
        write_shards(
            items, directory, shard_size=2, key_spec=KEY_SPEC, processes=processes
        )
    assert not list(directory.iterdir())


def test_a_property_name_with_a_slash_is_refused_before_writing(tmp_path):
    spec = KEY_SPEC.copy().add_embedding_features({"energy/pbe": {"per": "graph"}})
    directory = tmp_path / "out"
    with pytest.raises(ValueError, match="'energy/pbe'"):
        write_shards(configurations(), directory, shard_size=2, key_spec=spec)
    assert not directory.exists()


def test_a_text_subclass_and_a_numpy_table_are_written(tmp_path):
    items = configurations()
    items[0].properties["label"] = np.str_("numpy text")
    manifest = write_shards(
        items,
        tmp_path / "out",
        shard_size=5,
        key_spec=KEY_SPEC,
        atomic_numbers=np.array([8, 1]),
    )
    assert manifest.atomic_numbers == [1, 8]
    backend = HDF5Backend.open(str(tmp_path / "out"), key_spec=KEY_SPEC)
    assert backend[0].properties["label"] == "numpy text"


def test_a_value_h5py_cannot_store_names_the_structure(tmp_path):
    items = configurations()
    items[1].properties["total_spin"] = 2**70
    with pytest.raises(ValueError, match="structure 1"):
        write_shards(items, tmp_path / "out", shard_size=5, key_spec=KEY_SPEC)


def test_without_statistics_the_cutoff_is_the_neighbour_cutoff(tmp_path):
    manifest = write_shards(
        configurations(),
        tmp_path / "out",
        shard_size=5,
        key_spec=KEY_SPEC,
        neighbor_cutoff=3.0,
    )
    assert manifest.cutoff == 3.0


def test_the_least_recently_read_file_is_closed_first():
    closed = []

    class Handle:
        def __init__(self, part):
            self.part = part

        def close(self):
            closed.append(self.part)

    files = OpenFiles(capacity=2)
    for part in (0, 1, 0, 2, 1):
        files.get(part, lambda part=part: Handle(part))
    assert closed == [1, 0]
    assert pickle.loads(pickle.dumps(files)).get(5, lambda: Handle(5)).part == 5


def test_a_forked_process_opens_its_own_files(monkeypatch):
    """libhdf5 does not support a file used across a fork."""
    closed = []

    class Handle:
        def close(self):
            closed.append(self)

    files = OpenFiles()
    inherited = files.get(0, Handle)
    monkeypatch.setattr(hdf5_module.os, "getpid", lambda: -1)
    own = files.get(0, Handle)
    assert own is not inherited
    assert closed == [inherited]
    assert files.get(0, Handle) is own


def test_more_shards_than_stay_open_are_read_and_reread(tmp_path):
    many = [c for _ in range(14) for c in configurations()]
    write_shards(many, tmp_path / "many", shard_size=1, key_spec=KEY_SPEC)
    backend = HDF5Backend.open(str(tmp_path / "many"), key_spec=KEY_SPEC)
    order = list(range(len(many))) + list(reversed(range(len(many))))
    energies = [backend[index].properties["energy"] for index in order]
    assert energies == [many[index].properties["energy"] for index in order]


def test_orphaned_shards_are_claimed_by_no_backend(tmp_path):
    """A directory of v2 shards without its manifest is not a dataset."""
    directory = write_prepared(tmp_path)
    (directory / MANIFEST_NAME).unlink()
    with pytest.raises(DataBackendNotAvailableError, match="no dataset backend"):
        open_dataset(directory, key_spec=KEY_SPEC)


def test_a_file_of_a_shards_name_is_refused_and_kept(tmp_path):
    directory = tmp_path / "out"
    directory.mkdir()
    (directory / "shard_2.h5").write_bytes(b"someone else's file")
    with pytest.raises(FileExistsError, match=r"shard_2\.h5"):
        write_shards(configurations(), directory, shard_size=2, key_spec=KEY_SPEC)
    assert sorted(path.name for path in directory.iterdir()) == ["shard_2.h5"]
    assert (directory / "shard_2.h5").read_bytes() == b"someone else's file"


def _without_hard_links(monkeypatch) -> None:
    """The filesystem refuses ``os.link``, as exFAT and some FUSE mounts do."""

    def refuse(*args, **kwargs):
        raise OSError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(shard_format.os, "link", refuse)


@pytest.mark.parametrize("hard_links", [True, False])
def test_a_manifest_another_writer_puts_here_is_kept(tmp_path, monkeypatch, hard_links):
    """Two writers in one directory: the one that finishes second removes its
    own shards and leaves the other's manifest as it is."""
    if not hard_links:
        _without_hard_links(monkeypatch)
    directory = tmp_path / "out"
    write_all = shard_format._write_all

    def finished_meanwhile(*args, **kwargs):
        results = write_all(*args, **kwargs)
        (directory / MANIFEST_NAME).write_text("the other writer's manifest")
        return results

    monkeypatch.setattr(shard_format, "_write_all", finished_meanwhile)
    with pytest.raises(FileExistsError, match="another writer"):
        write_shards(
            configurations(), directory, shard_size=2, key_spec=KEY_SPEC, prefix="a"
        )
    assert sorted(path.name for path in directory.iterdir()) == [MANIFEST_NAME]
    assert (directory / MANIFEST_NAME).read_text() == "the other writer's manifest"


def test_without_hard_links_the_manifest_is_published_by_a_rename(
    tmp_path, monkeypatch
):
    _without_hard_links(monkeypatch)
    directory = tmp_path / "out"
    write_shards(configurations(), directory, shard_size=2, key_spec=KEY_SPEC)
    assert sorted(path.name for path in directory.iterdir()) == [
        MANIFEST_NAME,
        "shard_0.h5",
        "shard_1.h5",
        "shard_2.h5",
    ]
    assert len(HDF5Backend.open(str(directory), key_spec=KEY_SPEC)) == 5


def test_the_manifest_and_shards_are_readable_as_any_new_file(tmp_path):
    """A shared dataset is opened by other users: the files get the mode
    ``open`` gives, not an owner-only one."""
    previous = os.umask(0o022)
    try:
        directory = tmp_path / "out"
        write_shards(configurations(), directory, shard_size=2, key_spec=KEY_SPEC)
    finally:
        os.umask(previous)
    modes = {
        path.name: stat.S_IMODE(path.stat().st_mode) for path in directory.iterdir()
    }
    assert set(modes.values()) == {0o644}, modes


def test_an_integer_cutoff_is_a_length(tmp_path):
    directory = tmp_path / "out"
    manifest = write_shards(
        configurations(),
        directory,
        shard_size=5,
        key_spec=KEY_SPEC,
        cutoff=3,
        neighbor_cutoff=3,
    )
    assert manifest.cutoff == 3.0
    assert manifest.shards[0].neighbors is not None
    assert manifest.shards[0].neighbors.cutoff == 3.0
    record = _manifest(directory)
    record["cutoff"] = 3
    record["shards"][0]["neighbors"]["cutoff"] = 3
    (directory / MANIFEST_NAME).write_text(json.dumps(record))
    assert read_manifest(directory).cutoff == 3.0


def test_a_manifest_counting_more_labels_than_structures_is_refused(tmp_path):
    directory = write_prepared(tmp_path)
    manifest = _manifest(directory)
    manifest["label_counts"]["energy"] = 6
    (directory / MANIFEST_NAME).write_text(json.dumps(manifest))
    with pytest.raises(DataBackendError, match="exceed the 5 structures"):
        read_manifest(directory)


def test_a_manifest_listing_a_shard_twice_is_refused(tmp_path):
    directory = write_prepared(tmp_path)
    manifest = _manifest(directory)
    manifest["shards"][1]["name"] = manifest["shards"][0]["name"]
    (directory / MANIFEST_NAME).write_text(json.dumps(manifest))
    with pytest.raises(DataBackendError, match="listed more than once"):
        read_manifest(directory)


def _round_trip(tmp_path: Path, values: list[Any], name: str = "label") -> list[Any]:
    """``values`` written as property ``name`` of the fixture structures and
    read back, in order."""
    items = configurations(len(values))
    for item, value in zip(items, values, strict=True):
        item.properties[name] = value
        item.property_weights[name] = 0.0 if value is None else 1.0
    write_shards(items, tmp_path / "out", shard_size=len(values), key_spec=KEY_SPEC)
    backend = HDF5Backend.open(str(tmp_path / "out"), key_spec=KEY_SPEC)
    return [backend[index].properties[name] for index in range(len(values))]


@pytest.mark.parametrize(
    "values",
    [
        # One shape for every value.
        [np.arange(3.0), None, np.ones(3), np.zeros(3), np.full(3, 2.0)],
        # A different shape in each structure, a scalar among them.
        [np.arange(3.0), np.ones((2, 2)), None, 4.5, np.zeros(0)],
        # Text and numbers in one property.
        ["a", 1.5, None, np.ones(2), ""],
    ],
    ids=["fixed", "ragged", "mixed-kinds"],
)
def test_a_property_of_any_shape_and_kind_round_trips(tmp_path, values):
    read = _round_trip(tmp_path, values)
    for written, back in zip(values, read, strict=True):
        if written is None:
            assert back is None
        elif isinstance(written, str):
            assert back == written and isinstance(back, str)
        elif isinstance(written, float):
            assert back == written and isinstance(back, float)
        else:
            assert isinstance(back, np.ndarray)
            assert back.shape == written.shape
            np.testing.assert_array_equal(back, written)


def test_a_property_s_numbers_share_the_common_dtype_of_the_shard(tmp_path):
    """The recorded cost of one column per property: an integer comes back as
    the float another structure's value makes the column."""
    read = _round_trip(tmp_path, [1, 2.5, None, np.int64(3), 0.0])
    assert read == [1.0, 2.5, None, 3.0, 0.0]
    assert all(isinstance(value, float) for value in read if value is not None)


def test_per_atom_values_follow_each_structure_s_atom_count(tmp_path):
    """The fixture's structures hold 2, 3 and 4 atoms, so forces are laid out
    per atom."""
    write_shards(configurations(), tmp_path / "out", shard_size=5, key_spec=KEY_SPEC)
    with h5py.File(tmp_path / "out" / "shard_0.h5") as shard:
        assert shard["properties/forces"].attrs["layout"] == "per_atom"
        assert shard["properties/energy"].attrs["layout"] == "fixed"
    backend = HDF5Backend.open(str(tmp_path / "out"), key_spec=KEY_SPEC)
    for written, back in zip(configurations(), backend.iter_range(), strict=True):
        np.testing.assert_array_equal(
            back.properties["forces"], written.properties["forces"]
        )


def test_a_shard_holds_as_many_hdf5_objects_whatever_its_length(tmp_path):
    """One column per field, never one group per structure: a long shard
    costs libhdf5 no more metadata than a short one."""

    def objects(count: int) -> int:
        directory = tmp_path / str(count)
        write_shards(
            configurations(count), directory, shard_size=count, key_spec=KEY_SPEC
        )
        seen: list[str] = []
        with h5py.File(directory / "shard_0.h5") as shard:
            shard.visit(seen.append)
        return len(seen)

    assert objects(5) == objects(50)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("kind", "this reader knows"),
        ("layout", "this reader knows"),
        ("values", "holds numbers and has no values"),
    ],
)
def test_a_property_column_this_reader_cannot_read_is_refused(
    tmp_path, change, message
):
    directory = write_prepared(tmp_path)
    with h5py.File(directory / "train_0.h5", "a") as shard:
        energy = shard["properties/energy"]
        if change == "kind":
            kinds = energy["kind"][()]
            kinds[0] = 7
            del energy["kind"]
            energy["kind"] = kinds
        elif change == "layout":
            energy.attrs["layout"] = "sparse"
        else:
            del energy["values"]
    backend = HDF5Backend.open(str(directory), key_spec=KEY_SPEC)
    with pytest.raises(DataBackendError, match=message):
        backend[0]
