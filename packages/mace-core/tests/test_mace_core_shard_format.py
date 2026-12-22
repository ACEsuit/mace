"""The v2 shard format: the writer, the manifest, and what each records.

The manifest is a file format, so its field set and its version are pinned
the way a checkpoint schema is: a field added or renamed shows up here.
"""

from __future__ import annotations

import ast
import json
import os
import re
import stat
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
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
from mace_core.data.backends.hdf5 import HDF5Backend
from mace_core.data.backends.parts import OPEN_PARTS, OpenParts
from mace_core.data.configuration import Configuration
from mace_core.data.conformance import _same_sequence
from mace_core.data_spec import (
    MANIFEST_NAME,
    SCHEMA_VERSION,
    ReadOptions,
    read_manifest,
)
from mace_core.data_spec.shard_format import _narrowest_signed, write_shard_file
from mace_core.data_spec.shard_writer import ShardWriterConfig, write_shards
from mace_core.neighbors import DEFAULT_NEIGHBOR_BACKEND, SearchedNeighborListConfig
from mace_core_shard_fixtures import (
    ISOLATED_ATOM_ENERGIES,
    KEY_SPEC,
    READ_OPTIONS,
    STATISTICS,
    configurations,
    write_dataset,
    write_prepared,
)

DATA_LAYER = Path(__file__).resolve().parents[1] / "src" / "mace_core"


def _manifest(directory: Path) -> dict:
    return json.loads((directory / MANIFEST_NAME).read_text())


def test_the_manifest_is_this_version_with_these_fields(tmp_path):
    """One snapshot of the file format, nested records included: a field
    added, renamed or removed at any level changes it, and so must the version
    beside it."""
    manifest = _manifest(
        write_prepared(tmp_path, neighbor_list=SearchedNeighborListConfig())
    )
    assert manifest["schema_version"] == SCHEMA_VERSION == "1.0"
    assert {
        "manifest": set(manifest),
        "shard": set(manifest["shards"][0]),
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
            "stored_neighbors_backend",
            "statistics",
            "label_counts",
            "isolated_atom_energies",
            "read_options",
        },
        "shard": {"name", "n_structures"},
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
    assert manifest.atomic_numbers == (1, 8)
    assert manifest.cutoff == STATISTICS.cutoff
    assert manifest.stored_neighbors_backend is None
    assert manifest.statistics is not None
    assert manifest.statistics.e0_source == "table"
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
    manifest = write_dataset(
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
    serial = write_dataset(
        configurations(), tmp_path / "s", shard_size=2, key_spec=KEY_SPEC
    )
    parallel = write_dataset(
        configurations(), tmp_path / "p", shard_size=2, key_spec=KEY_SPEC, processes=3
    )
    assert serial == parallel
    one = open_dataset(tmp_path / "s", format="hdf5", key_spec=KEY_SPEC)
    two = open_dataset(tmp_path / "p", format="hdf5", key_spec=KEY_SPEC)
    assert _same_sequence(list(one.iter_range()), list(two.iter_range()))


@pytest.mark.parametrize("processes", [1, 2])
def test_an_opened_backend_is_a_source_for_the_writer(tmp_path, processes):
    """A dataset is re-sharded straight from another backend, each writer
    process reading its own shards from it in sequence."""
    source = open_dataset(write_prepared(tmp_path), format="hdf5", key_spec=KEY_SPEC)
    manifest = write_shards(
        source,
        tmp_path / "again",
        ShardWriterConfig(shard_size=3, processes=processes),
        key_spec=KEY_SPEC,
    )
    assert [s.n_structures for s in manifest.shards] == [3, 2]
    assert manifest.isolated_atom_energies == ISOLATED_ATOM_ENERGIES
    again = open_dataset(tmp_path / "again", format="hdf5", key_spec=KEY_SPEC)
    assert _same_sequence(list(source.iter_range()), list(again.iter_range()))


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"shard_size": 0}, "shard_size"),
        ({"processes": 0}, "processes"),
        ({"prefix": "sub/train"}, "prefix"),
        ({"cutoff": 4.0, "statistics": STATISTICS}, "statistics were measured"),
        ({"neighbor_list": SearchedNeighborListConfig()}, "none is given"),
        ({"cutoff": True}, "cutoff"),
        ({"cutoff": "three"}, "cutoff"),
        ({"cutoff": 0.0}, "cutoff"),
        ({"atomic_numbers": [8]}, r"elements \[1\]"),
    ],
)
def test_the_writer_refuses_what_it_cannot_record(
    tmp_path, arguments: dict[str, Any], message
):
    options: dict[str, Any] = {"shard_size": 2, "key_spec": KEY_SPEC, **arguments}
    with pytest.raises(ValueError, match=message):
        write_dataset(configurations(), tmp_path / "out", **options)


def test_the_writer_refuses_a_structure_missing_a_declared_property(tmp_path):
    spec = KEY_SPEC.copy().add_embedding_features({"spin_state": {"per": "graph"}})
    with pytest.raises(ValueError, match=r"structure 0.*spin_state"):
        write_dataset(configurations(), tmp_path / "out", shard_size=2, key_spec=spec)


def test_the_writer_refuses_nothing_to_write(tmp_path):
    with pytest.raises(ValueError, match="no structures"):
        write_dataset([], tmp_path / "out", shard_size=2, key_spec=KEY_SPEC)


def test_the_writer_does_not_overwrite_a_dataset(tmp_path):
    directory = write_prepared(tmp_path)
    before = sorted(path.name for path in directory.iterdir())
    with pytest.raises(FileExistsError, match="already exists"):
        write_dataset(configurations(), directory, shard_size=2, key_spec=KEY_SPEC)
    assert sorted(path.name for path in directory.iterdir()) == before


# Reading the manifest: the version comes first, then the schema.


def _edit_manifest(directory: Path, edit: Callable[[dict], object]) -> None:
    """Rewrite the manifest of ``directory`` with ``edit`` applied to it."""
    manifest = _manifest(directory)
    edit(manifest)
    (directory / MANIFEST_NAME).write_text(json.dumps(manifest))


def _rewrite(directory: Path, **changes) -> None:
    _edit_manifest(directory, lambda manifest: manifest.update(changes))


@pytest.mark.parametrize(
    ("version", "way_out"),
    [
        ("1.1", "Upgrade mace-core to a release that reads schema_version 1.1"),
        ("2.0", "Upgrade mace-core to a release that reads schema_version 2.0"),
        ("0.9", "prepare the dataset again"),
        ("1", "not a '<major>.<minor>' string"),
        (1, "not a '<major>.<minor>' string"),
    ],
)
def test_a_manifest_of_another_version_is_refused_with_a_way_out(
    tmp_path, version, way_out
):
    directory = write_prepared(tmp_path)
    _rewrite(directory, schema_version=version)
    with pytest.raises(DataBackendError, match=re.escape(way_out)):
        read_manifest(directory)


def test_a_newer_minor_is_refused_for_its_version_not_its_new_fields(tmp_path):
    directory = write_prepared(tmp_path)
    _rewrite(directory, schema_version="1.1", a_field_from_the_future=True)
    with pytest.raises(DataBackendError, match="Upgrade mace-core"):
        read_manifest(directory)


def test_a_manifest_without_a_version_is_refused(tmp_path):
    directory = write_prepared(tmp_path)
    _edit_manifest(directory, lambda manifest: manifest.pop("schema_version"))
    with pytest.raises(DataBackendError, match="no schema_version"):
        read_manifest(directory)


@pytest.mark.parametrize(
    "section",
    [
        lambda manifest: manifest["shards"][0],
        lambda manifest: manifest["statistics"],
        lambda manifest: manifest["read_options"],
        lambda manifest: manifest["key_spec"],
    ],
    ids=["shard entry", "statistics", "read_options", "key_spec"],
)
def test_an_unknown_field_in_a_nested_section_is_refused(tmp_path, section):
    directory = write_prepared(tmp_path)
    _edit_manifest(directory, lambda manifest: section(manifest).update(unknown=1))
    with pytest.raises(DataBackendError, match="unknown"):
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
    _edit_manifest(
        directory, lambda manifest: manifest["shards"][0].update(name="../elsewhere.h5")
    )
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
    parent = tmp_path / "parent"
    with pytest.raises(ValueError, match="isolated_atom_energies"):
        write_dataset(
            configurations(),
            parent / "out",
            shard_size=2,
            key_spec=KEY_SPEC,
            isolated_atom_energies={0: 1.0},
        )
    # The writer creates the parent before the first shard.
    assert not parent.exists()


def test_the_writer_stores_only_the_declared_properties(tmp_path):
    directory = tmp_path / "defaults"
    write_dataset(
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
    _edit_manifest(
        directory, lambda manifest: manifest["shards"][shard].update(n_structures=count)
    )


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
    manifest = write_dataset(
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
    manifest = write_dataset(
        configurations(), tmp_path / "out", shard_size=5, key_spec=spec
    )
    spec.add_embedding_features({"later": {"per": "graph"}})
    assert "later" not in manifest.key_spec.graph_keys


@pytest.mark.parametrize("processes", [1, 2])
@pytest.mark.parametrize(
    ("name", "value"),
    [("label", [object()]), ("total_spin", 2**70)],
    ids=["an object", "an integer no numpy type holds"],
)
def test_a_value_a_shard_cannot_store_fails_the_write_and_leaves_nothing(
    tmp_path, processes, name, value
):
    """Shards without their manifest are files no backend can open, and the
    directory was the write's own. Structure 3 is in the second shard, so with
    two writers the other shard is written before the failure."""
    items = configurations()
    items[3].properties[name] = value
    directory = tmp_path / "out"
    with pytest.raises(ValueError, match=f"structure 3: property '{name}'"):
        write_dataset(
            items, directory, shard_size=2, key_spec=KEY_SPEC, processes=processes
        )
    assert not directory.exists()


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
        write_dataset(
            items, directory, shard_size=2, key_spec=KEY_SPEC, processes=processes
        )
    assert not directory.exists()


@pytest.mark.parametrize("name", ["energy/pbe", "."])
def test_a_property_name_hdf5_reads_as_a_path_is_refused_before_writing(tmp_path, name):
    spec = KEY_SPEC.copy().add_embedding_features({name: {"per": "graph"}})
    items = configurations()
    for item in items:
        item.properties[name] = 1.0
        item.property_weights[name] = 1.0
    parent = tmp_path / "parent"
    with pytest.raises(
        ValueError, match=rf"\[{re.escape(repr(name))}\] cannot be stored"
    ):
        write_dataset(items, parent / "out", shard_size=2, key_spec=spec)
    assert not parent.exists()


def test_a_shard_where_every_structure_holds_every_property_round_trips(tmp_path):
    """Its list of absent properties is empty, which HDF5 stores as an
    attribute like any other."""
    spec = KeySpecification(
        graph_keys={"energy": "REF_energy"}, atom_keys={"forces": "REF_forces"}
    )
    items = [
        Configuration(
            atomic_numbers=np.array([1, 8]),
            positions=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.96]]),
            properties={"energy": -1.5 * index, "forces": np.full((2, 3), index)},
            property_weights={"energy": 1.0, "forces": 1.0},
        )
        for index in range(3)
    ]
    write_dataset(items, tmp_path / "out", shard_size=2, key_spec=spec)
    backend = HDF5Backend.open(str(tmp_path / "out"), key_spec=spec)
    assert _same_sequence(list(backend.iter_range(0, len(backend))), items)


def test_a_link_to_the_manifest_opens_the_dataset_it_belongs_to(tmp_path):
    write_dataset(configurations(), tmp_path / "data", shard_size=2, key_spec=KEY_SPEC)
    (tmp_path / "links").mkdir()
    link = tmp_path / "links" / MANIFEST_NAME
    link.symlink_to(tmp_path / "data" / MANIFEST_NAME)
    backend = HDF5Backend.open(str(link), key_spec=KEY_SPEC)
    assert len(backend) == len(configurations())


def test_a_text_subclass_and_a_numpy_table_are_written(tmp_path):
    items = configurations()
    items[0].properties["label"] = np.str_("numpy text")
    manifest = write_dataset(
        items,
        tmp_path / "out",
        shard_size=5,
        key_spec=KEY_SPEC,
        atomic_numbers=np.array([8, 1]),
    )
    assert manifest.atomic_numbers == (1, 8)
    backend = HDF5Backend.open(str(tmp_path / "out"), key_spec=KEY_SPEC)
    assert backend[0].properties["label"] == "numpy text"


def test_without_statistics_the_cutoff_is_the_one_given(tmp_path):
    manifest = write_dataset(
        configurations(),
        tmp_path / "out",
        shard_size=5,
        key_spec=KEY_SPEC,
        cutoff=3.0,
        neighbor_list=SearchedNeighborListConfig(),
    )
    assert manifest.cutoff == 3.0
    assert manifest.stored_neighbors_backend == DEFAULT_NEIGHBOR_BACKEND


class _Handle:
    def __init__(self, name, closed):
        self.name, self._closed = name, closed

    def close(self):
        self._closed.append(self.name)


def test_the_least_recently_leased_file_is_closed_first():
    closed = []
    parts = OpenParts(capacity=2)
    for name in ("a", "b", "a", "c", "b"):
        with parts.lease(name, lambda name=name: _Handle(name, closed)):
            pass
    assert closed == ["b", "a"]


def test_a_leased_file_is_not_closed_however_many_are_opened():
    closed = []
    parts = OpenParts(capacity=1)
    with parts.lease("held", lambda: _Handle("held", closed)) as held:
        for name in ("x", "y"):
            with parts.lease(name, lambda name=name: _Handle(name, closed)):
                pass
        assert "held" not in closed
    assert held.name == "held"
    assert closed == ["x", "y"]


def test_a_slow_open_does_not_hold_up_a_file_already_open():
    closed: list[str] = []
    parts = OpenParts(capacity=4)
    with parts.lease("open", lambda: _Handle("open", closed)):
        pass
    opening, release = threading.Event(), threading.Event()

    def slow_open():
        opening.set()
        release.wait(timeout=5)
        return _Handle("slow", closed)

    def lease_slow():
        with parts.lease("slow", slow_open):
            pass

    worker = threading.Thread(target=lease_slow)
    worker.start()
    try:
        assert opening.wait(timeout=5)

        def lease_open():
            with parts.lease("open", lambda: _Handle("again", closed)):
                pass

        leased = threading.Thread(target=lease_open)
        leased.start()
        leased.join(timeout=2)
        assert not leased.is_alive(), "the lease waited behind another file's open"
    finally:
        release.set()
        worker.join(timeout=5)


def test_threads_asking_for_a_file_while_it_opens_share_one_open():
    closed: list[str] = []
    parts = OpenParts(capacity=4)
    opens, release = [], threading.Event()

    def opener():
        opens.append(1)
        release.wait(timeout=5)
        return _Handle("shared", closed)

    def lease():
        with parts.lease("shared", opener) as handle:
            return handle

    with ThreadPoolExecutor(8) as pool:
        handles = [pool.submit(lease) for _ in range(8)]
        time.sleep(0.1)
        release.set()
        names = {future.result(timeout=5).name for future in handles}
    assert opens == [1] and names == {"shared"}


def test_a_failed_open_lets_the_next_lease_open_the_file():
    parts = OpenParts(capacity=4)

    def failing():
        raise OSError("unreadable")

    with pytest.raises(OSError, match="unreadable"), parts.lease("a", failing):
        pass
    assert not parts.holds("a")
    with parts.lease("a", lambda: _Handle("a", [])) as handle:
        assert handle.name == "a"


def test_a_forked_process_closes_the_files_it_inherited():
    """libhdf5 and LMDB do not support a file used across a fork; the child
    closes its copies and opens its own."""
    closed = []
    parts = OpenParts(capacity=4)
    with parts.lease("a", lambda: _Handle("inherited", closed)):
        pass
    parts._forget_inherited()
    assert closed == ["inherited"]
    with parts.lease("a", lambda: _Handle("own", closed)) as own:
        assert own.name == "own"


def test_iter_range_reads_each_shard_through_one_lease(tmp_path, monkeypatch):
    backend = HDF5Backend.open(str(write_prepared(tmp_path)), key_spec=KEY_SPEC)
    leases = []
    lease = OPEN_PARTS.lease

    def counted(key, opener):
        leases.append(key[1])
        return lease(key, opener)

    monkeypatch.setattr(OPEN_PARTS, "lease", counted)
    assert len(list(backend.iter_range())) == 5
    assert [Path(name).name for name in leases] == [
        "train_0.h5",
        "train_1.h5",
        "train_2.h5",
    ]
    assert [c.weight for c in backend.iter_range(1, 5, 2)] == [2.0, 4.0]


def test_more_shards_than_stay_open_are_read_and_reread(tmp_path, monkeypatch):
    many = [c for _ in range(14) for c in configurations()]
    write_dataset(many, tmp_path / "many", shard_size=1, key_spec=KEY_SPEC)
    backend = HDF5Backend.open(str(tmp_path / "many"), key_spec=KEY_SPEC)
    opened = []
    open_shard = backend._open_shard
    monkeypatch.setattr(
        backend, "_open_shard", lambda part: opened.append(part) or open_shard(part)
    )
    order = list(range(len(many))) + list(reversed(range(len(many))))
    energies = [backend[index].properties["energy"] for index in order]
    assert energies == [many[index].properties["energy"] for index in order]
    # 70 shards through a cache of 64: the first ones read were closed and
    # are opened again on the way back.
    assert len(opened) > len(many) and opened.count(0) == 2


def test_orphaned_shards_are_claimed_by_no_backend(tmp_path):
    """A directory of v2 shards without its manifest is not a dataset."""
    directory = write_prepared(tmp_path)
    (directory / MANIFEST_NAME).unlink()
    with pytest.raises(DataBackendNotAvailableError, match="no dataset backend"):
        open_dataset(directory, key_spec=KEY_SPEC)


@pytest.mark.parametrize("contents", [[], ["notes.txt"]])
def test_a_directory_that_exists_is_refused_and_kept(tmp_path, contents):
    """The write creates its directory, so what it removes on failure is
    never another's."""
    directory = tmp_path / "out"
    directory.mkdir()
    for name in contents:
        (directory / name).write_text("someone else's file")
    with pytest.raises(FileExistsError, match="already exists"):
        write_dataset(configurations(), directory, shard_size=2, key_spec=KEY_SPEC)
    assert sorted(path.name for path in directory.iterdir()) == contents


def test_the_parent_of_the_directory_is_created(tmp_path):
    directory = tmp_path / "a" / "b" / "out"
    write_dataset(configurations(), directory, shard_size=2, key_spec=KEY_SPEC)
    assert len(HDF5Backend.open(str(directory), key_spec=KEY_SPEC)) == 5


def test_the_manifest_and_shards_are_readable_as_any_new_file(tmp_path):
    """A shared dataset is opened by other users: the files get the mode
    ``open`` gives, not an owner-only one."""
    previous = os.umask(0o022)
    try:
        directory = tmp_path / "out"
        write_dataset(configurations(), directory, shard_size=2, key_spec=KEY_SPEC)
    finally:
        os.umask(previous)
    modes = {
        path.name: stat.S_IMODE(path.stat().st_mode) for path in directory.iterdir()
    }
    assert set(modes.values()) == {0o644}, modes


def test_an_integer_cutoff_is_a_length(tmp_path):
    directory = tmp_path / "out"
    manifest = write_dataset(
        configurations(),
        directory,
        shard_size=5,
        key_spec=KEY_SPEC,
        cutoff=3,
        neighbor_list=SearchedNeighborListConfig(),
    )
    assert manifest.cutoff == 3.0
    _rewrite(directory, cutoff=3)
    assert read_manifest(directory).cutoff == 3.0


def test_a_manifest_counting_more_labels_than_structures_is_refused(tmp_path):
    directory = write_prepared(tmp_path)
    _edit_manifest(
        directory, lambda manifest: manifest["label_counts"].update(energy=6)
    )
    with pytest.raises(DataBackendError, match="exceed the 5 structures"):
        read_manifest(directory)


def test_a_manifest_listing_a_shard_twice_is_refused(tmp_path):
    directory = write_prepared(tmp_path)
    _edit_manifest(
        directory,
        lambda manifest: manifest["shards"][1].update(
            name=manifest["shards"][0]["name"]
        ),
    )
    with pytest.raises(DataBackendError, match="listed more than once"):
        read_manifest(directory)


def _write_label(
    tmp_path: Path, values: list[Any], name: str = "label", processes: int = 1
) -> Path:
    """``values`` written as property ``name`` of the fixture structures, in
    one shard, or in shards of two with more than one writer."""
    items = configurations(len(values))
    for item, value in zip(items, values, strict=True):
        item.properties[name] = value
        item.property_weights[name] = 0.0 if value is None else 1.0
    write_dataset(
        items,
        tmp_path / "out",
        shard_size=len(values) if processes == 1 else 2,
        key_spec=KEY_SPEC,
        processes=processes,
    )
    return tmp_path / "out"


def _round_trip(
    tmp_path: Path, values: list[Any], name: str = "label", processes: int = 1
) -> list[Any]:
    """``values`` written as property ``name`` and read back, in order."""
    directory = _write_label(tmp_path, values, name, processes)
    backend = HDF5Backend.open(str(directory), key_spec=KEY_SPEC)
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
        [np.arange(3), np.arange(2), None, np.arange(3), np.arange(1)],
        [np.ones(2, bool), np.zeros(2, bool), None, np.ones(2, bool), None],
        [np.ones(2) * 1j, np.arange(2) + 0.5j, None, np.zeros(2, complex), None],
    ],
    ids=["fixed", "ragged", "mixed-kinds", "integer", "bool", "complex"],
)
@pytest.mark.parametrize("processes", [1, 2])
def test_a_property_of_any_shape_and_kind_round_trips(tmp_path, values, processes):
    read = _round_trip(tmp_path, values, processes=processes)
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
            assert back.dtype == written.dtype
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
    write_dataset(configurations(), tmp_path / "out", shard_size=5, key_spec=KEY_SPEC)
    with h5py.File(tmp_path / "out" / "shard_0.h5") as shard:
        assert shard["properties/forces"].attrs["sizing"] == "per_atom"
        assert shard["properties/energy"].attrs["sizing"] == "fixed"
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
        write_dataset(
            configurations(count), directory, shard_size=count, key_spec=KEY_SPEC
        )
        seen: list[str] = []
        with h5py.File(directory / "shard_0.h5") as shard:
            shard.visit(seen.append)
        return len(seen)

    assert objects(5) == objects(50)


def _replace(group: h5py.Group, name: str, data: Any) -> None:
    del group[name]
    group[name] = data


def _cut(group: h5py.Group, name: str) -> None:
    _replace(group, name, group[name][()][:1])


def _as_group(group: h5py.Group, name: str) -> None:
    del group[name]
    group.create_group(name)


def _wrong_kind(shard: h5py.File) -> None:
    kinds = shard["properties/energy/kind"][()]
    kinds[0] = 7
    _replace(shard["properties/energy"], "kind", kinds)


def _wrong_config_type(shard: h5py.File) -> None:
    rows = shard["structures"][()]
    rows["config_type"][1] = 7
    _replace(shard, "structures", rows)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_wrong_kind, "kinds \\[7\\]; this reader knows"),
        (
            lambda shard: shard["properties/energy"].attrs.update(sizing="sparse"),
            "sizing 'sparse'; this reader knows",
        ),
        (
            lambda shard: shard["properties/energy"].attrs.pop("sizing"),
            "holds values and no sizing",
        ),
        (
            lambda shard: shard["properties/energy"].attrs.update(sizing="ragged"),
            "is ragged and lacks its offsets",
        ),
        (lambda shard: _cut(shard["properties/energy"], "kind"), "'kind': 1"),
        (lambda shard: _cut(shard["properties/energy"], "weight"), "'weight': 1"),
        (lambda shard: _cut(shard["properties/energy"], "values"), "'values': 1"),
        (lambda shard: _cut(shard["properties/label"], "text"), "'text': 1"),
        (
            lambda shard: _cut(shard["properties/forces"], "values"),
            "is per atom and holds 1 rows for 5 atoms",
        ),
        (lambda shard: _cut(shard, "positions"), "positions has shape"),
        (
            lambda shard: shard["properties/energy"].pop("values"),
            "holds numbers and has no values",
        ),
        (
            lambda shard: shard["properties/label"].pop("text"),
            "holds text and has no text column",
        ),
        (_wrong_config_type, "config_type index 7"),
        (
            lambda shard: _as_group(shard["properties/energy"], "weight"),
            "a column is not a dataset",
        ),
    ],
    ids=[
        "unknown kind",
        "unknown sizing",
        "no sizing",
        "ragged without offsets",
        "short kind",
        "short weight",
        "short fixed values",
        "short text",
        "short per-atom values",
        "short positions",
        "no values",
        "no text",
        "config type out of range",
        "column as a group",
    ],
)
def test_a_corrupt_shard_column_is_refused_naming_it(tmp_path, change, message):
    """Each is refused when the shard opens, which the read of its second
    structure does here, so the error names that structure."""
    directory = write_prepared(tmp_path)
    with h5py.File(directory / "train_0.h5", "a") as shard:
        change(shard)
    backend = HDF5Backend.open(str(directory), key_spec=KEY_SPEC)
    with pytest.raises(DataBackendError, match=message) as error:
        list(backend.iter_range(1, 2))
    assert error.value.index == 1


def test_a_value_that_fails_at_read_names_its_own_structure(tmp_path):
    """A kind that contradicts its value passes the open and fails when that
    one structure is read, after the structures before it were read."""
    directory = write_prepared(tmp_path)
    with h5py.File(directory / "train_0.h5", "a") as shard:
        kinds = shard["properties/forces/kind"][()]
        kinds[1] = 2  # a scalar, over three numbers per atom
        _replace(shard["properties/forces"], "kind", kinds)
    backend = HDF5Backend.open(str(directory), key_spec=KEY_SPEC)
    with pytest.raises(DataBackendError, match="size 1") as error:
        list(backend.iter_range(0, 2))
    assert error.value.index == 1


def _with_ragged_label(tmp_path: Path) -> Path:
    values = [np.arange(3.0), np.ones((2, 2)), None, 4.5, np.zeros(0)]
    return _write_label(tmp_path, values)


def _offsets_past_the_values(group: h5py.Group) -> None:
    offsets = group["offsets"][()]
    offsets[-1] += 1
    _replace(group, "offsets", offsets)


def _offsets_backwards(group: h5py.Group) -> None:
    offsets = group["offsets"][()]
    offsets[1], offsets[2] = offsets[2], offsets[1]
    _replace(group, "offsets", offsets)


def _shape_of_another_size(group: h5py.Group) -> None:
    shapes = group["shapes"][()]
    shapes[1, 0] = 3
    _replace(group, "shapes", shapes)


def _ndim_past_the_shapes(group: h5py.Group) -> None:
    ndim = group["ndim"][()]
    ndim[0] = 9
    _replace(group, "ndim", ndim)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_offsets_past_the_values, "offsets of property 'label' does not partition"),
        (_offsets_backwards, "offsets of property 'label' does not partition"),
        (_shape_of_another_size, "shapes of property 'label' do not match"),
        (_ndim_past_the_shapes, "ndim above its 2 shape columns"),
    ],
    ids=["past the values", "backwards", "shape of another size", "ndim too large"],
)
def test_a_corrupt_ragged_column_is_refused_at_open(tmp_path, change, message):
    directory = _with_ragged_label(tmp_path)
    with h5py.File(directory / "shard_0.h5", "a") as shard:
        assert shard["properties/label"].attrs["sizing"] == "ragged"
        change(shard["properties/label"])
    backend = HDF5Backend.open(str(directory), key_spec=KEY_SPEC)
    with pytest.raises(DataBackendError, match=message) as error:
        backend[3]
    assert error.value.index == 3


@pytest.mark.parametrize(
    ("values", "dtype"),
    [
        ([], np.int8),
        ([-128, 127], np.int8),
        ([128], np.int16),
        ([-129], np.int16),
        ([-32768, 32767], np.int16),
        ([32768], np.int32),
        ([-(2**31) - 1], np.int64),
    ],
)
def test_integers_are_stored_in_the_narrowest_type_that_holds_them(values, dtype):
    assert _narrowest_signed(np.array(values, dtype=np.int64)) is dtype


@pytest.mark.parametrize("prefix", [".", "..", "sub/shard", "/shard"])
def test_a_prefix_that_is_not_a_file_name_stem_is_refused(prefix):
    with pytest.raises(ValueError, match="not a file-name stem"):
        ShardWriterConfig(shard_size=2, prefix=prefix)


@pytest.mark.parametrize(
    ("cutoff", "lists"),
    [(3.0, None), (None, []), (3.0, [])],
    ids=["a cutoff without lists", "lists without a cutoff", "too few lists"],
)
def test_a_shard_file_stores_one_list_per_structure_with_its_cutoff(
    tmp_path, cutoff, lists
):
    with pytest.raises(ValueError, match="one per structure"):
        write_shard_file(
            tmp_path / "shard.h5",
            configurations(),
            property_names=KEY_SPEC.property_names(),
            neighbor_cutoff=cutoff,
            neighbor_lists=lists,
        )
    assert not (tmp_path / "shard.h5").exists()
