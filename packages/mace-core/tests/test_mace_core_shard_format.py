"""The v2 shard format: the writer, the manifest, and what each records.

The manifest is a file format, so its field set and its version are pinned
the way a checkpoint schema is: a field added or renamed shows up here.
"""

from __future__ import annotations

import ast
import json
import pickle
import warnings
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from mace_core.data import DataBackendError, KeySpecification, open_dataset
from mace_core.data.backends.hdf5 import HDF5Backend
from mace_core.data.backends.hdf5_legacy import (
    LegacyHDF5Backend,
    LegacyStatistics,
    read_legacy_statistics,
)
from mace_core.data.backends.parts import OpenFiles
from mace_core.data_spec import (
    MANIFEST_NAME,
    SCHEMA_VERSION,
    ReadOptions,
    read_manifest,
    write_shards,
)
from mace_core_shard_fixtures import (
    ISOLATED_ATOM_ENERGIES,
    KEY_SPEC,
    LEGACY_STATISTICS,
    READ_OPTIONS,
    STATISTICS,
    configurations,
    legacy_configurations,
    write_legacy_directory,
    write_legacy_file,
    write_prepared,
)

pytestmark = pytest.mark.filterwarnings("ignore:.*legacy HDF5 layout:FutureWarning")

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
            "n_edges",
            "n_receivers",
            "energy_mean",
            "energy_std",
            "rms_forces",
            "rms_dipoles",
        },
        "read_options": {"config_type_weights", "keep_isolated_atoms"},
    }


def test_uneven_shards_have_an_exact_length_in_both_hdf5_formats(tmp_path):
    """(2, 2, 1) structures are five. The frozen reader reports six."""
    prepared = write_prepared(tmp_path)
    assert [s["n_structures"] for s in _manifest(prepared)["shards"]] == [2, 2, 1]
    assert len(open_dataset(prepared, format="hdf5", key_spec=KEY_SPEC)) == 5
    legacy = write_legacy_file(tmp_path)
    with h5py.File(legacy) as handle:
        assert [len(handle[g]) for g in sorted(handle)] == [2, 2, 1]
    assert len(open_dataset(legacy, format="hdf5-legacy", key_spec=KEY_SPEC)) == 5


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


# The legacy layout: read-only, with a warning, and its statistics file.


def test_opening_the_legacy_layout_warns_with_a_future_warning(tmp_path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        LegacyHDF5Backend.open(str(write_legacy_file(tmp_path)), key_spec=KEY_SPEC)
    assert [w.category for w in caught] == [FutureWarning]
    assert "Prepare the dataset again" in str(caught[0].message)


def test_a_legacy_directory_is_one_dataset_read_in_sorted_order(tmp_path):
    """The frozen reader concatenates in glob order; the files here were
    created in another order than their names sort in."""
    backend = open_dataset(
        write_legacy_directory(tmp_path), format="hdf5-legacy", key_spec=KEY_SPEC
    )
    energies = [s.properties["energy"] for s in backend.iter_range()]
    assert energies == [-10.0, -11.0, -12.0, -13.0, -14.0]


def test_a_legacy_file_whose_only_group_is_empty_holds_no_structure(tmp_path):
    """The frozen preparation writes one per process left without a structure."""
    directory = write_legacy_directory(tmp_path)
    with h5py.File(directory / "train_d.h5", "w") as handle:
        handle.create_group("config_batch_0")
    backend = open_dataset(directory, format="hdf5-legacy", key_spec=KEY_SPEC)
    assert len(backend) == 5
    assert backend[4].properties["energy"] == -14.0


def test_the_legacy_head_property_is_not_carried_over(tmp_path):
    backend = open_dataset(
        write_legacy_file(tmp_path), format="hdf5-legacy", key_spec=KEY_SPEC
    )
    assert "head" not in backend[0].properties


def test_the_legacy_statistics_are_found_where_the_preparation_writes_them(tmp_path):
    backend = LegacyHDF5Backend.open(
        str(write_legacy_directory(tmp_path)), key_spec=KEY_SPEC
    )
    assert backend.statistics() == LegacyStatistics(
        atomic_energies={1: -13.6, 8: -2041.5},
        avg_num_neighbors=1.75,
        mean=0.125,
        std=0.875,
        atomic_numbers=[1, 8],
        cutoff=5.0,
    )


def test_a_legacy_file_with_no_statistics_beside_it_has_none(tmp_path):
    backend = LegacyHDF5Backend.open(
        str(write_legacy_file(tmp_path)), key_spec=KEY_SPEC
    )
    assert backend.statistics() is None


@pytest.mark.parametrize(
    ("energies", "numbers"),
    [
        ("{1: np.float64(-13.6), 8: -2041.5}", "[1, 8]"),
        ("{1: -13.6, 8: -2.0415e3}", "[np.int64(8), np.int64(1)]"),
        ({"1": -13.6, "8": -2041.5}, [8, 1]),
    ],
)
def test_the_legacy_statistics_shim_parses_every_spelling(tmp_path, energies, numbers):
    path = tmp_path / "statistics.json"
    path.write_text(
        json.dumps(
            {
                **LEGACY_STATISTICS,
                "atomic_energies": energies,
                "atomic_numbers": numbers,
            }
        )
    )
    statistics = read_legacy_statistics(path)
    assert statistics.atomic_energies == {1: -13.6, 8: -2041.5}
    assert statistics.atomic_numbers == [1, 8]
    assert statistics.cutoff == 5.0


def test_the_legacy_statistics_shim_follows_an_energies_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "e0s.json").write_text(json.dumps("{1: -13.6, 8: -2041.5}"))
    path = tmp_path / "statistics.json"
    path.write_text(json.dumps({**LEGACY_STATISTICS, "atomic_energies": "e0s.json"}))
    assert read_legacy_statistics(path).atomic_energies == {1: -13.6, 8: -2041.5}


@pytest.mark.parametrize(
    "energies", ["{1: __import__('os').getcwd()}", "[1, 2]", "{1: -13.6, 8}"]
)
def test_the_legacy_statistics_shim_evaluates_nothing(tmp_path, energies):
    path = tmp_path / "statistics.json"
    path.write_text(json.dumps({**LEGACY_STATISTICS, "atomic_energies": energies}))
    with pytest.raises(DataBackendError, match=r"statistics.json"):
        read_legacy_statistics(path)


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
        properties = shard["configs/0/properties"]
        assert "label" not in properties
        assert "label" not in set(properties.attrs["absent"])


def test_a_recorded_property_neither_stored_nor_absent_raises(tmp_path):
    directory = write_prepared(tmp_path)
    with h5py.File(directory / "train_0.h5", "a") as shard:
        properties = shard["configs/1/properties"]
        properties.attrs["absent"] = [
            n for n in properties.attrs["absent"] if n != "stress"
        ]
    backend = HDF5Backend.open(str(directory), key_spec=KEY_SPEC)
    with pytest.raises(DataBackendError, match="'stress' is neither stored") as error:
        backend[1]
    assert error.value.index == 1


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


def test_a_legacy_batch_that_is_not_a_group_is_refused(tmp_path):
    path = tmp_path / "flat.h5"
    with h5py.File(path, "w") as handle:
        handle["config_batch_0"] = [1.0, 2.0]
    with pytest.raises(DataBackendError, match="are not groups"):
        open_dataset(path, format="hdf5-legacy", key_spec=KEY_SPEC)


def test_an_empty_legacy_dataset_is_refused_unless_labels_are_not_required(tmp_path):
    directory = tmp_path / "empty_train"
    directory.mkdir()
    with h5py.File(directory / "train_0.h5", "w") as handle:
        handle.create_group("config_batch_0")
    with pytest.raises(DataBackendError, match="holds no structure"):
        open_dataset(directory, format="hdf5-legacy", key_spec=KEY_SPEC)
    assert not len(
        open_dataset(
            directory, format="hdf5-legacy", key_spec=KEY_SPEC, require_labels=False
        )
    )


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
    """Shards without their manifest would be claimed as legacy HDF5 files."""
    items = configurations()
    items[3].properties["label"] = [object()]
    directory = tmp_path / "out"
    with pytest.raises(ValueError, match="structure 3"):
        write_shards(items, directory, shard_size=2, key_spec=KEY_SPEC)
    assert not list(directory.iterdir())


def test_an_orphaned_v2_shard_is_named_as_one_by_the_legacy_reader(tmp_path):
    directory = write_prepared(tmp_path)
    (directory / MANIFEST_NAME).unlink()
    with pytest.raises(DataBackendError, match=r"a v2 shard with no dataset\.json"):
        open_dataset(directory, key_spec=KEY_SPEC)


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


def test_more_shards_than_stay_open_are_read_and_reread(tmp_path):
    many = [c for _ in range(14) for c in configurations()]
    write_shards(many, tmp_path / "many", shard_size=1, key_spec=KEY_SPEC)
    backend = HDF5Backend.open(str(tmp_path / "many"), key_spec=KEY_SPEC)
    order = list(range(len(many))) + list(reversed(range(len(many))))
    energies = [backend[index].properties["energy"] for index in order]
    assert energies == [many[index].properties["energy"] for index in order]


def test_a_legacy_nine_component_stress_is_the_matrix_row_by_row(tmp_path):
    """ase keeps nine numbers read from an XYZ file flat; the frozen tree read
    them as the matrix, row by row."""
    from mace_core_shard_fixtures import write_legacy_group

    item = legacy_configurations()[0]
    path = tmp_path / "stress9.h5"
    with h5py.File(path, "w") as handle:
        write_legacy_group(handle.create_group("config_batch_0"), [item, item])
        del handle["config_batch_0/config_0/properties/stress"]
        handle["config_batch_0/config_0/properties/stress"] = np.arange(9.0)
    backend = open_dataset(path, format="hdf5-legacy", key_spec=KEY_SPEC)
    assert np.array_equal(backend[0].properties["stress"], np.arange(9.0).reshape(3, 3))


@pytest.mark.parametrize("name", ["legacy", "lmdb"])
def test_a_hidden_sidecar_in_a_directory_is_not_a_part(tmp_path, name):
    """Copying onto some volumes leaves ``._`` sidecars beside each file."""
    if name == "legacy":
        directory = write_legacy_directory(tmp_path)
        (directory / "._train_a.h5").write_bytes(b"AppleDouble")
        format_name = "hdf5-legacy"
    else:
        from mace_core_shard_fixtures import lmdb_atoms, lmdb_row, write_lmdb

        directory = tmp_path / "corpus"
        directory.mkdir()
        write_lmdb(directory / "data.aselmdb", [lmdb_row(a) for a in lmdb_atoms(2, 1)])
        (directory / "._data.aselmdb").write_bytes(b"AppleDouble")
        format_name = "lmdb"
    backend = open_dataset(directory, key_spec=KEY_SPEC)
    assert (
        type(backend).__name__
        == {"hdf5-legacy": "LegacyHDF5Backend", "lmdb": "ASEDBBackend"}[format_name]
    )
    assert len(backend) == (5 if name == "legacy" else 2)
