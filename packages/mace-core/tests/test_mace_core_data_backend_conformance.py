"""The shard and LMDB backends keep the dataset contract.

Each backend runs the shared harness on a tiny fixture, then the parts the
harness leaves to the format: a corrupt source raises naming it and the
index, the read options follow the table each format is specified by, and an
unlabelled source is refused at open unless labels are not required.
"""

from __future__ import annotations

import json
import multiprocessing
import subprocess
import sys

import h5py
import numpy as np
import pytest
from mace_core.data import Configuration, DataBackendError, open_dataset
from mace_core.data.backends.lmdb import ASEDBBackend
from mace_core.data.conformance import _same, check_data_backend
from mace_core_shard_fixtures import (
    KEY_SPEC,
    configuration,
    configurations,
    lmdb_atoms,
    lmdb_row,
    write_legacy_directory,
    write_legacy_file,
    write_lmdb,
    write_lmdb_source,
    write_prepared,
)

pytestmark = pytest.mark.filterwarnings("ignore:.*legacy HDF5 layout:FutureWarning")


def _prepared(tmp_path) -> tuple[str, str, int]:
    return str(write_prepared(tmp_path)), "hdf5", 5


def _legacy_file(tmp_path) -> tuple[str, str, int]:
    return str(write_legacy_file(tmp_path)), "hdf5-legacy", 5


def _legacy_directory(tmp_path) -> tuple[str, str, int]:
    return str(write_legacy_directory(tmp_path)), "hdf5-legacy", 5


def _lmdb(tmp_path) -> tuple[str, str, int]:
    return write_lmdb_source(tmp_path), "lmdb", 9


SOURCES = {
    "hdf5": _prepared,
    "hdf5-legacy-file": _legacy_file,
    "hdf5-legacy-directory": _legacy_directory,
    "lmdb": _lmdb,
}


@pytest.fixture(params=sorted(SOURCES))
def source(request, tmp_path) -> tuple[str, str, int]:
    return SOURCES[request.param](tmp_path)


def _open(path: str, name: str, **options):
    return open_dataset(path, format=name, key_spec=KEY_SPEC, **options)


def test_every_backend_keeps_the_contract(source):
    path, name, length = source
    check_data_backend(_open(path, name, head="pbe"), expected_length=length)


def test_every_backend_yields_configurations_with_the_head_it_was_opened_for(source):
    path, name, _ = source
    backend = _open(path, name, head="pbe")
    for structure in backend.iter_range():
        assert isinstance(structure, Configuration)
        assert structure.head == "pbe"
        assert set(structure.properties) == set(KEY_SPEC.property_names())
        assert structure.is_labelled("energy")


def test_close_releases_the_lmdb_environments_and_a_later_read_reopens_them(
    tmp_path,
):
    import lmdb

    path = tmp_path / "corpus.aselmdb"
    write_lmdb(path, [lmdb_row(atoms) for atoms in lmdb_atoms(2, 1)])
    backend = _open(str(path), "lmdb")
    first = backend[0]
    with pytest.raises(lmdb.Error, match="already open"):
        lmdb.open(str(path), subdir=False, readonly=True, lock=False)
    backend.close()
    lmdb.open(str(path), subdir=False, readonly=True, lock=False).close()
    assert np.array_equal(backend[0].positions, first.positions)


def test_two_backends_on_one_source_read_side_by_side(source):
    """LMDB refuses to open one file twice in a process; the backends share
    the environment."""
    path, name, _ = source
    one, two = _open(path, name), _open(path, name)
    assert np.array_equal(one[1].positions, two[1].positions)


def _read_in_child(backend, index, queue) -> None:
    try:
        queue.put(np.asarray(backend[index].positions).tolist())
    except Exception as error:  # the parent asserts on what the child hit
        queue.put(repr(error))


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason="the platform cannot fork",
)
def test_a_forked_worker_reads_a_backend_its_parent_has_read(source):
    """A loader worker on Linux is a fork of a process that has already read,
    and inherits its open files."""
    path, name, length = source
    backend = _open(path, name)
    backend[0]
    context = multiprocessing.get_context("fork")
    queue = context.Queue()
    child = context.Process(target=_read_in_child, args=(backend, length - 1, queue))
    child.start()
    read = queue.get(timeout=60)
    child.join()
    assert read == np.asarray(backend[length - 1].positions).tolist(), read


def test_no_backend_imports_a_framework(source):
    path, name, _ = source
    probe = (
        "import json, sys, warnings\n"
        "warnings.simplefilter('ignore')\n"
        "from mace_core.data import KeySpecification, open_dataset\n"
        "spec = KeySpecification.from_defaults()\n"
        "spec.add_embedding_features({'label': {'per': 'graph'}})\n"
        f"backend = open_dataset({path!r}, format={name!r}, key_spec=spec)\n"
        "list(backend.iter_range())\n"
        "print(json.dumps(sorted({m.split('.')[0] for m in sys.modules})))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    modules = set(json.loads(result.stdout.splitlines()[-1]))
    assert not modules & {"torch", "jax", "jaxlib", "mace"}


# A corrupt entry, per format. Each names the file and the index it failed at.


def test_a_corrupt_v2_structure_raises_naming_the_shard_and_index(tmp_path):
    directory = write_prepared(tmp_path)
    with h5py.File(directory / "train_1.h5", "a") as shard:
        del shard["configs/1/positions"]
    backend = _open(str(directory), "hdf5")
    assert backend[2].is_labelled("energy")
    with pytest.raises(DataBackendError, match=r"train_1.h5") as error:
        backend[3]
    assert error.value.index == 3


def test_a_v2_shard_that_is_not_hdf5_raises_naming_it(tmp_path):
    directory = write_prepared(tmp_path)
    (directory / "train_2.h5").write_bytes(b"not an hdf5 file")
    backend = _open(str(directory), "hdf5")
    with pytest.raises(DataBackendError, match=r"train_2.h5") as error:
        list(backend.iter_range())
    assert error.value.index == 4


def test_a_missing_v2_shard_is_an_error_at_open(tmp_path):
    directory = write_prepared(tmp_path)
    (directory / "train_1.h5").unlink()
    with pytest.raises(DataBackendError, match=r"train_1.h5.*does not exist"):
        _open(str(directory), "hdf5")


def test_a_corrupt_legacy_structure_raises_naming_the_file_and_index(tmp_path):
    path = write_legacy_file(tmp_path)
    with h5py.File(path, "a") as handle:
        del handle["config_batch_2/config_0/positions"]
    backend = _open(str(path), "hdf5-legacy")
    with pytest.raises(DataBackendError, match=r"legacy.h5") as error:
        backend[4]
    assert error.value.index == 4


def test_a_legacy_file_without_the_layout_is_refused(tmp_path):
    path = tmp_path / "other.h5"
    with h5py.File(path, "w") as handle:
        handle["something"] = np.zeros(3)
    with pytest.raises(DataBackendError, match="not the legacy layout"):
        _open(str(path), "hdf5-legacy")


def test_a_corrupt_lmdb_row_raises_naming_the_database_and_index(tmp_path):
    rows = [lmdb_row(atoms) for atoms in lmdb_atoms(3, 1)]
    path = tmp_path / "data.aselmdb"
    write_lmdb(path, rows)
    import lmdb

    environment = lmdb.open(str(path), subdir=False)
    with environment.begin(write=True) as transaction:
        transaction.put(b"2", b"not compressed json")
    environment.close()
    backend = _open(str(path), "lmdb")
    assert backend[0].is_labelled("energy")
    with pytest.raises(DataBackendError, match=r"data.aselmdb.*row 2") as error:
        backend[1]
    assert error.value.index == 1


def test_an_lmdb_file_that_is_no_database_is_refused(tmp_path):
    path = tmp_path / "data.aselmdb"
    path.write_bytes(b"not a database")
    with pytest.raises(DataBackendError, match=r"data.aselmdb"):
        _open(str(path), "lmdb")


# The read options, per the table every shard and LMDB backend follows.


@pytest.mark.parametrize("name", ["hdf5", "hdf5-legacy"])
@pytest.mark.parametrize(
    "option", [{"config_type_weights": {"type0": 2.0}}, {"keep_isolated_atoms": True}]
)
def test_the_hdf5_formats_refuse_a_parsing_option(tmp_path, name, option):
    path = write_prepared(tmp_path) if name == "hdf5" else write_legacy_file(tmp_path)
    with pytest.raises(DataBackendError, match=next(iter(option))):
        _open(str(path), name, **option)


@pytest.mark.parametrize("name", ["hdf5", "hdf5-legacy"])
def test_the_hdf5_formats_take_the_default_options(tmp_path, name):
    path = write_prepared(tmp_path) if name == "hdf5" else write_legacy_file(tmp_path)
    assert len(
        _open(str(path), name, config_type_weights={}, keep_isolated_atoms=False)
    )


def test_lmdb_applies_config_type_weights_per_row(tmp_path):
    """The frozen reader never applied them to an LMDB source; v1 does, and
    the inventory records the DROP."""
    path = tmp_path / "data.aselmdb"
    write_lmdb(path, [lmdb_row(atoms) for atoms in lmdb_atoms(2, 1)])
    weighted = _open(str(path), "lmdb", config_type_weights={"type0": 0.25})
    assert [s.config_type for s in weighted.iter_range()] == ["type0", "type1"]
    assert [s.weight for s in weighted.iter_range()] == [0.25, 1.0]


def test_lmdb_refuses_keep_isolated_atoms(tmp_path):
    path = tmp_path / "data.aselmdb"
    write_lmdb(path, [lmdb_row(atoms) for atoms in lmdb_atoms(2, 1)])
    with pytest.raises(DataBackendError, match="keep_isolated_atoms"):
        _open(str(path), "lmdb", keep_isolated_atoms=True)


def test_no_shard_or_lmdb_backend_reports_isolated_atoms_it_does_not_record(tmp_path):
    assert (
        _open(str(write_legacy_file(tmp_path)), "hdf5-legacy").isolated_atom_energies()
        == {}
    )
    path = tmp_path / "data.aselmdb"
    write_lmdb(path, [lmdb_row(atoms) for atoms in lmdb_atoms(2, 1)])
    assert _open(str(path), "lmdb").isolated_atom_energies() == {}


# require_labels, per format.


def _unlabelled(n: int = 3) -> list[Configuration]:
    return [
        configuration([8, 1], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.96 + 0.1 * i]], {})
        for i in range(n)
    ]


def test_a_v2_dataset_counting_no_label_is_refused_unless_not_required(tmp_path):
    from mace_core.data_spec import write_shards

    directory = tmp_path / "unlabelled"
    write_shards(_unlabelled(), directory, shard_size=2, key_spec=KEY_SPEC)
    with pytest.raises(DataBackendError, match="counts no structure labelled"):
        _open(str(directory), "hdf5")
    assert len(_open(str(directory), "hdf5", require_labels=False)) == 3


def test_a_v2_dataset_with_forces_alone_is_labelled(tmp_path):
    from mace_core.data_spec import write_shards

    forces_only = [
        configuration(
            [8, 1], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.96]], {"forces": np.ones((2, 3))}
        ),
        *_unlabelled(1),
    ]
    directory = tmp_path / "forces"
    write_shards(forces_only, directory, shard_size=2, key_spec=KEY_SPEC)
    assert len(_open(str(directory), "hdf5")) == 2


def test_an_unlabelled_legacy_file_is_refused_on_its_first_structure(tmp_path):
    from mace_core_shard_fixtures import write_legacy_group

    path = tmp_path / "unlabelled.h5"
    items = [
        configuration(
            list(c.atomic_numbers),
            c.positions,
            {},
            key_spec=KEY_SPEC,
            cell=np.zeros((3, 3)),
            pbc=(False, False, False),
        )
        for c in _unlabelled()
    ]
    for item in items:
        del item.properties["label"], item.property_weights["label"]
    with h5py.File(path, "w") as handle:
        write_legacy_group(handle.create_group("config_batch_0"), items)
    with pytest.raises(DataBackendError, match="first structure") as error:
        _open(str(path), "hdf5-legacy")
    assert error.value.index == 0
    assert len(_open(str(path), "hdf5-legacy", require_labels=False)) == 3


def test_an_unlabelled_lmdb_database_is_refused_on_its_first_row(tmp_path):
    labelled = tmp_path / "a.aselmdb"
    write_lmdb(labelled, [lmdb_row(atoms) for atoms in lmdb_atoms(2, 1)])
    frames = lmdb_atoms(2, 2)
    for atoms in frames:
        atoms.calc = None
    unlabelled = tmp_path / "b.aselmdb"
    write_lmdb(unlabelled, [lmdb_row(atoms) for atoms in frames])
    source = f"{labelled}:{unlabelled}"
    with pytest.raises(DataBackendError, match=r"b.aselmdb.*first row") as error:
        _open(source, "lmdb")
    assert error.value.index == 2
    assert len(_open(source, "lmdb", require_labels=False)) == 4


def test_the_v2_round_trip_reproduces_every_field(tmp_path):
    """Every field and label as written, each label of the type it had."""
    backend = _open(str(write_prepared(tmp_path)), "hdf5")
    for written, read in zip(configurations(), backend.iter_range(), strict=True):
        assert _same(read, written)
        for name, value in written.properties.items():
            if value is not None and not isinstance(value, np.ndarray):
                assert type(read.properties[name]) is type(value), name


def test_lmdb_labels_are_arrays_as_the_calculator_holds_them(tmp_path):
    path = tmp_path / "data.aselmdb"
    write_lmdb(path, [lmdb_row(atoms) for atoms in lmdb_atoms(2, 1)])
    structure = _open(str(path), "lmdb")[0]
    assert isinstance(structure.properties["forces"], np.ndarray)
    assert structure.properties["forces"].dtype == np.float64
    assert structure.properties["stress"].shape == (3, 3)


def test_an_empty_part_in_an_lmdb_source_is_refused(tmp_path, monkeypatch):
    """``Path("")`` is the working directory, which may hold a database."""
    path = tmp_path / "real.aselmdb"
    write_lmdb(path, [lmdb_row(atoms) for atoms in lmdb_atoms(2, 1)])
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    write_lmdb(elsewhere / "stray.aselmdb", [lmdb_row(a) for a in lmdb_atoms(1, 2)])
    monkeypatch.chdir(elsewhere)
    assert not ASEDBBackend.sniff(f"{path}:")
    with pytest.raises(DataBackendError, match="empty part"):
        _open(f"{path}:", "lmdb")


def test_an_empty_lmdb_database_is_refused_unless_labels_are_not_required(tmp_path):
    path = tmp_path / "empty.aselmdb"
    write_lmdb(path, [])
    with pytest.raises(DataBackendError, match="holds no row"):
        _open(str(path), "lmdb")
    assert not len(_open(str(path), "lmdb", require_labels=False))


def test_an_unlabelled_lmdb_names_the_file_keys_it_looked_for(tmp_path):
    frames = lmdb_atoms(1, 2)
    frames[0].calc = None
    path = tmp_path / "b.aselmdb"
    write_lmdb(path, [lmdb_row(atoms) for atoms in frames])
    with pytest.raises(DataBackendError, match="REF_energy"):
        _open(str(path), "lmdb")


def test_a_missing_lmdb_row_raises_naming_it(tmp_path):
    import lmdb

    path = tmp_path / "data.aselmdb"
    write_lmdb(path, [lmdb_row(atoms) for atoms in lmdb_atoms(3, 1)])
    environment = lmdb.open(str(path), subdir=False)
    with environment.begin(write=True) as transaction:
        transaction.delete(b"3")
    environment.close()
    backend = _open(str(path), "lmdb")
    with pytest.raises(DataBackendError, match="row 3") as error:
        backend[2]
    assert error.value.index == 2


def test_an_lmdb_row_in_ase_array_encoding_decodes_complex_values(tmp_path):
    """ase writes arrays as ``__ndarray__`` objects; a complex one included."""
    import zlib

    import lmdb
    from ase.io.jsonio import encode

    atoms = lmdb_atoms(1, 1)[0]
    row = lmdb_row(atoms)
    row["data"] = {"__arrays__": {"phases": np.array([1 + 2j, 3 + 4j, 5 + 6j])}}
    path = tmp_path / "encoded.aselmdb"
    environment = lmdb.open(str(path), subdir=False, map_size=2**24)
    with environment.begin(write=True) as transaction:
        transaction.put(b"1", zlib.compress(encode(row).encode()))
        transaction.put(b"nextid", zlib.compress(b"2"))
    environment.close()
    spec = KEY_SPEC.copy().add_embedding_features({"phases": {"per": "atom"}})
    structure = open_dataset(path, format="lmdb", key_spec=spec)[0]
    assert np.array_equal(structure.properties["phases"], [1 + 2j, 3 + 4j, 5 + 6j])
    assert structure.properties["energy"] == atoms.get_potential_energy()


@pytest.mark.parametrize("name", ["hdf5", "hdf5-legacy", "lmdb"])
def test_iter_range_refuses_a_step_that_is_not_positive(tmp_path, name):
    path, _, _ = {
        "hdf5": _prepared,
        "hdf5-legacy": _legacy_file,
        "lmdb": _lmdb,
    }[name](tmp_path)
    with pytest.raises(DataBackendError, match="positive step"):
        list(_open(path, name).iter_range(0, None, 0))


def test_a_legacy_source_that_does_not_exist_is_refused(tmp_path):
    with pytest.raises(DataBackendError, match="no such file or directory"):
        _open(str(tmp_path / "missing.h5"), "hdf5-legacy")


def test_a_legacy_directory_without_hdf5_files_is_refused(tmp_path):
    (tmp_path / "notes.txt").write_text("nothing")
    with pytest.raises(DataBackendError, match=r"holds no \.h5 files"):
        _open(str(tmp_path), "hdf5-legacy")


def test_a_legacy_file_that_is_not_hdf5_is_refused(tmp_path):
    path = tmp_path / "broken.h5"
    path.write_bytes(b"not an hdf5 file")
    with pytest.raises(DataBackendError, match="not a readable HDF5 file"):
        _open(str(path), "hdf5-legacy")


def test_an_lmdb_directory_without_databases_is_refused(tmp_path):
    (tmp_path / "notes.txt").write_text("nothing")
    with pytest.raises(DataBackendError, match=r"holds no \.aselmdb or \.lmdb file"):
        _open(str(tmp_path), "lmdb")


def test_an_lmdb_part_that_does_not_exist_is_refused(tmp_path):
    path = tmp_path / "real.aselmdb"
    write_lmdb(path, [lmdb_row(atoms) for atoms in lmdb_atoms(1, 1)])
    with pytest.raises(DataBackendError, match="no such file or directory"):
        _open(f"{path}:{tmp_path / 'missing.aselmdb'}", "lmdb")


def test_a_structure_error_names_the_dataset_and_its_index(tmp_path):
    """The source is the dataset as opened, the index is its own; the shard
    the structure sits in is named in the reason."""
    directory = write_prepared(tmp_path)
    with h5py.File(directory / "train_1.h5", "a") as shard:
        del shard["configs/1/positions"]
    with pytest.raises(DataBackendError) as error:
        _open(str(directory), "hdf5")[3]
    assert error.value.source == str(directory)
    assert error.value.index == 3
    assert "structure 1 of" in str(error.value) and "train_1.h5" in str(error.value)


def test_lmdb_reads_a_nine_number_stress_row_by_row(tmp_path):
    """The frozen reader's consumer read nine numbers as the matrix, row by row."""
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator

    atoms = Atoms("OH2", positions=np.eye(3), cell=np.eye(3) * 6.0, pbc=True)
    atoms.calc = SinglePointCalculator(atoms, energy=-1.0, forces=np.zeros((3, 3)))
    row = lmdb_row(atoms)
    row["data"] = {"REF_stress": list(range(9))}
    path = tmp_path / "stress9.aselmdb"
    write_lmdb(path, [row])
    stress = _open(str(path), "lmdb")[0].properties["stress"]
    assert np.array_equal(stress, np.arange(9.0).reshape(3, 3))
