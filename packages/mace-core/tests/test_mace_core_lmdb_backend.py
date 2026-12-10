"""What is particular to the LMDB backend: how a source names databases, how
a row becomes a configuration, the state it ships to loader workers, how it
reads a range, and the extra it needs. The contract it shares with the other
backends is pinned in ``test_mace_core_data_backend_conformance.py``."""

from __future__ import annotations

import multiprocessing
import pickle
import subprocess
import sys
import zlib

import numpy as np
import pytest
from mace_core.data import DataBackendError, open_dataset
from mace_core.data.conformance import _same_sequence
from mace_core_shard_fixtures import (
    KEY_SPEC,
    lmdb_atoms,
    lmdb_row,
    write_lmdb,
    write_lmdb_atoms,
)

# The backend needs the lmdb extra, so its module is imported only where the
# extra is installed and the whole file skips elsewhere.
lmdb = pytest.importorskip("lmdb", reason="the lmdb extra is not installed")
lmdb_module = pytest.importorskip("mace_core.data.backends.lmdb")
ASEDBBackend = lmdb_module.ASEDBBackend
_source_parts = lmdb_module._source_parts


def _open(path: str, **options):
    return open_dataset(path, format="lmdb", key_spec=KEY_SPEC, **options)


def _database(tmp_path, count, deleted=()):
    path = tmp_path / f"data_{count}.aselmdb"
    write_lmdb_atoms(path, count, 7, deleted)
    return ASEDBBackend.open(str(path), key_spec=KEY_SPEC)


def test_the_row_ids_of_a_database_without_deletions_are_a_range(tmp_path):
    """The ids go to every loader worker: a range costs the same at ten rows
    as at a hundred million."""
    small, large = _database(tmp_path, 2), _database(tmp_path, 40)
    assert large._row_ids == [range(1, 41)]
    assert abs(len(pickle.dumps(small)) - len(pickle.dumps(large))) < 16


def test_the_row_ids_of_a_database_with_deletions_are_an_array(tmp_path):
    backend = _database(tmp_path, 4, deleted=[2, 4])
    (ids,) = backend._row_ids
    assert isinstance(ids, np.ndarray) and ids.dtype == np.int64
    assert ids.tolist() == [1, 3, 5, 6]
    assert len(backend) == 4


def test_iter_range_reads_each_database_in_one_transaction(tmp_path, monkeypatch):
    first = tmp_path / "a.aselmdb"
    second = tmp_path / "b.aselmdb"
    write_lmdb_atoms(first, 3, 1)
    write_lmdb_atoms(second, 2, 2)
    backend = _open(f"{first}:{second}")
    by_index = [backend[index] for index in range(len(backend))]
    transactions = []
    stored = lmdb_module._stored

    def counted(transaction, key):
        # The transaction itself, kept alive, so no two share an id.
        transactions.append(transaction)
        return stored(transaction, key)

    monkeypatch.setattr(lmdb_module, "_stored", counted)
    assert _same_sequence(list(backend.iter_range()), by_index)
    assert len({id(transaction) for transaction in transactions}) == 2
    assert _same_sequence(list(backend.iter_range(1, 5, 2)), by_index[1:5:2])


def test_without_lmdb_the_backend_names_the_extra():
    probe = (
        "import sys\n"
        "sys.modules['lmdb'] = None\n"
        "from mace_core.data import available_data_backends\n"
        "(lmdb,) = [b for b in available_data_backends() if b.name == 'lmdb']\n"
        "print(lmdb.reason)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    assert "mace-core[lmdb]" in result.stdout


def test_close_releases_the_lmdb_environments_and_a_later_read_reopens_them(
    tmp_path,
):
    path = tmp_path / "corpus.aselmdb"
    write_lmdb_atoms(path, 2, 1)
    backend = _open(str(path))
    first = backend[0]
    with pytest.raises(lmdb.Error, match="already open"):
        lmdb.open(str(path), subdir=False, readonly=True, lock=False)
    backend.close()
    lmdb.open(str(path), subdir=False, readonly=True, lock=False).close()
    assert np.array_equal(backend[0].positions, first.positions)


def test_a_corrupt_lmdb_row_raises_naming_the_database_and_index(tmp_path):
    rows = [lmdb_row(atoms) for atoms in lmdb_atoms(3, 1)]
    path = tmp_path / "data.aselmdb"
    write_lmdb(path, rows)
    environment = lmdb.open(str(path), subdir=False)
    with environment.begin(write=True) as transaction:
        transaction.put(b"2", b"not compressed json")
    environment.close()
    backend = _open(str(path))
    assert backend[0].is_labelled("energy")
    with pytest.raises(DataBackendError, match=r"data.aselmdb.*row 2") as error:
        backend[1]
    assert error.value.index == 1


def test_an_lmdb_file_that_is_no_database_is_refused(tmp_path):
    path = tmp_path / "data.aselmdb"
    path.write_bytes(b"not a database")
    with pytest.raises(DataBackendError, match=r"data.aselmdb"):
        _open(str(path))


def test_lmdb_applies_config_type_weights_per_row(tmp_path):
    """The frozen reader never applied them to an LMDB source; v1 does, and
    the inventory records the DROP."""
    path = tmp_path / "data.aselmdb"
    write_lmdb_atoms(path, 2, 1)
    weighted = _open(str(path), config_type_weights={"type0": 0.25})
    assert [s.config_type for s in weighted.iter_range()] == ["type0", "type1"]
    assert [s.weight for s in weighted.iter_range()] == [0.25, 1.0]


def test_lmdb_refuses_keep_isolated_atoms(tmp_path):
    path = tmp_path / "data.aselmdb"
    write_lmdb_atoms(path, 2, 1)
    with pytest.raises(DataBackendError, match="keep_isolated_atoms"):
        _open(str(path), keep_isolated_atoms=True)


def test_lmdb_reports_no_isolated_atoms(tmp_path):
    path = tmp_path / "data.aselmdb"
    write_lmdb_atoms(path, 2, 1)
    assert _open(str(path)).isolated_atom_energies() == {}


def test_an_unlabelled_lmdb_database_is_refused_on_its_first_row(tmp_path):
    labelled = tmp_path / "a.aselmdb"
    write_lmdb_atoms(labelled, 2, 1)
    frames = lmdb_atoms(2, 2)
    for atoms in frames:
        atoms.calc = None
    unlabelled = tmp_path / "b.aselmdb"
    write_lmdb(unlabelled, [lmdb_row(atoms) for atoms in frames])
    source = f"{labelled}:{unlabelled}"
    with pytest.raises(DataBackendError, match=r"b.aselmdb.*first row") as error:
        _open(source)
    assert error.value.index == 2
    assert len(_open(source, require_labels=False)) == 4


def test_lmdb_labels_are_arrays_as_the_calculator_holds_them(tmp_path):
    path = tmp_path / "data.aselmdb"
    write_lmdb_atoms(path, 2, 1)
    structure = _open(str(path))[0]
    assert isinstance(structure.properties["forces"], np.ndarray)
    assert structure.properties["forces"].dtype == np.float64
    assert structure.properties["stress"].shape == (3, 3)


@pytest.mark.parametrize("with_energy", [True, False])
def test_every_calculator_result_of_an_lmdb_row_is_read(tmp_path, with_energy):
    """ase stores a dipole beside the energy at the top level of a row; a row
    with an energy keeps it too."""
    from ase.calculators.singlepoint import SinglePointCalculator

    atoms = lmdb_atoms(1, 3)[0]
    labels = dict(atoms.calc.results) if with_energy else {}
    atoms.calc = SinglePointCalculator(
        atoms, dipole=np.array([0.1, 0.2, 0.3]), **labels
    )
    path = tmp_path / "dipole.aselmdb"
    write_lmdb(path, [lmdb_row(atoms)])
    structure = _open(str(path), require_labels=False)[0]
    np.testing.assert_array_equal(structure.properties["dipole"], [0.1, 0.2, 0.3])
    assert structure.is_labelled("energy") == with_energy


@pytest.mark.parametrize("stored", [-1.0, 5.0], ids=["same", "different"])
def test_an_lmdb_label_held_twice_must_agree(tmp_path, stored):
    """A row holding ``REF_energy`` and a calculator energy: the same value
    reads, a different one is refused rather than overwritten."""
    atoms = lmdb_atoms(1, 4)[0]
    atoms.calc.results["energy"] = -1.0
    atoms.info["REF_energy"] = stored
    path = tmp_path / "twice.aselmdb"
    write_lmdb(path, [lmdb_row(atoms)])
    if stored == -1.0:
        assert _open(str(path))[0].properties["energy"] == -1.0
        return
    with pytest.raises(DataBackendError, match=r"'REF_energy'.*ambiguous") as error:
        _open(str(path), require_labels=False)[0]
    assert error.value.index == 0


def test_a_refused_lmdb_open_closes_what_it_opened(tmp_path):
    """No backend comes back from a refused open to close its environments,
    so the open closes them; one another backend holds stays open."""
    held = tmp_path / "held.aselmdb"
    write_lmdb_atoms(held, 1, 5)
    holder = ASEDBBackend.open(str(held), key_spec=KEY_SPEC)
    unlabelled = lmdb_atoms(1, 6)[0]
    unlabelled.calc = None
    refused = tmp_path / "unlabelled.aselmdb"
    write_lmdb(refused, [lmdb_row(unlabelled)])
    with pytest.raises(DataBackendError, match="carries none of"):
        ASEDBBackend.open(f"{held}:{refused}", key_spec=KEY_SPEC)
    # LMDB refuses a second open of a file still open in this process.
    lmdb.open(str(refused.resolve()), subdir=False, readonly=True, lock=False).close()
    np.testing.assert_array_equal(holder[0].positions, lmdb_atoms(1, 5)[0].positions)
    holder.close()


def test_an_empty_part_in_an_lmdb_source_is_refused(tmp_path, monkeypatch):
    """``Path("")`` is the working directory, which may hold a database."""
    path = tmp_path / "real.aselmdb"
    write_lmdb_atoms(path, 2, 1)
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    write_lmdb_atoms(elsewhere / "stray.aselmdb", 1, 2)
    monkeypatch.chdir(elsewhere)
    assert not ASEDBBackend.sniff(f"{path}:")
    with pytest.raises(DataBackendError, match="empty part"):
        _open(f"{path}:")


def test_an_empty_lmdb_database_is_refused_unless_labels_are_not_required(tmp_path):
    path = tmp_path / "empty.aselmdb"
    write_lmdb(path, [])
    with pytest.raises(DataBackendError, match="holds no row"):
        _open(str(path))
    assert not len(_open(str(path), require_labels=False))


def test_an_unlabelled_lmdb_names_the_file_keys_it_looked_for(tmp_path):
    frames = lmdb_atoms(1, 2)
    frames[0].calc = None
    path = tmp_path / "b.aselmdb"
    write_lmdb(path, [lmdb_row(atoms) for atoms in frames])
    with pytest.raises(DataBackendError, match="REF_energy"):
        _open(str(path))


def test_a_missing_lmdb_row_raises_naming_it(tmp_path):
    path = tmp_path / "data.aselmdb"
    write_lmdb_atoms(path, 3, 1)
    environment = lmdb.open(str(path), subdir=False)
    with environment.begin(write=True) as transaction:
        transaction.delete(b"3")
    environment.close()
    backend = _open(str(path))
    with pytest.raises(DataBackendError, match="row 3") as error:
        backend[2]
    assert error.value.index == 2


def test_an_lmdb_row_in_ase_array_encoding_decodes_complex_values(tmp_path):
    """ase writes arrays as ``__ndarray__`` objects; a complex one included."""
    import zlib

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


def test_an_lmdb_directory_without_databases_is_refused(tmp_path):
    (tmp_path / "notes.txt").write_text("nothing")
    with pytest.raises(DataBackendError, match=r"holds no \.aselmdb or \.lmdb file"):
        _open(str(tmp_path))


def test_an_lmdb_part_that_does_not_exist_is_refused(tmp_path):
    path = tmp_path / "real.aselmdb"
    write_lmdb_atoms(path, 1, 1)
    with pytest.raises(DataBackendError, match="no such file or directory"):
        _open(f"{path}:{tmp_path / 'missing.aselmdb'}")


def test_a_hidden_sidecar_in_an_lmdb_directory_is_not_a_database(tmp_path):
    """Copying onto some volumes leaves ``._`` sidecars beside each file."""
    directory = tmp_path / "corpus"
    directory.mkdir()
    write_lmdb_atoms(directory / "data.aselmdb", 2, 1)
    (directory / "._data.aselmdb").write_bytes(b"AppleDouble")
    assert ASEDBBackend.sniff(str(directory))
    assert len(_open(str(directory))) == 2


def test_a_database_named_twice_is_refused(tmp_path):
    """Its rows would be read twice."""
    directory = tmp_path / "corpus"
    directory.mkdir()
    path = directory / "data.aselmdb"
    write_lmdb_atoms(path, 2, 1)
    for source in (f"{path}:{path}", f"{path}:{directory}"):
        with pytest.raises(DataBackendError, match="named more than once"):
            _open(source)


def test_an_empty_database_between_labelled_ones_is_skipped(tmp_path):
    first, empty, last = (tmp_path / f"{name}.aselmdb" for name in ("a", "b", "c"))
    write_lmdb_atoms(first, 1, 1)
    write_lmdb(empty, [])
    write_lmdb_atoms(last, 2, 2)
    backend = _open(f"{first}:{empty}:{last}")
    assert len(backend) == 3
    assert backend[1].is_labelled("energy")


def test_lmdb_refuses_a_nine_number_stress_as_the_xyz_parser_does(tmp_path):
    """One parser for both formats: nine numbers do not say whether they were
    written row by row, so the configuration refuses them."""
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator

    atoms = Atoms("OH2", positions=np.eye(3), cell=np.eye(3) * 6.0, pbc=True)
    atoms.calc = SinglePointCalculator(atoms, energy=-1.0, forces=np.zeros((3, 3)))
    row = lmdb_row(atoms)
    row["data"] = {"REF_stress": list(range(9))}
    path = tmp_path / "stress9.aselmdb"
    write_lmdb(path, [row])
    with pytest.raises(DataBackendError, match="A flat list of nine is refused"):
        _open(str(path), require_labels=False)[0]


def test_a_symbolic_link_and_its_database_are_one_database(tmp_path):
    directory = tmp_path / "corpus"
    directory.mkdir()
    write_lmdb_atoms(directory / "a.aselmdb", 2, 1)
    (directory / "b.aselmdb").symlink_to(directory / "a.aselmdb")
    with pytest.raises(DataBackendError, match="named more than once"):
        _open(str(directory))


def test_two_directories_linking_one_database_share_it(tmp_path):
    """Train and validation sets made of links into one corpus, read in one
    process."""
    corpus = tmp_path / "part.aselmdb"
    write_lmdb_atoms(corpus, 2, 1)
    for name in ("train", "valid"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "part.aselmdb").symlink_to(corpus)
    train = _open(str(tmp_path / "train"))
    valid = _open(str(tmp_path / "valid"))
    assert np.array_equal(train[1].positions, valid[1].positions)


def _write_pickled_lmdb(path) -> None:
    """A fairchem dataset of pickled objects: keys from 0 and a length."""
    import pickle

    environment = lmdb.open(str(path), subdir=False, map_size=2**20)
    with environment.begin(write=True) as transaction:
        for index in range(3):
            transaction.put(str(index).encode("ascii"), pickle.dumps({"x": index}))
        transaction.put(b"length", pickle.dumps(3))
    environment.close()


@pytest.mark.parametrize("alone", [True, False])
def test_an_lmdb_that_is_no_ase_database_is_refused(tmp_path, alone):
    """Read as an empty database it would drop its rows without a word."""
    directory = tmp_path / "corpus"
    directory.mkdir()
    _write_pickled_lmdb(directory / "oc20.lmdb")
    if not alone:
        write_lmdb_atoms(directory / "a.aselmdb", 2, 1)
    with pytest.raises(DataBackendError, match=r"oc20\.lmdb.*no nextid"):
        _open(str(directory), require_labels=False)


def test_a_malformed_lmdb_header_raises_naming_the_database(tmp_path):
    path = tmp_path / "bad.aselmdb"
    row = lmdb_row(lmdb_atoms(1, 1)[0])
    write_lmdb(path, [row], deleted=[])
    environment = lmdb.open(str(path), subdir=False, map_size=2**24)
    with environment.begin(write=True) as transaction:
        transaction.put(b"deleted_ids", zlib.compress(b"7"))
    environment.close()
    with pytest.raises(DataBackendError, match=r"bad\.aselmdb"):
        _open(str(path))


def _close_and_reopen_in_child(backend, path, queue) -> None:
    backend.close()
    try:
        lmdb.open(str(path), subdir=False, readonly=True, lock=False).close()
        queue.put("reopened")
    except Exception as error:  # the parent asserts on what the child hit
        queue.put(repr(error))


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason="the platform cannot fork",
)
def test_close_in_a_forked_worker_releases_the_inherited_environments(tmp_path):
    path = (tmp_path / "data.aselmdb").resolve()
    write_lmdb_atoms(path, 2, 1)
    backend = _open(str(path))
    backend[0]
    context = multiprocessing.get_context("fork")
    queue = context.Queue()
    child = context.Process(
        target=_close_and_reopen_in_child, args=(backend, path, queue)
    )
    child.start()
    outcome = queue.get(timeout=60)
    child.join()
    assert outcome == "reopened", outcome


@pytest.mark.parametrize(
    ("source", "windows", "parts"),
    [
        (r"C:\data\a.aselmdb", True, [r"C:\data\a.aselmdb"]),
        (r"C:\a.aselmdb:d:/b", True, [r"C:\a.aselmdb", "d:/b"]),
        (r"corpus:C:\a.aselmdb", True, ["corpus", r"C:\a.aselmdb"]),
        ("c:corpus", True, ["c", "corpus"]),
        ("a:/data/b.aselmdb", False, ["a", "/data/b.aselmdb"]),
    ],
)
def test_an_lmdb_source_keeps_a_windows_drive_letter_whole(source, windows, parts):
    assert _source_parts(source, windows=windows) == parts


def test_a_directory_reads_its_databases_in_sorted_order_with_what_was_written(
    tmp_path,
):
    """Values and order against what was written, outside the parity suite:
    ``b`` is written first and read second."""
    written = {
        name: write_lmdb_atoms(tmp_path / f"{name}.aselmdb", count, seed)
        for name, count, seed in (("b", 2, 3), ("a", 3, 4))
    }
    expected = [*written["a"], *written["b"]]
    backend = _open(str(tmp_path))
    assert len(backend) == len(expected)
    for structure, atoms in zip(backend.iter_range(), expected, strict=True):
        results = atoms.calc.results
        assert np.array_equal(structure.positions, atoms.positions)
        assert np.array_equal(structure.atomic_numbers, atoms.numbers)
        assert np.array_equal(structure.cell, atoms.cell[:])
        assert tuple(structure.pbc) == tuple(atoms.pbc)
        assert structure.config_type == atoms.info["config_type"]
        assert structure.properties["energy"] == results["energy"]
        assert np.array_equal(structure.properties["forces"], results["forces"])


def test_a_directory_reads_its_lmdb_databases_alone(tmp_path):
    """The recorded DROP: the frozen reader also read every other ASE database
    in a directory, and an LMDB suffix only in lower case."""
    import ase.db

    write_lmdb_atoms(tmp_path / "corpus.aselmdb", 2, 1)
    write_lmdb_atoms(tmp_path / "LOUD.ASELMDB", 1, 2)
    with ase.db.connect(tmp_path / "other.json") as other:
        other.write(lmdb_atoms(1, 3)[0])
    assert len(_open(str(tmp_path))) == 3
