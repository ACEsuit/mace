"""What is particular to the LMDB backend: the state it ships to loader
workers, how it reads a range, and the extra it needs."""

from __future__ import annotations

import pickle
import subprocess
import sys

import numpy as np
from mace_core.data import open_dataset
from mace_core.data.backends import lmdb as lmdb_module
from mace_core.data.backends.lmdb import ASEDBBackend
from mace_core.data.conformance import _same_sequence
from mace_core_shard_fixtures import KEY_SPEC, lmdb_atoms, lmdb_row, write_lmdb


def _database(tmp_path, count, deleted=()):
    path = tmp_path / f"data_{count}.aselmdb"
    write_lmdb(path, [lmdb_row(atoms) for atoms in lmdb_atoms(count, 7)], deleted)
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
    write_lmdb(first, [lmdb_row(atoms) for atoms in lmdb_atoms(3, 1)])
    write_lmdb(second, [lmdb_row(atoms) for atoms in lmdb_atoms(2, 2)])
    backend = open_dataset(f"{first}:{second}", format="lmdb", key_spec=KEY_SPEC)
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
