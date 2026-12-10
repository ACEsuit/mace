"""``format="auto"`` tells the shipped formats apart, and never falls through.

Each sniff recognises one kind of source: an XYZ file, a directory with a
``dataset.json``, LMDB databases. A source two of them claim, or none, is an
error naming the candidates. Files in the frozen tree's HDF5 layout are not a
dataset v1 reads.
"""

from __future__ import annotations

import ase.io
import pytest
from ase import Atoms
from mace_core.data import DataBackendNotAvailableError, open_dataset
from mace_core_shard_fixtures import (
    KEY_SPEC,
    needs_lmdb,
    write_lmdb_atoms,
    write_lmdb_source,
    write_prepared,
)


def _xyz(tmp_path) -> str:
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    atoms.info["REF_energy"] = -1.0
    path = tmp_path / "train.xyz"
    ase.io.write(path, [atoms, atoms])
    return str(path)


def _lmdb_file(tmp_path) -> str:
    path = tmp_path / "corpus.aselmdb"
    write_lmdb_atoms(path, 2, 1)
    return str(path)


#: Each fixture and the name of the backend that claims it.
FIXTURES = {
    "xyz": (_xyz, "XYZBackend"),
    "v2 directory": (lambda p: str(write_prepared(p)), "HDF5Backend"),
    "v2 manifest": (lambda p: str(write_prepared(p) / "dataset.json"), "HDF5Backend"),
    "lmdb file": (_lmdb_file, "ASEDBBackend"),
    "lmdb colon-joined directories": (write_lmdb_source, "ASEDBBackend"),
}


@pytest.mark.parametrize(
    "fixture",
    [
        pytest.param(name, marks=[needs_lmdb] if name.startswith("lmdb") else [])
        for name in sorted(FIXTURES)
    ],
)
def test_auto_resolves_each_format_to_its_backend(tmp_path, fixture):
    write, expected = FIXTURES[fixture]
    backend = open_dataset(write(tmp_path), key_spec=KEY_SPEC)
    assert type(backend).__name__ == expected


def test_a_single_v2_shard_is_claimed_by_no_backend(tmp_path):
    shard = write_prepared(tmp_path) / "train_0.h5"
    with pytest.raises(
        DataBackendNotAvailableError, match="no dataset backend recognises"
    ):
        open_dataset(shard, key_spec=KEY_SPEC)


@needs_lmdb
def test_a_directory_two_formats_claim_is_an_error_naming_both(tmp_path):
    directory = write_prepared(tmp_path)
    write_lmdb_atoms(directory / "corpus.aselmdb", 1, 1)
    with pytest.raises(DataBackendNotAvailableError, match=r"hdf5.*lmdb"):
        open_dataset(directory, key_spec=KEY_SPEC)


@pytest.mark.parametrize("name", ["missing", "empty", "notes.txt"])
def test_a_source_nothing_claims_is_an_error_not_a_fall_through(tmp_path, name):
    path = tmp_path / name
    if name == "empty":
        path.mkdir()
    elif name == "notes.txt":
        path.write_text("nothing")
    with pytest.raises(DataBackendNotAvailableError, match="no dataset backend"):
        open_dataset(path, key_spec=KEY_SPEC)


@needs_lmdb
def test_a_colon_joined_source_with_one_non_lmdb_part_is_not_lmdb(tmp_path):
    source = f"{_lmdb_file(tmp_path)}:{_xyz(tmp_path)}"
    with pytest.raises(DataBackendNotAvailableError, match="no dataset backend"):
        open_dataset(source, key_spec=KEY_SPEC)
