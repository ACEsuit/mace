"""``format="auto"`` tells the shipped formats apart, and never falls through.

Each sniff recognises one kind of source: an XYZ file, a directory with a
``dataset.json``, HDF5 files outside one, LMDB databases. A source two of them
claim, or none, is an error naming the candidates.
"""

from __future__ import annotations

import ase.io
import pytest
from ase import Atoms
from mace_core.data import DataBackendNotAvailableError, open_dataset
from mace_core.data.backends.hdf5 import HDF5Backend
from mace_core.data.backends.hdf5_legacy import LegacyHDF5Backend
from mace_core.data.backends.lmdb import ASEDBBackend
from mace_core.data.backends.xyz import XYZBackend
from mace_core_shard_fixtures import (
    KEY_SPEC,
    lmdb_atoms,
    lmdb_row,
    write_legacy_directory,
    write_legacy_file,
    write_lmdb,
    write_lmdb_source,
    write_prepared,
)

pytestmark = pytest.mark.filterwarnings("ignore:.*legacy HDF5 layout:FutureWarning")


def _xyz(tmp_path) -> str:
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    atoms.info["REF_energy"] = -1.0
    path = tmp_path / "train.xyz"
    ase.io.write(path, [atoms, atoms])
    return str(path)


def _lmdb_file(tmp_path) -> str:
    path = tmp_path / "corpus.aselmdb"
    write_lmdb(path, [lmdb_row(atoms) for atoms in lmdb_atoms(2, 1)])
    return str(path)


FIXTURES = {
    "xyz": (_xyz, XYZBackend),
    "v2 directory": (lambda p: str(write_prepared(p)), HDF5Backend),
    "v2 manifest": (lambda p: str(write_prepared(p) / "dataset.json"), HDF5Backend),
    "legacy file": (lambda p: str(write_legacy_file(p)), LegacyHDF5Backend),
    "legacy directory": (lambda p: str(write_legacy_directory(p)), LegacyHDF5Backend),
    "lmdb file": (_lmdb_file, ASEDBBackend),
    "lmdb colon-joined directories": (write_lmdb_source, ASEDBBackend),
}


@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_auto_resolves_each_format_to_its_backend(tmp_path, fixture):
    write, expected = FIXTURES[fixture]
    backend = open_dataset(write(tmp_path), key_spec=KEY_SPEC)
    assert type(backend) is expected


def test_a_single_v2_shard_is_claimed_by_no_backend(tmp_path):
    shard = write_prepared(tmp_path) / "train_0.h5"
    with pytest.raises(
        DataBackendNotAvailableError, match="no dataset backend recognises"
    ):
        open_dataset(shard, key_spec=KEY_SPEC)


def test_a_directory_two_formats_claim_is_an_error_naming_both(tmp_path):
    directory = tmp_path / "mixed"
    directory.mkdir()
    write_legacy_file(directory)
    write_lmdb(directory / "corpus.aselmdb", [lmdb_row(a) for a in lmdb_atoms(1, 1)])
    with pytest.raises(DataBackendNotAvailableError, match=r"hdf5-legacy.*lmdb"):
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


def test_a_colon_joined_source_with_one_non_lmdb_part_is_not_lmdb(tmp_path):
    source = f"{_lmdb_file(tmp_path)}:{_xyz(tmp_path)}"
    with pytest.raises(DataBackendNotAvailableError, match="no dataset backend"):
        open_dataset(source, key_spec=KEY_SPEC)
