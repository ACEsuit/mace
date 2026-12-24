"""The LMDB backend against the frozen tree's own databases and reader.

Every database here is written by the frozen tree's vendored fairchem
database. The frozen reader reads it back with graph construction stubbed
out, so what is compared is the parsed structure, and the v1 backend has to
read the same structures.

The frozen tree keeps a stress as its six Voigt components and v1 as the
matrix they determine, so the comparison expands the frozen one.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.stress import voigt_6_to_full_3x3_stress
from mace_core.data import DataBackendError, KeySpecification
from mace_core.data.backend import ReadOptions
from mace_core.data.backends.lmdb import ASEDBBackend

KEY_SPEC = KeySpecification.from_defaults()

#: Stored by the frozen tree as properties, and a field of the v1 structure.
_NOT_PROPERTIES = {"head"}


class ParsedOnly:
    """Stands in for ``AtomicData`` so a frozen reader returns its
    configuration rather than a graph."""

    @staticmethod
    def from_config(config, **_):
        return config


def frames(count: int, seed: int) -> list[Atoms]:
    generator = np.random.default_rng(seed)
    water = Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        cell=np.eye(3) * 5.0,
        pbc=True,
    )
    made = []
    for _ in range(count):
        atoms = water.copy()
        atoms.positions += generator.normal(scale=0.05, size=(3, 3))
        atoms.info["REF_energy"] = float(generator.normal())
        atoms.arrays["REF_forces"] = generator.normal(size=(3, 3))
        atoms.info["REF_stress"] = generator.normal(size=6)
        made.append(atoms)
    return made


def _frozen_value(name, value):
    value = np.asarray(value)
    if name in ("stress", "virials") and value.shape == (6,):
        return voigt_6_to_full_3x3_stress(value)
    return value


def assert_same(ours, theirs, where):
    np.testing.assert_array_equal(ours.atomic_numbers, theirs.atomic_numbers)
    np.testing.assert_array_equal(ours.positions, theirs.positions)
    np.testing.assert_array_equal(ours.cell, theirs.cell)
    assert tuple(ours.pbc) == tuple(bool(flag) for flag in theirs.pbc), where
    assert ours.weight == theirs.weight, where
    assert ours.config_type == theirs.config_type, where
    shared = set(theirs.properties) - _NOT_PROPERTIES
    assert shared <= set(ours.properties), where
    # Declared by the v1 key specification and not by the frozen writer's.
    for name in set(ours.properties) - shared:
        assert ours.properties[name] is None, (where, name)
        assert ours.property_weights[name] == 0.0, (where, name)
    for name in shared:
        mine, frozen = ours.properties[name], theirs.properties[name]
        if frozen is None:
            assert mine is None, (where, name)
        else:
            np.testing.assert_array_equal(np.asarray(mine), _frozen_value(name, frozen))
        assert ours.property_weights[name] == theirs.property_weights[name], (
            where,
            name,
        )


# LMDB, written by the vendored fairchem database.


def _write_frozen(path, rows) -> None:
    """A database written by the vendored fairchem writer, one row per
    ``(atoms, key_value_pairs)``."""
    from mace.tools.fairchem_dataset.lmdb_dataset_tools import LMDBDatabase

    database = LMDBDatabase(path, readonly=False)
    for atoms, key_value_pairs in rows:
        database.write(atoms, **key_value_pairs)
    database.close()


def _labelled(atoms: Atoms, **results) -> Atoms:
    """``atoms`` with its ``REF_*`` labels, or ``results``, on a single-point
    calculator, the way a fairchem corpus stores them."""
    labelled = Atoms(atoms.numbers, atoms.positions, cell=atoms.cell, pbc=atoms.pbc)
    labelled.calc = SinglePointCalculator(
        labelled,
        **(
            results
            or {
                "energy": atoms.info["REF_energy"],
                "forces": atoms.arrays["REF_forces"],
                "stress": atoms.info["REF_stress"],
            }
        ),
    )
    return labelled


# Each side reads everything and lets go before the other opens: the vendored
# reader opens its own environments, which LMDB refuses beside ours.


def _read_ours(source: str, **options) -> list:
    backend = ASEDBBackend.open(source, key_spec=KEY_SPEC, **options)
    try:
        return list(backend.iter_range())
    finally:
        backend.close()


def _read_frozen(source: str, monkeypatch) -> list:
    """Every structure the frozen reader parses from ``source``. Its
    environments close with the reader, when this returns."""
    import mace.data.lmdb_dataset as frozen_module
    from mace.tools import AtomicNumberTable

    monkeypatch.setattr(frozen_module, "AtomicData", ParsedOnly)
    reader = frozen_module.LMDBDataset(
        source, r_max=5.0, z_table=AtomicNumberTable([1, 8])
    )
    return [reader[index] for index in range(len(reader))]


@pytest.fixture(name="databases")
def fixture_databases(tmp_path):
    """Three directories of two databases of two rows, labels on a
    single-point calculator, as the frozen tree's own test writes them."""
    generator = np.random.default_rng(7)
    directories = []
    for folder in (2, 0, 1):
        directory = tmp_path / f"folder_{folder}"
        directory.mkdir()
        for index in range(2):
            rows = []
            for atoms in frames(2, int(generator.integers(1 << 30))):
                labelled = _labelled(atoms)
                labelled.info["config_type"] = "md"
                rows.append((labelled, {"key_value_pairs": {"config_type": "md"}}))
            _write_frozen(directory / f"data_{index}.aselmdb", rows)
        directories.append(str(directory))
    return ":".join(directories)


def test_lmdb_rows_read_as_the_frozen_reader_reads_them(databases, monkeypatch):
    ours = _read_ours(databases)
    theirs = _read_frozen(databases, monkeypatch)
    assert len(ours) == len(theirs) == 12
    for index, frozen in enumerate(theirs):
        assert frozen.properties["energy"] is not None
        assert frozen.properties["forces"] is not None
        assert frozen.config_type == "md"
        assert_same(ours[index], frozen, index)


def test_lmdb_config_type_weights_apply_where_the_frozen_tree_ignored_them(
    databases, monkeypatch
):
    """The recorded DROP: the frozen reader takes no weights, and v1 applies
    them as each row is parsed."""
    ours = _read_ours(
        databases, read_options=ReadOptions(config_type_weights={"md": 0.5})
    )
    theirs = _read_frozen(databases, monkeypatch)
    assert {structure.weight for structure in ours} == {0.5}
    assert {structure.weight for structure in theirs} == {1.0}


def test_lmdb_reads_a_dipole_the_frozen_reader_dropped(tmp_path, monkeypatch):
    """The recorded DROP: ase stores a dipole at the top level of a row, and
    the frozen reader replaced the row's calculator with one holding only the
    energy, forces and stress, so the dipole was lost. v1 keeps every result.

    The vendored writer also copies the *last* calculator result into the
    row's data, so the free energy goes last here, as in a fairchem corpus
    whose dipole lives only at the top level.
    """
    atoms = frames(1, 11)[0]
    labelled = _labelled(
        atoms,
        energy=atoms.info["REF_energy"],
        forces=atoms.arrays["REF_forces"],
        stress=atoms.info["REF_stress"],
        dipole=np.array([0.1, 0.2, 0.3]),
        free_energy=atoms.info["REF_energy"],
    )
    path = str(tmp_path / "data_0.aselmdb")
    _write_frozen(path, [(labelled, {})])

    (ours,) = _read_ours(path)
    (theirs,) = _read_frozen(path, monkeypatch)
    np.testing.assert_array_equal(ours.properties["dipole"], [0.1, 0.2, 0.3])
    assert theirs.properties["dipole"] is None
    assert ours.properties["energy"] == theirs.properties["energy"]


def test_lmdb_refuses_a_label_the_frozen_reader_overwrote(tmp_path, monkeypatch):
    """The recorded DROP: a row holding ``REF_energy`` among its key-value
    pairs and a calculator energy with another value. The frozen reader
    copied the calculator's value over the row's label without a word; v1
    refuses the row, since either value could be the label."""
    labelled = _labelled(frames(1, 12)[0], energy=-1.0)
    path = str(tmp_path / "data_0.aselmdb")
    _write_frozen(path, [(labelled, {"REF_energy": 5.0})])

    (theirs,) = _read_frozen(path, monkeypatch)
    assert theirs.properties["energy"] == -1.0
    with pytest.raises(DataBackendError, match="ambiguous"):
        _read_ours(path, require_labels=False)


def test_lmdb_reads_a_directory_without_its_other_ase_databases(tmp_path, monkeypatch):
    """The recorded DROP: the frozen reader connected every file of a
    directory that ase reads, so a JSON database beside the LMDB ones added
    its rows. v1 reads the LMDB databases alone."""
    import ase.db

    lmdb_rows = [(_labelled(atoms), {}) for atoms in frames(2, 13)]
    _write_frozen(tmp_path / "corpus.aselmdb", lmdb_rows)
    with ase.db.connect(tmp_path / "other.json") as other:
        other.write(_labelled(frames(1, 14)[0]))

    ours = _read_ours(str(tmp_path))
    theirs = _read_frozen(str(tmp_path), monkeypatch)
    assert len(ours) == 2
    assert len(theirs) == 3
    for index in range(2):
        assert_same(ours[index], theirs[index], index)
