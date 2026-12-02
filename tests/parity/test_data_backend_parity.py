"""The shard and LMDB backends against the frozen tree's own files and readers.

Every dataset here is written by the frozen tree: its preprocessing script, its
HDF5 writer and its vendored LMDB database. The frozen readers read them back
with graph construction stubbed out, so what is compared is the parsed
structure, and the v1 backends have to read the same structures.

Two differences are asserted rather than tolerated. A legacy file whose last
group is short has a length the frozen reader overstates, and v1 counts it.
The frozen statistics file is stringified Python, which the frozen tree
evaluates and v1 parses to the same numbers without evaluating anything.

The frozen tree keeps a stress as its six Voigt components and v1 as the
matrix they determine, so the comparison expands the frozen one.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write
from ase.stress import voigt_6_to_full_3x3_stress
from mace_core.data import KeySpecification, open_dataset
from mace_core.data.backends.hdf5 import HDF5Backend
from mace_core.data.backends.hdf5_legacy import LegacyHDF5Backend
from mace_core.data.backends.lmdb import ASEDBBackend
from mace_core.data_spec import write_shards

from tests.helpers import preprocess_data, run_mace_train

pytestmark = pytest.mark.filterwarnings("ignore:.*legacy HDF5 layout:FutureWarning")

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


# HDF5, written by the frozen preprocessing script.


@pytest.fixture(scope="module", name="prepared")
def fixture_prepared(tmp_path_factory):
    """A real ``mace_prepare_data`` run: two train shards and statistics."""
    directory = tmp_path_factory.mktemp("prepared")
    isolated = [Atoms("O", cell=np.eye(3) * 6.0), Atoms("H", cell=np.eye(3) * 6.0)]
    for atoms, energy in zip(isolated, (-2041.5, -13.6), strict=True):
        atoms.info["REF_energy"] = energy
        atoms.info["config_type"] = "IsolatedAtom"
    write(directory / "train.xyz", isolated + frames(9, 1), format="extxyz")
    run_mace_train(
        {
            "train_file": directory / "train.xyz",
            "r_max": 5.0,
            "num_process": 2,
            "valid_fraction": 0.2,
            "h5_prefix": f"{directory}/prep_",
            "compute_statistics": None,
            "seed": 3,
        },
        script=preprocess_data,
    )
    return directory


def frozen_hdf5(path: Path):
    from mace.data.hdf5_dataset import HDF5Dataset
    from mace.tools import AtomicNumberTable

    return HDF5Dataset(
        str(path),
        r_max=5.0,
        z_table=AtomicNumberTable([1, 8]),
        atomic_dataclass=ParsedOnly,
    )


def test_the_prepared_shards_read_as_the_frozen_reader_reads_them(prepared):
    train = prepared / "prep_train"
    ours = LegacyHDF5Backend.open(str(train), key_spec=KEY_SPEC)
    readers = [frozen_hdf5(path) for path in sorted(train.glob("*.h5"))]
    theirs = [reader[index] for reader in readers for index in range(len(reader))]
    assert len(readers) == 2
    assert len(ours) == len(theirs) > 0
    for index, frozen in enumerate(theirs):
        assert_same(ours[index], frozen, index)


def test_auto_takes_the_prepared_directories_for_the_legacy_layout(prepared):
    """What ``--multi_processed_test`` declared by hand is read from the
    source: a directory of files is one dataset, a file is one too."""
    for split in ("prep_train", "prep_val"):
        backend = open_dataset(prepared / split, key_spec=KEY_SPEC)
        assert type(backend) is LegacyHDF5Backend
        assert len(backend) > 0
    # One structure among two processes: the second writes a file whose only
    # group is empty, which the frozen reader reads as no structure.
    validation = sorted((prepared / "prep_val").glob("*.h5"))
    assert [len(frozen_hdf5(path)) for path in validation] == [1, 0]
    assert len(open_dataset(prepared / "prep_val", key_spec=KEY_SPEC)) == 1
    one_file = sorted((prepared / "prep_val").glob("*.h5"))[0]
    assert type(open_dataset(one_file, key_spec=KEY_SPEC)) is LegacyHDF5Backend


def test_the_prepared_statistics_parse_to_what_the_frozen_tree_evaluates(prepared):
    """The frozen training script evaluates these two fields."""
    payload = json.loads((prepared / "prep_statistics.json").read_text())
    assert isinstance(payload["atomic_energies"], str)
    energies = ast.literal_eval(payload["atomic_energies"])
    numbers = ast.literal_eval(payload["atomic_numbers"])

    ours = LegacyHDF5Backend.open(
        str(prepared / "prep_train"), key_spec=KEY_SPEC
    ).statistics()
    assert ours is not None
    assert ours.atomic_energies == {int(z): float(e) for z, e in energies.items()}
    assert ours.atomic_numbers == numbers
    assert ours.avg_num_neighbors == payload["avg_num_neighbors"]
    assert ours.mean == payload["mean"]
    assert ours.std == payload["std"]
    assert ours.cutoff == payload["r_max"]


def test_the_prepared_structures_survive_re_sharding_into_v2(prepared, tmp_path):
    legacy = LegacyHDF5Backend.open(str(prepared / "prep_train"), key_spec=KEY_SPEC)
    write_shards(legacy, tmp_path / "v2", shard_size=3, key_spec=KEY_SPEC)
    v2 = open_dataset(tmp_path / "v2", key_spec=KEY_SPEC)
    assert type(v2) is HDF5Backend
    readers = [frozen_hdf5(p) for p in sorted((prepared / "prep_train").glob("*.h5"))]
    theirs = [reader[index] for reader in readers for index in range(len(reader))]
    for index, frozen in enumerate(theirs):
        assert_same(v2[index], frozen, index)


def test_a_short_last_group_is_counted_where_the_frozen_reader_overstates(tmp_path):
    """Groups of (2, 2, 1) written by the frozen writer hold five structures.
    The frozen reader reports six, and the sixth does not exist."""
    from mace.data import KeySpecification as LegacyKeys
    from mace.data import config_from_atoms
    from mace.data.utils import save_configurations_as_HDF5

    configs = [
        config_from_atoms(atoms, key_specification=LegacyKeys.from_defaults())
        for atoms in frames(5, 2)
    ]
    path = tmp_path / "uneven.h5"
    with h5py.File(path, "w") as handle:
        for group, run in ((2, configs[4:5]), (1, configs[2:4]), (0, configs[0:2])):
            save_configurations_as_HDF5(run, None, handle)
            if group:
                handle.move("config_batch_0", f"config_batch_{group}")

    frozen = frozen_hdf5(path)
    assert len(frozen) == 6
    with pytest.raises(KeyError):
        frozen[5]

    ours = LegacyHDF5Backend.open(str(path), key_spec=KEY_SPEC)
    assert len(ours) == 5
    for index in range(5):
        assert_same(ours[index], frozen[index], index)


def test_a_legacy_file_trains_the_head_it_is_opened_for(tmp_path, fp64):
    """The recorded DROP: the frozen reader assigns a head only to a structure
    without one, its structures always carry the default, and a run whose
    heads lack the default fell back to the last head."""
    from mace.data import KeySpecification as LegacyKeys
    from mace.data import config_from_atoms
    from mace.data.atomic_data import AtomicData
    from mace.data.hdf5_dataset import HDF5Dataset
    from mace.data.utils import save_configurations_as_HDF5
    from mace.tools import AtomicNumberTable

    path = tmp_path / "head.h5"
    with h5py.File(path, "w") as handle:
        save_configurations_as_HDF5(
            [
                config_from_atoms(
                    frames(1, 4)[0], key_specification=LegacyKeys.from_defaults()
                )
            ],
            None,
            handle,
        )
    heads = ["mine", "pt_head"]
    frozen = HDF5Dataset(
        str(path),
        r_max=5.0,
        z_table=AtomicNumberTable([1, 8]),
        atomic_dataclass=AtomicData,
        heads=heads,
        head="mine",
    )
    assert heads[int(frozen[0].head)] == "pt_head"
    ours = LegacyHDF5Backend.open(str(path), key_spec=KEY_SPEC, head="mine")
    assert ours[0].head == "mine"


# LMDB, written by the vendored fairchem database.


@pytest.fixture(name="databases")
def fixture_databases(tmp_path):
    """Three directories of two databases of two rows, labels on a
    single-point calculator, as the frozen tree's own test writes them."""
    from mace.tools.fairchem_dataset.lmdb_dataset_tools import LMDBDatabase

    generator = np.random.default_rng(7)
    directories = []
    for folder in (2, 0, 1):
        directory = tmp_path / f"folder_{folder}"
        directory.mkdir()
        for index in range(2):
            database = LMDBDatabase(directory / f"data_{index}.aselmdb", readonly=False)
            for atoms in frames(2, int(generator.integers(1 << 30))):
                labelled = Atoms(
                    atoms.numbers, atoms.positions, cell=atoms.cell, pbc=atoms.pbc
                )
                labelled.info["config_type"] = "md"
                labelled.calc = SinglePointCalculator(
                    labelled,
                    energy=atoms.info["REF_energy"],
                    forces=atoms.arrays["REF_forces"],
                    stress=atoms.info["REF_stress"],
                )
                database.write(labelled, key_value_pairs={"config_type": "md"})
            database.close()
        directories.append(str(directory))
    return ":".join(directories)


def test_lmdb_rows_read_as_the_frozen_reader_reads_them(databases, monkeypatch):
    import mace.data.lmdb_dataset as frozen_module
    from mace.tools import AtomicNumberTable

    # Each side reads everything and lets go before the other opens: the
    # vendored reader opens its own environments, which LMDB would refuse
    # beside ours.
    backend = ASEDBBackend.open(databases, key_spec=KEY_SPEC)
    ours = list(backend.iter_range())
    backend.close()

    monkeypatch.setattr(frozen_module, "AtomicData", ParsedOnly)
    reader = frozen_module.LMDBDataset(
        databases, r_max=5.0, z_table=AtomicNumberTable([1, 8])
    )
    theirs = [reader[index] for index in range(len(reader))]
    del reader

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
    import mace.data.lmdb_dataset as frozen_module
    from mace.tools import AtomicNumberTable

    backend = ASEDBBackend.open(
        databases, key_spec=KEY_SPEC, config_type_weights={"md": 0.5}
    )
    ours = {structure.weight for structure in backend.iter_range()}
    backend.close()

    monkeypatch.setattr(frozen_module, "AtomicData", ParsedOnly)
    reader = frozen_module.LMDBDataset(
        databases, r_max=5.0, z_table=AtomicNumberTable([1, 8])
    )
    theirs = {reader[index].weight for index in range(len(reader))}
    del reader

    assert ours == {0.5}
    assert theirs == {1.0}
