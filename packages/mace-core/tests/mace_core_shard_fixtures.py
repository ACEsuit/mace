"""Tiny datasets in every on-disk format the shard and LMDB backends read.

The legacy files and the LMDB databases are written by hand, from the layout
each format defines, rather than through a backend under test: a reader tested
only against its own writer agrees with itself and nothing else. The frozen
tree's own writers are run against these readers in ``tests/parity``.

A module of its own, with a name no other package's tests use, because the
package test directories are collected in one session and are not packages.
"""

from __future__ import annotations

import json
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import h5py
import lmdb
import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.db.row import AtomsRow
from mace_core.data import Configuration, DatasetStatistics, KeySpecification
from mace_core.data_spec import ReadOptions, write_shards

#: The default keys and one text property, so every kind a shard stores is
#: exercised.
KEY_SPEC = KeySpecification.from_defaults().add_embedding_features(
    {"label": {"per": "graph"}}
)

STATISTICS = DatasetStatistics(
    cutoff=5.0,
    atomic_energies={1: -13.6, 8: -2041.5},
    n_edges=14,
    n_receivers=8,
    energy_mean=0.125,
    energy_std=0.875,
    rms_forces=1.25,
)

ISOLATED_ATOM_ENERGIES = {1: -13.6, 8: -2041.5}

READ_OPTIONS = ReadOptions(config_type_weights={"type0": 2.0})


def configuration(
    atomic_numbers: list[int],
    positions: Any,
    labels: dict[str, Any],
    *,
    key_spec: KeySpecification = KEY_SPEC,
    weights: dict[str, float] | None = None,
    **fields: Any,
) -> Configuration:
    """A structure declaring every property of ``key_spec``, as a parse
    leaves it: ``None`` with weight zero where it has no label."""
    weights = weights or {}
    names = key_spec.property_names()
    return Configuration(
        atomic_numbers=np.array(atomic_numbers),
        positions=np.asarray(positions, dtype=float),
        properties={name: labels.get(name) for name in names},
        property_weights={
            name: weights.get(name, 1.0) if labels.get(name) is not None else 0.0
            for name in names
        },
        **fields,
    )


def _symmetric(matrix: np.ndarray) -> np.ndarray:
    return (matrix + matrix.T) / 2


def configurations(count: int = 5) -> list[Configuration]:
    """Water-sized structures with every kind of value a property holds."""
    generator = np.random.default_rng(3)
    items = []
    for index in range(count):
        n_atoms = 2 + index % 3
        items.append(
            configuration(
                [8] + [1] * (n_atoms - 1),
                generator.normal(size=(n_atoms, 3)),
                {
                    "energy": -10.0 - index,
                    "forces": generator.normal(size=(n_atoms, 3)),
                    "stress": (
                        _symmetric(generator.normal(size=(3, 3)))
                        if index % 2 == 0
                        else None
                    ),
                    "total_spin": float(index),
                    "label": f"frame {index}",
                },
                weights={"forces": 0.5 * index},
                cell=np.eye(3) * (8.0 + index) if index != 3 else None,
                pbc=(True, True, index % 2 == 0) if index != 3 else None,
                weight=1.0 + index,
                config_type="None" if index == 4 else f"type{index % 2}",
            )
        )
    return items


def write_prepared(tmp_path: Path, **options: Any) -> Path:
    """Five structures as v2 shards of (2, 2, 1), with everything recorded."""
    directory = tmp_path / "prepared"
    arguments: dict[str, Any] = {
        "shard_size": 2,
        "key_spec": KEY_SPEC,
        "prefix": "train",
        "statistics": STATISTICS,
        "e0_provenance": "isolated atoms in train.xyz",
        "isolated_atom_energies": ISOLATED_ATOM_ENERGIES,
        "read_options": READ_OPTIONS,
    }
    write_shards(configurations(), directory, **{**arguments, **options})
    return directory


def _legacy_value(value: Any) -> Any:
    """What the frozen writer stores: the value, or the text ``None``."""
    return value if value is not None else "None"


def legacy_configurations() -> list[Configuration]:
    """The fixture structures as the frozen writer can store them: a cell and
    periodicity on each, and no text property, which it would hand back as
    bytes."""
    key_spec = KeySpecification.from_defaults()
    items = []
    for item in configurations():
        labels = {k: v for k, v in item.properties.items() if k != "label"}
        items.append(
            configuration(
                list(item.atomic_numbers),
                item.positions,
                labels,
                key_spec=key_spec,
                weights={k: v for k, v in item.property_weights.items() if v},
                cell=np.zeros((3, 3)) if item.cell is None else item.cell,
                pbc=(False, False, False) if item.pbc is None else item.pbc,
                weight=item.weight,
                config_type=item.config_type,
            )
        )
    return items


def write_legacy_group(group: h5py.Group, items: list[Configuration]) -> None:
    """``config_{j}`` subgroups in the frozen writer's layout, a ``head``
    property included as it writes one."""
    for index, item in enumerate(items):
        entry = group.create_group(f"config_{index}")
        entry["atomic_numbers"] = item.atomic_numbers
        entry["positions"] = item.positions
        properties = entry.create_group("properties")
        weights = entry.create_group("property_weights")
        for name, value in {**item.properties, "head": None}.items():
            properties[name] = _legacy_value(value)
            weights[name] = item.property_weights.get(name, 0.0)
        entry["cell"] = _legacy_value(item.cell)
        entry["pbc"] = _legacy_value(item.pbc)
        entry["weight"] = item.weight
        entry["config_type"] = item.config_type


def write_legacy_file(tmp_path: Path, name: str = "legacy.h5") -> Path:
    """One legacy file whose groups hold (2, 2, 1) structures. The frozen
    reader reports six."""
    path = tmp_path / name
    items = legacy_configurations()
    with h5py.File(path, "w") as handle:
        handle.attrs["drop_last"] = True
        for group, run in enumerate((items[0:2], items[2:4], items[4:5])):
            write_legacy_group(handle.create_group(f"config_batch_{group}"), run)
    return path


LEGACY_STATISTICS = {
    "atomic_energies": "{1: np.float64(-13.6), 8: -2041.5}",
    "avg_num_neighbors": 1.75,
    "mean": 0.125,
    "std": 0.875,
    "atomic_numbers": "[1, 8]",
    "r_max": 5.0,
}


def write_legacy_directory(tmp_path: Path) -> Path:
    """A sharded legacy directory as ``mace_prepare_data`` writes it, one
    ``config_batch_0`` per file, beside a stringified statistics file. The
    files are named so that sorted order differs from creation order."""
    directory = tmp_path / "prep_train"
    directory.mkdir()
    items = legacy_configurations()
    for name, run in (
        ("train_b", items[2:4]),
        ("train_a", items[0:2]),
        ("train_c", items[4:5]),
    ):
        with h5py.File(directory / f"{name}.h5", "w") as handle:
            write_legacy_group(handle.create_group("config_batch_0"), run)
    (tmp_path / "prep_statistics.json").write_text(json.dumps(LEGACY_STATISTICS))
    return directory


def lmdb_row(atoms: Atoms) -> dict[str, Any]:
    """A row as a fairchem database stores it: ase's row fields, as JSON."""
    row = AtomsRow(atoms)
    stored = {
        key: value
        for key, value in row.__dict__.items()
        if not key.startswith("_") and key != "id"
    }
    stored["cell"] = np.asarray(stored["cell"])
    if atoms.info:
        stored["key_value_pairs"] = dict(atoms.info)
    return stored


def _compressed_json(value: Any) -> bytes:
    def default(item: Any) -> Any:
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(type(item))

    return zlib.compress(json.dumps(value, default=default).encode())


def write_lmdb(
    path: Path, rows: list[dict[str, Any]], deleted: Sequence[int] = ()
) -> None:
    """A database of ``rows`` with ids from 1, the ``deleted`` ids left out."""
    environment = lmdb.open(str(path), subdir=False, map_size=2**24)
    with environment.begin(write=True) as transaction:
        identifier = 1
        for row in rows:
            while identifier in deleted:
                identifier += 1
            transaction.put(str(identifier).encode("ascii"), _compressed_json(row))
            identifier += 1
        transaction.put(b"nextid", _compressed_json(identifier))
        if deleted:
            transaction.put(b"deleted_ids", _compressed_json(list(deleted)))
    environment.close()


def lmdb_atoms(count: int, seed: int) -> list[Atoms]:
    """Structures whose labels live in a single-point calculator, the way a
    fairchem corpus stores them."""
    generator = np.random.default_rng(seed)
    frames = []
    for index in range(count):
        atoms = Atoms(
            "OH2",
            positions=generator.normal(scale=0.5, size=(3, 3)),
            cell=np.eye(3) * 6.0,
            pbc=True,
        )
        atoms.info["config_type"] = f"type{index % 2}"
        atoms.calc = SinglePointCalculator(
            atoms,
            energy=float(generator.uniform(-15.0, -5.0)),
            forces=generator.normal(size=(3, 3)),
            stress=generator.normal(size=6),
        )
        frames.append(atoms)
    return frames


def write_lmdb_source(tmp_path: Path) -> str:
    """Two directories of two databases each and one loose database, joined
    with colons, the loose one first so that the sorted order is not the
    given one: 2 + 2 + 1 + 1 + 3 = 9 rows."""
    parts = []
    seed = 0
    for folder, counts in (("a", (2, 2)), ("b", (1, 1))):
        directory = tmp_path / folder
        directory.mkdir()
        for index, count in enumerate(counts):
            seed += 1
            rows = [lmdb_row(atoms) for atoms in lmdb_atoms(count, seed)]
            write_lmdb(directory / f"data_{index}.aselmdb", rows)
        parts.append(str(directory))
    loose = tmp_path / "loose.aselmdb"
    write_lmdb(loose, [lmdb_row(atoms) for atoms in lmdb_atoms(3, 99)], deleted=[2])
    return ":".join([str(loose), *parts])
