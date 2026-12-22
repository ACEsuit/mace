"""Tiny datasets in every on-disk format the shard and LMDB backends read.

The LMDB databases are written by hand, from the layout the format defines,
rather than through the backend under test: a reader tested only against its
own writer agrees with itself and nothing else. The frozen tree's own writer
is run against the LMDB reader in ``tests/parity``.

A module of its own, with a name no other package's tests use, because the
package test directories are collected in one session and are not packages.
"""

from __future__ import annotations

import json
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.db.row import AtomsRow
from mace_core.data import (
    Configuration,
    DatasetStatistics,
    InMemoryBackend,
    KeySpecification,
)
from mace_core.data_spec import DatasetManifest, ReadOptions
from mace_core.data_spec.shard_writer import ShardWriterConfig, write_shards
from mace_core.neighbors import SearchedNeighborListConfig

#: The default keys and one text property, so every kind a shard stores is
#: exercised.
KEY_SPEC = KeySpecification.from_defaults().add_embedding_features(
    {"label": {"per": "graph"}}
)

STATISTICS = DatasetStatistics(
    cutoff=5.0,
    atomic_energies={1: -13.6, 8: -2041.5},
    e0_source="table",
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


def write_dataset(
    items: Sequence[Configuration],
    out_dir: Path,
    *,
    shard_size: int,
    key_spec: KeySpecification = KEY_SPEC,
    prefix: str = "shard",
    processes: int = 1,
    neighbor_list: SearchedNeighborListConfig | None = None,
    isolated_atom_energies: dict[int, float] | None = None,
    **manifest: Any,
) -> DatasetManifest:
    """``items`` written through :func:`write_shards`, from an in-memory
    source reporting ``isolated_atom_energies``."""
    return write_shards(
        InMemoryBackend(items, isolated_atom_energies=isolated_atom_energies),
        out_dir,
        ShardWriterConfig(
            shard_size=shard_size,
            prefix=prefix,
            processes=processes,
            neighbor_list=neighbor_list,
        ),
        key_spec=key_spec,
        **manifest,
    )


def write_prepared(tmp_path: Path, **options: Any) -> Path:
    """Five structures as v2 shards of (2, 2, 1), with everything recorded."""
    directory = tmp_path / "prepared"
    arguments: dict[str, Any] = {
        "shard_size": 2,
        "key_spec": KEY_SPEC,
        "prefix": "train",
        "statistics": STATISTICS,
        "isolated_atom_energies": ISOLATED_ATOM_ENERGIES,
        "read_options": READ_OPTIONS,
    }
    write_dataset(configurations(), directory, **{**arguments, **options})
    return directory


def _lmdb_is_installed() -> bool:
    try:
        import lmdb  # noqa: F401
    except ImportError:
        return False
    return True


#: Skips a test that reads or writes LMDB where the lmdb extra is not
#: installed, so the HDF5 tests run without it.
needs_lmdb = pytest.mark.skipif(
    not _lmdb_is_installed(), reason="the lmdb extra is not installed"
)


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
    import lmdb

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


def write_lmdb_atoms(
    path: Path, count: int, seed: int, deleted: Sequence[int] = ()
) -> list[Atoms]:
    """A database of ``lmdb_atoms(count, seed)``, which it returns."""
    frames = lmdb_atoms(count, seed)
    write_lmdb(path, [lmdb_row(atoms) for atoms in frames], deleted)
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
