"""Fairchem-style ASE databases in LMDB, read as they are.

OMat24 and OMol25 are published in this format, so it is read rather than
converted. A database is one LMDB file whose values are ASE database rows,
JSON compressed with zlib and keyed by row id; two more keys hold the
bookkeeping, ``nextid`` (one past the last id written) and ``deleted_ids``.

A source is a database file (``.aselmdb`` or ``.lmdb``), a directory of them,
or several of either joined with ``:``. The parts are taken in sorted order
and a directory's databases in sorted order within it, the order the frozen
tree's vendored reader uses, so an index names the same structure in both.

A row becomes a :class:`~mace_core.data.configuration.Configuration` through
:func:`~mace_core.data.xyz.configuration_from_atoms`, the function the XYZ
reader uses, so a row parses to the configuration the same structure written
to an XYZ file would. One step comes first, as in the frozen reader: the
energy, forces and stress a row stores as calculator results are copied to
the default file keys (``REF_energy``, ``REF_forces``, ``REF_stress``).

A row that cannot be read raises
:class:`~mace_core.data.backend.DataBackendError` naming the database and the
index; nothing is put into a batch in its place.
"""

from __future__ import annotations

import os
import zlib
from collections.abc import Iterator, Mapping, Sequence
from itertools import accumulate
from pathlib import Path
from typing import Any

import lmdb
import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.db.row import AtomsRow
from ase.io.jsonio import decode

from mace_core.data.backend import REQUIRED_LABELS, DataBackend, DataBackendError
from mace_core.data.backends.parts import iterate_by_index, locate_in_parts
from mace_core.data.configuration import DEFAULT_HEAD, MATRIX_PROPERTIES, Configuration
from mace_core.data.keys import KeySpecification
from mace_core.data.xyz import RESERVED_CALCULATOR_KEYS, configuration_from_atoms

__all__ = ["ASEDBBackend"]

#: The suffixes a database file carries.
_SUFFIXES = (".aselmdb", ".lmdb")


#: The quantities ase stores at the top level of a row, as calculator results.
_CALCULATOR_RESULTS = ("energy", "forces", "stress", "free_energy")

#: One environment per database, owned by the process that opened them. LMDB
#: refuses to open one file twice in a process, which a backend and its
#: unpickled copy would do, so they share the environment.
_ENVIRONMENTS: dict[str, lmdb.Environment] = {}

#: The process that opened the environments in ``_ENVIRONMENTS``.
_OWNER = os.getpid()


def _environment(path: Path) -> lmdb.Environment:
    """The environment of ``path``, an absolute path resolved when the backend
    was opened, so the key is computed without touching the filesystem.

    A forked process inherits the parent's environments, and with them the
    record that each file is open, so opening a file again there is refused.
    An environment must not be used across a fork either, so a new process
    closes the inherited ones, in its own copy only, and opens its own.
    """
    global _OWNER
    if os.getpid() != _OWNER:
        for inherited in _ENVIRONMENTS.values():
            inherited.close()
        _ENVIRONMENTS.clear()
        _OWNER = os.getpid()
    environment = _ENVIRONMENTS.get(str(path))
    if environment is None:
        environment = lmdb.open(
            str(path), subdir=False, readonly=True, lock=False, meminit=False
        )
        _ENVIRONMENTS[str(path)] = environment
    return environment


def _stored(transaction: lmdb.Transaction, key: str) -> Any:
    """A stored value, decoded as ase decodes its own JSON: arrays written in
    its ``__ndarray__`` encoding come back as arrays, complex ones included,
    and plain lists stay lists, as the frozen reader leaves them."""
    raw = transaction.get(key.encode("ascii"))
    return (
        None
        if raw is None
        else decode(zlib.decompress(raw).decode(), always_array=False)
    )


def _atoms_from_row(row: Mapping[str, Any], row_id: int) -> Atoms:
    """One stored row as ase atoms, with its labels where the frozen reader
    puts them.

    The row's ``data`` and key-value pairs land in ``atoms.info``, its extra
    per-atom arrays in ``atoms.arrays``, its calculator results on a
    single-point calculator and in ``atoms.info``, and its energy, forces and
    stress also under the default file keys.
    """
    parsed = AtomsRow(dict(row, id=row_id))
    atoms = parsed.toatoms()
    data = dict(parsed.data) if isinstance(parsed.get("data"), dict) else {}
    extra_arrays = data.pop("__arrays__", {})
    extra_info = data.pop("__info__", {})
    atoms.info.update(data)
    atoms.info.update(dict(parsed.key_value_pairs))

    results = {}
    for name in _CALCULATOR_RESULTS:
        value = parsed.get(name)
        if value is not None:
            results[name] = value
            atoms.info[name] = value
    if results:
        atoms.calc = SinglePointCalculator(atoms, **results)
    for name, value in extra_arrays.items():
        atoms.new_array(name, np.asarray(value))
    atoms.info.update(extra_info)

    # Copied from the calculator, which holds them as arrays, onto the keys the
    # XYZ parser rewrites ase's reserved spellings to.
    calculated = atoms.calc.results if results else {}
    for name, reserved in RESERVED_CALCULATOR_KEYS.items():
        if name in calculated:
            getattr(atoms, reserved.stored_in)[reserved.rewritten] = calculated[name]
    return atoms


def _files_with_suffix(directory: Path, suffixes: Sequence[str]) -> list[Path]:
    """The visible files of ``directory`` with one of ``suffixes``, sorted.

    A name starting with a dot is skipped, as ``glob`` skips it: copying onto
    some volumes leaves sidecars such as ``._data.aselmdb`` that are not data.
    """
    return sorted(
        child
        for child in directory.iterdir()
        if child.is_file()
        and not child.name.startswith(".")
        and child.suffix.lower() in suffixes
    )


def _row_by_row(name: str, value: Any) -> Any:
    """A stress or virial of nine numbers as the matrix, row by row.

    The frozen reader's consumer read such a value row by row, and ase keeps
    nine numbers read from an XYZ file flat, so a corpus written from one holds
    them. Any other name or shape comes back as it is.
    """
    if name in MATRIX_PROPERTIES and np.shape(value) == (9,):
        return np.asarray(value).reshape(3, 3)
    return value


def _require_each_part_labelled(
    backend: DataBackend,
    parts: Sequence[Path],
    ends: Sequence[int],
    file_keys: Mapping[str, str],
    *,
    structure: str,
) -> None:
    """Refuse a dataset that is empty, or one of whose parts starts unlabelled.

    A part is labelled uniformly, and a mis-pointed key shows on its first
    structure, so only that one is read. An empty part is skipped.

    Args:
        backend: The dataset, already opened.
        parts: Its parts in reading order, one per entry of ``ends``.
        ends: The running totals of the parts' lengths.
        file_keys: Convention name to the key it was read from, per declared
            label; an error names the keys.
        structure: What one structure of this format is called in a message.

    Raises:
        DataBackendError: if the dataset holds nothing, or a part's first
            structure carries none of :data:`REQUIRED_LABELS`.
    """
    if not len(backend):
        raise DataBackendError(
            backend.source,
            reason=(
                f"it holds no {structure}. Pass require_labels=False to open it empty."
            ),
        )
    names = [name for name in REQUIRED_LABELS if name in file_keys]
    for part, start, end in zip(parts, [0, *ends[:-1]], ends, strict=True):
        if start == end:
            continue
        if not any(backend[start].is_labelled(name) for name in names):
            raise DataBackendError(
                backend.source,
                start,
                f"the first {structure} of {str(part)!r} carries none of "
                f"{[file_keys[name] for name in names]}. Pass "
                f"require_labels=False to open it unlabelled.",
            )


def _databases(source: str) -> list[Path]:
    paths: list[Path] = []
    for part in sorted(source.split(":")):
        if not part:
            raise DataBackendError(
                source, reason="an empty part between colons names no database"
            )
        path = Path(part).resolve()
        if path.is_dir():
            found = _files_with_suffix(path, _SUFFIXES)
            if not found:
                raise DataBackendError(
                    part, reason=f"the directory holds no {' or '.join(_SUFFIXES)} file"
                )
            paths.extend(found)
        elif path.is_file():
            paths.append(path)
        else:
            raise DataBackendError(part, reason="no such file or directory")
    return paths


def _row_ids(path: Path) -> list[int]:
    try:
        with _environment(path).begin() as transaction:
            next_id = _stored(transaction, "nextid") or 1
            deleted = set(_stored(transaction, "deleted_ids") or [])
    except (lmdb.Error, zlib.error, ValueError) as failure:
        raise DataBackendError(
            str(path), reason=f"not a readable ASE LMDB database: {failure}"
        ) from failure
    return [row for row in range(1, int(next_id)) if row not in deleted]


class ASEDBBackend:
    """One or more fairchem-style LMDB databases, read as one dataset."""

    def __init__(
        self,
        source: str,
        databases: list[Path],
        row_ids: list[list[int]],
        key_spec: KeySpecification,
        head: str,
        config_type_weights: dict[str, float],
    ) -> None:
        self.source = source
        self._databases = databases
        self._row_ids = row_ids
        self._ends = list(accumulate(len(ids) for ids in row_ids))
        self._key_spec = key_spec
        self._head = head
        self._config_type_weights = config_type_weights

    @classmethod
    def sniff(cls, source: str) -> bool:
        """Every ``:``-joined part a database file or a directory of them."""
        for part in source.split(":"):
            path = Path(part)
            if not part:
                return False
            if path.is_file():
                if path.suffix.lower() not in _SUFFIXES:
                    return False
            elif path.is_dir():
                if not _files_with_suffix(path, _SUFFIXES):
                    return False
            else:
                return False
        return True

    @classmethod
    def open(
        cls,
        source: str,
        *,
        key_spec: KeySpecification,
        head: str = DEFAULT_HEAD,
        config_type_weights: Mapping[str, float] | None = None,
        keep_isolated_atoms: bool = False,
        require_labels: bool = True,
    ) -> ASEDBBackend:
        """List every database's row ids. See
        :meth:`~mace_core.data.backend.DataBackend.open`.

        ``config_type_weights`` apply to every row as it is parsed. No
        isolated-atom reference is taken out of a corpus, so
        ``keep_isolated_atoms`` has nothing to keep and is refused.

        Raises:
            DataBackendError: if a part is missing or holds no database, a
                database cannot be read, ``keep_isolated_atoms`` is set, or,
                while ``require_labels`` is set, it holds no row or the first
                row of a database carries none of the labels ``key_spec``
                declares. A corpus is labelled uniformly, and a
                mis-pointed key shows on its first row; a full scan at every
                open is not affordable.
        """
        text = str(source)
        if keep_isolated_atoms:
            raise DataBackendError(
                text,
                reason=(
                    "keep_isolated_atoms is refused: no isolated-atom reference "
                    "is taken out of a corpus, so every row is kept already."
                ),
            )
        databases = _databases(text)
        row_ids = [_row_ids(path) for path in databases]
        backend = cls(
            text, databases, row_ids, key_spec, head, dict(config_type_weights or {})
        )
        if require_labels:
            _require_each_part_labelled(
                backend,
                databases,
                backend._ends,
                key_spec.graph_keys | key_spec.atom_keys,
                structure="row",
            )
        return backend

    def __len__(self) -> int:
        return self._ends[-1] if self._ends else 0

    def __getitem__(self, index: int) -> Configuration:
        database, local = locate_in_parts(self._ends, index, self.source)
        row_id = self._row_ids[database][local]
        path = self._databases[database]
        try:
            with _environment(path).begin() as transaction:
                row = _stored(transaction, str(row_id))
            if row is None:
                raise KeyError(f"row {row_id} is missing")
            atoms = _atoms_from_row(row, row_id)
            for name in MATRIX_PROPERTIES & set(self._key_spec.graph_keys):
                key = self._key_spec.graph_keys[name]
                if key in atoms.info:
                    atoms.info[key] = _row_by_row(name, atoms.info[key])
            return configuration_from_atoms(
                atoms,
                self._key_spec,
                config_type_weights=self._config_type_weights,
                head_name=self._head,
            )
        except Exception as failure:
            # Deliberately broad: a row is decoded by zlib, json and ase, each
            # with exceptions of its own, and every one of them means the same
            # thing here, that this structure cannot be read.
            raise DataBackendError(
                self.source,
                index,
                f"row {row_id} of {str(path)!r} cannot be read: {failure!r}",
            ) from failure

    def __iter__(self) -> Iterator[Configuration]:
        return self.iter_range()

    def iter_range(
        self, start: int = 0, stop: int | None = None, step: int = 1
    ) -> Iterator[Configuration]:
        """The structures at ``range(start, stop, step)``, each database read
        through the one environment this process holds for it."""
        return iterate_by_index(self, start, stop, step)

    def isolated_atom_energies(self) -> dict[int, float]:
        """Empty: no isolated-atom reference is taken out of a corpus. Its E0s
        come from a file, a fit or a foundation model."""
        return {}

    def close(self) -> None:
        """Close this process's environments for these databases.

        Needed only when something else in the process opens the same files,
        which LMDB refuses while they are open here. A later read reopens
        them.
        """
        for path in self._databases:
            environment = (
                _ENVIRONMENTS.pop(str(path), None) if os.getpid() == _OWNER else None
            )
            if environment is not None:
                environment.close()
