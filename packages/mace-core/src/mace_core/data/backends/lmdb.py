"""Fairchem-style ASE databases in LMDB, read as they are.

OMat24 and OMol25 are published in this format, so it is read rather than
converted. A database is one LMDB file whose values are ASE database rows,
JSON compressed with zlib and keyed by row id; two more keys hold the
bookkeeping, ``nextid`` (one past the last id written) and ``deleted_ids``.

A source is a database file (``.aselmdb`` or ``.lmdb``), a directory of them,
or several of either joined with ``:``. The parts are taken in sorted order
and a directory's databases in sorted order within it. For a directory that
holds only such files this is the order of the frozen tree's vendored reader,
so an index names the same structure in both. That reader also opens every
other file ASE can connect to, ``.db`` and ``.json`` included, and matches
suffixes case-sensitively; this one reads LMDB alone, whatever the case of
its suffix, so the indices differ in a directory that mixes formats.

A row becomes a :class:`~mace_core.data.configuration.Configuration` through
:func:`~mace_core.data.xyz.configuration_from_atoms`, the function the XYZ
reader uses, so a row parses to the configuration the same structure written
to an XYZ file would. One step comes first, as in the frozen reader: the
energy, forces and stress a row stores as calculator results are copied to
the default file keys (``REF_energy``, ``REF_forces``, ``REF_stress``).
A row that already holds one of those keys with another value is refused
rather than overwritten, since either could be the label.

A row that cannot be read raises
:class:`~mace_core.data.backend.DataBackendError` naming the database and the
index; nothing is put into a batch in its place.
"""

from __future__ import annotations

import operator
import os
import zlib
from collections.abc import Generator, Iterator, Mapping, Sequence
from itertools import accumulate
from pathlib import Path
from typing import Any

import numpy as np

try:
    import lmdb
except ImportError as missing:
    raise ImportError(
        "the lmdb dataset backend needs the lmdb package: install mace-core[lmdb]."
    ) from missing
from ase import Atoms
from ase.db.row import AtomsRow
from ase.io.jsonio import decode

from mace_core.data.backend import (
    DEFAULT_READ_OPTIONS,
    DataBackendError,
    ReadOptions,
    required_labels,
)
from mace_core.data.backends.parts import (
    OPEN_PARTS,
    iterate_in_parts,
    locate_in_parts,
)
from mace_core.data.configuration import DEFAULT_HEAD, Configuration
from mace_core.data.default_keys import DEFAULT_KEYS_BY_NAME
from mace_core.data.keys import KeySpecification
from mace_core.data.xyz import RESERVED_CALCULATOR_KEYS, configuration_from_atoms

__all__ = ["ASEDBBackend"]

#: The suffixes a database file carries.
_SUFFIXES = (".aselmdb", ".lmdb")


#: The calculator results also copied into ``atoms.info``, as the frozen reader
#: copies them.
_CALCULATOR_RESULTS = ("energy", "forces", "stress", "free_energy")


def _key(path: Path) -> tuple[str, str]:
    """What the environment of ``path`` is cached under. One per file: LMDB
    refuses to open a file twice in a process, which a backend and its
    unpickled copy would otherwise do."""
    return ("lmdb", str(path))


def _open_environment(path: Path) -> lmdb.Environment:
    # Read-ahead helps a sequential pass and hurts the random reads of a
    # shuffled run over a database far larger than memory.
    return lmdb.open(
        str(path),
        subdir=False,
        readonly=True,
        lock=False,
        meminit=False,
        readahead=False,
    )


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
    per-atom arrays in ``atoms.arrays``, and every calculator result ase
    stores, the dipole and charges among them, on the single-point calculator
    ase builds from the row. Its energy, forces, stress and free energy are
    also copied into ``atoms.info``, and the first three under the default
    file keys.
    """
    parsed = AtomsRow(dict(row, id=row_id))
    atoms = parsed.toatoms()
    data = dict(parsed.data) if isinstance(parsed.get("data"), dict) else {}
    extra_arrays = data.pop("__arrays__", {})
    extra_info = data.pop("__info__", {})
    atoms.info.update(data)
    atoms.info.update(dict(parsed.key_value_pairs))

    calculated = atoms.calc.results if atoms.calc is not None else {}
    for name in _CALCULATOR_RESULTS:
        if name in calculated:
            atoms.info[name] = calculated[name]
    for name, value in extra_arrays.items():
        atoms.new_array(name, np.asarray(value))
    atoms.info.update(extra_info)

    # Copied from the calculator, which holds them as arrays, onto the
    # default file keys.
    for name, reserved in RESERVED_CALCULATOR_KEYS.items():
        if name not in calculated:
            continue
        stored = getattr(atoms, reserved.stored_in)
        key = DEFAULT_KEYS_BY_NAME[name].value
        if key in stored and not np.array_equal(
            np.asarray(stored[key]), np.asarray(calculated[name])
        ):
            raise ValueError(
                f"it stores {key!r} and a calculator {name} with a different "
                f"value, so which one is the label is ambiguous. Keep the label "
                f"in one place."
            )
        stored[key] = calculated[name]
    return atoms


def _database_files(directory: Path) -> list[Path]:
    """The visible database files of ``directory``, sorted.

    A name starting with a dot is skipped, as ``glob`` skips it: copying onto
    some volumes leaves sidecars such as ``._data.aselmdb`` that are not data.
    Each is resolved, as a part named directly is, so a symbolic link and the
    file it points to are one database.
    """
    return [
        child.resolve()
        for child in sorted(directory.iterdir())
        if child.is_file()
        and not child.name.startswith(".")
        and child.suffix.lower() in _SUFFIXES
    ]


def _source_parts(source: str, *, windows: bool = os.name == "nt") -> list[str]:
    """The ``:``-joined parts of ``source``.

    On Windows the colon of a drive letter belongs to its path, so a single
    letter followed by a part starting with a separator is one part:
    ``C:\\data.aselmdb`` stays whole. Elsewhere ``a:/data`` is two parts.
    """
    pieces = source.split(":")
    if not windows:
        return pieces
    parts: list[str] = []
    index = 0
    while index < len(pieces):
        piece = pieces[index]
        rest = pieces[index + 1] if index + 1 < len(pieces) else ""
        if (
            len(piece) == 1
            and piece.isascii()
            and piece.isalpha()
            and rest[:1] in ("\\", "/")
        ):
            parts.append(f"{piece}:{rest}")
            index += 2
        else:
            parts.append(piece)
            index += 1
    return parts


def _databases(source: str) -> list[Path]:
    paths: list[Path] = []
    for part in sorted(_source_parts(source)):
        if not part:
            raise DataBackendError(
                source, reason="an empty part between colons names no database"
            )
        path = Path(part).resolve()
        if path.is_dir():
            found = _database_files(path)
            if not found:
                raise DataBackendError(
                    part, reason=f"the directory holds no {' or '.join(_SUFFIXES)} file"
                )
            paths.extend(found)
        elif path.is_file():
            paths.append(path)
        else:
            raise DataBackendError(part, reason="no such file or directory")
    repeated = sorted({str(path) for path in paths if paths.count(path) > 1})
    if repeated:
        raise DataBackendError(
            source,
            reason=(
                f"{repeated} are named more than once, so their rows would be read "
                f"twice. Name each database once."
            ),
        )
    return paths


#: The keys an ASE database keeps beside its rows. One without ``nextid`` and
#: holding any other key is some other LMDB, such as a pickled fairchem
#: dataset, not an empty ASE database.
_BOOKKEEPING_KEYS = frozenset({b"nextid", b"deleted_ids", b"metadata"})


def _row_ids(path: Path) -> Sequence[int]:
    """The ids of the rows ``path`` holds, in order.

    A ``range`` when no row was deleted, as in a published corpus, and an
    int64 array otherwise: either is a few bytes per row at most, and the ids
    travel with the backend to every loader worker.
    """
    try:
        with (
            OPEN_PARTS.lease(_key(path), lambda: _open_environment(path)) as env,
            env.begin() as transaction,
        ):
            next_id = _stored(transaction, "nextid")
            if next_id is None and any(
                key not in _BOOKKEEPING_KEYS
                for key in transaction.cursor().iternext(values=False)
            ):
                raise ValueError("it holds entries but no nextid")
            deleted = _stored(transaction, "deleted_ids") or []
            if not isinstance(deleted, list) or not all(
                type(row) is int for row in deleted
            ):
                raise ValueError(f"deleted_ids is {deleted!r}, not a list of row ids")
            ids = range(1, int(next_id or 1))
            if not deleted:
                return ids
            return np.setdiff1d(np.asarray(ids, dtype=np.int64), deleted)
    except (lmdb.Error, zlib.error, ValueError, TypeError) as failure:
        raise DataBackendError(
            str(path), reason=f"not a readable ASE LMDB database: {failure}"
        ) from failure


class ASEDBBackend:
    """One or more fairchem-style LMDB databases, read as one dataset."""

    def __init__(
        self,
        source: str,
        databases: list[Path],
        row_ids: list[Sequence[int]],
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
        for part in _source_parts(source):
            path = Path(part)
            if not part:
                return False
            if path.is_file():
                if path.suffix.lower() not in _SUFFIXES:
                    return False
            elif path.is_dir():
                if not _database_files(path):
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
        read_options: ReadOptions = DEFAULT_READ_OPTIONS,
        require_labels: bool = True,
    ) -> ASEDBBackend:
        """List every database's row ids. See
        :meth:`~mace_core.data.backend.DataBackend.open`.

        The config type weights apply to every row as it is parsed. No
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
        if read_options.keep_isolated_atoms:
            raise DataBackendError(
                text,
                reason=(
                    "keep_isolated_atoms is refused: no isolated-atom reference "
                    "is taken out of a corpus, so every row is kept already."
                ),
            )
        databases = _databases(text)
        already_open = {path for path in databases if OPEN_PARTS.holds(_key(path))}
        try:
            row_ids = [_row_ids(path) for path in databases]
            backend = cls(
                text,
                databases,
                row_ids,
                key_spec,
                head,
                dict(read_options.config_type_weights),
            )
            if require_labels:
                backend._require_labels(text, key_spec)
        except BaseException:
            # No backend is returned to close them, so the environments this
            # call opened are closed here; those another backend holds stay.
            OPEN_PARTS.close(
                [_key(path) for path in databases if path not in already_open]
            )
            raise
        return backend

    def _require_labels(self, text: str, key_spec: KeySpecification) -> None:
        """Refuse an empty dataset, or a database whose first row carries none
        of the labels ``key_spec`` declares."""
        if not len(self):
            raise DataBackendError(
                text,
                reason="it holds no row. Pass require_labels=False to open it empty.",
            )
        labels = required_labels(key_spec, text)
        for path, start, end in zip(
            self._databases, [0, *self._ends[:-1]], self._ends, strict=True
        ):
            if start == end:
                continue
            if not any(self[start].is_labelled(name) for name in labels):
                raise DataBackendError(
                    text,
                    start,
                    f"the first row of {str(path)!r} carries none of "
                    f"{list(labels.values())}. Pass "
                    f"require_labels=False to open it unlabelled.",
                )

    def __len__(self) -> int:
        return self._ends[-1] if self._ends else 0

    def _read_part(
        self, part: int, local_indices: range, indices: range
    ) -> Generator[Configuration, None, None]:
        """The rows at ``local_indices`` of database ``part``, which are
        ``indices`` in the dataset, read in one transaction."""
        path = self._databases[part]
        ids = self._row_ids[part]
        at = (local_indices[0], indices[0])
        row_id = int(ids[at[0]])
        try:
            with (
                OPEN_PARTS.lease(_key(path), lambda: _open_environment(path)) as env,
                env.begin() as transaction,
            ):
                for at in zip(local_indices, indices, strict=True):
                    row_id = int(ids[at[0]])
                    row = _stored(transaction, str(row_id))
                    if row is None:
                        raise KeyError(f"row {row_id} is missing")
                    yield configuration_from_atoms(
                        _atoms_from_row(row, row_id),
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
                at[1],
                f"row {row_id} of {str(path)!r} cannot be read: {failure!r}",
            ) from failure

    def __getitem__(self, index: int) -> Configuration:
        part, local = locate_in_parts(self._ends, index, self.source)
        index = operator.index(index)
        reading = self._read_part(
            part, range(local, local + 1), range(index, index + 1)
        )
        try:
            return next(reading)
        finally:
            # Ends the transaction and the lease now, not when collected.
            reading.close()

    def __iter__(self) -> Iterator[Configuration]:
        return self.iter_range()

    def iter_range(
        self, start: int = 0, stop: int | None = None, step: int = 1
    ) -> Iterator[Configuration]:
        """The structures at ``range(start, stop, step)``, each database read
        in one transaction."""
        return iterate_in_parts(
            self._ends, self.source, self._read_part, start, stop, step
        )

    def isolated_atom_energies(self) -> dict[int, float]:
        """Empty: no isolated-atom reference is taken out of a corpus. Its E0s
        come from a file, a fit or a foundation model."""
        return {}

    def close(self) -> None:
        """Close this process's environments for these databases.

        Needed only when something else in the process opens the same files
        directly, which LMDB refuses while they are open here. A process holds
        one environment per file, so this closes it for every backend reading
        that file too; a later read by any of them reopens it.
        """
        OPEN_PARTS.close([_key(path) for path in self._databases])
