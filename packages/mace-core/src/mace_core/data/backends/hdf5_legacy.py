"""HDF5 files the frozen tree prepared, read until they are prepared again.

Read-only, and every open warns. A dataset in this layout is not converted:
unlike a checkpoint, it can simply be prepared again into the v2 shards of
:mod:`mace_core.data_spec.shard_format`. This backend goes with the legacy
data layer.

The layout is two levels, ``config_batch_{i}/config_{j}``, in one file or a
directory of files. Three things are read differently from the frozen reader,
on purpose:

* **the length is counted.** The frozen reader multiplies the number of
  groups by the size of the first, so a file whose last group is short
  reports structures that do not exist. Here every group is counted;
* **a directory's files are read in sorted order**, where the frozen reader
  takes them in the order ``glob`` returns, which is the filesystem's;
* **every structure trains the head it is opened for.** The frozen reader
  assigns a head only to a structure without one, and its structures always
  carry the default, so a run whose heads do not include it trained the
  last head instead.

A stress or virial stored as nine numbers, as ase keeps a flat nine read from
an XYZ file, is the matrix written row by row, the reading the frozen tree
gave it.

A source is opened as one file or as a directory of them according to what it
is, so a test set split across files needs nothing declared.

The frozen tree writes a missing value as the string ``"None"`` and reads any
value spelled so back as missing. A property is read the same way here, since
nothing else in the file tells the two apart; ``config_type`` never holds a
missing value, so it is read as written.

The ``statistics.json`` the frozen preparation writes holds its element table
and energies as stringified Python. :func:`read_legacy_statistics` parses
exactly that grammar and evaluates nothing.
"""

from __future__ import annotations

import json
import re
import warnings
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from mace_core.data.backend import DataBackendError
from mace_core.data.backends.parts import (
    OpenFiles,
    files_with_suffix,
    iterate_by_index,
    locate_in_parts,
    refuse_parsing_options,
    require_each_part_labelled,
)
from mace_core.data.configuration import DEFAULT_HEAD, Configuration
from mace_core.data.keys import KeySpecification
from mace_core.data_spec.shard_format import MANIFEST_NAME, SHARD_FORMAT
from mace_core.neighbors import periodicity

__all__ = ["LegacyHDF5Backend", "LegacyStatistics", "read_legacy_statistics"]

#: The suffixes the frozen preparation writes and this backend claims.
_SUFFIXES = (".h5", ".hdf5")

#: The directory of the training structures is ``<prefix>train``, beside
#: ``<prefix>statistics.json``.
_TRAIN = "train"

_GROUP = re.compile(r"config_batch_(\d+)")
_ENTRY = re.compile(r"config_(\d+)")


def _numbered(names: Any, pattern: re.Pattern[str]) -> list[str]:
    found = [
        (int(match.group(1)), name)
        for name in names
        if (match := pattern.fullmatch(name)) is not None
    ]
    return [name for _, name in sorted(found)]


def _text(value: Any) -> Any:
    return value.decode("utf-8") if isinstance(value, bytes) else value


def _value(value: Any) -> Any:
    """A stored value, with the frozen tree's ``"None"`` read as missing."""
    value = _text(value)
    if isinstance(value, str) and value == "None":
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


#: The two labels the frozen tree accepts as nine numbers, read row by row.
_MATRICES = frozenset({"stress", "virials"})


def _files(path: Path) -> list[Path]:
    return files_with_suffix(path, _SUFFIXES) if path.is_dir() else [path]


def _property(name: str, value: Any) -> Any:
    value = _value(value)
    if name in _MATRICES and np.shape(value) == (9,):
        return np.asarray(value).reshape(3, 3)
    return value


@dataclass(frozen=True)
class LegacyStatistics:
    """What the frozen preparation's ``statistics.json`` records.

    Not :class:`~mace_core.data.statistics.DatasetStatistics`: the frozen file
    holds the average neighbour count, not the edge and receiver counts it is
    the ratio of, so the two cannot be combined over heads the same way.

    Args:
        atomic_energies: ``{atomic number: eV}``.
        avg_num_neighbors: The average neighbour count of the training set.
        mean: The frozen tree's mean per-atom interaction energy, eV/atom.
        std: Its spread, eV/atom.
        atomic_numbers: The element table, sorted.
        cutoff: The cutoff the counts were taken at, in Angstrom; the file's
            ``r_max``.
    """

    atomic_energies: dict[int, float]
    avg_num_neighbors: float
    mean: float
    std: float
    atomic_numbers: list[int]
    cutoff: float


class LegacyHDF5Backend:
    """The frozen tree's HDF5 layout, one file or a directory of them."""

    def __init__(
        self,
        source: str,
        files: list[Path],
        entries: list[list[tuple[str, str]]],
        property_names: tuple[str, ...],
        head: str,
    ) -> None:
        self.source = source
        self._files = files
        self._entries = entries
        self._property_names = property_names
        self._head = head
        self._ends = list(accumulate(len(found) for found in entries))
        self._open = OpenFiles()

    @classmethod
    def sniff(cls, source: str) -> bool:
        """An HDF5 file outside a v2 dataset, or a directory of them that
        holds no manifest."""
        path = Path(source)
        if path.is_file():
            return (
                path.suffix.lower() in _SUFFIXES
                and not (path.parent / MANIFEST_NAME).exists()
            )
        if path.is_dir() and not (path / MANIFEST_NAME).exists():
            return bool(files_with_suffix(path, _SUFFIXES))
        return False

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
    ) -> LegacyHDF5Backend:
        """Open the file or directory, counting every structure it holds.

        See :meth:`~mace_core.data.backend.DataBackend.open`. The frozen
        preparation stored convention names, so ``key_spec`` says which
        properties each structure declares and renames nothing.

        Raises:
            DataBackendError: if the source is missing, holds no file in the
                layout, a file cannot be read, a parsing option is given, or,
                while ``require_labels`` is set, it holds no structure or the
                first structure of a file carries none of the labels
                ``key_spec`` declares. The frozen preparation checked the
                whole source for labels before writing it, so the first
                structure is the one that tells a mis-pointed key.
        """
        warnings.warn(
            f"{source} is in the legacy HDF5 layout, which is read-only and "
            f"is read until the legacy data layer is removed. Prepare the "
            f"dataset again to get v2 shards.",
            FutureWarning,
            stacklevel=2,
        )
        text = str(source)
        refuse_parsing_options(text, config_type_weights, keep_isolated_atoms)
        path = Path(text)
        if not path.exists():
            raise DataBackendError(text, reason="no such file or directory")
        files = _files(path)
        if not files:
            raise DataBackendError(text, reason="the directory holds no .h5 files")
        entries = [cls._index(file) for file in files]
        backend = cls(text, files, entries, key_spec.property_names(), head)
        if require_labels:
            # The frozen preparation stored convention names, so each label is
            # its own key.
            require_each_part_labelled(
                backend,
                files,
                backend._ends,
                {name: name for name in backend._property_names},
                structure="structure",
            )
        return backend

    @staticmethod
    def _index(file: Path) -> list[tuple[str, str]]:
        """Every ``(group, entry)`` of a file, in order. A group may be empty:
        the frozen preparation writes one per process, and a process with no
        structure left writes it with none."""
        try:
            with h5py.File(file, "r") as handle:
                if handle.attrs.get("format") == SHARD_FORMAT:
                    raise DataBackendError(
                        str(file),
                        reason=(
                            f"a v2 shard with no {MANIFEST_NAME} beside it: the "
                            f"write that made it did not finish, or it was moved "
                            f"out of its dataset. Prepare the dataset again."
                        ),
                    )
                groups = _numbered(handle.keys(), _GROUP)
                not_groups = [
                    g for g in groups if not isinstance(handle[g], h5py.Group)
                ]
                if not_groups:
                    raise DataBackendError(
                        str(file),
                        reason=f"{not_groups} are not groups; not the legacy layout",
                    )
                found = [
                    (group, entry)
                    for group in groups
                    for entry in _numbered(handle[group].keys(), _ENTRY)
                ]
        except OSError as failure:
            raise DataBackendError(
                str(file), reason=f"not a readable HDF5 file: {failure}"
            ) from failure
        if not groups:
            raise DataBackendError(
                str(file), reason="no config_batch_{i} group; not the legacy layout"
            )
        return found

    def __len__(self) -> int:
        return self._ends[-1]

    def __getitem__(self, index: int) -> Configuration:
        file, local = locate_in_parts(self._ends, index, self.source)
        group, entry = self._entries[file][local]
        try:
            handle = self._open.get(file, lambda: h5py.File(self._files[file], "r"))
            return self._read(handle[group][entry])
        except (KeyError, OSError, ValueError, TypeError) as failure:
            raise DataBackendError(
                self.source,
                index,
                f"{group}/{entry} of {str(self._files[file])!r} cannot be read: "
                f"{failure!r}",
            ) from failure

    def _read(self, group: h5py.Group) -> Configuration:
        stored = group["properties"]
        weights = group["property_weights"]
        properties = {
            name: _property(name, stored[name][()]) if name in stored else None
            for name in self._property_names
        }
        property_weights = {
            name: (
                0.0
                if properties[name] is None
                else float(_value(weights[name][()]))
                if name in weights
                else 1.0
            )
            for name in self._property_names
        }
        cell = _value(group["cell"][()])
        pbc = _value(group["pbc"][()])
        return Configuration(
            atomic_numbers=np.asarray(group["atomic_numbers"][()]),
            positions=np.asarray(group["positions"][()]),
            properties=properties,
            property_weights=property_weights,
            cell=None if cell is None else np.asarray(cell),
            pbc=None if pbc is None else periodicity(pbc),
            weight=float(_value(group["weight"][()])),
            config_type=str(_text(group["config_type"][()])),
            head=self._head,
        )

    def __iter__(self) -> Iterator[Configuration]:
        return self.iter_range()

    def iter_range(
        self, start: int = 0, stop: int | None = None, step: int = 1
    ) -> Iterator[Configuration]:
        """The structures at ``range(start, stop, step)``. The most recently
        read files stay open, so each is opened once for a contiguous run."""
        return iterate_by_index(self, start, stop, step)

    def isolated_atom_energies(self) -> dict[int, float]:
        """Empty: the frozen preparation leaves the isolated atoms out and
        records their energies in ``statistics.json``; see :meth:`statistics`."""
        return {}

    def statistics(self) -> LegacyStatistics | None:
        """The ``statistics.json`` the frozen preparation wrote for this
        dataset, ``None`` when it is not where the preparation writes it.

        That is ``<prefix>statistics.json`` beside the ``<prefix>train``
        directory the source is or lies in. A file anywhere else is read with
        :func:`read_legacy_statistics`.

        Raises:
            DataBackendError: if the file is there and does not parse.
        """
        path = Path(self.source)
        directory = path if path.is_dir() else path.parent
        if not directory.name.endswith(_TRAIN):
            return None
        prefix = directory.name[: -len(_TRAIN)]
        candidate = directory.parent / f"{prefix}statistics.json"
        return read_legacy_statistics(candidate) if candidate.is_file() else None


# The frozen preparation writes ``str(dict)`` and ``str(list)``. Their numbers
# are Python ints and floats, or numpy scalars, which numpy 2 prints as
# ``np.float64(-13.6)``.
_NUMBER = r"[-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?|inf|nan)"
_SCALAR = rf"(?:np\.\w+\(\s*{_NUMBER}\s*\)|{_NUMBER})"
_PAIR = re.compile(rf"\s*({_SCALAR})\s*:\s*({_SCALAR})\s*")
_ITEM = re.compile(rf"\s*({_SCALAR})\s*")
_WRAPPED = re.compile(rf"np\.\w+\(\s*({_NUMBER})\s*\)")


def _scalar(token: str) -> float:
    inner = _WRAPPED.fullmatch(token)
    return float(inner.group(1) if inner else token)


def _items(text: str, opening: str, closing: str, what: str) -> list[str]:
    stripped = text.strip()
    if not (stripped.startswith(opening) and stripped.endswith(closing)):
        raise ValueError(f"{what} is not a {opening}...{closing} literal: {text!r}")
    body = stripped[1:-1].strip()
    return body.rstrip(",").split(",") if body else []


def _energies(text: str) -> dict[int, float]:
    energies: dict[int, float] = {}
    for part in _items(text, "{", "}", "atomic_energies"):
        match = _PAIR.fullmatch(part)
        if match is None:
            raise ValueError(f"atomic_energies entry {part!r} is not 'Z: energy'")
        energies[int(_scalar(match.group(1)))] = _scalar(match.group(2))
    return energies


def _numbers(text: str) -> list[int]:
    numbers = []
    for part in _items(text, "[", "]", "atomic_numbers"):
        match = _ITEM.fullmatch(part)
        if match is None:
            raise ValueError(f"atomic_numbers entry {part!r} is not a number")
        numbers.append(int(_scalar(match.group(1))))
    return numbers


def read_legacy_statistics(path: str | Path) -> LegacyStatistics:
    """Read a ``statistics.json`` written by the frozen preparation.

    ``atomic_energies`` and ``atomic_numbers`` are read as the stringified
    literals the frozen tree writes, numpy scalar reprs included, or as real
    JSON. An ``atomic_energies`` that names a ``.json`` file is read from that
    file, which holds the same literal, as the frozen training script follows
    it; a relative name is taken from the working directory, as there.

    Raises:
        DataBackendError: naming the file, if it cannot be read or a field
            does not parse.
    """
    source = str(path)
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        energies = payload["atomic_energies"]
        if isinstance(energies, str) and energies.endswith(".json"):
            energies = json.loads(Path(energies).read_text(encoding="utf-8"))
        if isinstance(energies, str):
            energies = _energies(energies)
        numbers = payload["atomic_numbers"]
        if isinstance(numbers, str):
            numbers = _numbers(numbers)
        return LegacyStatistics(
            atomic_energies={int(z): float(e) for z, e in dict(energies).items()},
            avg_num_neighbors=float(payload["avg_num_neighbors"]),
            mean=float(payload["mean"]),
            std=float(payload["std"]),
            atomic_numbers=sorted(int(z) for z in numbers),
            cutoff=float(payload["r_max"]),
        )
    except (OSError, KeyError, TypeError, ValueError) as failure:
        raise DataBackendError(
            source, reason=f"not a legacy statistics file: {failure!r}"
        ) from failure
