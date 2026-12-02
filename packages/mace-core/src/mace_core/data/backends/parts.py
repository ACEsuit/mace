"""What the file backends share: a dataset read in parts, and its open files.

A shard directory, a directory of legacy files and a list of databases are
each one dataset made of parts read in order; an index is located by the
running totals of their lengths, and only the most recently read parts stay
open.
"""

from __future__ import annotations

import bisect
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from mace_core.data.backend import REQUIRED_LABELS, DataBackend, DataBackendError
from mace_core.data.configuration import MATRIX_PROPERTIES, Configuration

__all__ = [
    "OpenFiles",
    "files_with_suffix",
    "iterate_by_index",
    "legacy_matrix",
    "locate_in_parts",
    "refuse_parsing_options",
    "require_each_part_labelled",
]


def files_with_suffix(directory: Path, suffixes: Sequence[str]) -> list[Path]:
    """The visible files of ``directory`` with one of ``suffixes``, sorted.

    A name starting with a dot is skipped, as ``glob`` skips it: copying onto
    some volumes leaves sidecars such as ``._train_0.h5`` that are not data.
    """
    return sorted(
        child
        for child in directory.iterdir()
        if child.is_file()
        and not child.name.startswith(".")
        and child.suffix.lower() in suffixes
    )


def legacy_matrix(name: str, value: Any) -> Any:
    """A stress or virial of nine numbers as the matrix, row by row.

    The frozen tree reads such a value row by row, and ase keeps nine numbers
    read from an XYZ file flat, so data the frozen tree wrote or read holds
    them. Any other name or shape comes back as it is.
    """
    if name in MATRIX_PROPERTIES and np.shape(value) == (9,):
        return np.asarray(value).reshape(3, 3)
    return value


def refuse_parsing_options(
    source: str,
    config_type_weights: Mapping[str, float] | None,
    keep_isolated_atoms: bool,
) -> None:
    """Refuse a parsing option on a format that stores parsed structures.

    Its structures were parsed, and the options applied, when it was written;
    applying them again would compound them. An empty ``config_type_weights``
    applies nothing and passes.

    Raises:
        DataBackendError: naming every option given.
    """
    refused = []
    if config_type_weights:
        refused.append("config_type_weights")
    if keep_isolated_atoms:
        refused.append("keep_isolated_atoms")
    if refused:
        raise DataBackendError(
            source,
            reason=(
                f"{refused} act where structures are parsed, and this dataset "
                f"holds structures parsed when it was written. Prepare it again "
                f"with the options instead."
            ),
        )


class OpenFiles:
    """The most recently read parts of a dataset, kept open.

    A run reads its parts in sequence and opens each once; a shuffled run
    reopens a part that was closed. Either way at most ``capacity`` files are
    open, so a dataset of many shards, read by several loader workers, stays
    within the process's limit on open files.

    Open files cannot be pickled, so a pickled copy starts with none.

    Args:
        capacity: How many files stay open.
    """

    def __init__(self, capacity: int = 64) -> None:
        self._capacity = capacity
        self._open: OrderedDict[int, Any] = OrderedDict()

    def get(self, part: int, opener: Callable[[], Any]) -> Any:
        """The open file of ``part``, opened with ``opener`` if it is not.

        The least recently read file is closed when one more would exceed the
        capacity.
        """
        handle = self._open.get(part)
        if handle is not None:
            self._open.move_to_end(part)
            return handle
        handle = opener()
        self._open[part] = handle
        while len(self._open) > self._capacity:
            _, oldest = self._open.popitem(last=False)
            oldest.close()
        return handle

    def __getstate__(self) -> dict[str, Any]:
        return {"_capacity": self._capacity, "_open": OrderedDict()}


def locate_in_parts(ends: Sequence[int], index: int, source: str) -> tuple[int, int]:
    """``(part, index within it)`` of ``index`` among parts read in order.

    Args:
        ends: The running totals of the parts' lengths; the last is the length.
        index: The structure, ``0 <= index < ends[-1]``.
        source: What the error names.

    Raises:
        DataBackendError: with the index, if it is out of range.
    """
    length = ends[-1] if ends else 0
    if not 0 <= index < length:
        raise DataBackendError(
            source, index, f"out of range; the dataset holds {length} structures"
        )
    part = bisect.bisect_right(ends, index)
    return part, index - (ends[part - 1] if part else 0)


def iterate_by_index(
    backend: DataBackend, start: int = 0, stop: int | None = None, step: int = 1
) -> Iterator[Configuration]:
    """``backend[index]`` for every index of ``range(start, stop, step)``.

    Raises:
        DataBackendError: for a step that is not positive, or as indexing does.
    """
    if step < 1:
        raise DataBackendError(
            backend.source, reason=f"iter_range takes a positive step, not {step}"
        )
    stop = len(backend) if stop is None else stop
    for index in range(start, stop, step):
        yield backend[index]


def require_each_part_labelled(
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
