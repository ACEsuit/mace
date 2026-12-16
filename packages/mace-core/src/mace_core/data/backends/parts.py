"""What the shard and LMDB backends share: a dataset read in parts.

A shard directory and a list of databases are each one dataset made of parts
read in order; an index is located by the running totals of their lengths, a
range of indices is read part by part, and the parts' files are kept open in
one cache per process.
"""

from __future__ import annotations

import bisect
import operator
import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from mace_core.data.backend import DataBackendError
from mace_core.data.configuration import Configuration

__all__ = [
    "OPEN_PARTS",
    "OpenParts",
    "iterate_in_parts",
    "locate_in_parts",
]


def locate_in_parts(ends: Sequence[int], index: int, source: str) -> tuple[int, int]:
    """``(part, index within it)`` of ``index`` among parts read in order.

    Args:
        ends: The running totals of the parts' lengths; the last is the length.
        index: The structure, ``0 <= index < ends[-1]``.
        source: What the error names.

    Raises:
        DataBackendError: with the index, if it is out of range.
        TypeError: if ``index`` is not an integer, as a list raises it.
    """
    # A 0-d integer tensor or numpy scalar, as a sampler may hand over.
    index = operator.index(index)
    length = ends[-1] if ends else 0
    if not 0 <= index < length:
        raise DataBackendError(
            source, index, f"out of range; the dataset holds {length} structures"
        )
    part = bisect.bisect_right(ends, index)
    return part, index - (ends[part - 1] if part else 0)


def iterate_in_parts(
    ends: Sequence[int],
    source: str,
    read_part: Callable[[int, range, range], Iterator[Configuration]],
    start: int = 0,
    stop: int | None = None,
    step: int = 1,
) -> Iterator[Configuration]:
    """The structures at ``range(start, stop, step)``, read part by part.

    Args:
        ends: The running totals of the parts' lengths.
        source: What errors name.
        read_part: ``read_part(part, local_indices, indices)`` yields the
            structures of one part at ``local_indices`` within it, which are
            ``indices`` in the dataset, so it can open the part once and read
            them in sequence.
        start, stop, step: As for ``range``; ``stop=None`` is the length.

    Raises:
        DataBackendError: for a step that is not positive, an index out of
            range when it is reached, or as ``read_part`` does.
    """
    if step < 1:
        raise DataBackendError(
            source, reason=f"iter_range takes a positive step, not {step}"
        )
    length = ends[-1] if ends else 0
    indices = range(start, length if stop is None else stop, step)
    position = 0
    while position < len(indices):
        first = indices[position]
        part, local = locate_in_parts(ends, first, source)
        in_part = indices[position:][: len(range(first, ends[part], step))]
        yield from read_part(
            part, range(local, local + len(in_part) * step, step), in_part
        )
        position += len(in_part)


@dataclass
class _Entry:
    handle: Any
    leases: int = 0


class OpenParts:
    """The files of datasets read in parts, kept open, one cache per process.

    Every backend of a process shares it, so a file is open once however many
    backends read it, which LMDB requires, and the number of open files has
    one bound. A file is opened on its first lease and closed when it is the
    least recently leased of more than ``capacity``, unless it is leased at
    that moment. A file is opened outside the cache's lock, so a slow open
    delays only the leases of that file.

    Open files cannot be used across a fork, by libhdf5 or by LMDB. A forked
    process closes the files it inherited, in its own copy only, before it
    runs anything, and opens its own; a spawned process starts with none.

    Args:
        capacity: How many files stay open when none is leased.
    """

    def __init__(self, capacity: int) -> None:
        self._capacity = capacity
        self._open: OrderedDict[Hashable, _Entry] = OrderedDict()
        self._opening: dict[Hashable, threading.Event] = {}
        self._lock = threading.Lock()

    @contextmanager
    def lease(self, key: Hashable, opener: Callable[[], Any]) -> Iterator[Any]:
        """The open file under ``key``, opened with ``opener`` if it is not,
        and not closed while the lease lasts. ``opener`` runs once however
        many threads ask for the file while it opens, since LMDB refuses a
        second open of one file in a process."""
        entry = self._leased_entry(key, opener)
        try:
            yield entry.handle
        finally:
            with self._lock:
                entry.leases -= 1
                self._close_beyond_capacity()

    def _leased_entry(self, key: Hashable, opener: Callable[[], Any]) -> _Entry:
        while True:
            with self._lock:
                entry = self._open.get(key)
                if entry is not None:
                    self._open.move_to_end(key)
                    entry.leases += 1
                    return entry
                opened = self._opening.get(key)
                if opened is None:
                    opened = self._opening[key] = threading.Event()
                    break
            # Another thread is opening it: take its file, or open it anew if
            # that open failed.
            opened.wait()
        try:
            handle = opener()
        except BaseException:
            with self._lock:
                del self._opening[key]
            opened.set()
            raise
        with self._lock:
            del self._opening[key]
            entry = self._open[key] = _Entry(handle, leases=1)
        opened.set()
        return entry

    def holds(self, key: Hashable) -> bool:
        """Whether a file is open under ``key``."""
        with self._lock:
            return key in self._open

    def close(self, keys: Iterator[Hashable] | Sequence[Hashable]) -> None:
        """Close the files under ``keys`` that are open and not leased."""
        with self._lock:
            for key in keys:
                entry = self._open.get(key)
                if entry is not None and not entry.leases:
                    del self._open[key]
                    entry.handle.close()

    def _close_beyond_capacity(self) -> None:
        for key in [key for key, entry in self._open.items() if not entry.leases]:
            if len(self._open) <= self._capacity:
                break
            self._open.pop(key).handle.close()

    def _forget_inherited(self) -> None:
        self._lock = threading.Lock()
        self._opening = {}
        inherited, self._open = self._open, OrderedDict()
        for entry in inherited.values():
            entry.handle.close()


#: The cache every backend of this process reads its parts through. An open
#: shard of the columnar layout holds about a megabyte (measured on shards of
#: 2000 structures read at random), so a full cache holds about 64 MB.
OPEN_PARTS = OpenParts(capacity=64)

if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=OPEN_PARTS._forget_inherited)
