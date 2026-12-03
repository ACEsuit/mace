"""Indexing the shard and LMDB backends share: a dataset read in parts.

A shard directory and a list of databases are each one dataset made of parts
read in order; an index is located by the running totals of their lengths.
"""

from __future__ import annotations

import bisect
import operator
from collections.abc import Iterator, Sequence

from mace_core.data.backend import DataBackend, DataBackendError
from mace_core.data.configuration import Configuration

__all__ = ["iterate_by_index", "locate_in_parts"]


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
