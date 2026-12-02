"""Indexing shared by the backends: a dataset read in parts, and a run by index.

A shard directory, a directory of legacy files and a list of databases are
each one dataset made of parts read in order; an index is located by the
running totals of their lengths.
"""

from __future__ import annotations

import bisect
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from mace_core.data.backend import REQUIRED_LABELS, DataBackend, DataBackendError
from mace_core.data.configuration import Configuration

__all__ = ["iterate_by_index", "locate_in_parts", "require_each_part_labelled"]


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
