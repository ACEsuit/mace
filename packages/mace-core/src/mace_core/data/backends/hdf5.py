"""A prepared dataset of v2 shards, read lazily.

The format is :mod:`mace_core.data_spec.shard_format`, and nothing about it is
decided here. What this adds is access: an exact length from the manifest, a
structure by index without reading the others, a run that reads each shard in
sequence, and the neighbour lists the shards store.

A source is the dataset directory, or the path of its ``dataset.json``. A
single shard file is part of a dataset and not one, so nothing claims it.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from itertools import accumulate
from pathlib import Path
from typing import Any, TypeVar

from mace_core.data.backend import REQUIRED_LABELS, DataBackendError
from mace_core.data.backends.parts import iterate_by_index, locate_in_parts
from mace_core.data.configuration import DEFAULT_HEAD, Configuration
from mace_core.data.keys import KeySpecification
from mace_core.data.statistics import DatasetStatistics
from mace_core.data_spec.shard_format import (
    MANIFEST_NAME,
    DatasetManifest,
    Shard,
    open_shard,
    read_manifest,
)
from mace_core.neighbors import NeighborList

__all__ = ["HDF5Backend"]

_Read = TypeVar("_Read")


def _dataset_directory(source: str) -> Path:
    path = Path(source)
    return path.parent if path.name == MANIFEST_NAME else path


def _refuse_parsing_options(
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


class _OpenFiles:
    """The most recently read parts of a dataset, kept open.

    A run reads its parts in sequence and opens each once; a shuffled run
    reopens a part that was closed. Either way at most ``capacity`` files are
    open, so a dataset of many shards, read by several loader workers, stays
    within the process's limit on open files.

    Open files cannot be pickled, so a pickled copy starts with none. A forked
    process inherits them instead, and libhdf5 does not support using a file
    across a fork, so a new process closes the inherited files, in its own copy
    only, and opens its own.

    Args:
        capacity: How many files stay open.
    """

    def __init__(self, capacity: int = 64) -> None:
        self._capacity = capacity
        self._open: OrderedDict[int, Any] = OrderedDict()
        self._owner = os.getpid()

    def get(self, part: int, opener: Callable[[], Any]) -> Any:
        """The open file of ``part``, opened with ``opener`` if it is not.

        The least recently read file is closed when one more would exceed the
        capacity.
        """
        if os.getpid() != self._owner:
            for inherited in self._open.values():
                inherited.close()
            self._open.clear()
            self._owner = os.getpid()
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
        return {
            "_capacity": self._capacity,
            "_open": OrderedDict(),
            "_owner": os.getpid(),
        }


class HDF5Backend:
    """A directory of v2 shards and its manifest.

    The shards hold convention names, so the key specification passed to
    :meth:`open` renames nothing: it says which properties each structure
    declares. A name the dataset holds no value for comes back ``None``.
    """

    def __init__(
        self,
        directory: Path,
        manifest: DatasetManifest,
        property_names: tuple[str, ...],
        head: str,
    ) -> None:
        self.source = str(directory)
        self._directory = directory
        self._manifest = manifest
        self._property_names = property_names
        self._recorded_names = frozenset(manifest.key_spec.property_names())
        self._head = head
        # The cutoff every shard's stored lists were searched at, or None when
        # the shards store none.
        self._stored_cutoff = (
            None if manifest.stored_neighbors_backend is None else manifest.cutoff
        )
        self._ends = list(accumulate(shard.n_structures for shard in manifest.shards))
        self._open = _OpenFiles()

    @classmethod
    def sniff(cls, source: str) -> bool:
        """A directory holding a ``dataset.json``, or that file itself."""
        path = Path(source)
        if path.name == MANIFEST_NAME:
            return path.is_file()
        return (path / MANIFEST_NAME).is_file()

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
    ) -> HDF5Backend:
        """Read the manifest and check that every shard it lists exists.

        See :meth:`~mace_core.data.backend.DataBackend.open`. No shard is
        opened: the length and the label counts are the manifest's.

        Raises:
            DataBackendError: if the manifest is missing, malformed or of a
                version this code does not read, a listed shard is missing,
                a parsing option is given, or, while ``require_labels`` is
                set, the manifest counts no structure with an energy, forces
                or a dipole among the labels ``key_spec`` declares.
        """
        directory = _dataset_directory(str(source))
        _refuse_parsing_options(
            str(directory), config_type_weights, keep_isolated_atoms
        )
        manifest = read_manifest(directory)
        for shard in manifest.shards:
            if not (directory / shard.name).is_file():
                raise DataBackendError(
                    str(directory / shard.name),
                    reason="the manifest lists this shard, and it does not exist",
                )
        property_names = key_spec.property_names()
        if require_labels:
            labels = [name for name in REQUIRED_LABELS if name in property_names]
            if not any(manifest.label_counts.get(name, 0) for name in labels):
                raise DataBackendError(
                    str(directory),
                    reason=(
                        f"the manifest counts no structure labelled with any of "
                        f"{labels}. Pass require_labels=False to open it "
                        f"unlabelled."
                    ),
                )
        return cls(directory, manifest, property_names, head)

    def __len__(self) -> int:
        return self._manifest.n_structures

    def _read(
        self, index: int, what: str, read: Callable[[Shard, int], _Read]
    ) -> _Read:
        """``read`` applied to the shard of structure ``index`` and its index
        within it.

        Raises:
            DataBackendError: with the dataset and the index, naming the shard
                and the structure within it, if the shard or the structure
                cannot be read.
        """
        shard, local = locate_in_parts(self._ends, index, self.source)
        entry = self._manifest.shards[shard]
        path = self._directory / entry.name
        try:
            handle = self._open.get(
                shard,
                lambda: open_shard(
                    path,
                    n_structures=entry.n_structures,
                    recorded_names=self._recorded_names,
                    neighbor_cutoff=self._stored_cutoff,
                ),
            )
            return read(handle, local)
        except (KeyError, OSError, ValueError, TypeError) as failure:
            raise DataBackendError(
                self.source,
                index,
                f"{what} of structure {local} of {str(path)!r} cannot be read: "
                f"{failure!r}",
            ) from failure

    def __getitem__(self, index: int) -> Configuration:
        return self._read(
            index,
            "the configuration",
            lambda shard, local: shard.configuration(
                local, property_names=self._property_names, head=self._head
            ),
        )

    def __iter__(self) -> Iterator[Configuration]:
        return self.iter_range()

    def iter_range(
        self, start: int = 0, stop: int | None = None, step: int = 1
    ) -> Iterator[Configuration]:
        """The structures at ``range(start, stop, step)``.

        The most recently read shards stay open, so a contiguous slice reads
        its shards in sequence, each opened once.
        """
        return iterate_by_index(self, start, stop, step)

    def read_with_neighbors(
        self, index: int
    ) -> tuple[Configuration, NeighborList | None]:
        """The structure at ``index`` and the list its shard stores for it,
        from one lookup of the shard.

        See :class:`~mace_core.data.backend.StoredNeighbors`.
        """
        return self._read(
            index,
            "the configuration and its neighbour list",
            lambda shard, local: shard.configuration_with_neighbors(
                local, property_names=self._property_names, head=self._head
            ),
        )

    def isolated_atom_energies(self) -> dict[int, float]:
        """The isolated-atom energies the manifest records."""
        return dict(self._manifest.isolated_atom_energies)

    def statistics(self) -> DatasetStatistics | None:
        """The statistics embedded when the dataset was prepared. Never
        recomputed; ``None`` when none were embedded."""
        return self._manifest.statistics

    def metadata(self) -> DatasetManifest:
        """The manifest."""
        return self._manifest
