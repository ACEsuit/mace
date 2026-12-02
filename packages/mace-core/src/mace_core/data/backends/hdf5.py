"""A prepared dataset of v2 shards, read lazily.

The format is :mod:`mace_core.data_spec.shard_format`, and nothing about it is
decided here. What this adds is access: an exact length from the manifest, a
structure by index without reading the others, a run that reads each shard in
sequence, and the neighbour lists the shards store.

A source is the dataset directory, or the path of its ``dataset.json``. A
single shard file is part of a dataset and not one, so nothing claims it.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from itertools import accumulate
from pathlib import Path
from typing import Any

import h5py

from mace_core.data.backend import DataBackendError, required_labels
from mace_core.data.backends.parts import iterate_by_index, locate_in_parts
from mace_core.data.configuration import DEFAULT_HEAD, Configuration
from mace_core.data.keys import KeySpecification
from mace_core.data.statistics import DatasetStatistics
from mace_core.data_spec.shard_format import (
    MANIFEST_NAME,
    DatasetManifest,
    open_shard,
    read_configuration,
    read_manifest,
    read_neighbors,
)
from mace_core.neighbors import NeighborList

__all__ = ["HDF5Backend", "refuse_parsing_options"]


def _dataset_directory(source: str) -> Path:
    path = Path(source)
    return path.parent if path.name == MANIFEST_NAME else path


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
        self._ends = list(accumulate(shard.n_structures for shard in manifest.shards))
        self._handles: dict[int, h5py.File] = {}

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
        refuse_parsing_options(str(directory), config_type_weights, keep_isolated_atoms)
        manifest = read_manifest(directory)
        for shard in manifest.shards:
            if not (directory / shard.name).is_file():
                raise DataBackendError(
                    str(directory / shard.name),
                    reason="the manifest lists this shard, and it does not exist",
                )
        property_names = key_spec.property_names()
        if require_labels and required_labels(key_spec):
            searched = [
                name for name in required_labels(key_spec) if name in property_names
            ]
            if not any(manifest.label_counts.get(name, 0) for name in searched):
                raise DataBackendError(
                    str(directory),
                    reason=(
                        f"the manifest counts no structure labelled with any of "
                        f"{searched}. Pass require_labels=False to open it "
                        f"unlabelled."
                    ),
                )
        return cls(directory, manifest, property_names, head)

    def __len__(self) -> int:
        return self._manifest.n_structures

    def _shard_path(self, shard: int) -> Path:
        return self._directory / self._manifest.shards[shard].name

    def _configs(self, shard: int) -> h5py.Group:
        handle = self._handles.get(shard)
        if handle is None:
            handle = open_shard(
                self._shard_path(shard),
                n_structures=self._manifest.shards[shard].n_structures,
            )
            self._handles[shard] = handle
        return handle["configs"]

    def _group(self, index: int) -> tuple[h5py.Group, int, int]:
        shard, local = locate_in_parts(self._ends, index, self.source)
        try:
            return self._configs(shard)[str(local)], shard, local
        except (KeyError, OSError, ValueError) as failure:
            raise DataBackendError(
                str(self._shard_path(shard)),
                index,
                f"structure {local} of this shard cannot be read: {failure!r}",
            ) from failure

    def __getitem__(self, index: int) -> Configuration:
        group, shard, local = self._group(index)
        try:
            return read_configuration(
                group,
                property_names=self._property_names,
                recorded_names=self._recorded_names,
                head=self._head,
            )
        except (KeyError, OSError, ValueError, TypeError) as failure:
            raise DataBackendError(
                str(self._shard_path(shard)),
                index,
                f"structure {local} of this shard cannot be read: {failure!r}",
            ) from failure

    def __iter__(self) -> Iterator[Configuration]:
        return self.iter_range()

    def iter_range(
        self, start: int = 0, stop: int | None = None, step: int = 1
    ) -> Iterator[Configuration]:
        """The structures at ``range(start, stop, step)``.

        A shard stays open once read, so a contiguous slice reads its shards
        in sequence, each opened once.
        """
        return iterate_by_index(self, start, stop, step)

    def stored_neighbors(self, index: int) -> NeighborList | None:
        """The list the shard of ``index`` stores, ``None`` when it stores none.

        See :class:`~mace_core.data.backend.StoredNeighbors`.
        """
        shard, _ = locate_in_parts(self._ends, index, self.source)
        searched = self._manifest.shards[shard].neighbors
        if searched is None:
            return None
        group, shard, local = self._group(index)
        try:
            return read_neighbors(group, searched.cutoff)
        except (KeyError, OSError, ValueError, TypeError) as failure:
            raise DataBackendError(
                str(self._shard_path(shard)),
                index,
                f"the neighbour list of structure {local} of this shard cannot "
                f"be read: {failure!r}",
            ) from failure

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

    def __getstate__(self) -> dict[str, Any]:
        """Open files cannot be pickled, so they are dropped and reopened."""
        state = dict(self.__dict__)
        state["_handles"] = {}
        return state
