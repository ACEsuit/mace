"""A prepared dataset of v2 shards, read lazily.

The format is :mod:`mace_core.data_spec.shard_format`, and nothing about it is
decided here. What this adds is access: an exact length from the manifest, a
structure by index without reading the others, a run that reads each shard in
sequence, and the neighbour lists the shards store.

A source is the dataset directory, or the path of its ``dataset.json``. A
single shard file is part of a dataset and not one, so nothing claims it.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Generator, Iterator
from itertools import accumulate
from pathlib import Path
from typing import TypeVar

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
    # The shards sit beside the manifest itself, so a link to it is followed.
    return path.resolve().parent if path.name == MANIFEST_NAME else path


def _refuse_other_parsing_settings(
    source: str,
    key_spec: KeySpecification,
    read_options: ReadOptions,
    manifest: DatasetManifest,
) -> None:
    """Refuse parsing settings other than the ones the dataset was prepared
    with, or the defaults.

    The shards hold structures parsed when the dataset was prepared, so a
    run's file key or read options act on nothing. A run that asks for other
    ones would read values parsed under settings it did not ask for, or
    ``None`` for a property prepared with no column. The default settings
    pass, so a run left at the defaults opens a dataset prepared with other
    ones; for an input feature the default file key is its own name, and a
    feature the dataset was prepared without reads as missing.

    Raises:
        DataBackendError: naming each differing setting, what the dataset was
            prepared with and what the run asks for.
    """
    mismatches = []
    for name in key_spec.property_names():
        prepared_file_key = manifest.key_spec.file_key(name)
        run_file_key = key_spec.file_key(name)
        # A declared input feature is read from its own name by default.
        default = DEFAULT_KEYS_BY_NAME.get(name)
        default_file_key = name if default is None else default.value
        if run_file_key in (prepared_file_key, default_file_key):
            continue
        mismatches.append(
            f"file_keys.{name} (prepared from {prepared_file_key!r}, asked "
            f"from {run_file_key!r})"
        )
    if read_options not in (DEFAULT_READ_OPTIONS, manifest.read_options):
        mismatches.append(
            f"read_options (prepared with {manifest.read_options!r}, asked "
            f"with {read_options!r})"
        )
    if mismatches:
        raise DataBackendError(
            source,
            reason=(
                f"this dataset was prepared with other parsing settings: "
                f"{', '.join(mismatches)}. Set each to what the dataset was "
                f"prepared with, or prepare it again with these settings."
            ),
        )


class HDF5Backend:
    """A directory of v2 shards and its manifest.

    The shards hold convention names, so the key specification passed to
    :meth:`open` renames nothing: it says which properties each structure
    declares. :meth:`open` refuses parsing settings the dataset was not
    prepared with, as ``_refuse_other_parsing_settings`` states. A name the
    dataset holds no value for comes back ``None``.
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
        read_options: ReadOptions = DEFAULT_READ_OPTIONS,
        require_labels: bool = True,
    ) -> HDF5Backend:
        """Read the manifest and check that every shard it lists exists.

        See :meth:`~mace_core.data.backend.DataBackend.open`. No shard is
        opened: the length and the label counts are the manifest's.

        Raises:
            DataBackendError: if the manifest is missing, malformed or of a
                version this code does not read, a listed shard is missing,
                a parsing setting is neither the prepared one nor the
                default, or, while ``require_labels`` is
                set, the manifest counts no structure with an energy, forces
                or a dipole among the labels ``key_spec`` declares.
        """
        directory = _dataset_directory(str(source))
        manifest = read_manifest(directory)
        _refuse_other_parsing_settings(str(directory), key_spec, read_options, manifest)
        for shard in manifest.shards:
            if not (directory / shard.name).is_file():
                raise DataBackendError(
                    str(directory / shard.name),
                    reason="the manifest lists this shard, and it does not exist",
                )
        property_names = key_spec.property_names()
        if require_labels:
            labels = required_labels(key_spec, str(directory))
            if not any(manifest.label_counts.get(name, 0) for name in labels):
                raise DataBackendError(
                    str(directory),
                    reason=(
                        f"the manifest counts no structure labelled with any of "
                        f"{list(labels)}. Pass require_labels=False to open it "
                        f"unlabelled."
                    ),
                )
        return cls(directory, manifest, property_names, head)

    def __len__(self) -> int:
        return self._manifest.n_structures

    def _shard_key(self, part: int) -> tuple[object, ...]:
        """What the open shard of ``part`` is cached under: its file and every
        check it was opened against, so two manifests never share one."""
        entry = self._manifest.shards[part]
        return (
            "hdf5",
            str(self._directory / entry.name),
            entry.n_structures,
            self._recorded_names,
            self._stored_cutoff,
        )

    def _open_shard(self, part: int) -> Shard:
        entry = self._manifest.shards[part]
        return open_shard(
            self._directory / entry.name,
            n_structures=entry.n_structures,
            recorded_names=self._recorded_names,
            neighbor_cutoff=self._stored_cutoff,
        )

    def _read_part(
        self,
        part: int,
        local_indices: range,
        indices: range,
        what: str,
        read: Callable[[Shard, int], _Read],
    ) -> Generator[_Read, None, None]:
        """``read`` applied to the structures at ``local_indices`` of shard
        ``part``, which are ``indices`` in the dataset, through one lease of
        the open shard.

        Raises:
            DataBackendError: with the dataset and the index, naming the shard
                and the structure within it, if the shard or the structure
                cannot be read.
        """
        path = self._directory / self._manifest.shards[part].name
        position = (local_indices[0], indices[0])
        try:
            with OPEN_PARTS.lease(
                self._shard_key(part), lambda: self._open_shard(part)
            ) as shard:
                for position in zip(local_indices, indices, strict=True):
                    yield read(shard, position[0])
        except (KeyError, OSError, ValueError) as failure:
            local, index = position
            raise DataBackendError(
                self.source,
                index,
                f"{what} of structure {local} of {str(path)!r} cannot be read: "
                f"{failure!r}",
            ) from failure

    def _read(
        self, index: int, what: str, read: Callable[[Shard, int], _Read]
    ) -> _Read:
        part, local = locate_in_parts(self._ends, index, self.source)
        index = operator.index(index)
        reading = self._read_part(
            part, range(local, local + 1), range(index, index + 1), what, read
        )
        try:
            return next(reading)
        finally:
            # Ends the lease now rather than when the generator is collected.
            reading.close()

    def _configuration(self, shard: Shard, local: int) -> Configuration:
        return shard.configuration(
            local, property_names=self._property_names, head=self._head
        )

    def __getitem__(self, index: int) -> Configuration:
        return self._read(index, "the configuration", self._configuration)

    def __iter__(self) -> Iterator[Configuration]:
        return self.iter_range()

    def iter_range(
        self, start: int = 0, stop: int | None = None, step: int = 1
    ) -> Iterator[Configuration]:
        """The structures at ``range(start, stop, step)``, each shard leased
        once and read in sequence."""
        return iterate_in_parts(
            self._ends,
            self.source,
            lambda part, local_indices, indices: self._read_part(
                part, local_indices, indices, "the configuration", self._configuration
            ),
            start,
            stop,
            step,
        )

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
