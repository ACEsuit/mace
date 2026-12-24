"""Writing a dataset as v2 shards.

The layout of a shard and the manifest are
:mod:`mace_core.data_spec.shard_format`'s; this module decides only how a
source is cut into shards, who writes each, and when the dataset becomes
readable. It is kept apart from the format so that reading a dataset never
imports a process pool or a neighbour search.

The dataset directory is created by the write and must not exist before it:
everything in it is then this write's, so a failed write removes it whole and
no other writer can share it. The manifest is written last, under a temporary
name renamed into place, so a directory with a manifest holds a complete
dataset.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

from pydantic import AfterValidator, Field, PositiveInt

from mace_core.config.base import ConfigSection
from mace_core.data.backend import DEFAULT_READ_OPTIONS, DataBackend
from mace_core.data.configuration import Configuration
from mace_core.data.keys import KeySpecification
from mace_core.data.statistics import DatasetStatistics
from mace_core.data_spec.shard_format import (
    MANIFEST_NAME,
    DatasetManifest,
    ReadOptions,
    ShardEntry,
    write_shard_file,
)
from mace_core.neighbors import (
    DEFAULT_NEIGHBOR_BACKEND,
    NeighborList,
    NeighborListBackend,
    SearchedNeighborListConfig,
    get_neighborhood,
    resolve_neighbor_backend,
)

__all__ = ["ShardWriterConfig", "write_shards"]


def _a_file_name_stem(prefix: str) -> str:
    if Path(prefix).name != prefix or prefix in (".", ".."):
        raise ValueError(
            f"prefix {prefix!r} is not a file-name stem; the shards are written "
            f"into the dataset directory itself."
        )
    return prefix


class ShardWriterConfig(ConfigSection):
    """How a dataset is cut into shards and written.

    Args:
        shard_size: At most this many structures per shard; the last holds
            the remainder.
        prefix: The shards are named ``<prefix>_<i>.h5``.
        processes: How many processes read and write shards at once; each
            shard is read from the source and written by one of them.
        neighbor_list: Store every structure's neighbour list, searched at the
            dataset's cutoff by this backend; ``None`` stores none. A section
            that names no backend gets the framework-free default.
    """

    shard_size: PositiveInt
    prefix: Annotated[str, Field(min_length=1), AfterValidator(_a_file_name_stem)] = (
        "shard"
    )
    processes: PositiveInt = 1
    neighbor_list: SearchedNeighborListConfig | None = None


@dataclass(frozen=True)
class _ShardTask:
    path: Path
    start: int
    stop: int
    property_names: tuple[str, ...]
    element_table: frozenset[int] | None
    cutoff: float | None
    neighbor_list: SearchedNeighborListConfig | None


@dataclass(frozen=True)
class _ShardResult:
    label_counts: dict[str, int]
    atomic_numbers: frozenset[int]
    head: str


#: The source a writer process reads, set once when the process starts so
#: that it is not sent again with every shard.
_SOURCE: DataBackend | None = None


def _set_source(source: DataBackend) -> None:
    global _SOURCE
    _SOURCE = source


def _write_from_process_source(task: _ShardTask) -> _ShardResult:
    if _SOURCE is None:
        raise RuntimeError("a writer process was started without its source.")
    return _write_shard(_SOURCE, task)


def _write_shard(source: DataBackend, task: _ShardTask) -> _ShardResult:
    """Read one shard's structures from ``source`` in sequence and write
    them."""
    configurations = list(source.iter_range(task.start, task.stop))
    head = configurations[0].head
    present: set[int] = set()
    for local, configuration in enumerate(configurations):
        index = task.start + local
        if configuration.head != head:
            raise ValueError(
                f"structure {index}: its head is {configuration.head!r} where "
                f"structure {task.start}'s is {head!r}. A dataset stores no "
                f"head, so one holds one head's structures: write each head to "
                f"its own directory."
            )
        elements = {int(number) for number in configuration.atomic_numbers}
        if task.element_table is not None and not elements <= task.element_table:
            raise ValueError(
                f"structure {index}: it holds elements "
                f"{sorted(elements - task.element_table)} outside the element "
                f"table {sorted(task.element_table)}."
            )
        present |= elements
    lists = None
    if task.neighbor_list is not None and task.cutoff is not None:
        search = resolve_neighbor_backend(task.neighbor_list)
        lists = [
            _search(search, configuration, task.cutoff, task.start + local)
            for local, configuration in enumerate(configurations)
        ]
    counts = write_shard_file(
        task.path,
        configurations,
        property_names=task.property_names,
        first_index=task.start,
        neighbor_cutoff=task.cutoff if lists is not None else None,
        neighbor_lists=lists,
    )
    return _ShardResult(
        label_counts=counts, atomic_numbers=frozenset(present), head=head
    )


def _search(
    search: NeighborListBackend,
    configuration: Configuration,
    cutoff: float,
    index: int,
) -> NeighborList:
    try:
        return get_neighborhood(
            configuration.positions,
            cutoff,
            pbc=configuration.pbc,
            cell=configuration.cell,
            backend=search,
        )
    except Exception as error:
        raise ValueError(f"structure {index}: {error}") from error


def _write_all(
    source: DataBackend, tasks: Sequence[_ShardTask], processes: int
) -> list[_ShardResult]:
    """Write every shard, in ``processes`` processes when there are several.

    A process holds one shard's structures at a time, read by itself from its
    own copy of the source, so reading is as parallel as writing.
    """
    if processes == 1 or len(tasks) == 1:
        return [_write_shard(source, task) for task in tasks]
    with ProcessPoolExecutor(
        max_workers=min(processes, len(tasks)),
        initializer=_set_source,
        initargs=(source,),
    ) as pool:
        return list(pool.map(_write_from_process_source, tasks))


def write_shards(
    source: DataBackend,
    out_dir: str | os.PathLike[str],
    config: ShardWriterConfig,
    *,
    key_spec: KeySpecification,
    atomic_numbers: Iterable[int] | None = None,
    cutoff: float | None = None,
    statistics: DatasetStatistics | None = None,
    read_options: ReadOptions = DEFAULT_READ_OPTIONS,
) -> DatasetManifest:
    """Write ``source`` as v2 shards and the manifest that describes them.

    Args:
        source: The structures, in the order they are read back. Every one
            declares every property of ``key_spec``, and all share one head,
            which is not stored. Its isolated-atom references are recorded in
            the manifest. A list of structures is written through
            :class:`~mace_core.data.InMemoryBackend`.
        out_dir: The dataset directory, which the write creates. One that
            exists is refused, so nothing a write removes on failure is
            another's.
        config: How the source is cut into shards and written.
        key_spec: The key specification the structures were parsed with. The
            labelled structures are counted per property it declares.
        atomic_numbers: The element table; it must cover every element of
            ``source``. Defaults to the elements present.
        cutoff: The cutoff the dataset is prepared for, in Angstrom. Defaults
            to the statistics' cutoff. Required to store neighbour lists,
            which are searched at it.
        statistics: The training statistics, embedded so a reader gets them
            without recomputing. Counted at ``cutoff``.
        read_options: The parsing options ``source`` was read with.

    Returns:
        The manifest, as written.

    Raises:
        ValueError: for an empty source; neighbour lists without a cutoff; a
            cutoff the statistics disagree with; a property name with a
            ``/``; or, naming the structure, a head other than the first
            structure's, an element outside ``atomic_numbers``, a property
            it does not declare or a value a shard cannot store.
        NeighborBackendNotAvailableError: if ``config.neighbor_list`` names a
            backend that cannot be built.
        FileExistsError: if ``out_dir`` exists.
    """
    n_structures = len(source)
    if not n_structures:
        raise ValueError("there are no structures to write.")
    if cutoff is None and statistics is not None:
        cutoff = statistics.cutoff
    stored_backend = None
    if config.neighbor_list is not None:
        if cutoff is None:
            raise ValueError(
                "neighbour lists are searched at the dataset's cutoff, and none "
                "is given. Give cutoff or statistics, or store no lists."
            )
        # Resolved here once to refuse an unknown name before any file is
        # written; each writer process resolves it again by name.
        resolve_neighbor_backend(config.neighbor_list)
        stored_backend = config.neighbor_list.backend or DEFAULT_NEIGHBOR_BACKEND
    element_table = (
        None
        if atomic_numbers is None
        else sorted({int(number) for number in atomic_numbers})
    )
    starts = range(0, n_structures, config.shard_size)
    shards = [
        ShardEntry(
            name=f"{config.prefix}_{number}.h5",
            n_structures=min(config.shard_size, n_structures - start),
        )
        for number, start in enumerate(starts)
    ]
    property_names = key_spec.property_names()
    draft: dict[str, Any] = {
        "shards": shards,
        "key_spec": key_spec,
        "atomic_numbers": element_table,
        "cutoff": cutoff,
        "stored_neighbors_backend": stored_backend,
        "statistics": statistics,
        "label_counts": dict.fromkeys(property_names, 0),
        "isolated_atom_energies": source.isolated_atom_energies(),
        "read_options": read_options,
    }
    # Everything but the counts and the element table is known before a shard
    # is written, so a value the manifest refuses is refused before any file.
    # A table read from the structures is checked once they are read; any
    # valid table stands in for it until then.
    DatasetManifest.model_validate(
        draft | {"atomic_numbers": (1,) if element_table is None else element_table}
    )

    directory = Path(out_dir)
    directory.parent.mkdir(parents=True, exist_ok=True)
    try:
        directory.mkdir()
    except FileExistsError as error:
        raise FileExistsError(
            f"{directory} already exists. A dataset is written into a directory "
            f"of its own, which the write creates."
        ) from error
    try:
        results = _write_all(
            source,
            [
                _ShardTask(
                    path=directory / shard.name,
                    start=start,
                    stop=start + shard.n_structures,
                    property_names=property_names,
                    element_table=(
                        None if element_table is None else frozenset(element_table)
                    ),
                    cutoff=cutoff,
                    neighbor_list=config.neighbor_list,
                )
                for shard, start in zip(shards, starts, strict=True)
            ],
            config.processes,
        )
        head = results[0].head
        for start, result in zip(starts, results, strict=True):
            if result.head != head:
                raise ValueError(
                    f"structure {start}: its head is {result.head!r} where "
                    f"structure 0's is {head!r}. A dataset stores no head, so "
                    f"one holds one head's structures: write each head to its "
                    f"own directory."
                )
        present = sorted(set().union(*(result.atomic_numbers for result in results)))
        manifest = DatasetManifest.model_validate(
            draft
            | {
                "atomic_numbers": present if element_table is None else element_table,
                "label_counts": {
                    name: sum(result.label_counts[name] for result in results)
                    for name in property_names
                },
            }
        )
        staging = directory / f".{MANIFEST_NAME}.partial"
        staging.write_text(manifest.model_dump_json(indent=2) + "\n", "utf-8")
        os.replace(staging, directory / MANIFEST_NAME)
    except BaseException:
        # A directory holds a dataset only with its manifest; shards left
        # without one would be files nothing can open.
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return manifest
