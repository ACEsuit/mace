"""The v2 shard format: HDF5 files of configurations and a JSON manifest.

This module is the format, written down once: where each field of a
:class:`~mace_core.data.configuration.Configuration` lives inside a shard, how
a missing value and a piece of text are told apart from an array, and what the
manifest beside the shards holds. :func:`write_shards` writes it and
:mod:`mace_core.data.backends.hdf5` reads it through the functions here, so
neither decides any of it.

A dataset is a directory::

    dataset.json            the manifest, a DatasetManifest as JSON
    <prefix>_0.h5           one shard per file, in the order the manifest lists
    <prefix>_1.h5
    ...

and one shard is::

    /                       attrs: format, schema_version, and
                            neighbor_cutoff when lists are stored
    configs/{i}             one group per structure, i counting from 0 within
                            the shard; attrs: weight, config_type, absent
        atomic_numbers      int64 [n_atoms]
        positions           float64 [n_atoms, 3], Angstrom
        cell                float64 [3, 3], Angstrom; listed in absent if none
        pbc                 bool [3]; listed in absent if none
        properties/{name}   one dataset per labelled property, keyed by
                            convention name; attrs: kind. The group's absent
                            attr lists the declared properties without a value
        property_weights    group whose attrs hold one float per property
        neighbors/          only in a shard written with a neighbour cutoff
            edge_index      int32 [2, n_edges]
            unit_shifts     the narrowest signed integer type [n_edges, 3]

**Absence is recorded, not spelled.** A value that is missing is named in an
``absent`` attribute and has no dataset, so no string stands for it and a
``config_type`` of ``"None"`` stays a string.

**Every property dataset says what it holds.** Its ``kind`` attribute is
``array``, ``scalar`` or ``text``, so an energy comes back a float, a stress
an array and a label a string, whatever HDF5 would hand back otherwise.

**The head is not stored.** Which head a dataset trains is chosen when it is
opened, as for an XYZ file, so one set of shards serves any head.

**The length is the manifest's.** It is the sum of the per-shard counts, so it
is exact without opening a shard, and a shard missing from the directory is an
error when the dataset is opened.

**Neighbour lists are stored only on request.** They are tens of times larger
than the structures, and a list searched at one cutoff serves no model of
another, so the manifest records per shard the cutoff it was searched at and
the backend that searched, or ``null``. The shard records the cutoff too, and
a shard put under a manifest that names another is refused. ``shifts`` are not
stored: they are ``unit_shifts @ cell`` of the parsed cell.
"""

from __future__ import annotations

import numbers
import os
import uuid
from collections import deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Final

import h5py
import numpy as np
from pydantic import (
    Field,
    FiniteFloat,
    NonNegativeInt,
    PositiveInt,
    ValidationError,
    field_validator,
    model_validator,
)

from mace_core.config.base import ConfigError, ConfigSection, read_config_file
from mace_core.data.backend import DataBackend, DataBackendError
from mace_core.data.configuration import DEFAULT_HEAD, Configuration
from mace_core.data.keys import KeySpecification
from mace_core.data.statistics import DatasetStatistics
from mace_core.metadata import is_readable_schema_version
from mace_core.neighbors import (
    DEFAULT_NEIGHBOR_BACKEND,
    NeighborList,
    NeighborListConfig,
    get_neighborhood,
    periodicity,
    resolve_neighbor_backend,
)
from mace_core.neighbors.neighborhood import checked_edges

__all__ = [
    "MANIFEST_NAME",
    "SCHEMA_VERSION",
    "SHARD_FORMAT",
    "DatasetManifest",
    "ReadOptions",
    "ShardEntry",
    "ShardNeighbors",
    "open_shard",
    "read_configuration",
    "read_manifest",
    "read_neighbors",
    "write_shards",
]

#: The manifest's file name, inside the dataset directory.
MANIFEST_NAME: Final = "dataset.json"

#: The version of the manifest and the shard layout, ``"<major>.<minor>"``. A
#: minor bump only adds manifest fields, each with a default; anything else
#: that changes either shape is a major bump. A reader takes its own major at
#: its own minor or an older one, and refuses the rest with a message to
#: prepare the dataset again.
SCHEMA_VERSION: Final = "1.0"

#: A shard's root ``format`` attribute, so a shard is recognisable without its
#: manifest.
SHARD_FORMAT: Final = "mace-v2-shard"

_KINDS: Final = ("array", "scalar", "text")

#: A length in Angstrom: positive and finite. Strict takes an int or a float
#: and refuses a bool or a numeric string.
_Length = Annotated[float, Field(gt=0, allow_inf_nan=False, strict=True)]


def _version_problem(version: object) -> str | None:
    """Why this code does not read a record of ``version``, or ``None``."""
    if is_readable_schema_version(version, SCHEMA_VERSION):
        return None
    return (
        f"schema_version {version!r} is not one this code reads: it reads "
        f"{SCHEMA_VERSION} and the older minors of its major. Prepare the "
        f"dataset again with this mace-core."
    )


class ReadOptions(ConfigSection):
    """The parsing options the configurations were read with.

    Applied when the source was parsed, before the shards were written, so a
    reader of the shards takes them as they are and refuses to apply them
    again.

    Args:
        config_type_weights: Per-config-type multiplier on the structure
            weight.
        keep_isolated_atoms: Whether the isolated-atom references were kept
            among the structures.
    """

    config_type_weights: dict[str, FiniteFloat] = Field(default_factory=dict)
    keep_isolated_atoms: bool = False


class ShardNeighbors(ConfigSection):
    """How the neighbour lists one shard stores were searched.

    Args:
        cutoff: The strict distance bound, in Angstrom.
        backend: The registered name of the backend that searched.
    """

    cutoff: _Length
    backend: Annotated[str, Field(min_length=1)]


class ShardEntry(ConfigSection):
    """One shard file of the dataset.

    Args:
        name: The file name, inside the dataset directory.
        n_structures: How many structures it holds.
        neighbors: How its neighbour lists were searched, ``None`` when it
            stores none.
    """

    name: Annotated[str, Field(min_length=1)]
    n_structures: PositiveInt
    neighbors: ShardNeighbors | None = None

    @field_validator("name")
    @classmethod
    def _a_file_in_the_directory(cls, name: str) -> str:
        if Path(name).name != name or name in (".", ".."):
            raise ValueError(
                f"shard name {name!r} is not a file name; a shard lives in the "
                f"dataset directory itself."
            )
        return name


class DatasetManifest(ConfigSection):
    """What a v2 dataset holds, read without opening a shard.

    Args:
        schema_version: The version of this record and of the shard layout.
            Always :data:`SCHEMA_VERSION` once read.
        shards: The shard files, in reading order. Listed rather than globbed,
            so a missing one is an error.
        key_spec: The key specification the configurations were parsed with.
        atomic_numbers: Every element of the dataset's table, sorted.
        cutoff: The cutoff the dataset was prepared for, in Angstrom, or
            ``None`` when it was prepared for none.
        e0_provenance: Where the isolated-atom energies of ``statistics``
            came from, in words, such as ``"average"`` or a file name.
        statistics: The training statistics, measured when the dataset was
            prepared and never recomputed when it is read.
        label_counts: Per property of ``key_spec``, how many structures carry
            a value for it.
        isolated_atom_energies: ``{atomic number: eV}`` from the isolated-atom
            references of the source.
        read_options: The parsing options the configurations were read with.
    """

    schema_version: str = SCHEMA_VERSION
    shards: Annotated[list[ShardEntry], Field(min_length=1)]
    key_spec: KeySpecification
    atomic_numbers: list[PositiveInt]
    cutoff: _Length | None = None
    e0_provenance: str | None = None
    statistics: DatasetStatistics | None = None
    label_counts: dict[str, NonNegativeInt]
    isolated_atom_energies: dict[PositiveInt, FiniteFloat] = Field(default_factory=dict)
    read_options: ReadOptions = Field(default_factory=ReadOptions)

    @model_validator(mode="before")
    @classmethod
    def _reads_a_schema_version_it_knows(cls, data: Any) -> Any:
        # Before the fields: a manifest from a newer release may hold fields
        # this code does not know, and its version is the error worth
        # reporting. A manifest built in code without one is being written.
        if isinstance(data, dict) and "schema_version" in data:
            problem = _version_problem(data["schema_version"])
            if problem is not None:
                raise ValueError(problem)
            data = {**data, "schema_version": SCHEMA_VERSION}
        return data

    @field_validator("key_spec")
    @classmethod
    def _its_own_copy(cls, key_spec: KeySpecification) -> KeySpecification:
        # HDF5 reads a "/" in a dataset name as a path, so such a property
        # would be stored inside another one's group.
        unstorable = sorted(name for name in key_spec.property_names() if "/" in name)
        if unstorable:
            raise ValueError(
                f"properties {unstorable} cannot be stored in a shard: HDF5 reads "
                f"'/' in a name as a path. Rename them."
            )
        # A specification is mutable, so the manifest does not share the one
        # the dataset was written with.
        return key_spec.copy()

    @field_validator("atomic_numbers")
    @classmethod
    def _sorted_and_unique(cls, atomic_numbers: list[int]) -> list[int]:
        if atomic_numbers != sorted(set(atomic_numbers)):
            raise ValueError(
                f"atomic_numbers {atomic_numbers} are not sorted and unique."
            )
        return atomic_numbers

    @model_validator(mode="after")
    def _consistent(self) -> DatasetManifest:
        names = [shard.name for shard in self.shards]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(f"shards {repeated} are listed more than once.")
        if self.statistics is not None and self.statistics.cutoff != self.cutoff:
            raise ValueError(
                f"the statistics were measured at cutoff {self.statistics.cutoff} "
                f"A and the dataset records cutoff {self.cutoff} A."
            )
        searched = sorted(
            {shard.neighbors.cutoff for shard in self.shards if shard.neighbors}
        )
        if self.cutoff is not None and searched and searched != [self.cutoff]:
            raise ValueError(
                f"the stored neighbour lists were searched at {searched} A and the "
                f"dataset records cutoff {self.cutoff} A."
            )
        declared = set(self.key_spec.property_names())
        if set(self.label_counts) != declared:
            raise ValueError(
                f"label_counts names {sorted(self.label_counts)} where the key "
                f"specification declares {sorted(declared)}."
            )
        over = sorted(
            name
            for name, count in self.label_counts.items()
            if count > self.n_structures
        )
        if over:
            raise ValueError(
                f"label_counts of {over} exceed the {self.n_structures} structures "
                f"the shards hold."
            )
        return self

    @property
    def n_structures(self) -> int:
        """The exact number of structures in the dataset."""
        return sum(shard.n_structures for shard in self.shards)


def read_manifest(directory: str | os.PathLike[str]) -> DatasetManifest:
    """Read and check the manifest of the dataset in ``directory``.

    The version is checked before any field, so a manifest written by a newer
    mace-core is refused for its version and not for a field this code does
    not know.

    Raises:
        DataBackendError: naming the manifest, if it is missing, is not a JSON
            object, carries no ``schema_version`` or one this code does not
            read, or breaks the schema.
    """
    path = Path(directory) / MANIFEST_NAME
    source = str(path)
    if not path.is_file():
        raise DataBackendError(source, reason="no manifest")
    try:
        payload = read_config_file(path)
    except ConfigError as failure:
        raise DataBackendError(source, reason=f"unreadable: {failure}") from failure
    if "schema_version" not in payload:
        raise DataBackendError(
            source,
            reason=(
                "the manifest has no schema_version, so it was not written by "
                "write_shards. Prepare the dataset again."
            ),
        )
    try:
        return DatasetManifest.model_validate(payload)
    except ValidationError as failure:
        raise DataBackendError(source, reason=str(failure)) from failure


def _property_kind(name: str, value: Any) -> str:
    if isinstance(value, str):
        return "text"
    if isinstance(value, numbers.Number | np.generic):
        return "scalar"
    if np.asarray(value).dtype.kind not in "biufc":
        raise ValueError(
            f"property {name!r} holds {type(value).__name__} values of dtype "
            f"{np.asarray(value).dtype}; a shard stores numbers, arrays of "
            f"numbers and text."
        )
    return "array"


def _string_list(values: Sequence[str]) -> np.ndarray:
    return np.array(list(values), dtype=h5py.string_dtype())


def _write_configuration(
    group: h5py.Group, configuration: Configuration, property_names: Sequence[str]
) -> None:
    group["atomic_numbers"] = np.asarray(configuration.atomic_numbers, dtype=np.int64)
    group["positions"] = np.asarray(configuration.positions, dtype=np.float64)
    absent = []
    if configuration.cell is None:
        absent.append("cell")
    else:
        group["cell"] = np.asarray(configuration.cell, dtype=np.float64)
    if configuration.pbc is None:
        absent.append("pbc")
    else:
        group["pbc"] = np.asarray(configuration.pbc, dtype=bool)
    group.attrs["absent"] = _string_list(absent)
    group.attrs["weight"] = float(configuration.weight)
    group.attrs["config_type"] = str(configuration.config_type)

    properties = group.create_group("properties")
    weights = group.create_group("property_weights")
    absent_properties = []
    for name in property_names:
        value = configuration.properties[name]
        if value is None:
            absent_properties.append(name)
            continue
        kind = _property_kind(name, value)
        data = {"array": np.asarray, "text": str}.get(kind, lambda same: same)(value)
        properties.create_dataset(name, data=data).attrs["kind"] = kind
        # A label without a weight in the structure weighs 1, as a parse
        # gives it one when the file names none.
        weights.attrs[name] = float(configuration.property_weights.get(name, 1.0))
    properties.attrs["absent"] = _string_list(absent_properties)


def _narrowest_signed(values: np.ndarray) -> type[np.signedinteger]:
    """The smallest signed integer type that holds every value."""
    if values.size == 0:
        return np.int8
    low, high = int(values.min()), int(values.max())
    for candidate in (np.int8, np.int16, np.int32):
        limits = np.iinfo(candidate)
        if limits.min <= low and high <= limits.max:
            return candidate
    return np.int64


def _write_neighbors(group: h5py.Group, neighbors: NeighborList) -> None:
    stored = group.create_group("neighbors")
    stored["edge_index"] = neighbors.edge_index.astype(np.int32)
    stored["unit_shifts"] = neighbors.unit_shifts.astype(
        _narrowest_signed(neighbors.unit_shifts)
    )


def open_shard(
    path: str | os.PathLike[str],
    *,
    n_structures: int,
    neighbors: ShardNeighbors | None = None,
) -> h5py.File:
    """A shard opened read-only, checked against what the manifest says of it.

    Args:
        path: The shard file.
        n_structures: How many structures the manifest says it holds.
        neighbors: How the manifest says its stored lists were searched, if it
            says they were.

    Raises:
        OSError: if it is not a readable HDF5 file.
        ValueError: if it carries no v2 shard marker, a schema version this
            code does not read, no ``configs`` group, another number of
            structures than the manifest's, or lists searched at another
            cutoff than the manifest's.
    """
    handle = h5py.File(path, "r")
    try:
        marker = handle.attrs.get("format")
        if marker != SHARD_FORMAT or "configs" not in handle:
            raise ValueError(
                f"not a v2 shard: its format attribute is {marker!r}, not "
                f"{SHARD_FORMAT!r}, or it has no configs group"
            )
        problem = _version_problem(handle.attrs.get("schema_version"))
        if problem is not None:
            raise ValueError(f"the shard's {problem}")
        held = len(handle["configs"])
        if held != n_structures:
            raise ValueError(
                f"it holds {held} structures and the manifest says {n_structures}"
            )
        # A list searched at a smaller cutoff lacks every pair between the two,
        # so one labelled with the manifest's cutoff alone could be wrong.
        searched = handle.attrs.get("neighbor_cutoff")
        if neighbors is not None and searched != neighbors.cutoff:
            raise ValueError(
                f"its neighbour lists were searched at {searched!r} A and the "
                f"manifest says {neighbors.cutoff} A"
            )
    except BaseException:
        handle.close()
        raise
    return handle


def _read_property(name: str, dataset: h5py.Dataset) -> Any:
    kind = dataset.attrs.get("kind")
    if kind == "text":
        return dataset.asstr()[()]
    if kind == "scalar":
        return dataset[()].item()
    if kind == "array":
        return np.asarray(dataset[()])
    raise ValueError(
        f"property {name!r} is stored as {kind!r}; this reader knows {list(_KINDS)}."
    )


def read_configuration(
    group: h5py.Group,
    *,
    property_names: Sequence[str],
    recorded_names: frozenset[str],
    head: str = DEFAULT_HEAD,
) -> Configuration:
    """One structure back out of its group, resolved against the declared names.

    Args:
        group: The structure's ``configs/{i}`` group.
        property_names: The convention names the reader declares. A name the
            dataset was not written with is ``None`` with weight ``0.0``, as
            for a key missing from a file; a name it holds and the reader does
            not declare is left out.
        recorded_names: The names the dataset was written with, the
            manifest's key specification. Each is stored or listed absent.
        head: The head the structure trains.

    Raises:
        KeyError: if a dataset or attribute the layout requires is missing.
        ValueError: if a recorded name is neither stored nor listed absent, a
            property names a kind this version does not know, or a value
            breaks a rule of :class:`Configuration`.
    """
    stored = group["properties"]
    listed_absent = set(stored.attrs["absent"])
    weights = group["property_weights"].attrs
    properties: dict[str, Any] = {}
    property_weights: dict[str, float] = {}
    for name in property_names:
        if name in stored:
            properties[name] = _read_property(name, stored[name])
            property_weights[name] = float(weights[name])
            continue
        if name in recorded_names and name not in listed_absent:
            raise ValueError(
                f"property {name!r} is neither stored nor listed as absent"
            )
        properties[name] = None
        property_weights[name] = 0.0
    absent = set(group.attrs["absent"])
    return Configuration(
        atomic_numbers=np.asarray(group["atomic_numbers"][()]),
        positions=np.asarray(group["positions"][()]),
        properties=properties,
        property_weights=property_weights,
        cell=None if "cell" in absent else np.asarray(group["cell"][()]),
        pbc=None if "pbc" in absent else periodicity(group["pbc"][()]),
        weight=float(group.attrs["weight"]),
        config_type=str(group.attrs["config_type"]),
        head=head,
    )


def read_neighbors(group: h5py.Group, cutoff: float) -> NeighborList:
    """The neighbour list stored in a structure's group, as a search returns it.

    The stored arrays are checked as a searched list is (shapes, integer
    dtypes, indices inside the structure, no image along an aperiodic axis)
    before they are widened to int64, and ``shifts`` are computed as
    ``unit_shifts @ cell`` in float64 from the structure's parsed cell.

    Args:
        group: The structure's ``configs/{i}`` group.
        cutoff: The cutoff the manifest records for the shard, in Angstrom.

    Raises:
        KeyError: if the group stores no list.
        ValueError: if the stored list fails a check.
    """
    stored = group["neighbors"]
    absent = set(group.attrs["absent"])
    pbc = periodicity(None if "pbc" in absent else group["pbc"][()])
    edge_index, unit_shifts = checked_edges(
        stored["edge_index"][()],
        stored["unit_shifts"][()],
        group["atomic_numbers"].shape[0],
        pbc,
        origin="the stored neighbour list",
    )
    return NeighborList.from_edges(
        edge_index,
        unit_shifts,
        pbc=pbc,
        cell=None if "cell" in absent else group["cell"][()],
        cutoff=cutoff,
    )


@dataclass(frozen=True)
class _ShardTask:
    path: Path
    start: int
    configurations: list[Configuration]
    property_names: tuple[str, ...]
    neighbor_cutoff: float | None
    neighbor_list: NeighborListConfig | None


@dataclass(frozen=True)
class _ShardResult:
    label_counts: dict[str, int]
    atomic_numbers: frozenset[int]


def _write_shard(task: _ShardTask) -> _ShardResult:
    """Write one shard. Runs in a writer process when there are several."""
    search = (
        None
        if task.neighbor_cutoff is None
        else resolve_neighbor_backend(task.neighbor_list)
    )
    counts = dict.fromkeys(task.property_names, 0)
    elements: set[int] = set()
    # The file is the empty one write_shards created for this shard.
    with h5py.File(task.path, "w") as shard:
        shard.attrs["format"] = SHARD_FORMAT
        shard.attrs["schema_version"] = SCHEMA_VERSION
        if task.neighbor_cutoff is not None:
            shard.attrs["neighbor_cutoff"] = float(task.neighbor_cutoff)
        configs = shard.create_group("configs")
        for local, configuration in enumerate(task.configurations):
            where = f"structure {task.start + local}"
            try:
                for name in task.property_names:
                    counts[name] += configuration.is_labelled(name)
                group = configs.create_group(str(local))
                _write_configuration(group, configuration, task.property_names)
                if search is not None and task.neighbor_cutoff is not None:
                    neighbors = get_neighborhood(
                        configuration.positions,
                        task.neighbor_cutoff,
                        pbc=configuration.pbc,
                        cell=configuration.cell,
                        backend=search,
                    )
                    _write_neighbors(group, neighbors)
            except (ValueError, TypeError) as error:
                # h5py refuses a value it has no type for with a TypeError.
                raise ValueError(f"{where}: {error}") from None
            elements.update(int(z) for z in configuration.atomic_numbers)
    return _ShardResult(label_counts=counts, atomic_numbers=frozenset(elements))


def _create(path: Path) -> int:
    """A descriptor of ``path``, created for writing; one that exists is
    refused.

    ``O_EXCL`` creates the file or refuses it in one step, so a file another
    writer made is never claimed or truncated. The mode is the one ``open``
    gives, ``0o666`` less the umask.
    """
    return os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)


def _publish(staging: Path, manifest: Path) -> None:
    """Put the complete manifest at ``staging`` in place as ``manifest``.

    A hard link refuses a manifest another writer put there, where a rename
    would replace it. A filesystem without hard links (exFAT, some FUSE and
    NFS mounts) is published by a rename after one more check.
    """
    refused = FileExistsError(
        f"{manifest} was written by another writer while this one ran. Write "
        f"to a new directory."
    )
    try:
        os.link(staging, manifest)
    except FileExistsError:
        raise refused from None
    except OSError:
        if manifest.exists():
            raise refused from None
        os.replace(staging, manifest)


def _write_all(
    tasks: Iterator[_ShardTask], processes: int, n_shards: int
) -> list[_ShardResult]:
    """Write every shard, in ``processes`` writers when there are several.

    A writer waits for the oldest pending shard before it reads the next, so
    at most ``processes + 1`` shards of structures are in memory at once.
    """
    if processes == 1 or n_shards == 1:
        return [_write_shard(task) for task in tasks]
    results = []
    with ProcessPoolExecutor(max_workers=min(processes, n_shards)) as pool:
        pending: deque = deque()
        for task in tasks:
            pending.append(pool.submit(_write_shard, task))
            if len(pending) > processes:
                results.append(pending.popleft().result())
        results.extend(future.result() for future in pending)
    return results


def write_shards(
    configs: Sequence[Configuration] | DataBackend,
    out_dir: str | os.PathLike[str],
    *,
    shard_size: int,
    key_spec: KeySpecification,
    prefix: str = "shard",
    statistics: DatasetStatistics | None = None,
    atomic_numbers: Iterable[int] | None = None,
    cutoff: float | None = None,
    e0_provenance: str | None = None,
    isolated_atom_energies: Mapping[int, float] | None = None,
    read_options: ReadOptions | None = None,
    processes: int = 1,
    neighbor_cutoff: float | None = None,
    neighbor_list: NeighborListConfig | None = None,
) -> DatasetManifest:
    """Write ``configs`` as v2 shards and the manifest that describes them.

    The manifest is written last, so a directory holds a dataset only once
    every shard is complete, and a write that fails removes the shards it
    wrote.

    Args:
        configs: The structures, in the order they are read back: a list, or
            any sized and indexable source such as an opened backend. Every
            one declares every property of ``key_spec``, and all share one
            head, which is not stored.
        out_dir: The dataset directory, created if missing. One that already
            holds a manifest or a file of a shard's name is refused rather
            than overwritten.
        shard_size: At most this many structures per shard; the last holds
            the remainder.
        key_spec: The key specification the structures were parsed with. The
            labelled structures are counted per property it declares.
        prefix: The shards are named ``<prefix>_<i>.h5``.
        statistics: The training statistics, embedded so a reader gets them
            without recomputing.
        atomic_numbers: The element table; it must cover every element of
            ``configs``. Defaults to the elements present.
        cutoff: The cutoff the dataset is prepared for, in Angstrom. Defaults
            to the statistics' cutoff, else to ``neighbor_cutoff``; the
            statistics and the stored lists must agree with it.
        e0_provenance: Where the statistics' isolated-atom energies came from.
        isolated_atom_energies: ``{atomic number: eV}`` from the source's
            isolated-atom references.
        read_options: The parsing options ``configs`` were read with.
        processes: How many processes write shards at once; each shard is
            written by one of them.
        neighbor_cutoff: Store every structure's neighbour list, searched at
            this cutoff in Angstrom. ``None`` stores none.
        neighbor_list: Which backend searches, resolved by name in each writer
            process. Defaults to the framework-free default.

    Returns:
        The manifest, as written.

    Raises:
        ValueError: for a non-positive ``shard_size``, ``processes`` or
            ``neighbor_cutoff``; a ``prefix`` that is not a file-name stem;
            nothing to write; ``neighbor_list`` without ``neighbor_cutoff``; a
            cutoff the statistics or the stored lists disagree with; a
            property name with a ``/``; structures of more than one head;
            an element outside
            ``atomic_numbers``; or, naming the structure, a property it does
            not declare or a value a shard cannot store.
        NeighborBackendNotAvailableError: if ``neighbor_list`` names a
            backend that cannot be built.
        FileExistsError: if ``out_dir`` already holds a manifest or a file
            of a shard's name, or another writer writes a manifest there while
            this one runs.
    """
    if shard_size < 1:
        raise ValueError(f"shard_size must be at least 1, not {shard_size}.")
    if processes < 1:
        raise ValueError(f"processes must be at least 1, not {processes}.")
    if not prefix or Path(prefix).name != prefix:
        raise ValueError(
            f"prefix {prefix!r} is not a file-name stem; the shards are written "
            f"into out_dir itself."
        )
    if not len(configs):
        raise ValueError("there are no structures to write.")
    if neighbor_cutoff is None and neighbor_list is not None:
        raise ValueError(
            "neighbor_list is given without neighbor_cutoff, so no list would be "
            "stored. Give the cutoff to search at, or leave both out."
        )
    if neighbor_cutoff is not None:
        # Resolved here once to refuse an unknown name before any file is
        # written; each writer process resolves it again by name.
        resolve_neighbor_backend(neighbor_list)
    if cutoff is None:
        cutoff = statistics.cutoff if statistics is not None else neighbor_cutoff

    directory = Path(out_dir)
    if (directory / MANIFEST_NAME).exists():
        raise FileExistsError(
            f"{directory / MANIFEST_NAME} already exists. Write to a new "
            f"directory; a dataset is not appended to in place."
        )
    property_names = key_spec.property_names()
    starts = range(0, len(configs), shard_size)
    searched = None
    if neighbor_cutoff is not None:
        try:
            searched = ShardNeighbors(
                cutoff=neighbor_cutoff,
                backend=(neighbor_list.kind if neighbor_list else None)
                or DEFAULT_NEIGHBOR_BACKEND,
            )
        except ValidationError:
            raise ValueError(
                f"neighbor_cutoff is {neighbor_cutoff!r}. Expected a positive, "
                f"finite distance in Angstrom."
            ) from None
    # Everything but the counts and the element table is known before a shard
    # is written, so a value the manifest refuses is refused before any file.
    draft: dict[str, Any] = {
        "shards": [
            ShardEntry(
                name=f"{prefix}_{number}.h5",
                n_structures=min(shard_size, len(configs) - start),
                neighbors=searched,
            )
            for number, start in enumerate(starts)
        ],
        "key_spec": key_spec,
        "atomic_numbers": sorted(
            {int(z) for z in (() if atomic_numbers is None else atomic_numbers)}
        ),
        "cutoff": cutoff,
        "e0_provenance": e0_provenance,
        "statistics": statistics,
        "label_counts": dict.fromkeys(property_names, 0),
        "isolated_atom_energies": dict(isolated_atom_energies or {}),
        "read_options": read_options or ReadOptions(),
    }
    DatasetManifest.model_validate(draft)

    def tasks() -> Iterator[_ShardTask]:
        # One shard's structures are read when its task is made, so the source
        # is never held in memory whole.
        head = None
        for shard, start in zip(draft["shards"], starts, strict=True):
            configurations = [
                configs[index] for index in range(start, start + shard.n_structures)
            ]
            for local, configuration in enumerate(configurations):
                head = configuration.head if head is None else head
                if configuration.head != head:
                    raise ValueError(
                        f"structure {start + local}: its head is "
                        f"{configuration.head!r} where the earlier structures' is "
                        f"{head!r}. A dataset stores no head, so one holds one "
                        f"head's structures: write each head to its own directory."
                    )
            yield _ShardTask(
                path=directory / shard.name,
                start=start,
                configurations=configurations,
                property_names=property_names,
                neighbor_cutoff=neighbor_cutoff,
                neighbor_list=neighbor_list,
            )

    directory.mkdir(parents=True, exist_ok=True)
    # Every file this write removes on failure is one it created.
    ours: list[Path] = []
    try:
        for shard in draft["shards"]:
            path = directory / shard.name
            try:
                os.close(_create(path))
            except FileExistsError:
                raise FileExistsError(
                    f"{path} already exists. Write to a new directory; a file "
                    f"of a shard's name is not overwritten."
                ) from None
            ours.append(path)
        results = _write_all(tasks(), processes, len(starts))
        present = sorted(set().union(*(result.atomic_numbers for result in results)))
        outside = sorted(set(present) - set(draft["atomic_numbers"]))
        if atomic_numbers is not None and outside:
            raise ValueError(
                f"the structures hold elements {outside} outside the table "
                f"{draft['atomic_numbers']}."
            )
        manifest = DatasetManifest.model_validate(
            draft
            | {
                "atomic_numbers": (
                    present if atomic_numbers is None else draft["atomic_numbers"]
                ),
                "label_counts": {
                    name: sum(result.label_counts[name] for result in results)
                    for name in property_names
                },
            }
        )
        staging = directory / f".{MANIFEST_NAME}.{uuid.uuid4().hex}.partial"
        handle = _create(staging)
        ours.append(staging)
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            file.write(manifest.model_dump_json(indent=2) + "\n")
        _publish(staging, directory / MANIFEST_NAME)
    except BaseException:
        # A directory holds a dataset only with its manifest; shards left
        # without one would be files nothing can open.
        for path in ours:
            path.unlink(missing_ok=True)
        raise
    # Gone already when the manifest was published by a rename.
    staging.unlink(missing_ok=True)
    return manifest
