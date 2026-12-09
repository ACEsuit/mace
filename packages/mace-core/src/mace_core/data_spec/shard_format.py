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

and one shard is a set of columns, each holding one field of every structure
in it, so a shard is a few dozen HDF5 objects whatever its length::

    /                       attrs: format, schema_version, absent_properties,
                            and neighbor_cutoff when lists are stored
    structures              compound [n]: weight, config_type (an index into
                            config_types), has_cell, has_pbc, pbc [3],
                            cell [3, 3] in Angstrom
    config_types            text [n_types], the distinct config types
    atom_offsets            int64 [n + 1]; structure i is atoms
                            atom_offsets[i] to atom_offsets[i + 1]
    atomic_numbers          the narrowest signed integer type [n_atoms_total]
    positions               float64 [n_atoms_total, 3], Angstrom
    properties/{name}       one group per declared property some structure
                            of the shard holds, keyed by convention name
        kind                uint8 [n]: 0 absent, 1 array, 2 scalar, 3 text
        weight              float64 [n], 0 where absent
        values              the numbers, laid out as the attr layout says:
                            "fixed" [n, *shape] when every value has one
                            shape, "per_atom" [n_atoms_total, *shape] when
                            each has one row per atom, and otherwise "ragged",
                            flat with offsets [n + 1], ndim [n] and
                            shapes [n, max_ndim]
        text                text [n], "" where the value is not text
    neighbors/              only in a shard written with a neighbour cutoff
        edge_offsets        int64 [n + 1]
        edge_index          int32 [2, n_edges_total], indices within the
                            structure
        unit_shifts         the narrowest signed integer type [n_edges_total, 3]

A shard is read through :class:`Shard`, which holds the offsets and the kind
columns in memory and reads one structure's rows of the rest.

**Absence is recorded, not spelled.** A missing value has kind 0, a missing
cell or pbc a false ``has_cell`` or ``has_pbc``, and a declared property no
structure of the shard holds is named in ``absent_properties``. No string
stands for absence, so a ``config_type`` of ``"None"`` stays a string.

**Every property value says what it holds.** Its kind is ``array``,
``scalar`` or ``text``, so an energy comes back a float, a stress an array
and a label a string. A property's numbers share one dtype per shard, the
common numpy type of the values written, so an integer label in a shard that
also holds a float one comes back a float.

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
    "Shard",
    "ShardEntry",
    "ShardNeighbors",
    "open_shard",
    "read_manifest",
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


#: The kind codes of a property column.
_ABSENT: Final = 0
_KIND_CODES: Final = {"array": 1, "scalar": 2, "text": 3}
_KIND_NAMES: Final = {code: name for name, code in _KIND_CODES.items()}

#: One row of the ``structures`` column.
_STRUCTURE_DTYPE: Final = np.dtype(
    [
        ("weight", np.float64),
        ("config_type", np.int32),
        ("has_cell", np.bool_),
        ("has_pbc", np.bool_),
        ("pbc", np.bool_, (3,)),
        ("cell", np.float64, (3, 3)),
    ]
)


def _property_kind(name: str, value: Any) -> str:
    if isinstance(value, str):
        return "text"
    if isinstance(value, numbers.Number | np.generic):
        return "scalar"
    return "array"


def _stored_value(name: str, value: Any) -> tuple[str, Any]:
    """``(kind, value)`` as a column stores it: text as ``str``, numbers as an
    array of a numeric dtype.

    Raises:
        ValueError: for a value that is neither text nor numbers, such as
            an integer too large for any numpy type.
    """
    kind = _property_kind(name, value)
    if kind == "text":
        return kind, str(value)
    array = np.asarray(value)
    if array.dtype.kind not in "biufc":
        raise ValueError(
            f"property {name!r} holds {type(value).__name__} values of dtype "
            f"{array.dtype}; a shard stores numbers, arrays of numbers and text."
        )
    return kind, array


def _string_list(values: Sequence[str]) -> np.ndarray:
    return np.array(list(values), dtype=h5py.string_dtype())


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


def _offsets(counts: Sequence[int]) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(counts, dtype=np.int64)]).astype(np.int64)


def _write_property(
    group: h5py.Group,
    entries: Sequence[tuple[str, Any] | None],
    weights: np.ndarray,
    atom_offsets: np.ndarray,
) -> None:
    """One property's column: its kinds, weights, numbers and text."""
    group["kind"] = np.array(
        [_ABSENT if entry is None else _KIND_CODES[entry[0]] for entry in entries],
        dtype=np.uint8,
    )
    group["weight"] = weights
    numeric = {
        index: entry[1]
        for index, entry in enumerate(entries)
        if entry is not None and entry[0] != "text"
    }
    if numeric:
        dtype = np.result_type(*(value.dtype for value in numeric.values()))
        shapes = {value.shape for value in numeric.values()}
        n_atoms = np.diff(atom_offsets)
        if len(shapes) == 1:
            (shape,) = shapes
            column = np.zeros((len(entries), *shape), dtype)
            for index, value in numeric.items():
                column[index] = value
            group.attrs["layout"] = "fixed"
        elif len({value.shape[1:] for value in numeric.values()}) == 1 and all(
            value.ndim >= 1 and value.shape[0] == n_atoms[index]
            for index, value in numeric.items()
        ):
            trailing = next(iter(numeric.values())).shape[1:]
            column = np.zeros((int(atom_offsets[-1]), *trailing), dtype)
            for index, value in numeric.items():
                column[atom_offsets[index] : atom_offsets[index + 1]] = value
            group.attrs["layout"] = "per_atom"
        else:
            sizes = [
                numeric[index].size if index in numeric else 0
                for index in range(len(entries))
            ]
            max_ndim = max(value.ndim for value in numeric.values())
            shape_rows = np.zeros((len(entries), max(max_ndim, 1)), np.int64)
            ndim = np.zeros(len(entries), np.uint8)
            for index, value in numeric.items():
                ndim[index] = value.ndim
                shape_rows[index, : value.ndim] = value.shape
            column = np.zeros(sum(sizes), dtype)
            starts = _offsets(sizes)
            for index, value in numeric.items():
                column[starts[index] : starts[index + 1]] = value.ravel()
            group["offsets"] = starts
            group["ndim"] = ndim
            group["shapes"] = shape_rows
            group.attrs["layout"] = "ragged"
        group["values"] = column
    if any(entry is not None and entry[0] == "text" for entry in entries):
        group["text"] = _string_list(
            [
                entry[1] if entry is not None and entry[0] == "text" else ""
                for entry in entries
            ]
        )


def _write_neighbors(group: h5py.Group, lists: Sequence[NeighborList]) -> None:
    group["edge_offsets"] = _offsets([nl.edge_index.shape[1] for nl in lists])
    group["edge_index"] = np.concatenate(
        [nl.edge_index for nl in lists], axis=1
    ).astype(np.int32)
    unit_shifts = np.concatenate([nl.unit_shifts for nl in lists]).reshape(-1, 3)
    group["unit_shifts"] = unit_shifts.astype(_narrowest_signed(unit_shifts))


def _require_offsets(name: str, offsets: np.ndarray, n: int, total: int) -> None:
    if (
        offsets.shape != (n + 1,)
        or offsets[0] != 0
        or offsets[-1] != total
        or np.any(np.diff(offsets) < 0)
    ):
        raise ValueError(f"{name} does not partition {total} rows among {n} structures")


@dataclass(frozen=True)
class _Column:
    """One property's column of an open shard: its kinds, read when the shard
    is opened, and handles on the rest."""

    kinds: np.ndarray
    weight: h5py.Dataset
    layout: str | None
    values: h5py.Dataset | None
    text: Any
    offsets: h5py.Dataset | None
    ndim: h5py.Dataset | None
    shapes: h5py.Dataset | None

    @classmethod
    def of(cls, name: str, group: h5py.Group) -> _Column:
        layout = group.attrs.get("layout")
        if layout is not None and layout not in ("fixed", "per_atom", "ragged"):
            raise ValueError(
                f"property {name!r} has layout {layout!r}; this reader knows "
                f"fixed, per_atom and ragged."
            )
        kinds = group["kind"][()]
        unknown = sorted(set(np.unique(kinds).tolist()) - {_ABSENT, *_KIND_NAMES})
        if unknown:
            raise ValueError(
                f"property {name!r} is stored as kinds {unknown}; this reader "
                f"knows {_KIND_NAMES}."
            )
        return cls(
            kinds=kinds,
            weight=group["weight"],
            layout=None if layout is None else str(layout),
            values=group.get("values"),
            text=group["text"].asstr() if "text" in group else None,
            offsets=group.get("offsets"),
            ndim=group.get("ndim"),
            shapes=group.get("shapes"),
        )


class Shard:
    """An open v2 shard, read one structure at a time.

    Holds the file and, read once when it is opened, the offsets and the kind
    columns: a few bytes per structure. Every other field is read as the rows
    of the one structure asked for.

    Args:
        handle: The shard file, open for reading. Closed by :meth:`close`.
        n_structures: How many structures the manifest says it holds.
        recorded_names: The names the dataset was written with, the
            manifest's key specification. Each is stored or listed absent.
        neighbor_cutoff: The cutoff the manifest says its lists were searched
            at, or ``None`` when it says the shard stores none.

    Raises:
        KeyError: if a column the layout requires is missing.
        ValueError: if it carries no v2 shard marker, a schema version this
            code does not read, another number of structures than the
            manifest's, offsets that do not partition their columns, lists
            searched at another cutoff than the manifest's, or a recorded
            property neither stored nor listed absent.
    """

    def __init__(
        self,
        handle: h5py.File,
        *,
        n_structures: int,
        recorded_names: frozenset[str],
        neighbor_cutoff: float | None,
    ) -> None:
        self._handle = handle
        marker = handle.attrs.get("format")
        if marker != SHARD_FORMAT or "structures" not in handle:
            raise ValueError(
                f"not a v2 shard: its format attribute is {marker!r}, not "
                f"{SHARD_FORMAT!r}, or it has no structures column"
            )
        problem = _version_problem(handle.attrs.get("schema_version"))
        if problem is not None:
            raise ValueError(f"the shard's {problem}")
        self._structures = handle["structures"]
        held = self._structures.shape[0]
        if held != n_structures:
            raise ValueError(
                f"it holds {held} structures and the manifest says {n_structures}"
            )
        self._atomic_numbers = handle["atomic_numbers"]
        self._positions = handle["positions"]
        self._atom_offsets = handle["atom_offsets"][()]
        _require_offsets(
            "atom_offsets", self._atom_offsets, held, self._atomic_numbers.shape[0]
        )
        if self._positions.shape != (self._atomic_numbers.shape[0], 3):
            raise ValueError(
                f"positions has shape {self._positions.shape} for "
                f"{self._atomic_numbers.shape[0]} atoms"
            )
        self._config_types = list(handle["config_types"].asstr()[()])

        properties = handle["properties"]
        listed_absent = set(handle.attrs["absent_properties"])
        missing = sorted(
            name
            for name in recorded_names
            if name not in properties and name not in listed_absent
        )
        if missing:
            raise ValueError(
                f"properties {missing} are neither stored nor listed as absent"
            )
        self._columns = {
            name: _Column.of(name, group) for name, group in properties.items()
        }

        # A list searched at a smaller cutoff lacks every pair between the two,
        # so one labelled with the manifest's cutoff alone could be wrong.
        searched = handle.attrs.get("neighbor_cutoff")
        self._edge_offsets = None
        if neighbor_cutoff is not None:
            if searched != neighbor_cutoff:
                raise ValueError(
                    f"its neighbour lists were searched at {searched!r} A and the "
                    f"manifest says {neighbor_cutoff} A"
                )
            neighbors = handle["neighbors"]
            self._edge_index = neighbors["edge_index"]
            self._unit_shifts = neighbors["unit_shifts"]
            self._edge_offsets = neighbors["edge_offsets"][()]
            _require_offsets(
                "edge_offsets",
                self._edge_offsets,
                held,
                neighbors["edge_index"].shape[-1],
            )

    def close(self) -> None:
        """Close the file."""
        self._handle.close()

    def _property(self, name: str, local: int) -> tuple[Any, float]:
        """``(value, weight)`` of ``name`` for structure ``local``."""
        column = self._columns[name]
        kind = column.kinds[local]
        if kind == _ABSENT:
            return None, 0.0
        weight = float(column.weight[local])
        if kind == _KIND_CODES["text"]:
            if column.text is None:
                raise ValueError(f"property {name!r} holds text and has no text column")
            return column.text[local], weight
        values = column.values
        if values is None:
            raise ValueError(f"property {name!r} holds numbers and has no values")
        if column.layout == "fixed":
            value = values[local]
        elif column.layout == "per_atom":
            value = values[self._atom_offsets[local] : self._atom_offsets[local + 1]]
        else:
            if column.offsets is None or column.ndim is None or column.shapes is None:
                raise ValueError(
                    f"property {name!r} is ragged and lacks its offsets, ndim or shapes"
                )
            start, stop = column.offsets[local : local + 2]
            shape = column.shapes[local, : column.ndim[local]]
            value = values[start:stop].reshape(shape)
        if kind == _KIND_CODES["scalar"]:
            return np.asarray(value).item(), weight
        return np.asarray(value), weight

    def configuration(
        self,
        local: int,
        *,
        property_names: Sequence[str],
        head: str = DEFAULT_HEAD,
    ) -> Configuration:
        """Structure ``local`` of the shard, resolved against the declared names.

        Args:
            local: Its index within the shard.
            property_names: The convention names the reader declares. A name
                the shard holds no value for is ``None`` with weight ``0.0``,
                as for a key missing from a file; a name it holds and the
                reader does not declare is left out.
            head: The head the structure trains.

        Raises:
            ValueError: if a property names a kind or a layout this version
                does not know, or a value breaks a rule of
                :class:`Configuration`.
        """
        properties: dict[str, Any] = {}
        property_weights: dict[str, float] = {}
        for name in property_names:
            if name in self._columns:
                properties[name], property_weights[name] = self._property(name, local)
            else:
                properties[name], property_weights[name] = None, 0.0
        start, stop = self._atom_offsets[local], self._atom_offsets[local + 1]
        row = self._structures[local]
        return Configuration(
            atomic_numbers=self._atomic_numbers[start:stop].astype(np.int64),
            positions=self._positions[start:stop],
            properties=properties,
            property_weights=property_weights,
            cell=np.array(row["cell"]) if row["has_cell"] else None,
            pbc=periodicity(row["pbc"]) if row["has_pbc"] else None,
            weight=float(row["weight"]),
            config_type=self._config_types[int(row["config_type"])],
            head=head,
        )

    def neighbors(self, local: int, cutoff: float) -> NeighborList | None:
        """The neighbour list of structure ``local``, as a search returns it,
        or ``None`` when the shard stores none.

        The stored arrays are checked as a searched list is (shapes, integer
        dtypes, indices inside the structure, no image along an aperiodic
        axis) before they are widened to int64, and ``shifts`` are computed as
        ``unit_shifts @ cell`` in float64 from the structure's parsed cell.

        Args:
            local: Its index within the shard.
            cutoff: The cutoff the manifest records for the shard, in Angstrom.

        Raises:
            ValueError: if the stored list fails a check.
        """
        if self._edge_offsets is None:
            return None
        start, stop = self._edge_offsets[local], self._edge_offsets[local + 1]
        row = self._structures[local]
        pbc = periodicity(row["pbc"] if row["has_pbc"] else None)
        edge_index, unit_shifts = checked_edges(
            self._edge_index[:, start:stop],
            self._unit_shifts[start:stop],
            int(self._atom_offsets[local + 1] - self._atom_offsets[local]),
            pbc,
            origin="the stored neighbour list",
        )
        return NeighborList.from_edges(
            edge_index,
            unit_shifts,
            pbc=pbc,
            cell=np.array(row["cell"]) if row["has_cell"] else None,
            cutoff=cutoff,
        )


def open_shard(
    path: str | os.PathLike[str],
    *,
    n_structures: int,
    recorded_names: frozenset[str],
    neighbors: ShardNeighbors | None = None,
) -> Shard:
    """A shard opened read-only, checked against what the manifest says of it.

    Args:
        path: The shard file.
        n_structures: How many structures the manifest says it holds.
        recorded_names: The property names of the manifest's key
            specification.
        neighbors: How the manifest says its stored lists were searched, if it
            says they were.

    Raises:
        OSError: if it is not a readable HDF5 file.
        KeyError: if a column the layout requires is missing.
        ValueError: as :class:`Shard`.
    """
    handle = h5py.File(path, "r")
    try:
        return Shard(
            handle,
            n_structures=n_structures,
            recorded_names=recorded_names,
            neighbor_cutoff=None if neighbors is None else neighbors.cutoff,
        )
    except BaseException:
        handle.close()
        raise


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
    n = len(task.configurations)
    counts = dict.fromkeys(task.property_names, 0)
    entries: dict[str, list[tuple[str, Any] | None]] = {
        name: [] for name in task.property_names
    }
    weights = {name: np.zeros(n) for name in task.property_names}
    structures = np.zeros(n, _STRUCTURE_DTYPE)
    config_types: dict[str, int] = {}
    lists: list[NeighborList] = []
    for local, configuration in enumerate(task.configurations):
        try:
            for name in task.property_names:
                if not configuration.is_labelled(name):
                    entries[name].append(None)
                    continue
                counts[name] += 1
                entries[name].append(
                    _stored_value(name, configuration.properties[name])
                )
                # A label without a weight in the structure weighs 1, as a
                # parse gives it one when the file names none.
                weights[name][local] = float(
                    configuration.property_weights.get(name, 1.0)
                )
            if search is not None and task.neighbor_cutoff is not None:
                lists.append(
                    get_neighborhood(
                        configuration.positions,
                        task.neighbor_cutoff,
                        pbc=configuration.pbc,
                        cell=configuration.cell,
                        backend=search,
                    )
                )
        except ValueError as error:
            raise ValueError(f"structure {task.start + local}: {error}") from error
        row = structures[local]
        row["weight"] = float(configuration.weight)
        row["config_type"] = config_types.setdefault(
            str(configuration.config_type), len(config_types)
        )
        row["has_cell"] = configuration.cell is not None
        if configuration.cell is not None:
            row["cell"] = np.asarray(configuration.cell, dtype=np.float64)
        row["has_pbc"] = configuration.pbc is not None
        if configuration.pbc is not None:
            row["pbc"] = np.asarray(configuration.pbc, dtype=bool)

    atom_offsets = _offsets([len(c.atomic_numbers) for c in task.configurations])
    atomic_numbers = np.concatenate(
        [np.asarray(c.atomic_numbers) for c in task.configurations]
    ).astype(np.int64)
    # The file is the empty one write_shards created for this shard.
    with h5py.File(task.path, "w") as shard:
        shard.attrs["format"] = SHARD_FORMAT
        shard.attrs["schema_version"] = SCHEMA_VERSION
        shard["structures"] = structures
        shard["config_types"] = _string_list(list(config_types))
        shard["atom_offsets"] = atom_offsets
        shard["atomic_numbers"] = atomic_numbers.astype(
            _narrowest_signed(atomic_numbers)
        )
        shard["positions"] = np.concatenate(
            [np.asarray(c.positions, dtype=np.float64) for c in task.configurations]
        ).reshape(-1, 3)
        properties = shard.create_group("properties")
        absent = []
        for name in task.property_names:
            if not counts[name]:
                absent.append(name)
                continue
            _write_property(
                properties.create_group(name),
                entries[name],
                weights[name],
                atom_offsets,
            )
        shard.attrs["absent_properties"] = _string_list(absent)
        if task.neighbor_cutoff is not None:
            shard.attrs["neighbor_cutoff"] = float(task.neighbor_cutoff)
            _write_neighbors(shard.create_group("neighbors"), lists)
    return _ShardResult(
        label_counts=counts, atomic_numbers=frozenset(int(z) for z in atomic_numbers)
    )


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
