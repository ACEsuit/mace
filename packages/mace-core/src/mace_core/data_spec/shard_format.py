"""The v2 shard format: HDF5 files of configurations and a JSON manifest.

This module is the format, written down once: where each field of a
:class:`~mace_core.data.configuration.Configuration` lives inside a shard, how
a missing value and a piece of text are told apart from an array, and what the
manifest beside the shards holds.
:func:`~mace_core.data_spec.shard_writer.write_shards` writes it and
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
        values              the numbers, sized as the attr sizing says:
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

A shard is read through :class:`Shard`, which checks every column when it is
opened, holds the offsets, kinds and weights in memory and reads one
structure's rows of the rest.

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
another. Every shard of a dataset stores them or none does, searched at the
dataset's cutoff, and the manifest names the backend that searched them in
``stored_neighbors_backend``, or ``null``. The shard records the cutoff too,
and a shard put under a manifest that names another is refused. ``shifts`` are
not stored: they are ``unit_shifts @ cell`` of the parsed cell.
"""

from __future__ import annotations

import numbers
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Final, cast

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
from mace_core.data.backend import DataBackendError
from mace_core.data.configuration import DEFAULT_HEAD, Configuration
from mace_core.data.keys import KeySpecification
from mace_core.data.statistics import DatasetStatistics
from mace_core.metadata import schema_version_problem
from mace_core.neighbors import NeighborList, periodicity
from mace_core.quantities import AtomicNumberKey, Cutoff, ElementTable

__all__ = [
    "MANIFEST_NAME",
    "SCHEMA_VERSION",
    "SHARD_FORMAT",
    "DatasetManifest",
    "ReadOptions",
    "Shard",
    "ShardEntry",
    "open_shard",
    "read_manifest",
    "write_shard_file",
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


def _version_problem(version: object, record: str) -> str | None:
    """Why this code does not read ``record`` at ``version``, or ``None``."""
    return schema_version_problem(
        version,
        writes=SCHEMA_VERSION,
        record=record,
        rebuild="prepare the dataset again with this mace-core",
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


class ShardEntry(ConfigSection):
    """One shard file of the dataset.

    Args:
        name: The file name, inside the dataset directory.
        n_structures: How many structures it holds.
    """

    name: Annotated[str, Field(min_length=1)]
    n_structures: PositiveInt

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
        atomic_numbers: The dataset's element table.
        cutoff: The cutoff the dataset was prepared for, in Angstrom, or
            ``None`` when it was prepared for none. The statistics were
            counted and any stored neighbour list searched at it.
        stored_neighbors_backend: The registered name of the backend that
            searched the neighbour lists every shard stores, or ``None`` when
            the shards store none.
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
    atomic_numbers: ElementTable
    cutoff: Cutoff | None = None
    stored_neighbors_backend: Annotated[str, Field(min_length=1)] | None = None
    statistics: DatasetStatistics | None = None
    label_counts: dict[str, NonNegativeInt]
    isolated_atom_energies: dict[AtomicNumberKey, FiniteFloat] = Field(
        default_factory=dict
    )
    read_options: ReadOptions = Field(default_factory=ReadOptions)

    @model_validator(mode="before")
    @classmethod
    def _reads_a_schema_version_it_knows(cls, data: Any) -> Any:
        # Before the fields: a manifest from a newer release may hold fields
        # this code does not know, and its version is the error worth
        # reporting. A manifest built in code without one is being written.
        if isinstance(data, dict) and "schema_version" in data:
            problem = _version_problem(data["schema_version"], "the manifest")
            if problem is not None:
                raise ValueError(problem)
            data = {**data, "schema_version": SCHEMA_VERSION}
        return data

    @field_validator("key_spec")
    @classmethod
    def _names_a_shard_can_store(cls, key_spec: KeySpecification) -> KeySpecification:
        # HDF5 reads a name as a path: a "/" would store the property inside
        # another one's group, and "." names the group that holds them all.
        unstorable = sorted(
            name for name in key_spec.property_names() if "/" in name or name == "."
        )
        if unstorable:
            raise ValueError(
                f"properties {unstorable} cannot be stored in a shard: HDF5 reads "
                f"a name as a path, where '/' separates groups and '.' is the "
                f"group itself. Rename them."
            )
        return key_spec

    @field_validator("key_spec")
    @classmethod
    def _its_own_copy(cls, key_spec: KeySpecification) -> KeySpecification:
        # A specification is mutable, so the manifest does not share the one
        # the dataset was written with.
        return key_spec.copy()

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
        if self.stored_neighbors_backend is not None and self.cutoff is None:
            raise ValueError(
                "the shards store neighbour lists and the dataset records no "
                "cutoff they were searched at."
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


def _property_kind(value: Any) -> str:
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
    kind = _property_kind(value)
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
            group.attrs["sizing"] = "fixed"
        elif len({value.shape[1:] for value in numeric.values()}) == 1 and all(
            value.ndim >= 1 and value.shape[0] == n_atoms[index]
            for index, value in numeric.items()
        ):
            trailing = next(iter(numeric.values())).shape[1:]
            column = np.zeros((int(atom_offsets[-1]), *trailing), dtype)
            for index, value in numeric.items():
                column[atom_offsets[index] : atom_offsets[index + 1]] = value
            group.attrs["sizing"] = "per_atom"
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
            group.attrs["sizing"] = "ragged"
        group["values"] = column
    if any(entry is not None and entry[0] == "text" for entry in entries):
        group["text"] = _string_list(
            [
                entry[1] if entry is not None and entry[0] == "text" else ""
                for entry in entries
            ]
        )


def _write_neighbors(group: h5py.Group, lists: Sequence[NeighborList]) -> None:
    group["edge_offsets"] = _offsets([edges.edge_index.shape[1] for edges in lists])
    group["edge_index"] = np.concatenate(
        [edges.edge_index for edges in lists], axis=1
    ).astype(np.int32)
    unit_shifts = np.concatenate([edges.unit_shifts for edges in lists]).reshape(-1, 3)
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
    """One property's column of an open shard. Everything but the values and
    the text is read when the shard is opened: a few bytes per structure."""

    kinds: np.ndarray
    weights: np.ndarray
    sizing: str | None
    values: h5py.Dataset | None
    text: Any
    #: Ragged only: where each structure's numbers start in ``values``, and
    #: the shape they are read back in.
    offsets: np.ndarray | None
    ndim: np.ndarray | None
    shapes: np.ndarray | None

    @classmethod
    def of(
        cls, name: str, group: h5py.Group, n_structures: int, n_atoms: int
    ) -> _Column:
        """The column of property ``name``, checked against a shard of
        ``n_structures`` structures and ``n_atoms`` atoms.

        Raises:
            ValueError: naming the property, for a sizing or a kind this
                reader does not know, a kind whose column is missing, a column
                of the wrong length, or ragged offsets and shapes that do not
                describe the values.
        """
        sizing = group.attrs.get("sizing")
        if sizing is not None and sizing not in ("fixed", "per_atom", "ragged"):
            raise ValueError(
                f"property {name!r} has sizing {sizing!r}; this reader knows "
                f"fixed, per_atom and ragged."
            )
        kinds = group["kind"][()]
        unknown = sorted(set(np.unique(kinds).tolist()) - {_ABSENT, *_KIND_NAMES})
        if unknown:
            raise ValueError(
                f"property {name!r} is stored as kinds {unknown}; this reader "
                f"knows {_KIND_NAMES}."
            )
        ragged = sizing == "ragged"
        column = cls(
            kinds=kinds,
            weights=group["weight"][()],
            sizing=None if sizing is None else str(sizing),
            values=group.get("values"),
            text=group["text"].asstr() if "text" in group else None,
            offsets=group["offsets"][()] if ragged and "offsets" in group else None,
            ndim=group["ndim"][()] if ragged and "ndim" in group else None,
            shapes=group["shapes"][()] if ragged and "shapes" in group else None,
        )
        column._check(name, n_structures, n_atoms)
        return column

    def _check(self, name: str, n_structures: int, n_atoms: int) -> None:
        if np.any(self.kinds == _KIND_CODES["text"]) and self.text is None:
            raise ValueError(f"property {name!r} holds text and has no text column")
        numeric = (self.kinds == _KIND_CODES["array"]) | (
            self.kinds == _KIND_CODES["scalar"]
        )
        if np.any(numeric) and self.values is None:
            raise ValueError(f"property {name!r} holds numbers and has no values")
        rows = {"kind": len(self.kinds), "weight": len(self.weights)}
        for field in ("text", "ndim", "shapes"):
            column = getattr(self, field)
            if column is not None:
                rows[field] = len(column)
        if self.values is not None and self.sizing == "fixed":
            rows["values"] = self.values.shape[0]
        wrong = {field: n for field, n in rows.items() if n != n_structures}
        if wrong:
            raise ValueError(
                f"property {name!r} has columns {wrong} rows long in a shard of "
                f"{n_structures} structures"
            )
        if self.values is None:
            return
        if self.sizing is None:
            raise ValueError(f"property {name!r} holds values and no sizing")
        if self.sizing == "per_atom" and self.values.shape[0] != n_atoms:
            raise ValueError(
                f"property {name!r} is per atom and holds {self.values.shape[0]} "
                f"rows for {n_atoms} atoms"
            )
        if self.sizing == "ragged":
            if self.offsets is None or self.ndim is None or self.shapes is None:
                raise ValueError(
                    f"property {name!r} is ragged and lacks its offsets, ndim or shapes"
                )
            _require_offsets(
                f"the offsets of property {name!r}",
                self.offsets,
                n_structures,
                self.values.shape[0],
            )
            dims = np.arange(self.shapes.shape[1])
            if np.any(self.ndim > len(dims)):
                raise ValueError(
                    f"property {name!r} has an ndim above its {len(dims)} shape columns"
                )
            used = dims[None, :] < self.ndim[:, None]
            sizes = np.where(used, self.shapes, 1).prod(axis=1)
            if np.any((sizes != np.diff(self.offsets)) & numeric):
                raise ValueError(
                    f"the shapes of property {name!r} do not match its offsets"
                )

    def numbers(self, local: int, atom_offsets: np.ndarray) -> np.ndarray:
        """The numbers of structure ``local``, which holds a numeric kind."""
        # The open checked that a numeric kind has values, and a ragged
        # column its offsets, ndim and shapes.
        values = cast("h5py.Dataset", self.values)
        if self.sizing == "fixed":
            return values[local]
        if self.sizing == "per_atom":
            return values[atom_offsets[local] : atom_offsets[local + 1]]
        offsets, ndim, shapes = cast(
            "tuple[np.ndarray, np.ndarray, np.ndarray]",
            (self.offsets, self.ndim, self.shapes),
        )
        start, stop = offsets[local], offsets[local + 1]
        return values[start:stop].reshape(shapes[local, : ndim[local]])


class Shard:
    """An open v2 shard, read one structure at a time.

    Holds the file and, read once when it is opened, the offsets, the kinds
    and the weights of every column: a few bytes per structure. The rest is
    read as the rows of the one structure asked for.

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
            manifest's, offsets that do not partition their columns, a column
            of another length than its offsets or structures, a kind whose
            column is missing, a config type index outside its table, lists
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
        problem = _version_problem(handle.attrs.get("schema_version"), "the shard")
        if problem is not None:
            raise ValueError(problem)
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
        indices = self._structures["config_type"]
        outside = (indices < 0) | (indices >= len(self._config_types))
        if np.any(outside):
            index = int(np.argmax(outside))
            raise ValueError(
                f"structure {index} has config_type index {indices[index]}, "
                f"outside the shard's {len(self._config_types)} config types"
            )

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
            name: _Column.of(name, group, held, self._atomic_numbers.shape[0])
            for name, group in properties.items()
        }

        # A list searched at a smaller cutoff lacks every pair between the two,
        # so one labelled with the manifest's cutoff alone could be wrong.
        searched = handle.attrs.get("neighbor_cutoff")
        self._neighbor_cutoff = neighbor_cutoff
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
            n_edges = self._edge_index.shape[-1]
            _require_offsets("edge_offsets", self._edge_offsets, held, n_edges)
            for field, shape in (
                ("edge_index", (2, n_edges)),
                ("unit_shifts", (n_edges, 3)),
            ):
                if neighbors[field].shape != shape:
                    raise ValueError(
                        f"{field} has shape {neighbors[field].shape} for "
                        f"{n_edges} edges; expected {shape}"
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
        weight = float(column.weights[local])
        if kind == _KIND_CODES["text"]:
            return column.text[local], weight
        value = column.numbers(local, self._atom_offsets)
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
            ValueError: if a value breaks a rule of :class:`Configuration`.
        """
        return self._configuration(local, self._structures[local], property_names, head)

    def configuration_with_neighbors(
        self,
        local: int,
        *,
        property_names: Sequence[str],
        head: str = DEFAULT_HEAD,
    ) -> tuple[Configuration, NeighborList | None]:
        """Structure ``local`` as :meth:`configuration` reads it, and the
        neighbour list the shard stores for it, or ``None`` when it stores
        none.

        The list is decoded against the structure just read: its periodicity,
        its cell and its atom count. The stored arrays are checked as a
        searched list is (shapes, integer dtypes, indices inside the
        structure, no image along an aperiodic axis) before they are widened
        to int64, and ``shifts`` are computed as ``unit_shifts @ cell`` in
        float64.

        Raises:
            ValueError: if a value breaks a rule of :class:`Configuration`, or
                the stored list fails a check.
        """
        configuration = self._configuration(
            local, self._structures[local], property_names, head
        )
        if self._edge_offsets is None or self._neighbor_cutoff is None:
            return configuration, None
        start, stop = self._edge_offsets[local], self._edge_offsets[local + 1]
        return configuration, NeighborList.from_edges(
            self._edge_index[:, start:stop],
            self._unit_shifts[start:stop],
            n_atoms=len(configuration),
            pbc=periodicity(configuration.pbc),
            cell=configuration.cell,
            cutoff=self._neighbor_cutoff,
            origin="the stored neighbour list",
        )

    def _configuration(
        self,
        local: int,
        row: np.void,
        property_names: Sequence[str],
        head: str,
    ) -> Configuration:
        properties: dict[str, Any] = {}
        property_weights: dict[str, float] = {}
        for name in property_names:
            if name in self._columns:
                properties[name], property_weights[name] = self._property(name, local)
            else:
                properties[name], property_weights[name] = None, 0.0
        start, stop = self._atom_offsets[local], self._atom_offsets[local + 1]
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


def open_shard(
    path: str | os.PathLike[str],
    *,
    n_structures: int,
    recorded_names: frozenset[str],
    neighbor_cutoff: float | None = None,
) -> Shard:
    """A shard opened read-only, checked against what the manifest says of it.

    Args:
        path: The shard file.
        n_structures: How many structures the manifest says it holds.
        recorded_names: The property names of the manifest's key
            specification.
        neighbor_cutoff: The cutoff the manifest says the stored lists were
            searched at, or ``None`` when it says the shard stores none.

    Raises:
        OSError: if it is not a readable HDF5 file.
        KeyError: if a column the layout requires is missing.
        ValueError: as :class:`Shard`, or if a column is an HDF5 group.
    """
    # A shard is never written once its dataset is complete, and HDF5's file
    # locking fails on some parallel filesystems.
    handle = h5py.File(path, "r", locking=False)
    try:
        return Shard(
            handle,
            n_structures=n_structures,
            recorded_names=recorded_names,
            neighbor_cutoff=neighbor_cutoff,
        )
    except TypeError as error:
        handle.close()
        # What h5py raises when a column is a group, not a dataset.
        raise ValueError(f"a column is not a dataset: {error}") from error
    except BaseException:
        handle.close()
        raise


def write_shard_file(
    path: Path,
    configurations: Sequence[Configuration],
    *,
    property_names: Sequence[str],
    first_index: int = 0,
    neighbor_cutoff: float | None = None,
    neighbor_lists: Sequence[NeighborList] | None = None,
) -> dict[str, int]:
    """Write ``configurations`` as one shard at ``path``.

    Args:
        path: The shard file, created or truncated.
        configurations: The structures, in order. Each declares every name of
            ``property_names``.
        property_names: The properties stored, the key specification's.
        first_index: The dataset index of the first structure, which errors
            name.
        neighbor_cutoff: The cutoff ``neighbor_lists`` were searched at, in
            Angstrom; ``None`` stores no lists.
        neighbor_lists: One list per structure, searched at
            ``neighbor_cutoff``.

    Returns:
        Per name of ``property_names``, how many structures hold a value.

    Raises:
        ValueError: naming the structure, for a property it does not declare
            or a value a shard cannot store; or for lists given without a
            cutoff, or not one per structure.
    """
    if (neighbor_cutoff is None) != (neighbor_lists is None) or (
        neighbor_lists is not None and len(neighbor_lists) != len(configurations)
    ):
        raise ValueError(
            "neighbour lists are stored one per structure, with the cutoff they "
            "were searched at."
        )
    n_structures = len(configurations)
    counts = dict.fromkeys(property_names, 0)
    entries: dict[str, list[tuple[str, Any] | None]] = {
        name: [] for name in property_names
    }
    weights = {name: np.zeros(n_structures) for name in property_names}
    structures = np.zeros(n_structures, _STRUCTURE_DTYPE)
    config_types: dict[str, int] = {}
    for local, configuration in enumerate(configurations):
        try:
            for name in property_names:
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
        except ValueError as error:
            raise ValueError(f"structure {first_index + local}: {error}") from error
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

    atom_offsets = _offsets([len(c.atomic_numbers) for c in configurations])
    atomic_numbers = np.concatenate(
        [np.asarray(c.atomic_numbers) for c in configurations]
    ).astype(np.int64)
    with h5py.File(path, "w") as shard:
        shard.attrs["format"] = SHARD_FORMAT
        shard.attrs["schema_version"] = SCHEMA_VERSION
        shard["structures"] = structures
        shard["config_types"] = _string_list(list(config_types))
        shard["atom_offsets"] = atom_offsets
        shard["atomic_numbers"] = atomic_numbers.astype(
            _narrowest_signed(atomic_numbers)
        )
        shard["positions"] = np.concatenate(
            [np.asarray(c.positions, dtype=np.float64) for c in configurations]
        ).reshape(-1, 3)
        properties = shard.create_group("properties")
        absent = []
        for name in property_names:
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
        if neighbor_cutoff is not None and neighbor_lists is not None:
            shard.attrs["neighbor_cutoff"] = float(neighbor_cutoff)
            _write_neighbors(shard.create_group("neighbors"), neighbor_lists)
    return counts
