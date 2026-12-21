"""The one interface the data pipeline reads datasets through.

A dataset backend turns a source (a file, a directory of shards, a database)
into a sized, indexable sequence of
:class:`~mace_core.data.configuration.Configuration`. It never builds graphs:
neighbour search, collation and padding happen once, above every backend, so
the same backend feeds every framework.

**Random access and an exact length are the whole contract.** They are what a
map-style loader, a seeded train/validation split and a distributed sampler
need. Which rank reads which index is the sampler's business; a backend never
knows about ranks.

**A read that fails raises.** A backend never hands back ``None`` or a
placeholder for a structure it could not read: :class:`DataBackendError`
names the source and, when the failure is one structure's, its index.

**A capability some formats have and others lack is a protocol of its own**,
checked with ``isinstance``, so adding one never changes :class:`DataBackend`.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Annotated, Protocol, runtime_checkable

from pydantic import Field

from mace_core.config.base import ConfigSection, NonNegativeFiniteFloat
from mace_core.data.configuration import DEFAULT_HEAD, Configuration
from mace_core.data.keys import KeySpecification
from mace_core.neighbors import NeighborList

__all__ = [
    "DEFAULT_READ_OPTIONS",
    "REQUIRED_LABELS",
    "DataBackend",
    "DataBackendError",
    "ReadOptions",
    "StoredNeighbors",
    "required_labels",
]

#: The labels ``require_labels`` asks for, any one of which makes a structure
#: labelled, among those the key specification declares.
REQUIRED_LABELS = ("energy", "forces", "dipole")


class ReadOptions(ConfigSection):
    """The options that act where a source's structures are parsed.

    A format that stores structures already parsed applied them when it was
    written and records them in its manifest. It opens with those options or
    the defaults, and refuses any other.

    Attributes:
        config_type_weights: A weight per ``config_type``, multiplying the
            structure weight of every structure of that type. A type not
            listed weighs 1.0. A weight of zero zeroes the loss terms of the
            type's structures; they still count in the mean, as in legacy,
            and still enter the E0 fit and the dataset statistics.
        keep_isolated_atoms: Keep the single-atom structures labelled
            ``IsolatedAtom`` among the structures. Left False, they are left
            out of them.
    """

    config_type_weights: dict[
        Annotated[str, Field(min_length=1)], NonNegativeFiniteFloat
    ] = Field(default_factory=dict)
    keep_isolated_atoms: bool = False


#: The read options a dataset is opened with when none are given.
DEFAULT_READ_OPTIONS = ReadOptions()


class DataBackendError(ValueError):
    """A dataset could not be opened, or one of its structures read.

    Args:
        source: The source as the backend was given it.
        index: The structure that failed, or ``None`` when the source as a
            whole did.
        reason: What went wrong and, where there is one, the fix.

    It pickles with its three fields, so it reaches another process whole.
    Built from a message alone, as a loader re-raises a worker's exception, it
    reads as that message.
    """

    def __init__(self, source: str, index: int | None = None, reason: str = "") -> None:
        self.source = source
        self.index = index
        self.reason = reason
        if index is None and not reason:
            super().__init__(source)
            return
        where = f"{source!r}" if index is None else f"structure {index} of {source!r}"
        super().__init__(f"{where}: {reason}" if reason else where)

    def __reduce__(self) -> tuple[type[DataBackendError], tuple[str, int | None, str]]:
        return type(self), (self.source, self.index, self.reason)


def required_labels(key_spec: KeySpecification, source: str) -> dict[str, str]:
    """The labels ``require_labels`` looks for, each with the key it is read
    from: those of :data:`REQUIRED_LABELS` that ``key_spec`` declares.

    Raises:
        DataBackendError: naming ``source``, if ``key_spec`` declares none of
            them, so no structure could show the dataset labelled.
    """
    keys = {**key_spec.atom_keys, **key_spec.graph_keys}
    labels = {name: keys[name] for name in REQUIRED_LABELS if name in keys}
    if not labels:
        raise DataBackendError(
            source,
            reason=(
                f"the key specification declares none of {list(REQUIRED_LABELS)}, "
                f"so require_labels has no label to look for. Declare one, or "
                f"pass require_labels=False."
            ),
        )
    return labels


@runtime_checkable
class DataBackend(Protocol):
    """A dataset as a sized, indexable sequence of configurations.

    A backend is picklable, so a loader worker or another rank can receive
    it: a backend holding an open file handle drops it in ``__getstate__`` and
    reopens it on the next read. What it pickles stays small whatever the
    dataset's length, since every worker receives a copy: an index of a
    hundred million rows is a ``range`` or an array, not a list.

    The head is not read from the source. Every structure a backend yields
    carries the ``head`` its :meth:`open` was given, so one opened backend
    serves one head.
    """

    #: The source the backend was opened on, as given. Errors name it.
    source: str

    @classmethod
    def sniff(cls, source: str) -> bool:
        """Whether ``source`` is in this backend's format.

        Cheap: a suffix or a few magic bytes, never a parse. ``format="auto"``
        calls the ``sniff`` of every registered backend and requires exactly
        one to answer ``True``.
        """
        ...

    @classmethod
    def open(
        cls,
        source: str,
        *,
        key_spec: KeySpecification,
        head: str = DEFAULT_HEAD,
        read_options: ReadOptions = DEFAULT_READ_OPTIONS,
        require_labels: bool = True,
    ) -> DataBackend:
        """Open ``source``, resolving file keys to convention names.

        Args:
            source: Whatever the format reads from: a file, a directory.
            key_spec: Which file key each convention name is read from. A
                format that stores configurations already parsed read them
                with the keys it was written with, and refuses, for every
                property, a key other than that one and the default one.
            head: The head every structure of this dataset trains.
            read_options: The options that act where structures are parsed.
                A format that stores configurations already parsed refuses
                any but the defaults and the ones it was written with.
            require_labels: Refuse a dataset in which no structure it yields
                carries one of :data:`REQUIRED_LABELS`; isolated-atom
                references taken out of it do not count. ``False`` reads an
                unlabelled dataset, such as structures to evaluate.

        Raises:
            DataBackendError: if the source cannot be read, yields no
                labelled structure while ``require_labels`` is set, or refuses
                an option.
        """
        ...

    def __len__(self) -> int:
        """The exact number of structures, known without reading them."""
        ...

    def __getitem__(self, index: int) -> Configuration:
        """The structure at ``index``, ``0 <= index < len(self)``.

        Raises:
            DataBackendError: with the index, for an index out of range or a
                structure that cannot be read.
        """
        ...

    def __iter__(self) -> Iterator[Configuration]:
        """Every structure, in order, as ``iter_range()`` yields them.

        Declared rather than left to Python's fallback through
        :meth:`__getitem__`, which stops only on an ``IndexError`` and would
        read past the end into a :class:`DataBackendError`.
        """
        ...

    def iter_range(
        self, start: int = 0, stop: int | None = None, step: int = 1
    ) -> Iterator[Configuration]:
        """The structures at ``range(start, stop, step)``, in that order.

        ``stop=None`` is the length and ``step`` is positive. Every index is
        in range, as for :meth:`__getitem__`. A format stored in shards reads them in
        sequence here instead of seeking per structure.
        """
        ...

    def isolated_atom_energies(self) -> dict[int, float]:
        """``{atomic number: energy in eV}`` from the isolated-atom references.

        Empty when the source has none. A conflict between two references of
        one element was already refused when the source was opened.
        """
        ...


@runtime_checkable
class StoredNeighbors(Protocol):
    """A backend whose dataset may store a neighbour list per structure.

    Asked for with ``isinstance``, once, where a run decides to read stored
    lists instead of searching. A backend never searches and never
    substitutes a list.
    """

    def read_with_neighbors(
        self, index: int
    ) -> tuple[Configuration, NeighborList | None]:
        """The structure at ``index`` and the list stored for it, read together.

        The configuration is the one :meth:`DataBackend.__getitem__` returns,
        whether a list is stored or not. The list is ``None`` when the dataset
        stores none; its ``cutoff`` is the one it was searched at, and its
        ``shifts`` are measured in the structure's own cell.

        Raises:
            DataBackendError: with the index, as :meth:`DataBackend.__getitem__`.
        """
        ...
