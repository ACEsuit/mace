"""The neighbour list of one structure: its edge set, recorded with its cutoff.

:func:`get_neighborhood` is a pure function. It copies what it needs and never
writes into its arguments, so a caller has nothing to protect with a copy of
its own.

The pinned semantics, each one a property the all-pairs backend states
directly:

* the list is **full and directed**: an edge ``i -> j`` with distance
  ``< cutoff`` (strict) appears once per direction. The comparison is on
  float64 squared lengths, ``|r|^2 < cutoff^2``, as matscipy makes it;
* the only pair removed is the **zero-shift self pair**, ``i == j`` with
  ``unit_shifts == 0``. A periodic image of an atom is a real neighbour, so a
  single atom in a cell smaller than the cutoff has edges, all to itself;
* a structure with **no edges** is legal and returns empty arrays;
* ``pbc=None`` means no axis is periodic, a missing cell is the zero cell, and
  a periodic axis with an all-zero lattice vector is refused;
* images exist only along periodic axes, so every unit shift is zero along an
  aperiodic one, and ``shifts`` are measured in the cell the graph carries,
  :func:`~mace_core.neighbors.geometry.graph_cell`. The box a backend searches
  in is its own and never comes back.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np

from mace_core.neighbors.backends import BatchedNeighborListBackend, NeighborListBackend
from mace_core.neighbors.geometry import SearchGeometry, graph_cell, search_geometry
from mace_core.quantities import as_cutoff

__all__ = [
    "NeighborList",
    "StructureSearchError",
    "checked_edges",
    "get_neighborhood",
    "get_neighborhoods",
    "search_all",
]

#: What a caller of :func:`search_all` keeps of each structure's edges.
Edges = TypeVar("Edges")


@dataclass(frozen=True)
class NeighborList:
    """The edges of one structure, and the cutoff they were searched with.

    Attributes:
        edge_index: ``[2, n_edges]`` int64; row 0 the sender, row 1 the receiver.
        unit_shifts: ``[n_edges, 3]`` int64 lattice-vector counts, zero along
            every aperiodic axis. The edge vector is
            ``positions[receiver] - positions[sender] + shifts``.
        shifts: ``[n_edges, 3]`` float64 displacements in Angstrom, exactly
            ``unit_shifts @ graph_cell(pbc, cell)``.
        cutoff: The strict distance bound the list was searched with, in
            Angstrom. A list is only valid for a model of the same cutoff.

    Every array is read-only.
    """

    edge_index: np.ndarray
    unit_shifts: np.ndarray
    shifts: np.ndarray
    cutoff: float

    @classmethod
    def from_edges(
        cls,
        edge_index: Any,
        unit_shifts: Any,
        *,
        n_atoms: int,
        pbc: tuple[bool, bool, bool],
        cell: Any,
        cutoff: float,
        origin: str = "the neighbour list",
    ) -> NeighborList:
        """The list of ``edge_index`` and ``unit_shifts`` for a structure of
        ``n_atoms`` atoms, whoever produced them: a search, or a list stored
        with the data.

        The arrays are checked by :func:`checked_edges` and copied as int64,
        so the caller's own arrays stay as they were. ``shifts`` are computed
        in the cell the graph carries, and every array of the list is
        read-only.

        Raises:
            ValueError: naming ``origin``, as :func:`checked_edges` does, or
                if ``cutoff`` is not a positive, finite distance.
        """
        cutoff = as_cutoff(cutoff)
        edge_index, unit_shifts = checked_edges(
            edge_index, unit_shifts, n_atoms, pbc, origin=origin
        )
        return cls._of_checked_edges(
            edge_index, unit_shifts, pbc=pbc, cell=cell, cutoff=cutoff
        )

    @classmethod
    def _of_checked_edges(
        cls,
        edge_index: np.ndarray,
        unit_shifts: np.ndarray,
        *,
        pbc: tuple[bool, bool, bool],
        cell: Any,
        cutoff: float,
    ) -> NeighborList:
        """The list of int64 arrays :func:`checked_edges` returned, which no
        caller holds, made read-only as they are."""
        shifts = np.dot(unit_shifts, graph_cell(pbc, cell))
        for array in (edge_index, unit_shifts, shifts):
            array.setflags(write=False)
        return cls(
            edge_index=edge_index,
            unit_shifts=unit_shifts,
            shifts=shifts,
            cutoff=float(cutoff),
        )


def get_neighborhood(
    positions: Any,
    cutoff: float,
    pbc: Any = None,
    cell: Any = None,
    *,
    backend: NeighborListBackend,
) -> NeighborList:
    """Every directed edge shorter than ``cutoff``.

    Args:
        positions: ``[n_atoms, 3]`` Cartesian positions in Angstrom.
        cutoff: Strict distance bound in Angstrom.
        pbc: Three flags, one per lattice vector; ``None`` is fully aperiodic.
        cell: ``[3, 3]`` lattice vectors as rows, in Angstrom, or ``None``.
        backend: The resolved backend, from
            :func:`~mace_core.neighbors.backends.get_neighbor_backend`.

    Raises:
        ValueError: if an input has the wrong shape (see
            :func:`~mace_core.neighbors.geometry.search_geometry`), or if the
            backend returns arrays of the wrong shape, non-integer shifts, or
            an image along an aperiodic axis.
    """
    positions, geometry = _search_input(positions, cutoff, pbc, cell)
    edge_index, unit_shifts = backend.search(positions, float(cutoff), geometry)
    return _searched_list(edge_index, unit_shifts, positions, geometry, cell, cutoff)


class StructureSearchError(ValueError):
    """One structure of several could not be searched, or a ``search_batch``
    that searched them all at once failed.

    Args:
        reason: What went wrong.
        index: The structure's position in the sequence; ``None`` for a
            failed ``search_batch``, which names no structure, and when built
            from a message alone, as a loader re-raises a worker's exception.

    The message names the structure. The data pipeline converts it into its
    own error in the worker that raised it; it pickles with both fields for a
    caller that lets it cross to another process.
    """

    def __init__(self, reason: str, index: int | None = None) -> None:
        super().__init__(reason if index is None else f"structure {index}: {reason}")
        self.reason = reason
        self.index = index


def search_all(
    backend: NeighborListBackend,
    structures: Iterable[tuple[Any, SearchGeometry]],
    cutoff: float,
    check: Callable[[Any, Any, int], Edges],
) -> Iterator[Edges]:
    """Search every structure and yield what ``check`` keeps of each, in
    order: the one dispatch every caller of a provider goes through, whatever
    array type it returns.

    A backend with ``search_batch`` reads every structure first and searches
    them all in one call. Any other searches one structure per ``search``:
    ``structures`` is read one item at a time and each result is checked
    before the next item is read, so the first structure that fails is the
    one reported, and a caller that consumes the edges as they come holds one
    structure's search beside what it built from the others.

    Args:
        backend: The resolved provider.
        structures: ``(positions, geometry)`` per structure: ``[n_atoms, 3]``
            positions of the type and on the device the provider searches,
            and the structure's search geometry.
        cutoff: Strict distance bound in Angstrom.
        check: ``(edge_index, unit_shifts, index)`` to what the caller keeps;
            raises ``ValueError`` for what the provider got wrong.

    Raises:
        StructureSearchError: naming the structure, for a ``search`` that
            fails, whatever it raises, or a ``check`` that raises
            ``ValueError``; without an index, for a ``search_batch`` that
            fails or does not return one result per structure.
    """
    if isinstance(backend, BatchedNeighborListBackend):
        positions, geometries = [], []
        for p, geometry in structures:
            positions.append(p)
            geometries.append(geometry)
        try:
            found = list(backend.search_batch(positions, float(cutoff), geometries))
        except Exception as error:
            raise StructureSearchError(f"search_batch: {error}") from error
        if len(found) != len(positions):
            raise StructureSearchError(
                f"the neighbour backend's search_batch returned {len(found)} "
                f"results for {len(positions)} structures."
            )
        found.reverse()
        for index in range(len(positions)):
            yield _checked(check, found.pop(), index)
        return
    for index, (p, geometry) in enumerate(structures):
        try:
            result = backend.search(p, float(cutoff), geometry)
        except Exception as error:
            raise StructureSearchError(str(error), index) from error
        yield _checked(check, result, index)


def _checked(check: Callable[[Any, Any, int], Edges], result: Any, index: int) -> Edges:
    try:
        edge_index, unit_shifts = result
        return check(edge_index, unit_shifts, index)
    except (TypeError, ValueError) as error:
        raise StructureSearchError(str(error), index) from error


def get_neighborhoods(
    structures: Iterable[tuple[Any, Any, Any]],
    cutoff: float,
    *,
    backend: NeighborListBackend,
) -> Iterator[NeighborList]:
    """The neighbour list of each structure, as :func:`get_neighborhood` gives
    it, in order and as :func:`search_all` searches them: a structure's input
    is checked only once the lists before it are out.

    Args:
        structures: ``(positions, pbc, cell)`` per structure.
        cutoff: Strict distance bound in Angstrom.
        backend: The resolved backend.

    Raises:
        StructureSearchError: naming the structure, for what
            :func:`get_neighborhood` refuses; as :func:`search_all` does.
    """
    search_inputs: list[tuple[np.ndarray, SearchGeometry, Any]] = []

    def inputs() -> Iterator[tuple[np.ndarray, SearchGeometry]]:
        for index, (positions, pbc, cell) in enumerate(structures):
            try:
                positions, geometry = _search_input(positions, cutoff, pbc, cell)
            except ValueError as error:
                raise StructureSearchError(str(error), index) from error
            search_inputs.append((positions, geometry, cell))
            yield positions, geometry

    def check(edge_index: Any, unit_shifts: Any, index: int) -> NeighborList:
        positions, geometry, cell = search_inputs[index]
        return _searched_list(
            edge_index, unit_shifts, positions, geometry, cell, cutoff
        )

    yield from search_all(backend, inputs(), cutoff, check)


def _search_input(
    positions: Any, cutoff: float, pbc: Any, cell: Any
) -> tuple[np.ndarray, SearchGeometry]:
    positions = np.array(positions, dtype=np.float64, copy=True)
    positions.setflags(write=False)
    return positions, search_geometry(positions, cutoff, pbc, cell)


def _searched_list(
    edge_index: Any,
    unit_shifts: Any,
    positions: np.ndarray,
    geometry: SearchGeometry,
    cell: Any,
    cutoff: float,
) -> NeighborList:
    """The list a search returned, checked, without its true self-edges."""
    edge_index, unit_shifts = checked_edges(
        edge_index, unit_shifts, len(positions), geometry.pbc
    )
    # Few edges join an atom to itself, so only their shifts are read.
    self_pairs = np.flatnonzero(edge_index[0] == edge_index[1])
    true_self_edges = self_pairs[~unit_shifts[self_pairs].any(axis=1)]
    if true_self_edges.size:
        edge_index = np.delete(edge_index, true_self_edges, axis=1)
        unit_shifts = np.delete(unit_shifts, true_self_edges, axis=0)
    return NeighborList._of_checked_edges(
        edge_index,
        unit_shifts,
        pbc=geometry.pbc,
        cell=cell,
        cutoff=cutoff,
    )


def checked_edges(
    edge_index: Any,
    unit_shifts: Any,
    n_atoms: int,
    pbc: tuple[bool, ...],
    *,
    origin: str = "the neighbour backend",
) -> tuple[np.ndarray, np.ndarray]:
    """A neighbour list's index arrays as int64, checked the same way whoever
    produced them: a search, or a list stored with the data.

    Args:
        edge_index: ``[2, n_edges]`` integer atom indices.
        unit_shifts: ``[n_edges, 3]`` integer lattice-vector counts.
        n_atoms: The atoms of the structure.
        pbc: Its periodicity per axis.
        origin: What produced the arrays, named in an error.

    Raises:
        ValueError: naming ``origin``, for a wrong shape, a non-integer dtype,
            an index outside the structure, or an image along an aperiodic
            axis.
    """
    edge_index = np.asarray(edge_index)
    unit_shifts = np.asarray(unit_shifts)
    if edge_index.size == 0:
        edge_index = edge_index.reshape(2, 0)
    if unit_shifts.size == 0:
        unit_shifts = unit_shifts.reshape(0, 3)
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(
            f"{origin} gave edge_index of shape {edge_index.shape}. Expected "
            f"[2, n_edges]."
        )
    n_edges = edge_index.shape[1]
    if unit_shifts.shape != (n_edges, 3):
        raise ValueError(
            f"{origin} gave unit_shifts of shape {unit_shifts.shape} for "
            f"{n_edges} edges. Expected [n_edges, 3]."
        )
    for name, array in (("edge_index", edge_index), ("unit_shifts", unit_shifts)):
        if array.size and not np.issubdtype(array.dtype, np.integer):
            raise ValueError(
                f"{origin} gave {name} as {array.dtype}. Expected integers."
            )
    outside = edge_index[(edge_index < 0) | (edge_index >= n_atoms)]
    if outside.size:
        raise ValueError(
            f"{origin} gave an edge to atom {int(outside[0])} in a structure of "
            f"{n_atoms} atoms."
        )
    aperiodic = [axis for axis in range(3) if not pbc[axis]]
    if unit_shifts[:, aperiodic].any():
        raise ValueError(
            f"{origin} gave an image along the aperiodic axes {aperiodic}. "
            f"Images exist only along periodic axes."
        )
    # astype copies, so what is returned never aliases what was passed in.
    return edge_index.astype(np.int64), unit_shifts.astype(np.int64)
