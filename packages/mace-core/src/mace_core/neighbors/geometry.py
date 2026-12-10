"""The box a neighbour search bins into, and the cell the graph carries.

These are two different matrices with different readers.

**The search cell** belongs to the search. A binning search cannot bin along an
axis that is not periodic, so every aperiodic row is replaced, for the search
only, by a row along a direction ``d`` orthogonal to every periodic lattice
vector, sized from the atom extent along it::

    search_cell[axis] = (extent + 2 * cutoff + 1) * d
    extent            = max(positions @ d) - min(positions @ d)

and the atoms are moved into that box, a cutoff clear of its wall, as the
:attr:`SearchGeometry.search_positions`. Both halves are needed for the edges
not to depend on where the caller put the structure: the move handles a
structure that starts outside the box, and ``d`` being orthogonal to the
periodic vectors stops a periodic image from carrying an atom back out of it,
which a box along a Cartesian axis allows as soon as a lattice vector has a
component there. A search that wraps such an atom reports the wrap as a unit
shift along an aperiodic axis (matscipy before 1.3 does). ``d`` is the
Cartesian axis itself whenever that is already free, which is every cell built
the usual way and every molecule. The move is rigid and only along the ``d``,
so it changes no distance and no unit shift along a periodic axis. This is the
legacy search geometry (``mace.data.neighborhood``) to the last bit, so a
matscipy search reproduces legacy edge for edge. A backend that bins takes the
box and the moved positions from :func:`search_geometry`; neither leaves the
search.

**The graph cell** is the cell as parsed. It is what the graph carries and what
``shifts`` are measured in, :func:`graph_cell`: the parsed cell, zero when
there is none. Nothing is invented: a periodic axis needs a non-zero lattice
vector, and a structure without one is refused rather than given an identity
cell. No row is extended and none is patched: unit shifts along an aperiodic
axis are zero, so the aperiodic rows never enter a shift, and nothing
downstream divides by a volume it did not ask for. The cell therefore never
depends on the positions.

Neither matrix is ever written back to the
:class:`~mace_core.data.configuration.Configuration` the positions came from.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["SearchGeometry", "graph_cell", "periodicity", "search_geometry"]


@dataclass(frozen=True)
class SearchGeometry:
    """Where a neighbour search looks.

    Attributes:
        pbc: ``(3,)`` per-axis periodicity, as plain ``bool``.
        search_cell: ``[3, 3]`` row-vector lattice in Angstrom that the search
            bins into. Its periodic rows are the physical lattice vectors; every
            aperiodic row is orthogonal to all of them and sized from the atom
            extent along it. Read-only.
        search_positions: ``[n_atoms, 3]`` float64 positions in Angstrom,
            rigidly moved inside ``search_cell`` along its aperiodic rows. A
            search over them gives the same edges and unit shifts as one over
            the caller's positions would, without an atom outside the box.
            Read-only.
    """

    pbc: tuple[bool, bool, bool]
    search_cell: np.ndarray
    search_positions: np.ndarray


def search_geometry(
    positions: Any,
    cutoff: float,
    pbc: Any = None,
    cell: Any = None,
) -> SearchGeometry:
    """The search box for one structure.

    Args:
        positions: ``[n_atoms, 3]`` Cartesian positions in Angstrom.
        cutoff: The neighbour cutoff in Angstrom, positive and finite.
        pbc: Three flags, one per lattice vector. ``None`` means no axis is
            periodic.
        cell: ``[3, 3]`` lattice vectors as rows, in Angstrom, or ``None``,
            which is the zero cell. Only the periodic rows are read.

    Nothing passed in is modified, and nothing returned shares memory with it.

    Raises:
        ValueError: if a shape is wrong, the cutoff is not a positive finite
            number, a ``pbc`` entry is not a boolean, the cell is not finite,
            or a periodic axis has an all-zero lattice vector, which leaves the
            search nothing to repeat.
    """
    positions = np.asarray(positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(
            f"positions has shape {positions.shape}. Expected [n_atoms, 3]."
        )
    cutoff = _distance(cutoff)
    periodic = periodicity(pbc)
    lattice = _lattice(cell, periodic)

    search_cell = lattice.copy()
    search_positions = positions.copy()
    for axis, direction in _aperiodic_directions(periodic, lattice).items():
        if not len(positions):
            search_cell[axis] = (2 * cutoff + 1) * direction
            continue
        # The operation order is legacy's, so that matscipy bins exactly the
        # numbers legacy hands it and the edge order matches too.
        projection = search_positions @ direction
        extent = projection.max() - projection.min()
        search_cell[axis] = (extent + 2 * cutoff + 1) * direction
        search_positions -= (projection.min() - cutoff) * direction

    search_cell.setflags(write=False)
    search_positions.setflags(write=False)
    return SearchGeometry(
        pbc=periodic, search_cell=search_cell, search_positions=search_positions
    )


#: A direction is free only if what is left of it after removing the periodic
#: span is a real direction rather than round-off.
_DEGENERATE = 1e-8


def _aperiodic_directions(
    periodic: tuple[bool, bool, bool], lattice: np.ndarray
) -> dict[int, np.ndarray]:
    """One unit vector per aperiodic axis, orthogonal to every periodic lattice
    vector and to each other: the Cartesian axis whenever it already is."""
    identity = np.identity(3, dtype=np.float64)
    aperiodic = [axis for axis in range(3) if not periodic[axis]]
    if not any(periodic):
        return {axis: identity[axis] for axis in aperiodic}
    spanned: list[np.ndarray] = []
    for axis in range(3):
        if periodic[axis]:
            residual = _orthogonal_residual(lattice[axis], spanned)
            scale = max(float(np.linalg.norm(lattice[axis])), 1.0)
            if np.linalg.norm(residual) > _DEGENERATE * scale:
                spanned.append(residual / np.linalg.norm(residual))
    directions: dict[int, np.ndarray] = {}
    for axis in aperiodic:
        # The axis this row stands for first, then the other two, for a cell
        # whose periodic vectors happen to span it.
        for candidate in (identity[axis], identity[0], identity[1], identity[2]):
            residual = _orthogonal_residual(candidate, spanned)
            norm = float(np.linalg.norm(residual))
            if norm > _DEGENERATE:
                directions[axis] = residual / norm
                spanned.append(directions[axis])
                break
    return directions


def _orthogonal_residual(vector: np.ndarray, basis: list[np.ndarray]) -> np.ndarray:
    residual = np.array(vector, dtype=np.float64)
    for unit in basis:
        residual = residual - (residual @ unit) * unit
    return residual


def graph_cell(pbc: Any = None, cell: Any = None) -> np.ndarray:
    """The cell a structure's graph carries, ``[3, 3]`` float64 in Angstrom:
    the cell as given, or zero when there is none. No row is ever extended or
    patched, so a slab whose aperiodic row is zero keeps that row and a cell
    of zero volume. Read-only.

    Raises:
        ValueError: if ``pbc`` or ``cell`` has the wrong form, the cell is not
            finite, or a periodic axis has an all-zero lattice vector (see
            :func:`search_geometry`).
    """
    carried = _lattice(cell, periodicity(pbc))
    carried.setflags(write=False)
    return carried


def _distance(cutoff: Any) -> float:
    """``cutoff`` as a float, if it is a positive finite number."""
    try:
        value = float(cutoff)
    except (TypeError, ValueError):
        value = math.nan
    if isinstance(cutoff, bool) or not (math.isfinite(value) and value > 0):
        raise ValueError(
            f"cutoff is {cutoff!r}. Expected a positive, finite distance in Angstrom."
        )
    return value


def periodicity(pbc: Any) -> tuple[bool, bool, bool]:
    """Three periodicity flags as plain ``bool``; ``None`` is fully aperiodic.

    Raises:
        ValueError: unless ``pbc`` is ``None`` or three booleans.
    """
    if pbc is None:
        return (False, False, False)
    flags = tuple(pbc)
    if len(flags) != 3 or not all(isinstance(f, bool | np.bool_) for f in flags):
        raise ValueError(
            f"pbc is {pbc!r}. Expected three booleans, one per lattice vector."
        )
    return (bool(flags[0]), bool(flags[1]), bool(flags[2]))


def _lattice(cell: Any, periodic: tuple[bool, bool, bool]) -> np.ndarray:
    """``cell`` as a new float64 array, zero for ``None``, checked."""
    if cell is None:
        lattice = np.zeros((3, 3), dtype=np.float64)
    else:
        lattice = np.array(cell, dtype=np.float64, copy=True)
    if lattice.shape != (3, 3):
        raise ValueError(
            f"cell has shape {lattice.shape}. Expected [3, 3], lattice vectors as rows."
        )
    if not np.isfinite(lattice).all():
        raise ValueError("the cell has a non-finite entry.")
    for axis in range(3):
        if periodic[axis] and not lattice[axis].any():
            raise ValueError(
                f"axis {axis} is periodic but its lattice vector is all zero, "
                f"so there is no image to repeat. Give the cell a non-zero row "
                f"{axis}, or set pbc[{axis}] to False."
            )
    return lattice
