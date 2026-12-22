"""Neighbour lists: the edge set of a structure, recorded with its cutoff.

:func:`get_neighborhood` is the one entry point every graph builder calls, and
no dataset backend ships neighbour code of its own. The search itself is a
pluggable :class:`NeighborListBackend`, selected by the ``neighbor_list``
config section (:class:`SearchedNeighborListConfig`). A backend that bins may
take its search box from :func:`search_geometry`; the cell the graph carries is
the parsed one, :func:`graph_cell`, whichever backend runs.

Everything here is numpy. No framework is imported.
"""

from mace_core.neighbors.all_pairs import AllPairsBackend
from mace_core.neighbors.backends import (
    DEFAULT_NEIGHBOR_BACKEND,
    NEIGHBOR_BACKEND_GROUP,
    BatchedNeighborListBackend,
    DiscoveredNeighborBackend,
    DuplicateNeighborBackendError,
    NeighborBackendNotAvailableError,
    NeighborListBackend,
    SearchedNeighborListConfig,
    available_neighbor_backends,
    find_neighbor_backend,
    get_neighbor_backend,
    resolve_neighbor_backend,
)
from mace_core.neighbors.capabilities import (
    NeighborListCapabilities,
    neighbor_capabilities,
)
from mace_core.neighbors.geometry import (
    SearchGeometry,
    graph_cell,
    periodicity,
    search_geometry,
)
from mace_core.neighbors.neighborhood import (
    NeighborList,
    StructureSearchError,
    get_neighborhood,
    get_neighborhoods,
    search_all,
)

__all__ = [
    "DEFAULT_NEIGHBOR_BACKEND",
    "NEIGHBOR_BACKEND_GROUP",
    "AllPairsBackend",
    "BatchedNeighborListBackend",
    "DiscoveredNeighborBackend",
    "DuplicateNeighborBackendError",
    "NeighborBackendNotAvailableError",
    "NeighborList",
    "NeighborListBackend",
    "NeighborListCapabilities",
    "SearchGeometry",
    "SearchedNeighborListConfig",
    "StructureSearchError",
    "available_neighbor_backends",
    "find_neighbor_backend",
    "get_neighbor_backend",
    "get_neighborhood",
    "get_neighborhoods",
    "graph_cell",
    "neighbor_capabilities",
    "periodicity",
    "resolve_neighbor_backend",
    "search_all",
    "search_geometry",
]
