"""Neighbour lists: the edge set of a structure, recorded with its cutoff.

:func:`get_neighborhood` is the one entry point every graph builder calls, and
no dataset backend ships neighbour code of its own. The search itself is a
pluggable :class:`NeighborListBackend`, selected by the ``neighbor_list``
config section (:class:`NeighborListConfig`). A backend that bins may take its
search box from :func:`search_geometry`; the cell the graph carries is the
parsed one, :func:`graph_cell`, whichever backend runs.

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
    NeighborListConfig,
    available_neighbor_backends,
    find_neighbor_backend,
    get_neighbor_backend,
    neighbor_backend_group,
    resolve_neighbor_backend,
)
from mace_core.neighbors.capabilities import (
    LIST_FEATURES,
    NeighborListCapabilities,
    neighbor_capabilities,
)
from mace_core.neighbors.geometry import SearchGeometry, graph_cell, search_geometry
from mace_core.neighbors.neighborhood import (
    NeighborList,
    StructureSearchError,
    get_neighborhood,
    get_neighborhoods,
    search_all,
)

__all__ = [
    "DEFAULT_NEIGHBOR_BACKEND",
    "LIST_FEATURES",
    "NEIGHBOR_BACKEND_GROUP",
    "AllPairsBackend",
    "BatchedNeighborListBackend",
    "DiscoveredNeighborBackend",
    "DuplicateNeighborBackendError",
    "NeighborBackendNotAvailableError",
    "NeighborList",
    "NeighborListBackend",
    "NeighborListCapabilities",
    "NeighborListConfig",
    "SearchGeometry",
    "StructureSearchError",
    "available_neighbor_backends",
    "find_neighbor_backend",
    "get_neighbor_backend",
    "get_neighborhood",
    "get_neighborhoods",
    "graph_cell",
    "neighbor_backend_group",
    "neighbor_capabilities",
    "resolve_neighbor_backend",
    "search_all",
    "search_geometry",
]
