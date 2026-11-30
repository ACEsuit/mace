"""One structure's neighbour list: searched, or read from where it is stored.

Which of the two is the ``neighbor_list`` config section's choice, resolved
once by :func:`~mace_core.neighbors.resolve_neighbor_search`: a search backend,
or ``None`` for ``kind = "stored"``. A stored list is read through the
:class:`~mace_core.data.backend.StoredNeighbors` capability and is never
replaced by a search, so a dataset that cannot serve one is an error.
"""

from __future__ import annotations

from mace_core.data.backend import DataBackend, DataBackendError, StoredNeighbors
from mace_core.data.configuration import Configuration
from mace_core.neighbors import NeighborList, NeighborListBackend, get_neighborhood

__all__ = ["structure_neighbors"]


def structure_neighbors(
    dataset: DataBackend,
    index: int,
    structure: Configuration,
    *,
    cutoff: float,
    search: NeighborListBackend | None,
) -> NeighborList:
    """The neighbour list of ``dataset[index]`` at the model's ``cutoff``.

    Args:
        dataset: The backend ``structure`` was read from.
        index: Its index there.
        structure: ``dataset[index]``, already read.
        cutoff: The model's cutoff, in Angstrom.
        search: The search backend, or ``None`` to read the stored list, as
            :func:`~mace_core.neighbors.resolve_neighbor_search` resolves the
            ``neighbor_list`` section.

    Raises:
        DataBackendError: when the list is read, if the backend stores no
            lists, the structure's part of the dataset stores none, or its
            list was searched at another cutoff. Nothing is searched instead.
    """
    if search is not None:
        return get_neighborhood(
            structure.positions,
            cutoff,
            pbc=structure.pbc,
            cell=structure.cell,
            backend=search,
        )
    if not isinstance(dataset, StoredNeighbors):
        raise DataBackendError(
            dataset.source,
            reason=(
                f"neighbor_list.kind is 'stored', and the "
                f"{type(dataset).__name__} backend stores no neighbour lists. "
                f"Name a search backend, or prepare the dataset as v2 shards "
                f"with lists at {cutoff} A."
            ),
        )
    stored = dataset.stored_neighbors(index)
    if stored is None:
        raise DataBackendError(
            dataset.source,
            index,
            f"neighbor_list.kind is 'stored', and its shard stores no neighbour "
            f"list. Prepare the dataset with neighbor_cutoff={cutoff}, or name a "
            f"search backend.",
        )
    if stored.cutoff != cutoff:
        raise DataBackendError(
            dataset.source,
            index,
            f"its stored neighbour list was searched at {stored.cutoff} A and the "
            f"model's cutoff is {cutoff} A. Prepare the dataset again at {cutoff} "
            f"A, or name a search backend.",
        )
    return stored
