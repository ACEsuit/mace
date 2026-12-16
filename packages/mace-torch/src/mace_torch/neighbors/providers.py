"""Neighbour-list providers for torch, and the one resolution step that pairs
a provider with the kernel backend.

:func:`resolve_neighbor_provider` resolves the ``neighbor_list`` section once,
at build or collation time, and checks the provider against the configured
kernel backend: the :class:`~mace_core.edges.EdgeOrder` it needs, if any, is
in the returned :class:`NeighborProvider` for the layout and the build report.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mace_core.edges import EdgeOrder, edge_order_for
from mace_core.kernels import BackendCapabilities
from mace_core.neighbors import (
    NeighborListConfig,
    get_neighbor_backend,
    neighbor_capabilities,
)

__all__ = ["DEFAULT_NEIGHBOR_BACKEND", "NeighborProvider", "resolve_neighbor_provider"]

#: The provider a ``neighbor_list`` section that names none gets.
DEFAULT_NEIGHBOR_BACKEND = "vesin"


@dataclass(frozen=True)
class NeighborProvider:
    """The resolution of a ``neighbor_list`` section, and what it costs the
    batch.

    Attributes:
        name: The registered name.
        backend: The neighbour-list backend that searches; one instance per
            system for a stateful one.
        edge_order: The requirement completing its edges to what the kernel
            backend reads, or ``None`` when they already are.
    """

    name: str
    backend: Any
    edge_order: EdgeOrder | None


def resolve_neighbor_provider(
    config: NeighborListConfig | None = None,
    *,
    backend_capabilities: BackendCapabilities,
) -> NeighborProvider:
    """The provider the section names, or this framework's default, checked
    against the kernel backend.

    The plan comes from :func:`~mace_core.edges.edge_order_for`: when the user
    named the provider and it needs adapters, a warning names them, once; the
    default never warns. Nothing is selected among installed providers.

    Args:
        config: The ``neighbor_list`` section.
        backend_capabilities: The configured kernel backend's.

    Raises:
        NeighborBackendNotAvailableError: as
            :func:`~mace_core.neighbors.get_neighbor_backend`.
        EdgeRequirementError: naming the provider and the feature, when no
            plan exists.
    """
    config = config or NeighborListConfig()
    name = config.kind or DEFAULT_NEIGHBOR_BACKEND
    neighbor_backend = get_neighbor_backend(name, config.settings)
    capabilities = neighbor_capabilities(neighbor_backend, name)
    edge_order = edge_order_for(
        backend_capabilities.edge_features,
        name,
        capabilities,
        named=config.kind is not None,
    )
    return NeighborProvider(name, neighbor_backend, edge_order)
