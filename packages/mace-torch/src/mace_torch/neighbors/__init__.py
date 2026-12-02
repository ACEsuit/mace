"""Neighbour-list providers for torch, and this framework's default.

A ``neighbor_list`` config section is resolved in one step,
:func:`resolve_neighbor_provider`, which also pairs the provider with the
kernel backend. A section that names no provider gets vesin, the fastest
search on the CPU. This package requires vesin and registers its
backend (:mod:`mace_torch.neighbors.vesin_backend`) in the framework-free
group, so the default is installed wherever this package is. Providers whose
edges stay on their device register in ``mace.neighbor_backends.torch``
(:mod:`mace_torch.neighbors.protocols`), and :func:`resolve_neighbor_provider`
pairs one with the kernel backend. Any other provider is used only when
the section names it.
"""

from __future__ import annotations

from mace_torch.neighbors.protocols import (
    BatchedTorchNeighborListBackend,
    BudgetedNeighborList,
    BudgetedNeighborListBackend,
    TorchNeighborListBackend,
)
from mace_torch.neighbors.providers import (
    DEFAULT_NEIGHBOR_BACKEND,
    NeighborProvider,
    resolve_neighbor_provider,
)

__all__ = [
    "DEFAULT_NEIGHBOR_BACKEND",
    "BatchedTorchNeighborListBackend",
    "BudgetedNeighborList",
    "BudgetedNeighborListBackend",
    "NeighborProvider",
    "TorchNeighborListBackend",
    "resolve_neighbor_provider",
]
