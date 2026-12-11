"""Neighbour-list providers for torch, and the one resolution step that pairs
a provider with the kernel backend.

Besides the framework-free group ``mace.neighbor_backends``, providers whose
edges stay on their device register in ``mace.neighbor_backends.torch``,
mirroring the kernel backends: discovery records import failures, resolution
raises. A torch provider returns the :class:`~mace_core.neighbors.NeighborList`
fields as tensors on its own device (``edge_index`` and ``unit_shifts`` int64,
``shifts = unit_shifts @ cell`` float64 with the parsed cell, and the cutoff)
and is held to the same edge set as every other provider. It returns no cell:
the graph carries the parsed cell whatever provider searched. A provider that
bins may take its search box from :func:`~mace_core.neighbors.search_geometry`,
and the box never leaves the provider.

**Optional methods.** ``search_batch(positions, cutoff, geometries)`` searches
several structures in one call and returns, per structure, the edges of
``search`` in the same order; a provider that keeps state between calls on one
system offers none, and its caller holds one instance per system.

:func:`resolve_neighbor_provider` resolves the ``neighbor_list`` section once,
at build or collation time, and checks the provider against the configured
kernel backend: the :class:`~mace_core.edges.EdgeOrder` it needs, if any, is
in the returned :class:`NeighborProvider` for the layout and the build report.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
from mace_core.batch import (
    BatchRequirement,
    BatchRequirementError,
    get_framework_builder,
)
from mace_core.edges import EdgeOrder, edge_order_for
from mace_core.graph.schema import EDGE_KEYS
from mace_core.kernels import BackendCapabilities
from mace_core.neighbors import (
    NEIGHBOR_BACKEND_GROUP,
    NeighborBackendNotAvailableError,
    NeighborListConfig,
    get_neighbor_backend,
    neighbor_capabilities,
    registered_neighbor_backends,
)

from mace_torch.neighbors.protocols import TorchNeighborListBackend

__all__ = ["DEFAULT_NEIGHBOR_BACKEND", "NeighborProvider", "resolve_neighbor_provider"]

#: The provider a ``neighbor_list`` section that names none gets.
DEFAULT_NEIGHBOR_BACKEND = "vesin"


@dataclass(frozen=True)
class NeighborProvider:
    """A resolved provider, and what it costs the batch.

    Attributes:
        name: The registered name.
        backend: The provider; one instance per system for a stateful one.
        on_device: Whether it is a torch provider, whose edges stay on its
            device and are joined into a batch built without edges.
        edge_order: The requirement completing its edges to what the kernel
            backend reads, or ``None`` when they already are.
    """

    name: str
    backend: Any
    on_device: bool
    edge_order: EdgeOrder | None


def resolve_neighbor_provider(
    config: NeighborListConfig | None = None,
    *,
    backend_capabilities: BackendCapabilities,
    requirements: Iterable[BatchRequirement] = (),
    device: torch.device | str = "cpu",
) -> NeighborProvider:
    """The provider the section names, from either group, or this framework's
    default, checked against the kernel backend.

    The plan comes from :func:`~mace_core.edges.edge_order_for`: when the user
    named the provider and it needs adapters, a warning names them, once; the
    default never warns. Nothing is selected among installed providers.

    Args:
        config: The ``neighbor_list`` section.
        backend_capabilities: The configured kernel backend's.
        requirements: The model's batch requirements; with a torch provider
            and a batch that is not on the CPU, each one reading the edges
            needs a torch builder.
        device: Where the batch goes. A torch provider must declare its kind.

    Raises:
        NeighborBackendNotAvailableError: as
            :func:`~mace_core.neighbors.get_neighbor_backend`, or for a torch
            provider that does not declare ``device``'s kind.
        EdgeRequirementError: naming the provider and the feature, when no
            plan exists.
        BatchRequirementError: for a requirement reading device edges whose
            kind has no torch builder.
    """
    config = config or NeighborListConfig()
    name = config.kind or DEFAULT_NEIGHBOR_BACKEND
    backend = get_neighbor_backend(name, config.settings, framework="torch")
    on_device = registered_neighbor_backends("torch")[name] != NEIGHBOR_BACKEND_GROUP
    capabilities = neighbor_capabilities(backend, name)
    kind = torch.device(device).type
    if on_device and not isinstance(backend, TorchNeighborListBackend):
        raise NeighborBackendNotAvailableError(
            f"the entry point {name!r} in 'mace.neighbor_backends.torch' built a "
            f"{type(backend).__name__}, which has no search(positions, cutoff, "
            f"geometry) method."
        )
    if on_device and kind not in capabilities.devices:
        raise NeighborBackendNotAvailableError(
            f"the neighbour-list provider {name!r} keeps its edges on "
            f"{sorted(capabilities.devices)}, and the batch goes to {kind!r}."
        )
    edge_order = edge_order_for(
        backend_capabilities.edge_features,
        name,
        capabilities,
        named=config.kind is not None,
    )
    if on_device and kind != "cpu":
        _check_device_edge_requirements(
            [*requirements, *([edge_order] if edge_order else [])]
        )
    return NeighborProvider(name, backend, on_device, edge_order)


def _check_device_edge_requirements(requirements: Iterable[BatchRequirement]) -> None:
    """Refuse a requirement that reads the edges and has no torch builder, for a
    provider whose edges stay on the device.

    Raises:
        BatchRequirementError: naming the requirement and its kind.
    """
    for requirement in requirements:
        if requirement.reads() & EDGE_KEYS and (
            get_framework_builder(requirement.kind, "torch") is None
        ):
            raise BatchRequirementError(
                f"{requirement!r} reads the edges, and the neighbour-list provider "
                f"keeps them on its device, but the kind {requirement.kind!r} "
                f"registers no builder in 'mace.batch_requirements.torch'. Choose a "
                f"provider that searches on the host."
            )
