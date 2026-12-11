"""Neighbour-list providers for torch, and the one resolution step that pairs
a provider with the kernel backend.

Besides the framework-free group ``mace.neighbor_backends``, providers whose
edges stay on their device register in ``mace.neighbor_backends.torch``,
mirroring the kernel backends: discovery records import failures, resolution
raises. A torch provider implements
:class:`~mace_core.neighbors.NeighborListBackend` on tensors: it returns
``(edge_index, unit_shifts)``, int64 on the device of the positions, and is
held to the same edge set as every other provider. The join computes the
shifts, and the graph carries the parsed cell whatever provider searched. A
provider that bins may take its search box from
:func:`~mace_core.neighbors.search_geometry`, and the box never leaves the
provider.

**Optional methods.** ``search_batch(positions, cutoff, geometries)`` searches
several structures in one call and returns, per structure, the edges of
``search`` in the same order.

One instance searches every structure, and the tensors a call returns are the
caller's, as :mod:`mace_core.neighbors.backends` states for both groups: the
join concatenates them only after the last search, so a provider that fills
one buffer again would change edges already returned.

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
    find_neighbor_backend,
    neighbor_capabilities,
)

from mace_torch.kernels.dtypes import holds_float64

__all__ = ["DEFAULT_NEIGHBOR_BACKEND", "NeighborProvider", "resolve_neighbor_provider"]

#: The provider a ``neighbor_list`` section that names none gets.
DEFAULT_NEIGHBOR_BACKEND = "vesin"


@dataclass(frozen=True)
class NeighborProvider:
    """The resolution of a ``neighbor_list`` section, and what it costs the
    batch.

    Attributes:
        name: The registered name.
        backend: The neighbour-list backend that searches every structure.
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
        device: Where the batch goes. A torch provider must declare its type.

    Raises:
        NeighborBackendNotAvailableError: as
            :func:`~mace_core.neighbors.get_neighbor_backend`, or for a torch
            provider that does not declare ``device``'s type.
        EdgeRequirementError: naming the provider and the feature, when no
            plan exists.
        BatchRequirementError: for a requirement reading device edges whose
            kind has no torch builder.
    """
    config = config or NeighborListConfig()
    name = config.kind or DEFAULT_NEIGHBOR_BACKEND
    neighbor_backend, group = find_neighbor_backend(
        name, config.settings, framework="torch"
    )
    on_device = group != NEIGHBOR_BACKEND_GROUP
    capabilities = neighbor_capabilities(neighbor_backend, name)
    device_type = torch.device(device).type
    if on_device and not holds_float64(device_type):
        raise NeighborBackendNotAvailableError(
            f"the neighbour-list provider {name!r} keeps its edges on the "
            f"device, and {device_type!r} holds no float64: a provider searches "
            f"float64 positions, as the host does. Search on the host instead, "
            f"with a provider of 'mace.neighbor_backends'."
        )
    if on_device and device_type not in capabilities.devices:
        raise NeighborBackendNotAvailableError(
            f"the neighbour-list provider {name!r} keeps its edges on "
            f"{sorted(capabilities.devices)}, and the batch goes to {device_type!r}. A "
            f"provider that searches there lists {device_type!r} in its "
            f"capabilities.devices; otherwise choose one that does."
        )
    edge_order = edge_order_for(
        backend_capabilities.edge_features,
        name,
        capabilities,
        named=config.kind is not None,
    )
    if on_device and device_type != "cpu":
        _check_device_edge_requirements(
            [*requirements, *([edge_order] if edge_order else [])]
        )
    return NeighborProvider(name, neighbor_backend, on_device, edge_order)


def _check_device_edge_requirements(requirements: Iterable[BatchRequirement]) -> None:
    """Refuse a requirement that reads the edges and could only be built by
    copying them back to the host every batch, for a provider whose edges stay
    on the device: one whose kind has no torch builder, and one with own
    dimensions, whose sizes are measured on the host.

    Raises:
        BatchRequirementError: naming the requirement and its kind.
    """
    for requirement in requirements:
        if not requirement.reads() & EDGE_KEYS:
            continue
        if requirement.own_dims():
            raise BatchRequirementError(
                f"{requirement!r} reads the edges and has the own dimensions "
                f"{sorted(requirement.own_dims())}, and the neighbour-list "
                f"provider keeps the edges on its device: measuring them would "
                f"copy the edges back to the host every batch. Choose a provider "
                f"that searches on the host."
            )
        if get_framework_builder(requirement.kind, "torch") is None:
            raise BatchRequirementError(
                f"{requirement!r} reads the edges, and the neighbour-list provider "
                f"keeps them on its device, but the kind {requirement.kind!r} "
                f"registers no builder in 'mace.batch_requirements.torch'. Choose a "
                f"provider that searches on the host."
            )
