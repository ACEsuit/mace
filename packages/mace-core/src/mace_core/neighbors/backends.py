"""Neighbour-list backends: the protocol, the registry and the config section.

A backend finds the edges and nothing else. It receives the
:class:`~mace_core.neighbors.geometry.SearchGeometry` the graph builder already
computed and returns ``(edge_index, unit_shifts)``; the shifts, measured in the
cell the graph carries, are filled in afterwards by
:func:`~mace_core.neighbors.neighborhood.get_neighborhood`, the same way
whichever backend ran. Swapping backends is therefore a choice about speed and
robustness and never about the numbers: every registered backend has to
reproduce the all-pairs edge set.

Backends register through the entry point group ``mace.neighbor_backends``,
the same way kernel backends do, so one can live in its own distribution. The
providers registered there return numpy arrays and import no framework. A
framework registers providers whose edges stay on their device under
``mace.neighbor_backends.<framework>`` (see ``mace_torch.neighbors``); a name
is looked up in both groups, and registered in at most one.

A provider may also implement :class:`BatchedNeighborListBackend`, which
searches several structures in one call and returns, for each, the edges
``search`` gives it on a fresh instance, in the same order. It is optional.

**Discovery records failures; resolution raises.** A backend whose import fails
is listed with the reason. Asking for it by name raises with that reason,
because substituting another one would hide that the request was not met.

**A name is registered once**, as :mod:`mace_core.entry_points` states: it
lives in one group, the framework-free one or a framework's, and two entry
points of one group that name the same object are one registration.

**Resolving a name imports one backend.** Listing imports every registered
backend, because that is how it learns which ones fail; a backend that sets up
a device at import pays for it there. :func:`get_neighbor_backend` reads the
metadata of all of them and imports only the one it names.

**One default per framework; anything else is asked for by name.** A config
section that names no backend gets the default of the framework building the
graphs: mace-torch resolves a section with
:func:`mace_torch.neighbors.resolve_neighbor_provider`, and mace-jax passes
its default to :func:`resolve_neighbor_backend`; ``all_pairs`` when no
framework is involved. A named backend is used as named. Either is
built or refused, never replaced by another. Only ``all_pairs`` is
guaranteed by ``mace-core``. ``matscipy`` is its extra of the same name;
``vesin`` is registered by mace-torch, because importing vesin also imports
torch whenever torch is installed. Each framework package requires the
library of its default. The choice never changes a number, since every
backend returns the same edge set, so it is not part of a model's state.

**Resolve once.** A graph builder resolves its backend when it is set up and
hands the object to every
:func:`~mace_core.neighbors.neighborhood.get_neighborhoods` or
``build_batch`` call.

**One instance searches every structure.** The builder hands its one backend
every structure it builds, in any order. A provider that keeps state between
calls, to reuse a search while atoms move little, tells the structures apart
itself: whatever it searched before, each call returns the edges a fresh
instance would. What a call returns is the caller's and the provider never
writes it again, so it cannot hand out views of a buffer a later call fills.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from pydantic import Field, ValidationError, field_validator, model_validator

from mace_core.config.base import ConfigSection, with_key_suggestions
from mace_core.entry_points import plugin_group, registered
from mace_core.neighbors.geometry import SearchGeometry

__all__ = [
    "DEFAULT_NEIGHBOR_BACKEND",
    "NEIGHBOR_BACKEND_GROUP",
    "BatchedNeighborListBackend",
    "DiscoveredNeighborBackend",
    "DuplicateNeighborBackendError",
    "NeighborBackendNotAvailableError",
    "NeighborListBackend",
    "SearchedNeighborListConfig",
    "available_neighbor_backends",
    "find_neighbor_backend",
    "get_neighbor_backend",
    "resolve_neighbor_backend",
]

#: The entry point group framework-free neighbour-list providers register in.
NEIGHBOR_BACKEND_GROUP = "mace.neighbor_backends"

#: The backend used when the config names none and no framework passes its
#: own default. It ships with ``mace-core`` and needs nothing beyond numpy.
DEFAULT_NEIGHBOR_BACKEND = "all_pairs"


@runtime_checkable
class NeighborListBackend(Protocol):
    """Finds every directed pair of atoms closer than the cutoff.

    A provider of ``mace.neighbor_backends`` takes and returns numpy arrays.
    One of a framework's group, ``mace.neighbor_backends.<framework>``, takes
    that framework's arrays and returns its edges as int64 arrays of that
    framework on the device of ``positions``, never with the zero-shift self
    pair: the batch keeps every edge such a provider returns, since dropping
    one would size it by a value on the device. The annotations name numpy
    for both.

    An entry point names a class or a factory. One that takes settings
    declares them as ``settings_section``, a
    :class:`~mace_core.config.ConfigSection` subclass: the registry validates
    the config section's ``settings`` against it and calls the factory with
    the validated section. A factory without one is called with no arguments
    and accepts no settings.

    A provider may declare ``capabilities``, a
    :class:`~mace_core.neighbors.NeighborListCapabilities`. Its ``devices``
    are the device kinds a framework provider's edges may stay on, the host
    alone when it declares none, so a provider searching on a GPU lists
    ``"cuda"`` there.
    """

    def search(
        self, positions: np.ndarray, cutoff: float, geometry: SearchGeometry
    ) -> tuple[np.ndarray, np.ndarray]:
        """The edge set of one structure.

        Args:
            positions: ``[n_atoms, 3]`` float64 Cartesian positions, Angstrom.
                Read-only to the backend.
            cutoff: Strict bound: a pair is an edge when its float64 squared
                length is ``< cutoff * cutoff``. Comparing a square-rooted
                length instead drops a pair whose length rounds onto the
                cutoff, such as the face diagonals of a unit cube against
                ``cutoff = np.sqrt(2)``.
            geometry: The periodicity, the search box to bin into, and the
                positions moved inside it. A backend that bins searches
                ``search_positions`` in ``search_cell``; one that does not may
                ignore both, but images exist only along axes where
                ``geometry.pbc`` is true. Either set of positions gives the
                same edges and unit shifts.

        Returns:
            ``edge_index``, ``[2, n_edges]`` integers, row 0 the sender ``i``
            and row 1 the receiver ``j``; and ``unit_shifts``, ``[n_edges, 3]``
            integers ``n`` such that ``positions[j] - positions[i] +
            n @ cell`` is the edge vector. Every pair appears once per
            direction. A host provider may include the zero-shift self pair
            or not, and
            :func:`~mace_core.neighbors.neighborhood.get_neighborhood` drops
            it either way; a framework's provider never includes it. Edge
            order is unspecified. Both arrays are the caller's: the backend
            never writes them again.
        """
        ...


@runtime_checkable
class BatchedNeighborListBackend(Protocol):
    """A provider that searches several structures in one call."""

    def search_batch(
        self,
        positions: Sequence[np.ndarray],
        cutoff: float,
        geometries: Sequence[SearchGeometry],
    ) -> Sequence[tuple[np.ndarray, np.ndarray]]:
        """``(edge_index, unit_shifts)`` per structure, each the edges
        ``search`` gives it on a fresh instance, in the same order."""
        ...


class SearchedNeighborListConfig(ConfigSection):
    """A neighbour list searched when the graphs are built, by a registered
    backend. Resolved when the graph builder is set up, never inside a model
    forward.

    Attributes:
        kind: ``"searched"``, the one way a list reaches a batch so far.
        backend: A name registered in the ``mace.neighbor_backends`` entry
            point group or in a framework's group, or ``None`` for the default
            of the framework building the graphs. A name of a framework's group
            is resolved by that framework's resolver, never by
            :func:`resolve_neighbor_backend`. ``all_pairs`` ships with
            ``mace-core``, ``matscipy`` with its extra of the same name, and
            ``vesin`` with mace-torch, where it takes ``n_threads``.
        settings: The backend's settings, validated against the section the
            backend declares (``settings_section``) when it is resolved. They
            stay a mapping here because a backend in its own distribution
            declares fields this schema cannot know. A backend without a
            section accepts none, and settings are only accepted with a
            ``backend``, because they belong to one backend.
    """

    kind: Literal["searched"] = "searched"
    backend: str | None = None
    settings: dict[str, Any] = Field(default_factory=dict)

    @field_validator("backend")
    @classmethod
    def _named(cls, backend: str | None) -> str | None:
        if backend is not None and not backend.strip():
            raise ValueError(
                "neighbor_list.backend is empty. Name a registered backend, such "
                f"as {DEFAULT_NEIGHBOR_BACKEND!r}, or leave it out for the "
                f"framework's default."
            )
        return backend

    @model_validator(mode="after")
    def _settings_need_a_backend(self) -> SearchedNeighborListConfig:
        if self.settings and self.backend is None:
            raise ValueError(
                f"neighbor_list.settings {sorted(self.settings)} are given "
                f"without neighbor_list.backend. Settings belong to one backend; "
                f"name it."
            )
        return self


class NeighborBackendNotAvailableError(RuntimeError):
    """A neighbour-list backend was asked for by name and could not be built."""


class DuplicateNeighborBackendError(RuntimeError):
    """Two entry points registered different backends under one name, or one
    name in two groups."""


@dataclass(frozen=True)
class DiscoveredNeighborBackend:
    """One entry point, and whether it loaded.

    Attributes:
        name: The registered name.
        loaded: Whether importing it succeeded on this machine.
        reason: Why it did not, when it did not.
    """

    name: str
    loaded: bool
    reason: str = ""
    factory: Any = field(default=None, repr=False, compare=False)


def _registered(framework: str | None = None) -> dict[str, Any]:
    """Every entry point of the framework-free group, and of ``framework``'s
    group, by name, read from metadata only.

    Raises:
        DuplicateNeighborBackendError: if two entry points register different
            objects under one name in a group, or one name in two groups.
    """
    groups = [NEIGHBOR_BACKEND_GROUP]
    if framework is not None:
        groups.append(plugin_group(NEIGHBOR_BACKEND_GROUP, framework))
    return registered(
        groups, error=DuplicateNeighborBackendError, what="neighbour-list backend name"
    )


def _load(name: str, entry: Any) -> DiscoveredNeighborBackend:
    try:
        factory = entry.load()
    except Exception as failure:
        return DiscoveredNeighborBackend(name, False, repr(failure))
    return DiscoveredNeighborBackend(name, True, "", factory)


def available_neighbor_backends(
    framework: str | None = None,
) -> list[DiscoveredNeighborBackend]:
    """Every registered neighbour-list backend, loaded or not, sorted by name:
    the framework-free group, and ``framework``'s group when one is named.

    Imports every registered backend to find the ones that fail. Use
    :func:`get_neighbor_backend` to resolve one; it imports only that one.

    Raises:
        DuplicateNeighborBackendError: if two entry points register different
            objects under one name in a group, or one name in two groups.
    """
    return [
        _load(name, entry) for name, entry in sorted(_registered(framework).items())
    ]


def get_neighbor_backend(
    name: str,
    settings: Mapping[str, Any] | None = None,
    *,
    framework: str | None = None,
) -> NeighborListBackend:
    """The backend registered under ``name``, built with ``settings``, as
    :func:`find_neighbor_backend` finds it.

    Raises:
        NeighborBackendNotAvailableError: as :func:`find_neighbor_backend`.
        DuplicateNeighborBackendError: as :func:`find_neighbor_backend`.
    """
    return find_neighbor_backend(name, settings, framework=framework)[0]


def find_neighbor_backend(
    name: str,
    settings: Mapping[str, Any] | None = None,
    *,
    framework: str | None = None,
) -> tuple[NeighborListBackend, str]:
    """The backend registered under ``name``, built with ``settings``, and
    the entry point group it is registered in: a framework's group keeps its
    edges on its device.

    Only that backend is imported.

    Args:
        name: A registered backend name, usually
            ``SearchedNeighborListConfig.backend``.
        settings: Its settings, usually ``SearchedNeighborListConfig.settings``,
            validated against the section the backend declares. ``None`` and
            an empty mapping give the section's defaults.
        framework: Also look in ``framework``'s group, whose providers keep
            their edges on their device.

    Raises:
        NeighborBackendNotAvailableError: if no backend of that name is
            registered, if it failed to import, if the settings are not valid
            for it, or if what it built does not implement
            :class:`NeighborListBackend`. The message says which.
        DuplicateNeighborBackendError: if two entry points register different
            objects under one name in a group, or one name in two groups.
    """
    entries_by_name = _registered(framework)
    if name not in entries_by_name:
        groups = sorted({entry.group for entry in entries_by_name.values()})
        raise NeighborBackendNotAvailableError(
            f"no neighbour-list backend is registered as {name!r}. The "
            f"registered names are {sorted(entries_by_name)}, from the entry point "
            f"groups {groups or [plugin_group(NEIGHBOR_BACKEND_GROUP, framework)]}."
        )
    discovered = _load(name, entries_by_name[name])
    if not discovered.loaded:
        raise NeighborBackendNotAvailableError(
            f"the neighbour-list backend {name!r} is registered but did not "
            f"import on this machine: {discovered.reason}. No other backend is "
            f"substituted."
        )
    backend = _build(name, discovered.factory, dict(settings or {}))
    if not isinstance(backend, NeighborListBackend):
        raise NeighborBackendNotAvailableError(
            f"the entry point {name!r} built a {type(backend).__name__}, which "
            f"has no search(positions, cutoff, geometry) method."
        )
    return backend, entries_by_name[name].group


def _build(name: str, factory: Any, settings: dict[str, Any]) -> Any:
    """Call ``factory`` with its settings validated against its own section."""
    section = getattr(factory, "settings_section", None)
    if section is None:
        if settings:
            raise NeighborBackendNotAvailableError(
                f"the neighbour-list backend {name!r} takes no settings, and "
                f"{sorted(settings)} were given."
            )
        return factory()
    if not (isinstance(section, type) and issubclass(section, ConfigSection)):
        raise NeighborBackendNotAvailableError(
            f"the neighbour-list backend {name!r} declares a settings_section "
            f"that is not a ConfigSection subclass: {section!r}."
        )
    try:
        validated = section.model_validate(settings)
    except ValidationError as failure:
        reported = with_key_suggestions(section, settings, failure) or failure
        raise NeighborBackendNotAvailableError(
            f"the settings of the neighbour-list backend {name!r} are not "
            f"valid: {reported}"
        ) from reported
    return factory(validated)


def resolve_neighbor_backend(
    config: SearchedNeighborListConfig | None = None,
    default: str = DEFAULT_NEIGHBOR_BACKEND,
) -> NeighborListBackend:
    """The backend a graph builder uses: the one the config names, or ``default``.

    Args:
        config: The ``neighbor_list`` section. ``None`` names no backend.
        default: The framework's default, used when the config names none.

    Raises:
        NeighborBackendNotAvailableError: if the backend is not registered,
            did not import or refused its settings, as
            :func:`get_neighbor_backend` does. No other backend is tried.
        DuplicateNeighborBackendError: if two entry points register different
            objects under one name in a group, or one name in two groups.
    """
    config = config or SearchedNeighborListConfig()
    if config.backend is None:
        return get_neighbor_backend(default)
    return get_neighbor_backend(config.backend, config.settings)
