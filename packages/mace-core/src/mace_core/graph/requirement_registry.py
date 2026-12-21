"""The batch requirement registry: one :class:`BatchRequirement` class per
kind, found through entry points, and reading a recorded requirement back
through it. Below :mod:`mace_core.graph.layout`, which reads records back, and
re-exported by :mod:`mace_core.batch`.

A kind registers its class in ``mace.batch_requirements`` and may register a
framework builder in ``mace.batch_requirements.<framework>``. Discovery
records import failures, resolution raises, and a kind registered twice is
refused. Resolving a kind imports only its entry point, once per process, and
a kind without a framework builder is looked up once per process too.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from mace_core.entry_points import plugin_group, registered
from mace_core.graph.requirement import BatchRequirement, BatchRequirementError

__all__ = [
    "REQUIREMENT_GROUP",
    "DiscoveredRequirementKind",
    "DuplicateRequirementKindError",
    "RequirementKindNotAvailableError",
    "available_requirement_kinds",
    "get_framework_builder",
    "get_requirement_type",
    "requirement_from_record",
]

#: The entry point group a kind registers its class in.
REQUIREMENT_GROUP = "mace.batch_requirements"


class DuplicateRequirementKindError(RuntimeError):
    """Two entry points registered different objects under one kind."""


class RequirementKindNotAvailableError(BatchRequirementError):
    """A kind was asked for and its class, or its framework builder, could not
    be delivered."""


@dataclass(frozen=True)
class DiscoveredRequirementKind:
    """One entry point, and whether it loaded.

    Attributes:
        kind: The registered kind.
        loaded: Whether importing it succeeded on this machine.
        reason: Why it did not, when it did not.
        target: What the entry point names, when it loaded: the kind's
            :class:`BatchRequirement` class, or a framework builder function.
    """

    kind: str
    loaded: bool
    reason: str = ""
    target: Any = field(default=None, repr=False, compare=False)


def _registered(group: str) -> dict[str, Any]:
    return registered(group, error=DuplicateRequirementKindError, what="kind")


def _load(kind: str, group: str, entry: Any) -> DiscoveredRequirementKind:
    try:
        target = entry.load()
    except Exception as failure:
        return DiscoveredRequirementKind(kind, False, repr(failure))
    if group == REQUIREMENT_GROUP:
        reason = _class_problem(kind, target)
        if reason:
            return DiscoveredRequirementKind(kind, False, reason)
    elif not callable(target):
        return DiscoveredRequirementKind(
            kind, False, f"it names {target!r}, which is not a function"
        )
    return DiscoveredRequirementKind(kind, True, "", target)


def _class_problem(kind: str, target: Any) -> str:
    if not (
        isinstance(target, type)
        and issubclass(target, BatchRequirement)
        and target is not BatchRequirement
    ):
        return f"it names {target!r}, which is not a BatchRequirement subclass"
    if target.kind != kind:
        return (
            f"it names {target.__name__}, of kind {target.kind!r}, not the "
            f"registered {kind!r}"
        )
    return ""


def available_requirement_kinds(
    framework: str | None = None,
) -> list[DiscoveredRequirementKind]:
    """Every entry point of ``mace.batch_requirements``, or of its framework
    group, loaded or not, sorted by kind. Imports every one of them.

    Raises:
        DuplicateRequirementKindError: if two entry points register different
            objects under one kind.
    """
    group = plugin_group(REQUIREMENT_GROUP, framework)
    return [
        _load(kind, group, entry) for kind, entry in sorted(_registered(group).items())
    ]


#: Entry points already resolved in this process, by group and kind; ``None``
#: for a kind its group does not register, so a framework builder that does
#: not exist is looked up once too.
_RESOLVED: dict[tuple[str, str], Any] = {}


def _resolve(kind: str, framework: str | None, required: bool) -> Any:
    group = plugin_group(REQUIREMENT_GROUP, framework)
    key = (group, kind)
    if key not in _RESOLVED:
        _RESOLVED.setdefault(key, _lookup(kind, group))
    target = _RESOLVED[key]
    if target is None and required:
        raise RequirementKindNotAvailableError(
            f"no class is registered for the requirement kind {kind!r}. The "
            f"registered kinds are {sorted(_registered(group))}, from the entry "
            f"point group {group!r}. Install the package that declares it."
        )
    return target


def _lookup(kind: str, group: str) -> Any:
    """What ``group`` registers for ``kind``, or ``None``.

    Raises:
        RequirementKindNotAvailableError: for one that is registered and
            failed to import or is malformed.
    """
    entries_by_name = _registered(group)
    if kind not in entries_by_name:
        return None
    discovered = _load(kind, group, entries_by_name[kind])
    if not discovered.loaded:
        raise RequirementKindNotAvailableError(
            f"the requirement kind {kind!r} in {group!r} is registered but "
            f"cannot be used on this machine: {discovered.reason}."
        )
    return discovered.target


def get_requirement_type(kind: str) -> type[BatchRequirement]:
    """The class registered for ``kind``. Only that entry point is imported.

    Raises:
        RequirementKindNotAvailableError: if no class is registered for the
            kind, or it failed to import or is malformed.
        DuplicateRequirementKindError: if two entry points register
            different objects under one kind.
    """
    return _resolve(kind, None, required=True)


def get_framework_builder(kind: str, framework: str) -> Callable[..., Any] | None:
    """The framework builder of ``kind``, or ``None`` if it registers none.

    A framework builder takes ``(requirement, graph, info, budgets)`` with the
    graph's arrays on their device and returns the fields there.

    Raises:
        RequirementKindNotAvailableError: if one is registered and failed to
            import.
    """
    return _resolve(kind, framework, required=False)


def requirement_from_record(record: Mapping[str, Any]) -> BatchRequirement:
    """The requirement :func:`requirement_record` wrote, rebuilt through its
    kind's registered class. The record is validated as JSON, as strictly as
    on construction: lists become the tuples the parameters declare, a
    parameter the class does not declare is refused at every level, and one
    the record leaves out takes its default.

    Raises:
        BatchRequirementError: for a record without a string kind, that is not JSON
            data, or that does not validate as the kind's class.
        RequirementKindNotAvailableError: if the kind is not registered.
    """
    if not isinstance(record, Mapping) or "kind" not in record:
        raise BatchRequirementError(
            f"the requirement record {record!r} has no 'kind'; it cannot be read back."
        )
    parameters = dict(record)
    kind = parameters.pop("kind")
    if not isinstance(kind, str):
        raise BatchRequirementError(
            f"the requirement record {record!r} names its kind as {kind!r}; a "
            f"kind is a string."
        )
    cls = get_requirement_type(kind)
    try:
        text = json.dumps(parameters)
    except (TypeError, ValueError) as error:
        raise BatchRequirementError(
            f"the record of a {cls.kind!r} requirement is not JSON data: {error}"
        ) from error
    try:
        return cls.model_validate_json(text)
    except ValidationError as error:
        raise BatchRequirementError(
            f"the record of a {cls.kind!r} requirement does not match "
            f"{cls.__name__}: {error}"
        ) from error
