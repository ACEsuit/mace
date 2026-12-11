"""The batch requirement builder registry: one :class:`RequirementBuilder`
per kind, found through entry points, and reading a recorded requirement back
through it. Below :mod:`mace_core.graph.layout`, which reads records back, and
re-exported by :mod:`mace_core.batch`.

A kind registers its host builder in ``mace.batch_requirements`` and may
register a framework builder in ``mace.batch_requirements.<framework>``.
Discovery records import failures, resolution raises, and a kind registered
twice is refused. Resolving a kind imports only its builder, once per process,
and a kind without a framework builder is looked up once per process too.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from pydantic import TypeAdapter, ValidationError

from mace_core.entry_points import plugin_group, registered
from mace_core.graph.requirement import (
    BatchRequirement,
    BatchRequirementError,
    _parameter_hints,
)

__all__ = [
    "REQUIREMENT_GROUP",
    "DiscoveredRequirementBuilder",
    "DuplicateRequirementBuilderError",
    "RequirementBuilder",
    "RequirementBuilderNotAvailableError",
    "available_requirement_builders",
    "get_framework_builder",
    "get_requirement_builder",
    "requirement_from_record",
]

#: The entry point group a kind registers its host builder in.
REQUIREMENT_GROUP = "mace.batch_requirements"


class DuplicateRequirementBuilderError(RuntimeError):
    """Two entry points registered different builders under one kind."""


@dataclass(frozen=True)
class RequirementBuilder:
    """A kind's host builder: the type of its requirement and four functions.

    Each function is module level, so a worker reaches it by importing the
    kind's entry point, never by unpickling it.

    Attributes:
        requirement_type: The requirement's class; its ``kind`` is the entry
            point name.
        build: ``(requirement, view, budgets) -> {field: array}``. ``budgets``
            maps each own dimension to its padded size, or is ``None`` when
            the batch is not padded and each takes its real size.
        measure: ``(requirement, view) -> {own dimension: real size}``, with
            nothing built.
        validate: Per structure, in ``graph_sample`` (a loader worker, a
            calculator call): ``(requirement, structure)``; raises
            :class:`BatchRequirementError` for a structure the requirement
            cannot serve, naming the reason and the fix.
        check_fields: ``(requirement, graph, info)``; raises for fields whose
            values are inconsistent. A batch-level check: tests, provider
            conformance and ``validate=True``, never per training batch.
    """

    requirement_type: type[BatchRequirement]
    build: Callable[..., Mapping[str, Any]]
    measure: Callable[..., Mapping[str, int]]
    validate: Callable[..., None]
    check_fields: Callable[..., None]


class RequirementBuilderNotAvailableError(BatchRequirementError):
    """A kind was asked for and its builder could not be delivered."""


@dataclass(frozen=True)
class DiscoveredRequirementBuilder:
    """One entry point, and whether it loaded.

    Attributes:
        kind: The registered kind.
        loaded: Whether importing it succeeded on this machine.
        reason: Why it did not, when it did not.
        builder: What the entry point names, when it loaded: the kind's
            :class:`RequirementBuilder`, or a framework builder function.
    """

    kind: str
    loaded: bool
    reason: str = ""
    builder: Any = field(default=None, repr=False, compare=False)


def _registered(group: str) -> dict[str, Any]:
    return registered([group], error=DuplicateRequirementBuilderError, what="kind")


def _load(kind: str, group: str, entry: Any) -> DiscoveredRequirementBuilder:
    try:
        builder = entry.load()
    except Exception as failure:
        return DiscoveredRequirementBuilder(kind, False, repr(failure))
    if group == REQUIREMENT_GROUP:
        reason = _builder_problem(kind, builder)
        if reason:
            return DiscoveredRequirementBuilder(kind, False, reason)
    elif not callable(builder):
        return DiscoveredRequirementBuilder(
            kind, False, f"it names {builder!r}, which is not a function"
        )
    return DiscoveredRequirementBuilder(kind, True, "", builder)


def _builder_problem(kind: str, builder: Any) -> str:
    if not isinstance(builder, RequirementBuilder):
        return f"it names {builder!r}, which is not a RequirementBuilder"
    cls = builder.requirement_type
    if not (isinstance(cls, type) and issubclass(cls, BatchRequirement)):
        return f"its requirement_type {cls!r} is not a BatchRequirement subclass"
    if getattr(cls, "kind", None) != kind:
        return (
            f"its requirement_type {cls.__name__} has kind "
            f"{getattr(cls, 'kind', None)!r}, not the registered {kind!r}"
        )
    try:
        _parameter_hints(cls)
    except BatchRequirementError as error:
        return str(error)
    return ""


def available_requirement_builders(
    framework: str | None = None,
) -> list[DiscoveredRequirementBuilder]:
    """Every builder of ``mace.batch_requirements``, or of its framework group,
    loaded or not, sorted by kind. Imports every one of them.

    Raises:
        DuplicateRequirementBuilderError: if two entry points register
            different builders under one kind.
    """
    group = plugin_group(REQUIREMENT_GROUP, framework)
    return [
        _load(kind, group, entry) for kind, entry in sorted(_registered(group).items())
    ]


#: Builders already resolved in this process, by group and kind; ``None`` for
#: a kind its group does not register, so a framework builder that does not
#: exist is looked up once too.
_RESOLVED: dict[tuple[str, str], Any] = {}


def _resolve(kind: str, framework: str | None, required: bool) -> Any:
    group = plugin_group(REQUIREMENT_GROUP, framework)
    key = (group, kind)
    if key not in _RESOLVED:
        _RESOLVED.setdefault(key, _lookup(kind, group))
    builder = _RESOLVED[key]
    if builder is None and required:
        raise RequirementBuilderNotAvailableError(
            f"no builder is registered for the requirement kind {kind!r}. The "
            f"registered kinds are {sorted(_registered(group))}, from the entry "
            f"point group {group!r}. Install the package that declares it."
        )
    return builder


def _lookup(kind: str, group: str) -> Any:
    """The builder ``group`` registers for ``kind``, or ``None``.

    Raises:
        RequirementBuilderNotAvailableError: for one that is registered and
            failed to import or is malformed.
    """
    entries_by_name = _registered(group)
    if kind not in entries_by_name:
        return None
    discovered = _load(kind, group, entries_by_name[kind])
    if not discovered.loaded:
        raise RequirementBuilderNotAvailableError(
            f"the builder of the requirement kind {kind!r} in {group!r} is "
            f"registered but cannot be used on this machine: {discovered.reason}."
        )
    return discovered.builder


def get_requirement_builder(kind: str) -> RequirementBuilder:
    """The host builder of ``kind``. Only that builder is imported.

    Raises:
        RequirementBuilderNotAvailableError: if no builder is registered for
            the kind, or it failed to import or is malformed.
        DuplicateRequirementBuilderError: if two entry points register
            different builders under one kind.
    """
    return _resolve(kind, None, required=True)


def get_framework_builder(kind: str, framework: str) -> Callable[..., Any] | None:
    """The framework builder of ``kind``, or ``None`` if it registers none.

    A framework builder takes ``(requirement, graph, info, budgets)`` with the
    graph's arrays on their device and returns the fields there.

    Raises:
        RequirementBuilderNotAvailableError: if one is registered and failed
            to import.
    """
    return _resolve(kind, framework, required=False)


def requirement_from_record(record: Mapping[str, Any]) -> BatchRequirement:
    """The requirement :func:`requirement_record` wrote, rebuilt through its
    kind's registered type. The record is validated as JSON, strictly, as on
    construction: lists become the tuples and frozensets the parameters
    declare, a parameter the type does not declare is refused at every level,
    and one the record leaves out takes its default, so a record written
    before a type gained a defaulted parameter still reads back.

    Raises:
        BatchRequirementError: for a record without a kind, that is not JSON
            data, or that does not validate as the kind's type.
        RequirementBuilderNotAvailableError: if the kind is not registered.
    """
    if not isinstance(record, Mapping) or "kind" not in record:
        raise BatchRequirementError(
            f"the requirement record {record!r} has no 'kind'; it cannot be read back."
        )
    parameters = dict(record)
    cls = get_requirement_builder(parameters.pop("kind")).requirement_type
    try:
        text = json.dumps(parameters)
    except (TypeError, ValueError) as error:
        raise BatchRequirementError(
            f"the record of a {cls.kind!r} requirement is not JSON data: {error}"
        ) from error
    try:
        return TypeAdapter(cls).validate_json(text, strict=True)
    except ValidationError as error:
        raise BatchRequirementError(
            f"the record of a {cls.kind!r} requirement does not match "
            f"{cls.__name__}: {error}"
        ) from error
