"""The builder registry: one :class:`RequirementBuilder` per kind, found
through entry points, and reading a recorded requirement back through it.

A kind registers its host builder in ``mace.batch_requirements`` and may
register a framework builder in ``mace.batch_requirements.<framework>``.
Discovery records import failures, resolution raises, and a kind registered
twice is refused. Resolving a kind imports only its builder, once per process.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, get_args, get_origin

from pydantic import TypeAdapter, ValidationError

from mace_core.batch.requirement import (
    BatchRequirement,
    BatchRequirementError,
    _field_hints,
)
from mace_core.entry_points import plugin_group, registered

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
        validate: ``(requirement, structure)``; raises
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
        _field_hints(cls)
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


#: Builders already resolved in this process, by group and kind.
_RESOLVED: dict[tuple[str, str], Any] = {}


def _resolve(kind: str, framework: str | None, required: bool) -> Any:
    group = plugin_group(REQUIREMENT_GROUP, framework)
    key = (group, kind)
    if key in _RESOLVED:
        return _RESOLVED[key]
    registered = _registered(group)
    if kind not in registered:
        if not required:
            return None
        raise RequirementBuilderNotAvailableError(
            f"no builder is registered for the requirement kind {kind!r}. The "
            f"registered kinds are {sorted(registered)}, from the entry point "
            f"group {group!r}. Install the package that declares it."
        )
    discovered = _load(kind, group, registered[kind])
    if not discovered.loaded:
        raise RequirementBuilderNotAvailableError(
            f"the builder of the requirement kind {kind!r} in {group!r} is "
            f"registered but cannot be used on this machine: {discovered.reason}."
        )
    _RESOLVED[key] = discovered.builder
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
    kind's registered type. The record is validated as JSON in strict mode:
    lists become the tuples and frozensets the fields declare, and nothing
    else is converted, so a value meets the same check as on construction.

    Raises:
        BatchRequirementError: for a record without a kind, with fields its
            type does not declare at any level, a nested record naming
            another kind, or a value that is not of its declared type.
        RequirementBuilderNotAvailableError: if the kind is not registered.
    """
    if not isinstance(record, Mapping) or "kind" not in record:
        raise BatchRequirementError(
            f"the requirement record {record!r} has no 'kind'; it cannot be read back."
        )
    fields = dict(record)
    cls = get_requirement_builder(fields.pop("kind")).requirement_type
    _check_record(fields, cls)
    try:
        return TypeAdapter(cls).validate_json(json.dumps(fields), strict=True)
    except (TypeError, ValidationError) as error:
        raise BatchRequirementError(
            f"the record of a {cls.kind!r} requirement does not match "
            f"{cls.__name__}: {error}"
        ) from error


def _check_record(fields: Mapping[str, Any], cls: type[BatchRequirement]) -> None:
    """What validation would ignore: fields ``cls`` does not declare, at any
    level, and a nested record naming another kind."""
    declared = {item.name for item in dataclasses.fields(cls)}
    if set(fields) != declared:
        raise BatchRequirementError(
            f"the record of a {cls.kind!r} requirement holds {sorted(fields)}; "
            f"{cls.__name__} declares {sorted(declared)}."
        )
    hints = _field_hints(cls)
    for name, value in fields.items():
        _check_nested(value, hints[name], f"{cls.__name__}.{name}")


def _check_nested(value: Any, hint: Any, where: str) -> None:
    origin = get_origin(hint)
    if origin in (tuple, frozenset) and isinstance(value, list):
        arguments = get_args(hint)
        variadic = origin is frozenset or Ellipsis in arguments
        # A length that differs from the declared one is validation's to refuse.
        for index, element in enumerate(value):
            if variadic or index < len(arguments):
                _check_nested(element, arguments[0 if variadic else index], where)
    elif isinstance(hint, type) and issubclass(hint, BatchRequirement):
        if not isinstance(value, Mapping) or value.get("kind") != hint.kind:
            raise BatchRequirementError(
                f"{where} holds the record {value!r}; it is declared as a "
                f"{hint.kind!r} requirement, so its record names that kind."
            )
        _check_record({key: item for key, item in value.items() if key != "kind"}, hint)
