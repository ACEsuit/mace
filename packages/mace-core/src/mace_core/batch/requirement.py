"""The requirement type, how it is recorded, and how a run collects them.

A requirement is a frozen dataclass of plain values, checked against its
declared types on construction. :func:`collect_requirements` deduplicates a
run's requirements into a canonical order and refuses those that would write
the same field or both reorder the edges.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, get_args, get_origin, get_type_hints

from pydantic import TypeAdapter, ValidationError

from mace_core.graph.schema import (
    EDGE_LEVEL,
    GRAPH_CORE,
    GRAPH_LEVEL,
    NODE_LEVEL,
    FieldSpec,
)

__all__ = [
    "EDGE_PERMUTATION",
    "BatchRequirement",
    "BatchRequirementError",
    "build_order",
    "collect_requirements",
    "requirement_record",
]

#: What a builder of a kind that permutes edges returns beside its fields: the
#: permutation of the edge axis, applied to every edge key of the core.
EDGE_PERMUTATION = "edge_permutation"

#: The dimensions a requirement field may name besides its own.
_SHARED_DIMENSIONS = frozenset({NODE_LEVEL, EDGE_LEVEL, GRAPH_LEVEL})


class BatchRequirementError(ValueError):
    """A requirement that is malformed, cannot be built, or refuses a
    structure. The message names the requirement and the fix."""


@dataclass(frozen=True)
class BatchRequirement:
    """What a consumer needs on a batch, as a frozen dataclass of plain values.

    A subclass is a dataclass, frozen like this one (``dataclasses`` refuses
    anything else), sets the two class variables, and declares its fields
    with plain types: ``str``, ``int``, ``float``, ``bool``, a ``Literal``,
    tuples and frozensets of those, or another requirement. Constructing one
    checks every value against its declared type.

    Attributes:
        kind: Names the builder, the entry point name in
            ``mace.batch_requirements``.
        field_prefix: Unique across kinds. The requirement's fields are named
            ``<prefix>_<name>`` and its own dimensions ``<prefix>:<name>``.
    """

    kind: ClassVar[str]
    field_prefix: ClassVar[str]

    def __post_init__(self) -> None:
        cls = type(self)
        for name in ("kind", "field_prefix"):
            value = getattr(cls, name, None)
            if not isinstance(value, str) or not value.isidentifier():
                raise BatchRequirementError(
                    f"{cls.__name__}.{name} is {value!r}; a requirement names "
                    f"its {name} as a Python identifier."
                )
        for name, hint in _field_hints(cls).items():
            try:
                TypeAdapter(hint).validate_python(getattr(self, name), strict=True)
            except ValidationError as error:
                raise BatchRequirementError(
                    f"{cls.__name__}.{name} is {getattr(self, name)!r}, which is "
                    f"not a {hint!r} as declared."
                ) from error

    def fields(self) -> Mapping[str, FieldSpec]:
        """The fields its builder writes, by name, each ``<prefix>_<name>``.
        A shape may name the requirement's own dimensions beside ``n_nodes``,
        ``n_edges`` and ``n_graphs``."""
        raise NotImplementedError

    def own_dims(self) -> Mapping[str, int]:
        """Its own padded dimensions, each ``<prefix>:<name>``, with the floor
        no padded batch goes below, at least 1."""
        return {}

    def reads(self) -> frozenset[str]:
        """The keys of :class:`BatchHostView` its builder reads."""
        return frozenset()

    def permutes_edges(self) -> bool:
        """Whether its builder returns :data:`EDGE_PERMUTATION`. Such a
        requirement is built first, and a run has at most one."""
        return False


def _field_hints(cls: type[BatchRequirement]) -> dict[str, Any]:
    """The declared type of each field, checked to be one a record carries.

    Raises:
        BatchRequirementError: naming the field typed otherwise.
    """
    hints = get_type_hints(cls)
    fields = {item.name: hints[item.name] for item in dataclasses.fields(cls)}
    for name, hint in fields.items():
        if not _plain(hint):
            raise BatchRequirementError(
                f"{cls.__name__}.{name} is typed {hint!r}. A requirement holds "
                f"plain values only (str, int, float, bool, a Literal, tuples "
                f"and frozensets of those, another requirement), so it pickles "
                f"without code and is recorded with the layout."
            )
    return fields


def _plain(hint: Any) -> bool:
    origin = get_origin(hint)
    if origin in (tuple, frozenset):
        return all(_plain(a) for a in get_args(hint) if a is not Ellipsis)
    if origin is Literal or hint in (str, int, float, bool):
        return True
    return (
        isinstance(hint, type)
        and issubclass(hint, BatchRequirement)
        and hint is not BatchRequirement
    )


def requirement_record(requirement: BatchRequirement) -> dict[str, Any]:
    """``requirement`` as JSON-ready data: its kind and its fields. Tuples
    become lists, frozensets sorted lists."""
    record: dict[str, Any] = {"kind": requirement.kind}
    for item in dataclasses.fields(requirement):
        record[item.name] = _encode(getattr(requirement, item.name))
    return record


def _encode(value: Any) -> Any:
    if isinstance(value, BatchRequirement):
        return requirement_record(value)
    if isinstance(value, tuple):
        return [_encode(element) for element in value]
    if isinstance(value, frozenset):
        encoded = [_encode(element) for element in value]
        return sorted(encoded, key=lambda element: json.dumps(element, sort_keys=True))
    return value


def collect_requirements(
    requirements: Iterable[BatchRequirement],
) -> tuple[BatchRequirement, ...]:
    """The requirements of a run: equal ones once, in a canonical order.

    Raises:
        BatchRequirementError: for a value that is not a requirement, a field
            or own dimension named outside its prefix or after a core key, a
            field naming an undeclared dimension, two kinds sharing a prefix,
            two kinds that permute edges, or two requirements declaring the
            same field; the message names both.
    """
    unique = set()
    for requirement in requirements:
        if not isinstance(requirement, BatchRequirement):
            raise BatchRequirementError(f"{requirement!r} is not a BatchRequirement.")
        unique.add(requirement)
    ordered = tuple(sorted(unique, key=_sort_key))
    owners: dict[str, BatchRequirement] = {}
    prefixes: dict[str, str] = {}
    permuting = [r for r in ordered if r.permutes_edges()]
    if len(permuting) > 1:
        raise BatchRequirementError(
            f"{permuting[0]!r} and {permuting[1]!r} both permute the edges; a "
            f"batch has one edge order."
        )
    for requirement in ordered:
        seen = prefixes.setdefault(requirement.field_prefix, requirement.kind)
        if seen != requirement.kind:
            raise BatchRequirementError(
                f"the kinds {seen!r} and {requirement.kind!r} share the field "
                f"prefix {requirement.field_prefix!r}; a prefix belongs to one "
                f"kind."
            )
        own = _checked_own_dims(requirement)
        for name, spec in requirement.fields().items():
            _check_field(requirement, name, spec, own)
            if name in owners:
                raise BatchRequirementError(
                    f"{owners[name]!r} and {requirement!r} both declare the "
                    f"field {name!r}. Each field is built by one requirement."
                )
            owners[name] = requirement
    return ordered


def _sort_key(requirement: BatchRequirement) -> tuple[str, str]:
    record = json.dumps(requirement_record(requirement), sort_keys=True)
    return requirement.kind, record


def _checked_own_dims(requirement: BatchRequirement) -> dict[str, int]:
    own = dict(requirement.own_dims())
    for name, floor in own.items():
        if not name.startswith(f"{requirement.field_prefix}:"):
            raise BatchRequirementError(
                f"{requirement!r} declares the own dimension {name!r}; its own "
                f"dimensions are named '{requirement.field_prefix}:<name>'."
            )
        if type(floor) is not int or floor < 1:
            raise BatchRequirementError(
                f"{requirement!r} gives its dimension {name!r} the floor "
                f"{floor!r}; a floor is an integer of at least 1, so a padded "
                f"batch always has a row to put padding in."
            )
    return own


def _check_field(
    requirement: BatchRequirement,
    name: str,
    spec: FieldSpec,
    own: Mapping[str, int],
) -> None:
    if name in GRAPH_CORE or name == EDGE_PERMUTATION:
        raise BatchRequirementError(
            f"{requirement!r} declares the field {name!r}, which is named like a "
            f"key of the graph core. Name it '{requirement.field_prefix}_<name>'."
        )
    if not name.startswith(f"{requirement.field_prefix}_"):
        raise BatchRequirementError(
            f"{requirement!r} declares the field {name!r}; its fields are named "
            f"'{requirement.field_prefix}_<name>'."
        )
    if not isinstance(spec, FieldSpec) or not spec.required:
        raise BatchRequirementError(
            f"{requirement!r} declares {name!r} as {spec!r}; a requirement field "
            f"is a required FieldSpec, since its fields come all together."
        )
    for dimension in spec.shape:
        if isinstance(dimension, str) and not (
            dimension in _SHARED_DIMENSIONS or dimension in own
        ):
            raise BatchRequirementError(
                f"{requirement!r} declares {name!r} over the dimension "
                f"{dimension!r}, which is neither n_nodes, n_edges, n_graphs nor "
                f"one of its own dimensions {sorted(own)}."
            )


def build_order(
    requirements: Iterable[BatchRequirement],
) -> list[BatchRequirement]:
    """The requirements in the order they are built: a kind that permutes the
    edges first, since every other kind's edge-level reads follow it."""
    return sorted(requirements, key=lambda r: not r.permutes_edges())
