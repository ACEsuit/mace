"""The batch requirement type, how it is recorded, and how a run collects them.

A requirement is a frozen dataclass of plain values, checked against its
declared types on construction. :func:`collect_requirements` deduplicates a
run's requirements into a canonical order and refuses those that would write
the same field or own dimension, or both reorder the edges. Also here: the
keys a builder may read (:data:`HOST_VIEW_KEYS`) and the structure a
requirement validates (:class:`StructureHostView`).

It sits below :mod:`mace_core.graph.layout`, which holds a run's
requirements, and :func:`~mace_core.graph.graph_sample`, which validates each
structure against them. Building them on a batch is :mod:`mace_core.batch`'s,
which re-exports everything here.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, get_args, get_origin, get_type_hints

import numpy as np
from pydantic import ConfigDict, TypeAdapter, ValidationError

from mace_core.graph.schema import (
    EDGE_LEVEL,
    GRAPH_CORE,
    GRAPH_LEVEL,
    NODE_LEVEL,
    FieldSpec,
)

__all__ = [
    "EDGE_PERMUTATION",
    "HOST_VIEW_KEYS",
    "BatchRequirement",
    "BatchRequirementError",
    "StructureHostView",
    "build_order",
    "collect_requirements",
    "requirement_record",
]

#: What a builder of a kind that permutes edges returns beside its fields: the
#: permutation of the edge axis, applied to every edge key of the core.
EDGE_PERMUTATION = "edge_permutation"

#: The keys of a collated batch a builder may read, beside the declared
#: per-structure inputs. Nothing that depends on positions or parameters.
HOST_VIEW_KEYS: frozenset[str] = frozenset(
    {"ptr", "cell", "pbc", "unit_shifts", "edge_index"}
)

#: The dimensions a requirement field may name besides its own.
_SHARED_DIMENSIONS = frozenset({NODE_LEVEL, EDGE_LEVEL, GRAPH_LEVEL})

#: How a requirement's parameters are validated, on construction and when a
#: record is read back: strictly, and with no parameter beyond the declared
#: ones.
_VALIDATION = ConfigDict(extra="forbid", strict=True)


class BatchRequirementError(ValueError):
    """A requirement that is malformed, cannot be built, or refuses a
    structure. The message names the requirement and the fix."""


@dataclass(frozen=True)
class BatchRequirement:
    """What a consumer needs on a batch, as a frozen dataclass of plain values.

    A subclass is decorated with ``@dataclass(frozen=True)``, sets the two
    class variables, and declares its parameters with plain types: ``str``,
    ``int``, ``float``, ``bool``, a ``Literal`` of ``str``, ``int`` or
    ``bool`` values, tuples and frozensets of those, or another requirement.
    Constructing one checks every parameter against its declared type,
    strictly, and keeps the checked value: a declared ``float`` holds a
    Python float, a declared frozenset given as a tuple, list or set holds a
    frozenset. A float is never NaN, which equals
    nothing, so two equal requirements would not be collected once.

    Attributes:
        kind: Names the builder, the entry point name in
            ``mace.batch_requirements``.
        field_prefix: Unique across kinds. The requirement's batch fields are
            named ``<prefix>_<name>`` and its own dimensions
            ``<prefix>:<name>``. It names what the fields hold, which need
            not be the kind: edge order builds edge runs.
    """

    __pydantic_config__ = _VALIDATION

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
        for name, hint in _parameter_hints(cls).items():
            value = getattr(self, name)
            try:
                checked = _adapter(hint).validate_python(
                    _as_declared_collection(value, hint), strict=True
                )
            except ValidationError as error:
                reason = error.errors()[0]["msg"]
                raise BatchRequirementError(
                    f"{cls.__name__}.{name} is {value!r}, and it is declared "
                    f"{_type_name(hint)}: {reason}."
                ) from error
            if _holds_nan(checked):
                raise BatchRequirementError(
                    f"{cls.__name__}.{name} is {value!r}, which holds NaN. A NaN "
                    f"equals nothing, so a requirement holding one is never "
                    f"recognised as built already; give a number."
                )
            object.__setattr__(self, name, checked)

    def batch_fields(self) -> Mapping[str, FieldSpec]:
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


def _parameter_hints(cls: type[BatchRequirement]) -> dict[str, Any]:
    """The declared type of each parameter, checked to be one a record carries.

    Raises:
        BatchRequirementError: naming a class that is not a dataclass of its
            own, an annotation that does not resolve, or a parameter typed
            otherwise.
    """
    if "__dataclass_fields__" not in vars(cls):
        raise BatchRequirementError(
            f"{cls.__name__} subclasses BatchRequirement without being a "
            f"dataclass itself, so its parameters are not declared. Decorate it "
            f"with @dataclass(frozen=True)."
        )
    try:
        hints = get_type_hints(cls)
    except (NameError, TypeError) as error:
        raise BatchRequirementError(
            f"the annotations of {cls.__name__} do not resolve: {error}. Declare "
            f"its parameters with types its module defines or imports."
        ) from error
    parameters = {item.name: hints[item.name] for item in dataclasses.fields(cls)}
    for name, hint in parameters.items():
        if not _plain(hint):
            raise BatchRequirementError(
                f"{cls.__name__}.{name} is typed {_type_name(hint)}. A requirement "
                f"holds plain values only (str, int, float, bool, a Literal of "
                f"str, int or bool values, tuples and frozensets of those, "
                f"another requirement), so it pickles without code and is "
                f"recorded with the layout."
            )
    return parameters


def _plain(hint: Any) -> bool:
    origin = get_origin(hint)
    if origin in (tuple, frozenset):
        return all(_plain(a) for a in get_args(hint) if a is not Ellipsis)
    if origin is Literal:
        return all(type(value) in (str, int, bool) for value in get_args(hint))
    if hint in (str, int, float, bool):
        return True
    return (
        isinstance(hint, type)
        and issubclass(hint, BatchRequirement)
        and hint is not BatchRequirement
    )


def _adapter(hint: Any) -> TypeAdapter[Any]:
    """The validator of one parameter. A nested requirement carries
    :data:`_VALIDATION` itself; pydantic takes no config beside it."""
    if dataclasses.is_dataclass(hint):
        return TypeAdapter(hint)
    return TypeAdapter(hint, config=_VALIDATION)


def _as_declared_collection(value: Any, hint: Any) -> Any:
    """``value`` as the frozenset or tuple ``hint`` declares, when it is a
    collection of another kind: a set, list or tuple for a frozenset, a list
    for a tuple. A requirement is immutable, so it holds its own collections.
    Elements are converted the same way; anything else is left for the
    strict check to refuse."""
    origin, arguments = get_origin(hint), get_args(hint)
    if origin is frozenset and isinstance(value, set | frozenset | list | tuple):
        return frozenset(_as_declared_collection(v, arguments[0]) for v in value)
    if origin is tuple and isinstance(value, list | tuple):
        variadic = len(arguments) == 2 and arguments[1] is Ellipsis
        if variadic or len(arguments) == len(value):
            return tuple(
                _as_declared_collection(v, arguments[0 if variadic else i])
                for i, v in enumerate(value)
            )
    return value


def _holds_nan(value: Any) -> bool:
    if isinstance(value, float):
        return value != value
    if isinstance(value, tuple | frozenset):
        return any(_holds_nan(element) for element in value)
    return False


def _type_name(hint: Any) -> str:
    """``hint`` as written in an annotation: ``float``, ``tuple[str, ...]``."""
    return hint.__name__ if isinstance(hint, type) else repr(hint)


def requirement_record(requirement: BatchRequirement) -> dict[str, Any]:
    """``requirement`` as JSON-ready data: its kind and its parameters. Tuples
    become lists and frozensets sorted lists; a nested requirement is the
    record of its parameters, since its declared type names its kind."""
    return {"kind": requirement.kind, **_parameters(requirement)}


def _parameters(requirement: BatchRequirement) -> dict[str, Any]:
    return {
        item.name: _encode(getattr(requirement, item.name))
        for item in dataclasses.fields(requirement)
    }


def _encode(value: Any) -> Any:
    if isinstance(value, BatchRequirement):
        return _parameters(value)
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
            or own dimension named outside its prefix, a field named as a key
            of the graph core or as the edge permutation, a field naming an undeclared
            dimension, two kinds sharing a prefix, two kinds that permute
            edges, or two requirements declaring the same field or the same
            own dimension; the message names both.
    """
    unique = set()
    for requirement in requirements:
        if not isinstance(requirement, BatchRequirement):
            raise BatchRequirementError(f"{requirement!r} is not a BatchRequirement.")
        unique.add(requirement)
    ordered = tuple(sorted(unique, key=_sort_key))
    owners: dict[str, BatchRequirement] = {}
    dimension_owners: dict[str, BatchRequirement] = {}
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
        for dimension in own:
            first = dimension_owners.setdefault(dimension, requirement)
            if first is not requirement:
                raise BatchRequirementError(
                    f"{first!r} and {requirement!r} both declare the own dimension "
                    f"{dimension!r}. A dimension has one size per batch, so it "
                    f"belongs to one requirement; name each after its parameters."
                )
        for name, spec in requirement.batch_fields().items():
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
    if name == EDGE_PERMUTATION:
        raise BatchRequirementError(
            f"{requirement!r} declares the field {name!r}, the name reserved for "
            f"the permutation a builder returns beside its fields. Choose another "
            f"name."
        )
    if name in GRAPH_CORE:
        raise BatchRequirementError(
            f"{requirement!r} declares the field {name!r}, which is a key of the "
            f"graph core. Choose another name after the prefix."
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


@dataclass(frozen=True, eq=False)
class StructureHostView:
    """One structure as a requirement's ``validate`` sees it.

    Attributes:
        n_atoms: How many atoms it has.
        cell: ``[3, 3]`` its parsed cell, Angstrom; zero without one. A copy.
        pbc: Its periodicity per axis.
        inputs: Its declared per-structure inputs, by name, each a copy.
    """

    n_atoms: int
    cell: np.ndarray
    pbc: tuple[bool, bool, bool]
    inputs: Mapping[str, np.ndarray]
