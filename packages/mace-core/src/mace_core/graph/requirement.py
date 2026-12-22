"""The batch requirement type, how it is recorded, and how a run collects them.

A requirement is a frozen config section of plain values, checked strictly
against its declared types on construction. :func:`collect_requirements`
deduplicates a run's requirements into a canonical order and refuses those
that would write the same field or own dimension. Also here: the keys a
requirement may read when it is built (:data:`HOST_VIEW_KEYS`), the batch it
reads them from (:class:`BatchHostView`) and the structure it validates
(:class:`StructureHostView`).

It sits below :mod:`mace_core.graph.layout`, which holds a run's
requirements, and :func:`~mace_core.graph.graph_sample`, which validates each
structure against them. Building them on a batch is :mod:`mace_core.batch`'s,
which re-exports everything here.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, get_args, get_origin

import numpy as np
from pydantic import ConfigDict, ValidationInfo, field_validator

from mace_core.config.base import ConfigSection
from mace_core.graph.info import GraphInfo, PaddingInfo
from mace_core.graph.schema import (
    EDGE_LEVEL,
    GRAPH_CORE,
    GRAPH_LEVEL,
    NODE_LEVEL,
    FieldSpec,
)

__all__ = [
    "HOST_VIEW_KEYS",
    "BatchHostView",
    "BatchRequirement",
    "BatchRequirementError",
    "StructureHostView",
    "collect_requirements",
    "requirement_record",
]

#: The keys of a collated batch a requirement may read, beside the declared
#: per-structure inputs. Nothing that depends on positions or parameters.
HOST_VIEW_KEYS: frozenset[str] = frozenset(
    {"ptr", "cell", "pbc", "unit_shifts", "edge_index"}
)

#: The dimensions a requirement field may name besides its own.
_SHARED_DIMENSIONS = frozenset({NODE_LEVEL, EDGE_LEVEL, GRAPH_LEVEL})

#: The parameter types a requirement record carries, as a message lists them.
_PLAIN_TYPES = (
    "str, int, float, bool, a Literal of str, int or bool values, tuples of "
    "those, another requirement"
)


class BatchRequirementError(ValueError):
    """A requirement that is malformed, cannot be built, or refuses a
    structure. The message names the requirement and the fix."""


class BatchRequirement(ConfigSection):
    """What a consumer needs on a batch, as a frozen section of plain values.

    A subclass sets the two class variables and declares its parameters with
    plain types: ``str``, ``int``, ``float``, ``bool``, a ``Literal`` of
    ``str``, ``int`` or ``bool`` values, tuples of those, or another
    requirement, whose value is then exactly that class. A class declaring
    anything else is a ``TypeError`` once its annotations resolve, when it is
    defined or, for a type its module defines later, when it is first used, so
    every requirement pickles by reference to its class and is recorded with
    the layout.

    Construction checks every parameter strictly, as pydantic does: a tuple
    takes a tuple, an ``int`` is not a ``bool``, and an ``int`` given for a
    ``float`` is held as a float. A float is never NaN, which equals nothing,
    and ``-0.0`` is held as ``0.0``, so equal requirements are collected once
    and record the same way. A collection whose order means nothing is a
    tuple the subclass puts in a canonical order.

    Attributes:
        kind: Names the requirement, the entry point name in
            ``mace.batch_requirements``, which names the class.
        field_prefix: Unique across kinds. The requirement's batch fields are
            named ``<prefix>_<name>`` and its own dimensions
            ``<prefix>:<name>``. It names what the fields hold, which need
            not be the kind.
    """

    model_config = ConfigDict(strict=True)

    kind: ClassVar[str]
    field_prefix: ClassVar[str]

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        for name in ("kind", "field_prefix"):
            value = getattr(cls, name, None)
            if not isinstance(value, str) or not value.isidentifier():
                raise TypeError(
                    f"{cls.__name__}.{name} is {value!r}; a requirement names "
                    f"its {name} as a Python identifier."
                )

    @classmethod
    def __pydantic_on_complete__(cls) -> None:
        super().__pydantic_on_complete__()
        for name, field in cls.model_fields.items():
            if not _plain(field.annotation):
                raise TypeError(
                    f"{cls.__name__}.{name} is typed {_type_name(field.annotation)}. "
                    f"A requirement holds plain values only ({_PLAIN_TYPES}), so "
                    f"it pickles without code and is recorded with the layout."
                )

    @field_validator("*", mode="after")
    @classmethod
    def _held_canonically(cls, value: Any, info: ValidationInfo) -> Any:
        """Refuse NaN and a nested requirement of a subclass of its declared
        type, whose record would read back as the declared type; hold
        ``-0.0`` as ``0.0``."""
        assert info.field_name is not None
        hint = cls.model_fields[info.field_name].annotation
        return _canonical(value, hint, f"{cls.__name__}.{info.field_name}")

    def batch_fields(self) -> Mapping[str, FieldSpec]:
        """The fields it builds, by name, each ``<prefix>_<name>``.
        A shape may name the requirement's own dimensions beside ``n_nodes``,
        ``n_edges`` and ``n_graphs``."""
        raise NotImplementedError

    def own_dims(self) -> Mapping[str, int]:
        """Its own padded dimensions, each ``<prefix>:<name>``, with the floor
        no padded batch goes below, at least 1."""
        return {}

    def reads(self) -> frozenset[str]:
        """The keys of the batch it reads when it is built, which its
        :class:`BatchHostView` holds: from :data:`HOST_VIEW_KEYS` and the
        declared per-structure inputs."""
        return frozenset()

    def measure(self, view: BatchHostView) -> Mapping[str, int]:
        """The real size of each own dimension on this batch, with nothing
        built. Asked only of a requirement that declares own dimensions."""
        raise NotImplementedError

    def build(
        self, view: BatchHostView, budgets: Mapping[str, int] | None
    ) -> Mapping[str, Any]:
        """Its fields on the host batch ``view``, by name.

        Args:
            view: What it reads, with the batch's info.
            budgets: The padded size of each own dimension, or ``None`` when
                the batch is not padded and each takes its real size.
        """
        raise NotImplementedError

    def check_fields(self, graph: Mapping[str, Any], info: GraphInfo) -> None:
        """Refuse fields whose values are inconsistent. A batch-level check:
        tests, provider conformance and ``validate=True``, never per training
        batch.

        Args:
            graph: The built batch as host numpy arrays, for reading only,
                whatever framework and device it lives on. A two-byte float
                is widened to float32.
            info: Its ``GraphInfo``.

        Raises:
            BatchRequirementError: naming the field and what is wrong.
        """
        raise NotImplementedError

    def validate_structure(self, structure: StructureHostView) -> None:
        """Refuse one structure the requirement cannot serve. It runs per
        structure, in ``graph_sample`` (a loader worker, a calculator call),
        and serves every structure unless a subclass says otherwise.

        Raises:
            BatchRequirementError: naming the reason and the fix.
        """
        del structure


def _plain(hint: Any) -> bool:
    origin = get_origin(hint)
    if origin is tuple:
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


def _canonical(value: Any, hint: Any, where: str) -> Any:
    """``value``, already validated as ``hint``, with ``-0.0`` as ``0.0``.

    Raises:
        ValueError: for NaN, or a nested requirement that is not exactly of
            its declared class.
    """
    if isinstance(value, float):
        if math.isnan(value):
            raise ValueError(
                f"{where} holds NaN. A NaN equals nothing, so a requirement "
                f"holding one is never recognised as built already; give a number"
            )
        return value + 0.0
    if isinstance(value, tuple):
        arguments = get_args(hint)
        variadic = len(arguments) == 2 and arguments[1] is Ellipsis
        return tuple(
            _canonical(element, arguments[0 if variadic else i], f"{where}[{i}]")
            for i, element in enumerate(value)
        )
    if isinstance(value, BatchRequirement) and type(value) is not hint:
        raise ValueError(
            f"{where} is of class {type(value).__name__}, a subclass of the "
            f"declared {_type_name(hint)}. Its record reads back as the declared "
            f"class, so the value is of exactly that class; to hold the "
            f"subclass, declare the parameter with it"
        )
    return value


def _type_name(hint: Any) -> str:
    """``hint`` as written in an annotation: ``float``, ``tuple[str, ...]``."""
    return hint.__name__ if isinstance(hint, type) else repr(hint)


def requirement_record(requirement: BatchRequirement) -> dict[str, Any]:
    """``requirement`` as JSON-ready data: its kind and its parameters. Tuples
    become lists; a nested requirement is the record of its parameters, since
    its declared class names its kind."""
    return {"kind": requirement.kind, **requirement.model_dump(mode="json")}


def collect_requirements(
    requirements: Iterable[BatchRequirement],
) -> tuple[BatchRequirement, ...]:
    """The requirements of a run: equal ones once, in a canonical order.

    Raises:
        BatchRequirementError: for one requirement given in place of the
            collection (a pydantic model iterates over its parameters), a
            value that is not a requirement, a field
            or own dimension named outside its prefix, a field named as a key
            of the graph core, a field naming an undeclared dimension, two
            kinds sharing a prefix, or two requirements declaring the same
            field or the same own dimension; the message names both.
    """
    if isinstance(requirements, BatchRequirement):
        raise BatchRequirementError(
            f"{requirements!r} is one batch requirement, not a collection of "
            f"them; pass a list of requirements."
        )
    unique = set()
    for requirement in requirements:
        if not isinstance(requirement, BatchRequirement):
            raise BatchRequirementError(f"{requirement!r} is not a BatchRequirement.")
        unique.add(requirement)
    ordered = tuple(sorted(unique, key=_sort_key))
    owners: dict[str, BatchRequirement] = {}
    dimension_owners: dict[str, BatchRequirement] = {}
    prefixes: dict[str, str] = {}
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


@dataclass(frozen=True, eq=False)
class BatchHostView:
    """The host arrays of a collated, padded batch that a requirement reads,
    and the batch's :class:`~mace_core.graph.GraphInfo`.

    Sizes and padding come from ``info``, never from keys of the dict.

    Attributes:
        arrays: The keys the requirement reads, as host numpy copies.
        info: The batch's info, with its padding set.
    """

    arrays: Mapping[str, np.ndarray]
    info: GraphInfo

    def __post_init__(self) -> None:
        if not isinstance(self.info, GraphInfo):
            raise BatchRequirementError(
                "a BatchHostView needs the batch's GraphInfo: a requirement "
                "takes sizes and padding from it, never from the dict."
            )
        padding_of(self.info)

    def __contains__(self, key: object) -> bool:
        return key in self.arrays

    def __iter__(self) -> Iterator[str]:
        return iter(self.arrays)

    def __getitem__(self, key: str) -> np.ndarray:
        if key not in self.arrays:
            raise BatchRequirementError(
                f"the requirement reads {key!r}, which it does not declare in "
                f"reads(): {sorted(self.arrays)}."
            )
        return self.arrays[key]


def padding_of(info: GraphInfo) -> PaddingInfo:
    """The padding record of a batch requirements are built on.

    Raises:
        BatchRequirementError: for a batch that has not been through
            ``pad_batch``.
    """
    if info.padding is None:
        raise BatchRequirementError(
            "the batch has not been through pad_batch, so its padding is "
            "unknown. Requirements are built on the padded batch; pad it "
            "first, NoPadding included."
        )
    return info.padding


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
