"""Batch requirements: fields a consumer needs on a batch, declared as data.

A consumer, a model or a kernel backend, declares the fields it needs beyond
the graph core as a frozen :class:`BatchRequirement`. A builder registered for
the requirement's ``kind`` produces them on the collated, padded batch,
wherever batches are built (a loader worker, the calculator, a runtime
adapter) and never inside a forward. The model never learns where a field
came from. Edge order, :class:`mace_core.edges.EdgeOrder`, is the first kind.

**A requirement is data.** Its fields hold plain values only: ``str``,
``int``, ``float``, ``bool``, tuples and frozensets of those, and other
requirements. So it pickles without code, hashes, compares, deduplicates, and
is recorded with the :class:`~mace_core.graph.GraphLayout`. A consumer that
declares nothing pays nothing.

**Builders are found by kind.** A kind registers one
:class:`RequirementBuilder` in the entry point group
``mace.batch_requirements``, and may register a framework builder under
``mace.batch_requirements.<framework>`` for inputs that live on a device. A
worker imports the builder of the kind it is handed, so no callable is ever
pickled. As with the kernel backends, discovery records import failures,
resolution raises, and a kind registered twice is refused. Resolving a kind
imports only its builder, once per process: a scan of the entry points costs
over a millisecond and :func:`~mace_core.graph.graph_sample` validates every
structure against every requirement.

**A requirement changes no number.** A builder reads the host view of the
batch (:class:`BatchHostView`), never positions or parameters, and returns
fields that are a pure function of it; the one kind that reorders anything
(edge order) only permutes the edge axis.

**Padding.** Requirements are built on the padded batch. A builder takes
sizes and padding from the batch's :class:`~mace_core.graph.GraphInfo`, skips
padding structures, and writes the rows it must write for them as self-pairs
on one padding atom (:meth:`BatchHostView.padding_atom`). A requirement's own
dimensions are padded beside nodes, edges and structures:
:func:`requirement_budgets` sizes them under each policy and never below their
floor.

Nothing here imports a framework.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from numbers import Integral
from typing import Any, ClassVar, Literal, get_args, get_origin, get_type_hints

import numpy as np
from pydantic import TypeAdapter, ValidationError

from mace_core.entry_points import plugin_group, registered
from mace_core.graph.info import GraphInfo, PaddingInfo
from mace_core.graph.padding import (
    AutoPadding,
    FixedPadding,
    NoPadding,
    auto_padded_size,
    fixed_padded_size,
    padding_atom,
)
from mace_core.graph.schema import (
    EDGE_KEYS,
    EDGE_LEVEL,
    GRAPH_CORE,
    GRAPH_LEVEL,
    NODE_LEVEL,
    FieldSpec,
)
from mace_core.graph.validation import host_array

__all__ = [
    "EDGE_PERMUTATION",
    "HOST_VIEW_KEYS",
    "REQUIREMENT_GROUP",
    "BatchHostView",
    "BatchRequirement",
    "BatchRequirementError",
    "DiscoveredRequirementBuilder",
    "DuplicateRequirementBuilderError",
    "RequirementBuilder",
    "RequirementBuilderNotAvailableError",
    "StructureHostView",
    "available_requirement_builders",
    "batch_host_view",
    "build_order",
    "build_requirements",
    "check_reads",
    "check_requirement_fields",
    "checked_build",
    "collect_requirements",
    "get_framework_builder",
    "get_requirement_builder",
    "measure_own_dimensions",
    "permute_edges",
    "requirement_budgets",
    "requirement_from_record",
    "requirement_record",
]

#: The entry point group a kind registers its host builder in.
REQUIREMENT_GROUP = "mace.batch_requirements"

#: The keys of a collated batch a builder may read, beside the declared
#: per-structure inputs. Nothing that depends on positions or parameters.
HOST_VIEW_KEYS: frozenset[str] = frozenset(
    {"ptr", "cell", "pbc", "unit_shifts", "edge_index"}
)

#: What a builder of a kind that permutes edges returns beside its fields: the
#: permutation of the edge axis, applied to every edge key of the core.
EDGE_PERMUTATION = "edge_permutation"

#: The dimensions a requirement field may name besides its own.
_SHARED_DIMENSIONS = frozenset({NODE_LEVEL, EDGE_LEVEL, GRAPH_LEVEL})


class BatchRequirementError(ValueError):
    """A requirement that is malformed, cannot be built, or refuses a
    structure. The message names the requirement and the fix."""


class DuplicateRequirementBuilderError(RuntimeError):
    """Two entry points registered different builders under one kind."""


# --- the requirement --------------------------------------------------------------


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
            except ValidationError:
                raise BatchRequirementError(
                    f"{cls.__name__}.{name} is {getattr(self, name)!r}, which is "
                    f"not a {hint!r} as declared."
                ) from None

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


# --- records ----------------------------------------------------------------------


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


def requirement_from_record(record: Mapping[str, Any]) -> BatchRequirement:
    """The requirement :func:`requirement_record` wrote, rebuilt through its
    kind's registered type. Lists become the tuples and frozensets the fields
    declare and nothing else is converted, so every value meets the same
    strict check as on construction.

    Raises:
        BatchRequirementError: for a record without a kind, with fields its
            type does not declare, or with a value that is not of its
            declared type.
        RequirementBuilderNotAvailableError: if the kind is not registered.
    """
    if not isinstance(record, Mapping) or "kind" not in record:
        raise BatchRequirementError(
            f"the requirement record {record!r} has no 'kind'; it cannot be read back."
        )
    fields = dict(record)
    cls = get_requirement_builder(fields.pop("kind")).requirement_type
    return _from_fields(fields, cls)


def _from_fields(fields: Mapping[str, Any], cls: type[BatchRequirement]) -> Any:
    declared = {item.name for item in dataclasses.fields(cls)}
    if set(fields) != declared:
        raise BatchRequirementError(
            f"the record of a {cls.kind!r} requirement holds {sorted(fields)}; "
            f"{cls.__name__} declares {sorted(declared)}."
        )
    hints = _field_hints(cls)
    return cls(
        **{
            name: _decode(value, hints[name], f"{cls.__name__}.{name}")
            for name, value in fields.items()
        }
    )


def _decode(value: Any, hint: Any, where: str) -> Any:
    """``value`` as read from a record, in the container its ``hint`` names."""
    origin = get_origin(hint)
    if origin in (tuple, frozenset):
        if not isinstance(value, list | tuple):
            raise BatchRequirementError(
                f"{where} holds {value!r}; a record writes a {hint!r} as a list."
            )
        arguments = get_args(hint)
        if origin is frozenset or Ellipsis in arguments:
            elements = [arguments[0]] * len(value)
        elif len(value) != len(arguments):
            raise BatchRequirementError(
                f"{where} holds {len(value)} elements; it is declared as "
                f"{hint!r}, which holds {len(arguments)}."
            )
        else:
            elements = list(arguments)
        return origin(
            _decode(element, argument, where)
            for element, argument in zip(value, elements, strict=True)
        )
    if isinstance(hint, type) and issubclass(hint, BatchRequirement):
        if not isinstance(value, Mapping) or value.get("kind") != hint.kind:
            raise BatchRequirementError(
                f"{where} holds the record {value!r}; it is declared as a "
                f"{hint.kind!r} requirement, so its record names that kind."
            )
        return _from_fields(
            {key: item for key, item in value.items() if key != "kind"}, hint
        )
    return value


# --- collection -------------------------------------------------------------------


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


# --- the builder registry ---------------------------------------------------------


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


# --- the host views ---------------------------------------------------------------


@dataclass(frozen=True)
class BatchHostView:
    """The host arrays of a collated, padded batch that a builder reads, and
    the batch's :class:`~mace_core.graph.GraphInfo`.

    Sizes and padding come from ``info``, never from keys of the dict.

    Attributes:
        arrays: The keys the requirement reads, as host numpy arrays.
        info: The batch's info, with its padding set.
    """

    arrays: Mapping[str, np.ndarray]
    info: GraphInfo

    def __post_init__(self) -> None:
        if not isinstance(self.info, GraphInfo):
            raise BatchRequirementError(
                "a BatchHostView needs the batch's GraphInfo: builders take "
                "sizes and padding from it, never from the dict."
            )
        if self.info.padding is None:
            raise BatchRequirementError(
                "the batch has not been through pad_batch, so its padding is "
                "unknown. Requirements are built on the padded batch; pad it "
                "first, NoPadding included."
            )

    def __getitem__(self, key: str) -> np.ndarray:
        if key not in self.arrays:
            raise BatchRequirementError(
                f"the builder reads {key!r}, which its requirement does not "
                f"declare in reads(): {sorted(self.arrays)}."
            )
        return self.arrays[key]

    @property
    def padding(self) -> PaddingInfo:
        """The real sizes of the batch."""
        padding = self.info.padding
        assert padding is not None
        return padding

    def padding_atom(self) -> int | None:
        """The padding atom padding rows are self-pairs on, as
        :func:`~mace_core.graph.padding_atom` gives it."""
        return padding_atom(self.info)


def batch_host_view(
    graph: Mapping[str, Any], info: GraphInfo | None, reads: Iterable[str]
) -> BatchHostView:
    """The host view of ``graph`` holding ``reads``, copied from any device.

    Raises:
        BatchRequirementError: for a missing ``info``, an unpadded batch, or a
            read key the batch does not carry.
    """
    if info is None:
        raise BatchRequirementError(
            "a BatchHostView needs the batch's GraphInfo: builders take sizes "
            "and padding from it, never from the dict."
        )
    reads = frozenset(reads)
    _check_missing(reads, graph)
    return BatchHostView({key: host_array(graph[key]) for key in reads}, info)


def _check_missing(reads: frozenset[str], graph: Mapping[str, Any]) -> None:
    missing = sorted(reads - set(graph))
    if missing:
        raise BatchRequirementError(
            f"a requirement reads {missing}, which the batch does not carry yet. "
            f"Build it once the batch has them: edges, for instance, after a "
            f"device search joined them."
        )


def check_reads(requirement: BatchRequirement, graph: Mapping[str, Any]) -> None:
    """Refuse to build ``requirement`` on a batch missing a key it reads.

    Raises:
        BatchRequirementError: naming the keys.
    """
    _check_missing(requirement.reads(), graph)


def permute_edges(graph: Mapping[str, Any], permutation: Any) -> dict[str, Any]:
    """``graph`` with its edge keys reordered by ``permutation``, numpy or
    torch alike: ``edge_index`` along its columns, the others along rows."""
    result = dict(graph)
    for key in EDGE_KEYS & set(result):
        result[key] = (
            result[key][:, permutation]
            if key == "edge_index"
            else result[key][permutation]
        )
    return result


@dataclass(frozen=True)
class StructureHostView:
    """One structure as :func:`BatchRequirement` validation sees it.

    Attributes:
        n_atoms: Its atoms.
        cell: ``[3, 3]`` its parsed cell, Angstrom; zero without one.
        pbc: Its periodicity per axis.
        inputs: Its declared per-structure inputs, by name.
    """

    n_atoms: int
    cell: np.ndarray
    pbc: tuple[bool, bool, bool]
    inputs: Mapping[str, np.ndarray]


# --- building ---------------------------------------------------------------------


def measure_own_dimensions(
    builder: RequirementBuilder, requirement: BatchRequirement, view: BatchHostView
) -> dict[str, int]:
    """The real size of each own dimension of ``requirement``, as its
    builder's ``measure`` reports it; empty for a requirement without one.

    Raises:
        BatchRequirementError: naming the requirement, for a report that
            misses or adds a dimension, or a size that is not a
            non-negative integer.
    """
    own = requirement.own_dims()
    if not own:
        return {}
    measured = builder.measure(requirement, view)
    if not isinstance(measured, Mapping) or set(measured) != set(own):
        reported = sorted(measured) if isinstance(measured, Mapping) else measured
        raise BatchRequirementError(
            f"the builder of {requirement!r} measured {reported!r}; the "
            f"requirement declares the own dimensions {sorted(own)}."
        )
    sizes: dict[str, int] = {}
    for dimension, size in measured.items():
        if isinstance(size, bool) or not isinstance(size, Integral) or size < 0:
            raise BatchRequirementError(
                f"the builder of {requirement!r} measured {size!r} rows along "
                f"{dimension!r}; a size is a non-negative integer."
            )
        sizes[dimension] = int(size)
    return sizes


def requirement_budgets(
    requirement: BatchRequirement,
    measured: Mapping[str, int],
    policy: NoPadding | FixedPadding | AutoPadding,
) -> dict[str, int] | None:
    """The padded size of each own dimension of ``requirement``, or ``None``
    under ``NoPadding``, where each takes its real size: the ``budgets`` its
    builder is handed.

    ``FixedPadding`` reads ``extra_budgets``; ``AutoPadding`` applies its
    edge rule, headroom then a multiple. Neither goes below the floor.

    Raises:
        PaddingOverflowError: naming the dimension, for a fixed budget the
            batch does not fit under ``on_overflow="error"``.
        BatchRequirementError: for a fixed policy without a budget for an own
            dimension.
    """
    if isinstance(policy, NoPadding):
        return None
    budgets: dict[str, int] = {}
    for dimension, floor in requirement.own_dims().items():
        size = int(measured[dimension])
        if isinstance(policy, AutoPadding):
            budgets[dimension] = max(auto_padded_size(size, policy), floor)
            continue
        if dimension not in policy.extra_budgets:
            raise BatchRequirementError(
                f"FixedPadding.extra_budgets has no budget for {dimension!r}, an "
                f"own dimension of {requirement!r}. Budgets are fixed before the "
                f"first step; measure it over the dataset and set one."
            )
        budget = fixed_padded_size(
            f"rows along {dimension!r}",
            size,
            policy.extra_budgets[dimension],
            policy.on_overflow,
        )
        budgets[dimension] = max(budget, floor)
    return budgets


def checked_build(
    requirement: BatchRequirement,
    built: Mapping[str, Any],
    info: GraphInfo,
    own_sizes: Mapping[str, int],
) -> tuple[dict[str, Any], Any]:
    """The fields a builder returned, checked against what ``requirement``
    declares, and the edge permutation it returned or ``None``.

    Args:
        requirement: The requirement built.
        built: What its builder returned, arrays of any framework.
        info: The batch's info, for ``n_nodes``, ``n_edges`` and ``n_graphs``.
        own_sizes: The size each own dimension must have: its budget, or its
            measured size when the batch is not padded.

    Raises:
        BatchRequirementError: for a missing or extra key, a permutation from
            a requirement that does not permute edges, or a field whose shape
            is not the declared one.
    """
    fields = dict(built)
    permutation = fields.pop(EDGE_PERMUTATION, None)
    if permutation is not None and not requirement.permutes_edges():
        raise BatchRequirementError(
            f"the builder of {requirement!r} returned an edge permutation, and "
            f"the requirement does not permute the edges."
        )
    declared = requirement.fields()
    if set(fields) != set(declared):
        raise BatchRequirementError(
            f"the builder of {requirement!r} returned {sorted(fields)}; the "
            f"requirement declares {sorted(declared)}. A requirement's fields "
            f"come all together."
        )
    sizes = {
        NODE_LEVEL: info.num_nodes,
        EDGE_LEVEL: info.num_edges,
        GRAPH_LEVEL: info.num_graphs,
        **own_sizes,
    }
    for name, spec in declared.items():
        shape = tuple(int(n) for n in fields[name].shape)
        expected = tuple(sizes[d] if isinstance(d, str) else d for d in spec.shape)
        if shape != expected:
            raise BatchRequirementError(
                f"the builder of {requirement!r} wrote {name!r} with shape "
                f"{list(shape)}; it is declared {list(spec.shape)}, which is "
                f"{list(expected)} in this batch."
            )
    return fields, permutation


def build_requirements(
    graph: Mapping[str, Any],
    info: GraphInfo,
    requirements: Iterable[BatchRequirement],
    policy: NoPadding | FixedPadding | AutoPadding,
    *,
    validate: bool = False,
) -> dict[str, Any]:
    """``graph`` with every requirement's fields built: the numpy reference.

    Runs each builder once, on the collated, padded batch, the kind that
    permutes edges first. ``graph`` is not modified. A batch without
    requirements comes back as a copy and no builder is imported.

    Args:
        graph: A padded batch of numpy arrays.
        info: Its ``GraphInfo``, as ``pad_batch`` returned it.
        requirements: The layout's requirements.
        policy: The padding policy the batch was padded under; it sizes the
            requirements' own dimensions.
        validate: Also run each kind's ``check_fields`` on the result, which
            reads its values: for tests, conformance and a hand-built batch.

    Raises:
        BatchRequirementError: as :func:`batch_host_view` and
            :func:`checked_build` do, for a kind without a builder, or, with
            ``validate``, as a kind's ``check_fields`` does.
        PaddingOverflowError: as :func:`requirement_budgets` does.
    """
    result = dict(graph)
    for requirement in build_order(requirements):
        builder = get_requirement_builder(requirement.kind)
        view = batch_host_view(result, info, requirement.reads())
        measured = measure_own_dimensions(builder, requirement, view)
        budgets = requirement_budgets(requirement, measured, policy)
        sizes = measured if budgets is None else budgets
        fields, permutation = checked_build(
            requirement, builder.build(requirement, view, budgets), info, sizes
        )
        if permutation is not None:
            result = permute_edges(result, np.asarray(permutation))
        result.update(fields)
    if validate:
        check_requirement_fields(result, info, requirements)
    return result


def check_requirement_fields(
    graph: Mapping[str, Any],
    info: GraphInfo,
    requirements: Iterable[BatchRequirement],
) -> None:
    """Run each requirement kind's ``check_fields`` on a built batch. Reads
    values, so it is a batch-level check: tests, conformance and
    ``validate=True``, never per training batch.

    Raises:
        BatchRequirementError: as a kind's ``check_fields`` does.
    """
    for requirement in requirements:
        get_requirement_builder(requirement.kind).check_fields(requirement, graph, info)
