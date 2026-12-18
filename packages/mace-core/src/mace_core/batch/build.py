"""Building requirements on a padded batch: the one loop every framework runs,
:func:`build_requirements`, with the host views a builder reads and the sizes
of its own dimensions under each padding policy. A framework hands the loop a
:class:`BatchFramework`, the hooks that place the fields on its batch; without
one it builds the numpy reference.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np

from mace_core.graph.info import GraphInfo, PaddingInfo
from mace_core.graph.padding import (
    AutoPadding,
    NoPadding,
    auto_padded_size,
    fixed_padded_size,
)
from mace_core.graph.requirement import (
    EDGE_PERMUTATION,
    BatchRequirement,
    BatchRequirementError,
    build_order,
)
from mace_core.graph.requirement_registry import (
    RequirementBuilder,
    get_framework_builder,
    get_requirement_builder,
)
from mace_core.graph.schema import (
    EDGE_KEYS,
    EDGE_LEVEL,
    FLOAT,
    GRAPH_CORE,
    GRAPH_LEVEL,
    NODE_LEVEL,
    FieldSpec,
)
from mace_core.graph.validation import host_array

__all__ = [
    "NUMPY_BATCH",
    "BatchFramework",
    "BatchHostView",
    "batch_host_view",
    "build_requirements",
]


@dataclass(frozen=True, eq=False)
class BatchHostView:
    """The host arrays of a collated, padded batch that a builder reads, and
    the batch's :class:`~mace_core.graph.GraphInfo`.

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
                "a BatchHostView needs the batch's GraphInfo: builders take "
                "sizes and padding from it, never from the dict."
            )
        _padding_of(self.info)

    def __contains__(self, key: object) -> bool:
        return key in self.arrays

    def __iter__(self) -> Iterator[str]:
        return iter(self.arrays)

    def __getitem__(self, key: str) -> np.ndarray:
        if key not in self.arrays:
            raise BatchRequirementError(
                f"the builder reads {key!r}, which its requirement does not "
                f"declare in reads(): {sorted(self.arrays)}."
            )
        return self.arrays[key]


def _padding_of(info: GraphInfo) -> PaddingInfo:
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


def batch_host_view(
    graph: Mapping[str, Any], info: GraphInfo, requirement: BatchRequirement
) -> BatchHostView:
    """The host view of ``graph`` holding what ``requirement`` reads, as numpy
    copies the builder owns: writing into one leaves the batch as it was.

    Raises:
        BatchRequirementError: naming the requirement, for a read key the
            batch does not carry; for a missing ``info`` or an unpadded batch.
    """
    _check_missing(requirement, graph)
    return _host_view(graph, info, requirement.reads())


def _host_view(
    graph: Mapping[str, Any], info: GraphInfo, reads: frozenset[str]
) -> BatchHostView:
    return BatchHostView({key: np.array(host_array(graph[key])) for key in reads}, info)


def _check_missing(requirement: BatchRequirement, graph: Mapping[str, Any]) -> None:
    missing = sorted(requirement.reads() - set(graph))
    if missing:
        raise BatchRequirementError(
            f"{requirement!r} reads {missing}, which the batch does not carry yet. "
            f"Build it once the batch has them: edges, for instance, after a "
            f"device search joined them."
        )


def _permute_edges(graph: Mapping[str, Any], permutation: Any) -> dict[str, Any]:
    """``graph`` with its edge keys reordered by ``permutation``, numpy or
    torch alike, each along the axis its schema declares for the edges."""
    result = dict(graph)
    for key in EDGE_KEYS & set(result):
        axis = GRAPH_CORE[key].shape.index(EDGE_LEVEL)
        result[key] = result[key][(slice(None),) * axis + (permutation,)]
    return result


def _measure_own_dims(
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


def _requirement_budgets(
    requirement: BatchRequirement,
    measured: Mapping[str, int],
    padding: PaddingInfo,
) -> dict[str, int] | None:
    """The padded size of each own dimension of ``requirement``, or ``None``
    under ``NoPadding``, where each takes its real size: the ``budgets`` its
    builder is handed. The policy is the one the batch was padded under.

    ``FixedPadding`` reads ``extra_budgets``, which ``pad_batch`` checked name
    exactly the layout's own dimensions, each at least its floor;
    ``AutoPadding`` applies its edge rule, headroom then a multiple, and
    raises it to the floor.

    Raises:
        PaddingOverflowError: naming the dimension, for a fixed budget the
            batch does not fit under ``on_overflow="error"``.
    """
    policy = padding.policy
    if isinstance(policy, NoPadding):
        return None
    budgets: dict[str, int] = {}
    for dimension, floor in requirement.own_dims().items():
        size = int(measured[dimension])
        if isinstance(policy, AutoPadding):
            budgets[dimension] = max(auto_padded_size(size, policy), floor)
            continue
        budgets[dimension] = fixed_padded_size(
            f"rows along {dimension!r}",
            size,
            policy.extra_budgets[dimension],
            policy,
        )
    return budgets


def _checked_build(
    requirement: BatchRequirement,
    built: Mapping[str, Any],
    info: GraphInfo,
    own_sizes: Mapping[str, int],
    framework: BatchFramework,
) -> tuple[dict[str, Any], Any]:
    """The fields a builder returned, checked against what ``requirement``
    declares, and the edge permutation it returned or ``None``. Nothing is
    cast: a value of another dtype class is refused, as numpy and torch would
    otherwise cast it differently.

    Args:
        requirement: The requirement built.
        built: What its builder returned, arrays of any framework.
        info: The batch's info, for ``n_nodes``, ``n_edges`` and ``n_graphs``.
        own_sizes: The size each own dimension must have: its budget, or its
            measured size when the batch is not padded.
        framework: Whose arrays they may be.

    Raises:
        BatchRequirementError: for a missing or extra key, a permutation from
            a requirement that does not permute edges or one that is not
            ``n_edges`` integers, or a field whose shape or dtype class is not
            the declared one.
    """
    fields = dict(built)
    permutation = fields.pop(EDGE_PERMUTATION, None)
    if permutation is not None and not requirement.permutes_edges():
        raise BatchRequirementError(
            f"the builder of {requirement!r} returned an edge permutation, and "
            f"the requirement does not permute the edges."
        )
    if permutation is not None and (
        tuple(int(n) for n in permutation.shape) != (info.num_edges,)
        or framework.dtype_kind(permutation) != "i"
    ):
        raise BatchRequirementError(
            f"the builder of {requirement!r} returned an edge permutation of "
            f"shape {list(permutation.shape)} and dtype {permutation.dtype}; a "
            f"permutation is {info.num_edges} integers, one per edge."
        )
    declared = requirement.batch_fields()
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
        kind = framework.dtype_kind(fields[name])
        if kind not in _DTYPE_KINDS[spec.dtype]:
            raise BatchRequirementError(
                f"the builder of {requirement!r} wrote {name!r} as "
                f"{fields[name].dtype}; it is declared {spec.dtype}, which a batch "
                f"does not cast to."
            )
    return fields, permutation


def build_requirements(
    graph: Mapping[str, Any],
    info: GraphInfo,
    requirements: Iterable[BatchRequirement],
    *,
    framework: BatchFramework | None = None,
    validate: bool = False,
) -> dict[str, Any]:
    """``graph`` with every requirement's fields built, as a new dict.

    Runs each builder once, on the collated, padded batch, the kind that
    permutes edges first. A kind that reads edges a framework keeps off the
    host runs through that framework's builder when it registers one; every
    other kind runs its host builder on a :class:`BatchHostView`. ``graph``
    is not modified. A batch without requirements comes back as a copy and no
    builder is imported.

    The edge order is the kernel backend's, fixed when the provider is
    resolved, so a run permutes a batch's edges once: in the call that builds
    every requirement reading them. A permutation reorders the core edge keys
    only, so a later call that permuted again would leave the edge-level
    fields of an earlier one in the old order.

    Args:
        graph: A padded batch.
        info: Its ``GraphInfo``, as ``pad_batch`` returned it.
        requirements: The requirements to build now. Their own dimensions are
            padded under the policy ``info`` records.
        framework: Whose batch it is; ``None`` for numpy, the reference.
        validate: Also check that each edge permutation reorders the real
            edges among themselves, and run each kind's ``check_fields`` on
            the result. Both read values: for tests, conformance and a
            hand-built batch.

    Raises:
        BatchRequirementError: for a kind without a builder, a requirement
            reading a key the batch does not carry yet, an unpadded batch, a
            builder breaking its declaration, or, with ``validate``, a
            permutation or values the checks refuse.
        PaddingOverflowError: for an own dimension over its fixed budget under
            ``on_overflow="error"``.
    """
    framework = framework or NUMPY_BATCH
    ordered = build_order(requirements)
    result = dict(graph)
    for requirement in ordered:
        fields, permutation = _build(requirement, result, info, framework)
        if permutation is not None:
            if validate:
                _check_permutation(requirement, permutation, info)
            index = framework.edge_index(permutation, result["edge_index"])
            result = _permute_edges(result, index)
        result.update(framework.place(fields, requirement.batch_fields(), result))
    if validate:
        for requirement in ordered:
            builder = get_requirement_builder(requirement.kind)
            builder.check_fields(requirement, result, info)
    return result


def _build(
    requirement: BatchRequirement,
    graph: Mapping[str, Any],
    info: GraphInfo,
    framework: BatchFramework,
) -> tuple[dict[str, Any], Any]:
    _check_missing(requirement, graph)
    builder = get_requirement_builder(requirement.kind)
    device_builder = None
    if (
        framework.name is not None
        and requirement.reads() & EDGE_KEYS
        and not framework.on_host(graph["edge_index"])
    ):
        device_builder = get_framework_builder(requirement.kind, framework.name)
    view = None
    measured: Mapping[str, int] = {}
    if requirement.own_dims() or device_builder is None:
        view = _host_view(graph, info, requirement.reads())
        measured = _measure_own_dims(builder, requirement, view)
    budgets = _requirement_budgets(requirement, measured, _padding_of(info))
    if device_builder is not None:
        built = device_builder(requirement, graph, info, budgets)
    else:
        assert view is not None
        built = builder.build(requirement, view, budgets)
    return _checked_build(
        requirement,
        built,
        info,
        measured if budgets is None else budgets,
        framework,
    )


def _check_permutation(
    requirement: BatchRequirement, permutation: Any, info: GraphInfo
) -> None:
    """Refuse a permutation that is not a bijection keeping the padding edges
    after the real ones."""
    values = host_array(permutation)
    n_real = _padding_of(info).n_real_edges
    if not (
        np.array_equal(np.sort(values), np.arange(info.num_edges))
        and np.array_equal(np.sort(values[:n_real]), np.arange(n_real))
    ):
        raise BatchRequirementError(
            f"the builder of {requirement!r} returned an edge permutation that "
            f"does not reorder the {n_real} real edges among themselves and "
            f"keep the padding edges after them."
        )


#: The numpy dtype kinds a field of each declared dtype may be written in.
_DTYPE_KINDS = {FLOAT: frozenset("f"), "int64": frozenset("iu"), "bool": frozenset("b")}


@dataclass(frozen=True)
class BatchFramework:
    """How :func:`build_requirements` builds on one framework's batch.

    Attributes:
        name: The framework whose builders register in
            ``mace.batch_requirements.<name>``; ``None`` for numpy, which
            has only host builders.
        on_host: Whether an ``edge_index`` of the batch is on the host, where
            the host builder reads it.
        dtype_kind: The numpy dtype kind of an array a builder returned:
            ``"f"``, ``"i"``, ``"u"`` or ``"b"``.
        place: ``(fields, specs, batch)`` to the fields as the batch holds
            them, on its device and in its dtypes.
        edge_index: ``(permutation, edge_index)`` to the permutation as an
            index of the batch's edges, on their device.
    """

    name: str | None
    on_host: Callable[[Any], bool]
    dtype_kind: Callable[[Any], str]
    place: Callable[
        [Mapping[str, Any], Mapping[str, FieldSpec], Mapping[str, Any]],
        dict[str, Any],
    ]
    edge_index: Callable[[Any, Any], Any]


def _numpy_place(
    fields: Mapping[str, Any],
    specs: Mapping[str, FieldSpec],
    batch: Mapping[str, Any],
) -> dict[str, Any]:
    del specs, batch
    return {name: np.asarray(value) for name, value in fields.items()}


#: The numpy reference: host arrays, as builders return them.
NUMPY_BATCH = BatchFramework(
    name=None,
    on_host=lambda edge_index: True,
    dtype_kind=lambda value: np.asarray(value).dtype.kind,
    place=_numpy_place,
    edge_index=lambda permutation, edge_index: np.asarray(permutation),
)
