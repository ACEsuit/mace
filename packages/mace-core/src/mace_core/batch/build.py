"""Building requirements on a padded batch: the one loop every framework runs,
:func:`build_requirements`, with the host views a requirement reads and the
sizes of its own dimensions under each padding policy. A framework hands the loop a
:class:`BatchFramework`, the hooks that place the fields on its batch; without
one it builds the numpy reference.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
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
    BatchHostView,
    BatchRequirement,
    BatchRequirementError,
    padding_of,
)
from mace_core.graph.requirement_registry import get_framework_builder
from mace_core.graph.schema import (
    EDGE_KEYS,
    EDGE_LEVEL,
    FLOAT,
    GRAPH_LEVEL,
    NODE_LEVEL,
    FieldSpec,
)
from mace_core.graph.validation import host_array

__all__ = [
    "NUMPY_BATCH",
    "BatchFramework",
    "batch_host_view",
    "build_requirements",
]


def batch_host_view(
    graph: Mapping[str, Any], info: GraphInfo, requirement: BatchRequirement
) -> BatchHostView:
    """The host view of ``graph`` holding what ``requirement`` reads, as numpy
    copies the requirement owns: writing into one leaves the batch as it was.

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


def _measure_own_dims(
    requirement: BatchRequirement, view: BatchHostView
) -> dict[str, int]:
    """The real size of each own dimension of ``requirement``, as its
    ``measure`` reports it; empty for a requirement without one.

    Raises:
        BatchRequirementError: naming the requirement, for a report that
            misses or adds a dimension, or a size that is not a
            non-negative integer.
    """
    own = requirement.own_dims()
    if not own:
        return {}
    measured = requirement.measure(view)
    if not isinstance(measured, Mapping) or set(measured) != set(own):
        reported = sorted(measured) if isinstance(measured, Mapping) else measured
        raise BatchRequirementError(
            f"{requirement!r} measured {reported!r}; it declares the own "
            f"dimensions {sorted(own)}."
        )
    sizes: dict[str, int] = {}
    for dimension, size in measured.items():
        if isinstance(size, bool) or not isinstance(size, Integral) or size < 0:
            raise BatchRequirementError(
                f"{requirement!r} measured {size!r} rows along "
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
    ``build`` is handed. The policy is the one the batch was padded under.

    ``FixedPadding`` reads ``extra_budgets``. ``pad_batch`` checked them
    against the layout it padded for, but the requirements built here are
    passed apart from it, so each budget is checked again: present, and at
    least its floor. ``AutoPadding`` applies its edge rule, headroom then a
    multiple, and raises it to the floor.

    Raises:
        BatchRequirementError: naming the requirement and the dimension, for
            a fixed policy that budgets no rows for it or fewer than its
            floor: the batch was padded for another layout.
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
        budget = policy.extra_budgets.get(dimension)
        if budget is None or budget < floor:
            given = "no budget" if budget is None else f"a budget of {budget}"
            raise BatchRequirementError(
                f"{requirement!r} has {given} for {dimension!r} in "
                f"FixedPadding.extra_budgets, whose floor is {floor}. The batch "
                f"was padded for a layout without this requirement: build the "
                f"requirements of the layout passed to pad_batch."
            )
        budgets[dimension] = fixed_padded_size(
            f"rows along {dimension!r}", size, budget, policy
        )
    return budgets


def _checked_build(
    requirement: BatchRequirement,
    built: Mapping[str, Any],
    info: GraphInfo,
    own_sizes: Mapping[str, int],
    framework: BatchFramework,
) -> dict[str, Any]:
    """The fields a build returned, checked against what ``requirement``
    declares. A value of another dtype class is refused, as numpy and torch
    would cast it differently; within its class, the framework's ``place``
    casts it to the declared dtype.

    Args:
        requirement: The requirement built.
        built: What its build returned, arrays of any framework.
        info: The batch's info, for ``n_nodes``, ``n_edges`` and ``n_graphs``.
        own_sizes: The size each own dimension must have: its budget, or its
            measured size when the batch is not padded.
        framework: Whose arrays they may be.

    Raises:
        BatchRequirementError: for a missing or extra key, or a field whose
            shape or dtype class is not the declared one.
    """
    fields = dict(built)
    declared = requirement.batch_fields()
    if set(fields) != set(declared):
        raise BatchRequirementError(
            f"{requirement!r} built {sorted(fields)}; it declares "
            f"{sorted(declared)}. A requirement's fields come all together."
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
                f"{requirement!r} built {name!r} with shape "
                f"{list(shape)}; it is declared {list(spec.shape)}, which is "
                f"{list(expected)} in this batch."
            )
        kind = framework.dtype_kind(fields[name])
        if kind not in _DTYPE_KINDS[spec.dtype]:
            raise BatchRequirementError(
                f"{requirement!r} built {name!r} as "
                f"{fields[name].dtype}; it is declared {spec.dtype}, which a batch "
                f"does not cast to."
            )
    return fields


def build_requirements(
    graph: Mapping[str, Any],
    info: GraphInfo,
    requirements: Iterable[BatchRequirement],
    *,
    framework: BatchFramework | None = None,
    validate: bool = False,
) -> dict[str, Any]:
    """``graph`` with every requirement's fields built, as a new dict.

    Builds each requirement once, on the collated, padded batch. A kind that
    reads edges a framework keeps off the host runs through that framework's
    builder when it registers one; every other requirement runs its own
    ``build`` on a :class:`BatchHostView`. ``graph`` is not modified. A batch
    without requirements comes back as a copy and no framework builder is
    imported.

    Args:
        graph: A padded batch.
        info: Its ``GraphInfo``, as ``pad_batch`` returned it.
        requirements: The requirements to build now. Their own dimensions are
            padded under the policy ``info`` records.
        framework: Whose batch it is; ``None`` for numpy, the reference.
        validate: Also run each requirement's ``check_fields`` on the result, which
            reads values: for tests, conformance and a hand-built batch.

    Raises:
        BatchRequirementError: for a requirement reading a key the batch does
            not carry yet, an unpadded batch, a fixed policy without a
            budget for an own dimension or with one below its floor, a build
            breaking its declaration, or, with ``validate``, values the
            checks refuse.
        PaddingOverflowError: for an own dimension over its fixed budget under
            ``on_overflow="error"``.
    """
    framework = framework or NUMPY_BATCH
    ordered = list(requirements)
    result = dict(graph)
    for requirement in ordered:
        fields = _build(requirement, result, info, framework)
        result.update(framework.place(fields, requirement.batch_fields(), result))
    if validate:
        for requirement in ordered:
            requirement.check_fields(result, info)
    return result


def _build(
    requirement: BatchRequirement,
    graph: Mapping[str, Any],
    info: GraphInfo,
    framework: BatchFramework,
) -> dict[str, Any]:
    _check_missing(requirement, graph)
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
        measured = _measure_own_dims(requirement, view)
    budgets = _requirement_budgets(requirement, measured, padding_of(info))
    if device_builder is not None:
        built = device_builder(requirement, graph, info, budgets)
    else:
        assert view is not None
        built = requirement.build(view, budgets)
    return _checked_build(
        requirement,
        built,
        info,
        measured if budgets is None else budgets,
        framework,
    )


#: The numpy dtype kinds a field of each declared dtype may be written in.
_DTYPE_KINDS = {FLOAT: frozenset("f"), "int64": frozenset("iu"), "bool": frozenset("b")}


@dataclass(frozen=True)
class BatchFramework:
    """How :func:`build_requirements` builds on one framework's batch.

    Attributes:
        name: The framework whose builders register in
            ``mace.batch_requirements.<name>``; ``None`` for numpy, where
            every requirement builds itself on the host.
        on_host: Whether an ``edge_index`` of the batch is on the host, where
            a requirement's own ``build`` reads it.
        dtype_kind: The numpy dtype kind of an array a build returned:
            ``"f"``, ``"i"``, ``"u"``, ``"b"`` or ``"c"``.
        place: ``(fields, specs, batch)`` to the fields as the batch holds
            them, on its device and in the dtypes ``specs`` declare: floating
            fields in the dtype of ``positions``.
    """

    name: str | None
    on_host: Callable[[Any], bool]
    dtype_kind: Callable[[Any], str]
    place: Callable[
        [Mapping[str, Any], Mapping[str, FieldSpec], Mapping[str, Any]],
        dict[str, Any],
    ]


def _numpy_place(
    fields: Mapping[str, Any],
    specs: Mapping[str, FieldSpec],
    batch: Mapping[str, Any],
) -> dict[str, Any]:
    float_dtype = np.asarray(batch["positions"]).dtype
    return {
        name: np.asarray(value).astype(
            float_dtype if specs[name].dtype == FLOAT else specs[name].dtype,
            copy=False,
        )
        for name, value in fields.items()
    }


#: The numpy reference: host arrays in the dtypes the requirement declares.
NUMPY_BATCH = BatchFramework(
    name=None,
    on_host=lambda edge_index: True,
    dtype_kind=lambda value: np.asarray(value).dtype.kind,
    place=_numpy_place,
)
