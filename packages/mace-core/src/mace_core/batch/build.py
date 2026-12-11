"""Building requirements on a padded batch: the host views a builder reads,
the sizes of its own dimensions under each padding policy, and the numpy
reference :func:`build_requirements`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np

from mace_core.batch.registry import RequirementBuilder, get_requirement_builder
from mace_core.batch.requirement import (
    EDGE_PERMUTATION,
    BatchRequirement,
    BatchRequirementError,
    build_order,
)
from mace_core.graph.info import GraphInfo
from mace_core.graph.padding import (
    AutoPadding,
    FixedPadding,
    NoPadding,
    auto_padded_size,
    fixed_padded_size,
)
from mace_core.graph.schema import EDGE_KEYS, EDGE_LEVEL, GRAPH_LEVEL, NODE_LEVEL
from mace_core.graph.validation import host_array

__all__ = [
    "HOST_VIEW_KEYS",
    "BatchHostView",
    "StructureHostView",
    "batch_host_view",
    "build_requirements",
    "check_reads",
    "check_requirement_fields",
    "checked_build",
    "measure_own_dimensions",
    "permute_edges",
    "requirement_budgets",
]

#: The keys of a collated batch a builder may read, beside the declared
#: per-structure inputs. Nothing that depends on positions or parameters.
HOST_VIEW_KEYS: frozenset[str] = frozenset(
    {"ptr", "cell", "pbc", "unit_shifts", "edge_index"}
)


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
