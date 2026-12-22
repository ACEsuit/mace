"""Building requirements on a padded batch: the one loop every framework runs,
:func:`build_requirements`, with the host views a requirement reads. A framework
hands the loop a :class:`BatchFramework`, the hooks that place the fields on its
batch; without one it builds the numpy reference.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from mace_core.graph.info import GraphInfo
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
from mace_core.graph.validation import dtype_name, host_array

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


def _checked_build(
    requirement: BatchRequirement, built: Mapping[str, Any], info: GraphInfo
) -> dict[str, Any]:
    """The fields a build returned, checked against what ``requirement``
    declares. A value of another dtype class is refused, as numpy and torch
    would cast it differently; within its class, the framework's ``place``
    casts it to the declared dtype.

    Args:
        requirement: The requirement built.
        built: What its build returned, arrays of any framework.
        info: The batch's info, which gives the size of each dimension.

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
        "n_graphs_plus_one": info.num_graphs + 1,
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
        if not dtype_name(fields[name]).startswith(_DTYPE_PREFIXES[spec.dtype]):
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
        requirements: The requirements to build now.
        framework: Whose batch it is; ``None`` for numpy, the reference.
        validate: Also run each requirement's ``check_fields`` on a host copy
            of the result: for tests, conformance and a hand-built batch.

    Raises:
        BatchRequirementError: for a requirement reading a key the batch does
            not carry yet, an unpadded batch, a build breaking its
            declaration, or, with ``validate``, values the checks refuse.
    """
    framework = framework or NUMPY_BATCH
    ordered = list(requirements)
    result = dict(graph)
    for requirement in ordered:
        fields = _build(requirement, result, info, framework)
        result.update(framework.place(fields, requirement.batch_fields(), result))
    if validate:
        host = {key: host_array(value) for key, value in result.items()}
        for requirement in ordered:
            requirement.check_fields(host, info)
    return result


def _build(
    requirement: BatchRequirement,
    graph: Mapping[str, Any],
    info: GraphInfo,
    framework: BatchFramework,
) -> dict[str, Any]:
    _check_missing(requirement, graph)
    padding_of(info)
    builder = None
    if (
        framework.name is not None
        and requirement.reads() & EDGE_KEYS
        and not framework.on_host(graph["edge_index"])
    ):
        builder = get_framework_builder(requirement.kind, framework.name)
    if builder is not None:
        built = builder(requirement, graph, info)
    else:
        built = requirement.build(_host_view(graph, info, requirement.reads()))
    return _checked_build(requirement, built, info)


#: How the dtype names a field of each declared dtype may be written in start,
#: in any framework.
_DTYPE_PREFIXES = {
    FLOAT: ("float", "bfloat"),
    "int64": ("int", "uint"),
    "bool": ("bool",),
}


@dataclass(frozen=True)
class BatchFramework:
    """How :func:`build_requirements` builds on one framework's batch.

    Attributes:
        name: The framework whose builders register in
            ``mace.batch_requirements.<name>``; ``None`` for numpy, where
            every requirement builds itself on the host.
        on_host: Whether an ``edge_index`` of the batch is on the host, where
            a requirement's own ``build`` reads it.
        place: ``(fields, specs, batch)`` to the fields as the batch holds
            them, on its device and in the dtypes ``specs`` declare: floating
            fields in the dtype of ``positions``.
    """

    name: str | None
    on_host: Callable[[Any], bool]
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
    place=_numpy_place,
)
