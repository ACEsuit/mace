"""Building a layout's batch requirements on a torch batch.

:func:`apply_batch_requirements` is :func:`mace_core.batch.build_requirements`
for tensors. It runs each builder once per batch, after collation and padding
and never inside a forward, and puts the fields on the batch's device. Edge
order is built first, since it is the one kind that permutes the edge axis of
the core keys.

A kind runs where its inputs are. One that reads the edges runs through its
torch builder when the edges are on a device, as a device search leaves them;
every other case runs the host builder on a :class:`~mace_core.batch.BatchHostView`
and copies the result over. So the training loader builds the host kinds in
its workers, before transfer, and the edge kinds after the device edges are
joined.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import torch
from mace_core.batch import (
    BatchRequirement,
    BatchRequirementError,
    batch_host_view,
    build_order,
    check_requirement_fields,
    checked_build,
    get_framework_builder,
    get_requirement_builder,
    requirement_budgets,
)
from mace_core.graph import AutoPadding, FixedPadding, GraphInfo, NoPadding
from mace_core.graph.schema import EDGE_KEYS

from mace_torch.graph.collate import as_tensor

__all__ = ["apply_batch_requirements", "check_device_edge_requirements"]


def apply_batch_requirements(
    graph: Mapping[str, torch.Tensor],
    info: GraphInfo,
    requirements: Iterable[BatchRequirement],
    policy: NoPadding | FixedPadding | AutoPadding,
    *,
    validate: bool = False,
) -> dict[str, torch.Tensor]:
    """``graph`` with each requirement's fields built, as a new dict.

    Args:
        graph: A collated, padded batch. Not modified.
        info: Its ``GraphInfo``, as ``pad_batch`` returned it.
        requirements: The requirements to build now: all of the layout's, or
            the subset whose reads the batch already carries.
        policy: The padding policy the batch was padded under; it sizes the
            requirements' own dimensions.
        validate: Also run each kind's ``check_fields`` on the result, which
            copies its values to the host: for tests and conformance.

    Returns:
        The batch with the fields on its device: floating fields in the dtype
        of ``positions``, indices ``int64``, flags ``bool``. A batch without
        requirements comes back as a copy, and no builder is imported.

    Raises:
        BatchRequirementError: for a requirement reading a key the batch does
            not carry, one reading device edges whose kind has no torch
            builder, a builder breaking its declaration, or, with
            ``validate``, values a kind's ``check_fields`` refuses.
        PaddingOverflowError: for an own dimension over its fixed budget under
            ``on_overflow="error"``.
    """
    result = dict(graph)
    for requirement in build_order(requirements):
        fields, permutation = _build(requirement, result, info, policy)
        if permutation is not None:
            permutation = torch.as_tensor(
                permutation, device=result["edge_index"].device
            )
            for key in EDGE_KEYS & set(result):
                result[key] = (
                    result[key][:, permutation]
                    if key == "edge_index"
                    else result[key][permutation]
                )
        result.update(fields)
    if validate:
        check_requirement_fields(result, info, requirements)
    return result


def _on_device_edges(requirement: BatchRequirement, graph: Mapping) -> bool:
    return bool(requirement.reads() & EDGE_KEYS) and (
        graph["edge_index"].device.type != "cpu"
    )


def _build(
    requirement: BatchRequirement,
    graph: dict[str, torch.Tensor],
    info: GraphInfo,
    policy: NoPadding | FixedPadding | AutoPadding,
) -> tuple[dict[str, torch.Tensor], object]:
    missing = sorted(requirement.reads() - set(graph))
    if missing:
        raise BatchRequirementError(
            f"{requirement!r} reads {missing}, which the batch does not carry yet. "
            f"Build it once they are there: the edges, for instance, after the "
            f"device search joined them."
        )
    builder = get_requirement_builder(requirement.kind)
    device_builder = None
    if _on_device_edges(requirement, graph):
        device_builder = get_framework_builder(requirement.kind, "torch")
        if device_builder is None:
            raise BatchRequirementError(
                f"{requirement!r} reads the edges, which are on "
                f"{graph['edge_index'].device}, and the kind {requirement.kind!r} "
                f"registers no builder in 'mace.batch_requirements.torch'. Search "
                f"the neighbours on the host instead."
            )
    view = None
    measured: Mapping[str, int] = {}
    if requirement.own_dims() or device_builder is None:
        view = batch_host_view(graph, info, requirement.reads())
        if requirement.own_dims():
            measured = builder.measure(requirement, view)
    budgets = requirement_budgets(requirement, measured, policy)
    if device_builder is not None:
        built = device_builder(requirement, graph, info, budgets)
    else:
        assert view is not None
        built = builder.build(requirement, view, budgets)
    fields, permutation = checked_build(
        requirement, built, info, measured if budgets is None else budgets
    )
    device, float_dtype = graph["positions"].device, graph["positions"].dtype
    specs = requirement.fields()
    tensors = {
        name: as_tensor(value, specs[name], float_dtype, device)
        for name, value in fields.items()
    }
    return tensors, permutation


def check_device_edge_requirements(requirements: Iterable[BatchRequirement]) -> None:
    """Refuse, at resolution, a requirement that reads the edges and has no
    torch builder, for a provider whose edges stay on the device.

    Raises:
        BatchRequirementError: naming the requirement and its kind.
    """
    for requirement in requirements:
        if requirement.reads() & EDGE_KEYS and (
            get_framework_builder(requirement.kind, "torch") is None
        ):
            raise BatchRequirementError(
                f"{requirement!r} reads the edges, and the neighbour-list provider "
                f"keeps them on its device, but the kind {requirement.kind!r} "
                f"registers no builder in 'mace.batch_requirements.torch'. Choose a "
                f"provider that searches on the host."
            )
