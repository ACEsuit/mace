"""Building a layout's batch requirements on a torch batch.

:func:`apply_batch_requirements` is :func:`mace_core.batch.build_requirements`
for tensors, with the hooks of :data:`TORCH_BATCH`. It runs each builder once
per batch, after collation and padding and never inside a forward, and puts
the fields on the batch's device. Edge order is built first, since it is the
one kind that permutes the edge axis of the core keys.

A kind runs where its inputs are. One that reads the edges and has no own
dimension runs through its torch builder when the edges are on a device, as a
device search leaves them; every other case runs the host builder on a
:class:`~mace_core.batch.BatchHostView` and copies the result over. A kind
that reads device edges and has no torch builder, or has own dimensions, which
are measured on the host, is refused when the provider is resolved
(:func:`mace_torch.neighbors.resolve_neighbor_provider`), not here. So the
training loader builds the host kinds in its workers, before transfer, and the
edge kinds after the device edges are joined.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import torch
from mace_core.batch import BatchFramework, BatchRequirement, build_requirements
from mace_core.graph import GraphInfo
from mace_core.graph.schema import FieldSpec

from mace_torch.graph.collate import as_tensor

__all__ = ["TORCH_BATCH", "apply_batch_requirements"]


def apply_batch_requirements(
    graph: Mapping[str, torch.Tensor],
    info: GraphInfo,
    requirements: Iterable[BatchRequirement],
    *,
    validate: bool = False,
) -> dict[str, torch.Tensor]:
    """``graph`` with each requirement's fields built, as a new dict.

    Args:
        graph: A collated, padded batch. Not modified.
        info: Its ``GraphInfo``, as ``pad_batch`` returned it.
        requirements: The requirements to build now: all of the layout's, or
            the subset whose reads the batch already carries. Their own
            dimensions are padded under the policy ``info`` records.
        validate: As :func:`~mace_core.batch.build_requirements`; copies
            values to the host, for tests and conformance.

    Returns:
        The batch with the fields on its device: floating fields in the dtype
        of ``positions``, indices ``int64``, flags ``bool``. A batch without
        requirements comes back as a copy, and no builder is imported.

    Raises:
        BatchRequirementError: as :func:`~mace_core.batch.build_requirements`.
        PaddingOverflowError: as :func:`~mace_core.batch.build_requirements`.
    """
    return build_requirements(
        graph, info, requirements, framework=TORCH_BATCH, validate=validate
    )


def _place(
    fields: Mapping[str, Any],
    specs: Mapping[str, FieldSpec],
    batch: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    device, float_dtype = batch["positions"].device, batch["positions"].dtype
    return {
        name: as_tensor(value, specs[name], float_dtype, device)
        for name, value in fields.items()
    }


def _dtype_kind(value: Any) -> str:
    if not isinstance(value, torch.Tensor):
        return np.asarray(value).dtype.kind
    if value.dtype == torch.bool:
        return "b"
    if value.dtype.is_floating_point:
        return "f"
    return "u" if value.dtype == torch.uint8 else "i"


#: The hooks that build requirements on a torch batch: fields go to the
#: batch's device in its floating dtype, and a kind reading edges off the host
#: runs through its torch builder.
TORCH_BATCH = BatchFramework(
    name="torch",
    on_host=lambda edge_index: edge_index.device.type == "cpu",
    dtype_kind=_dtype_kind,
    place=_place,
    edge_index=lambda permutation, edge_index: torch.as_tensor(
        permutation, device=edge_index.device
    ),
)
