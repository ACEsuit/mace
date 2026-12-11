"""Building a layout's batch requirements on a torch batch.

:func:`apply_batch_requirements` is :func:`mace_core.batch.build_requirements`
for tensors, with the hooks of :data:`TORCH_BATCH`. It builds each requirement
once per batch, after collation and padding and never inside a forward, and
puts the fields on the batch's device.

A kind runs where its inputs are. One that reads the edges and registers a torch
builder runs through it when the edges are on a device, as a device search
leaves them; every other case runs the requirement's own ``build`` on a
:class:`~mace_core.batch.BatchHostView` and copies the result over. A kind that
reads device edges and has no torch builder is refused when the provider is
resolved (:func:`mace_torch.neighbors.resolve_neighbor_provider`), not here. So
the training loader builds the host kinds in its workers, before transfer, and
the edge kinds after the device edges are joined.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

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
            the subset whose reads the batch already carries.
        validate: As :func:`~mace_core.batch.build_requirements`; copies
            values to the host, for tests and conformance.

    Returns:
        The batch with the fields on its device: floating fields in the dtype
        of ``positions``, indices ``int64``, flags ``bool``. A batch without
        requirements comes back as a copy, and no framework builder is imported.

    Raises:
        BatchRequirementError: as :func:`~mace_core.batch.build_requirements`.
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


#: The hooks that build requirements on a torch batch: fields go to the
#: batch's device in its floating dtype, and a kind reading edges off the host
#: runs through its torch builder.
TORCH_BATCH = BatchFramework(
    name="torch",
    on_host=lambda edge_index: edge_index.device.type == "cpu",
    place=_place,
)
