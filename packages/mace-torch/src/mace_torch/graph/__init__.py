"""The torch binding of the flat graph dict.

``collate``, ``collate_targets`` and ``build_batch`` turn graph samples, or
parsed structures, into one batched dict of tensors with its
:class:`~mace_core.graph.GraphInfo` beside it; ``pad_batch`` and
``pad_targets`` implement the static-shape padding contract, and
:func:`mace_core.graph.unpad_outputs` strips it from outputs.
:func:`join_neighborhoods` joins lists a device provider searched, and
:func:`apply_edge_plan` completes the edge order a kernel backend requires,
building the :class:`EdgeRuns` fields on the padded batch. The core and the
layout are :mod:`mace_core.graph`'s; nothing here redefines them, and nothing
here imports torch_geometric.
"""

from mace_torch.graph.collate import (
    build_batch,
    collate,
    collate_targets,
    join_neighborhoods,
)
from mace_torch.graph.edges import (
    EDGE_RUN_KEYS,
    EdgeRuns,
    apply_edge_plan,
    check_edge_runs,
    edge_run_fields,
)
from mace_torch.graph.padding import pad_batch, pad_targets, padding_structures

__all__ = [
    "EDGE_RUN_KEYS",
    "EdgeRuns",
    "apply_edge_plan",
    "build_batch",
    "check_edge_runs",
    "collate",
    "collate_targets",
    "edge_run_fields",
    "join_neighborhoods",
    "pad_batch",
    "pad_targets",
    "padding_structures",
]
