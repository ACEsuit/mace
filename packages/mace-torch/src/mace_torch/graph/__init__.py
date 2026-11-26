"""The torch binding of the flat graph dict.

``collate``, ``collate_targets`` and ``build_batch`` turn graph samples, or
parsed structures, into one batched dict of tensors with its
:class:`~mace_core.graph.GraphInfo` beside it; ``pad_batch`` and
``pad_targets`` implement the static-shape padding contract, and
:func:`mace_core.graph.unpad_outputs` strips it from outputs.
``apply_batch_requirements`` builds a layout's batch requirements on the
padded batch, :class:`EdgeRuns` is the view a kernel reads of the edge runs,
and ``join_device_edges`` joins the edges of a device search into a batch
built without them. The core and the layout are :mod:`mace_core.graph`'s;
nothing here redefines them, and nothing here imports torch_geometric.
"""

from mace_torch.graph.collate import build_batch, collate, collate_targets
from mace_torch.graph.device_edges import (
    EdgeBudgetExceededError,
    EdgeJoin,
    join_device_edges,
)
from mace_torch.graph.edges import EdgeRuns
from mace_torch.graph.padding import pad_batch, pad_targets
from mace_torch.graph.requirements import apply_batch_requirements

__all__ = [
    "EdgeBudgetExceededError",
    "EdgeJoin",
    "EdgeRuns",
    "apply_batch_requirements",
    "build_batch",
    "collate",
    "collate_targets",
    "join_device_edges",
    "pad_batch",
    "pad_targets",
]
