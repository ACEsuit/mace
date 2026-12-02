"""The torch view of edge runs, for a kernel that works node by node.

An :class:`~mace_core.edges.EdgeOrder` builds, for each side it is asked for,
a stable permutation grouping the edges by that node and the edge count of
every node. :class:`EdgeRuns` is what a consumer reads: the permutation and
the offsets into it. It is public API, because a kernel backend in its own
wheel reads it. Forming the offsets is one cumulative sum, so it may run
inside a forward; nothing here sorts or reads the host.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import torch
from mace_core.edges import EdgeOrder

__all__ = ["EdgeRuns"]


@dataclass(frozen=True)
class EdgeRuns:
    """The edges of each node, grouped.

    ``order[offsets[node]:offsets[node + 1]]`` are the indices of the edges
    of ``node``, in their order in ``edge_index``. A node with no edge has two
    equal offsets.

    Attributes:
        order: ``[n_edges]`` int64, a stable permutation of the edges.
        offsets: ``[n_nodes + 1]`` int64, starting at 0 and ending at
            ``n_edges``.
    """

    order: torch.Tensor
    offsets: torch.Tensor

    @classmethod
    def from_batch(
        cls, graph: Mapping[str, torch.Tensor], side: Literal["receiver", "sender"]
    ) -> EdgeRuns:
        """The runs of ``side`` from a batch its ``EdgeOrder`` was built on.

        Raises:
            KeyError: naming the field, when the batch carries no runs for
                ``side``: the kernel backend does not declare the feature, or
                the requirements were not built.
        """
        if side not in ("receiver", "sender"):
            raise ValueError(f"edge runs are by 'receiver' or 'sender', not {side!r}.")
        order_key, counts_key = (
            EdgeOrder.order_field(side),
            EdgeOrder.counts_field(side),
        )
        for key in (order_key, counts_key):
            if key not in graph:
                raise KeyError(
                    f"the batch carries no {key!r}. Declare '{side}_runs' in the "
                    f"kernel backend's edge_features, and build the layout's "
                    f"requirements on the batch."
                )
        counts = graph[counts_key]
        offsets = torch.cat((counts.new_zeros(1), torch.cumsum(counts, dim=0)))
        return cls(order=graph[order_key], offsets=offsets)
