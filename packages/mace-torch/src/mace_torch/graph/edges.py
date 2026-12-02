"""Complete edge-order requirements on device, once after collation and padding.

The edge runs are batch-requirement fields: a layout that uses them declares
:func:`edge_run_fields` among its ``requirement_fields``, and they are built on
the padded batch, never carried by a sample.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import torch
from mace_core.edges import EdgePlan
from mace_core.graph import GraphValidationError
from mace_core.graph.schema import EDGE_KEYS, EDGE_LEVEL, NODE_LEVEL, FieldSpec

__all__ = [
    "EDGE_RUN_KEYS",
    "EdgeRuns",
    "apply_edge_plan",
    "check_edge_runs",
    "edge_run_fields",
]

#: The fields the edge runs add to a batch, per side.
EDGE_RUN_KEYS: frozenset[str] = frozenset(
    f"{side}_{part}" for side in ("sender", "receiver") for part in ("order", "counts")
)


def edge_run_fields() -> dict[str, FieldSpec]:
    """The batch-requirement fields of the edge runs: a stable edge
    permutation by sender or receiver, ``[n_edges]``, and the number of edges
    of each sender or receiver, ``[n_nodes]``, zero-degree nodes included."""
    return {
        key: FieldSpec(
            shape=(EDGE_LEVEL if key.endswith("_order") else NODE_LEVEL,),
            dtype="int64",
        )
        for key in sorted(EDGE_RUN_KEYS)
    }


@dataclass(frozen=True)
class EdgeRuns:
    """A stable edge permutation and its node offsets, both int64 on device.

    ``order[offsets[node]:offsets[node + 1]]`` gives that node's edge indices.
    Zero-degree nodes have equal adjacent offsets. Construct outside a forward
    and pass the tensors to the consumer; no host values are read here.
    """

    order: torch.Tensor
    offsets: torch.Tensor

    @classmethod
    def from_graph(
        cls, graph: Mapping[str, Any], side: Literal["sender", "receiver"]
    ) -> EdgeRuns:
        if side not in ("sender", "receiver"):
            raise ValueError(f"edge runs side is {side!r}; use 'sender' or 'receiver'.")
        counts = graph[f"{side}_counts"]
        return cls(
            graph[f"{side}_order"], torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        )


def _runs(graph: dict[str, Any], side: str, *, ordered: bool = False) -> None:
    nodes = graph["edge_index"][0 if side == "sender" else 1]
    graph[f"{side}_order"] = (
        torch.arange(len(nodes), device=nodes.device)
        if ordered
        else torch.argsort(nodes, stable=True)
    )
    graph[f"{side}_counts"] = torch.bincount(
        nodes, minlength=graph["positions"].shape[0]
    )


def apply_edge_plan(graph: Mapping[str, Any], plan: EdgePlan) -> dict[str, Any]:
    """Return a new dict satisfying ``plan``; never modify input tensors.

    Sorting applies the same permutation to the edge keys of the graph core.
    Existing runs are rebuilt against the new edge indices, so they remain
    valid even if a later adapter sorts. Every other key is carried unchanged.
    """
    result = dict(graph)
    runs_to_build: set[str] = set()
    sender_sorted = "sorted_by_sender" in plan.guaranteed
    for adapter in plan.adapters:
        if adapter.name == "sort_by_sender":
            sender_sorted = True
            order = torch.argsort(result["edge_index"][0], stable=True)
            for key in EDGE_KEYS & result.keys():
                result[key] = (
                    result[key][:, order] if key == "edge_index" else result[key][order]
                )
            for side in ("sender", "receiver"):
                if f"{side}_order" in result or f"{side}_counts" in result:
                    runs_to_build.add(side)
        elif adapter.name in ("sender_runs", "receiver_runs"):
            runs_to_build.add(adapter.name.removesuffix("_runs"))
        else:
            raise ValueError(f"unknown torch edge adapter {adapter.name!r}.")
    for side in sorted(runs_to_build):
        _runs(result, side, ordered=side == "sender" and sender_sorted)
    return result


def check_edge_runs(graph: Mapping[str, Any]) -> None:
    """Check the edge runs a batch carries against its ``edge_index``. Reads
    the arrays, so it belongs beside :func:`~mace_core.graph.check_batch_invariants`
    in test suites and conformance, not in the training loop.

    Raises:
        GraphValidationError: if one of a side's two fields comes without the
            other, an order is not a permutation of the edges or does not
            stably group them by that side's node, or the counts do not count
            them.
    """
    edge_index = graph["edge_index"].detach().cpu()
    n_edges, n_nodes = int(edge_index.shape[1]), int(graph["positions"].shape[0])
    for side, row in (("sender", 0), ("receiver", 1)):
        order_key, counts_key = f"{side}_order", f"{side}_counts"
        if order_key not in graph and counts_key not in graph:
            continue
        if order_key not in graph or counts_key not in graph:
            raise GraphValidationError(
                f"{order_key!r} and {counts_key!r} must travel together."
            )
        order = graph[order_key].detach().cpu()
        counts = graph[counts_key].detach().cpu()
        if (
            order.shape != (n_edges,)
            or bool(torch.any(order < 0))
            or bool(torch.any(order >= n_edges))
            or not bool(torch.all(torch.bincount(order, minlength=n_edges) == 1))
        ):
            raise GraphValidationError(
                f"{order_key!r} must be a permutation of [0, {n_edges})."
            )
        nodes = edge_index[row]
        if not torch.equal(counts, torch.bincount(nodes, minlength=n_nodes)):
            raise GraphValidationError(
                f"{counts_key!r} does not count edge_index[{row}]."
            )
        grouped = nodes[order]
        if bool(torch.any(grouped[1:] < grouped[:-1])) or bool(
            torch.any((grouped[1:] == grouped[:-1]) & (order[1:] < order[:-1]))
        ):
            raise GraphValidationError(
                f"{order_key!r} must stably group edge_index[{row}]."
            )
