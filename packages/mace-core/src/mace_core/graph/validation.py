"""Checking a batch, split by what each check costs.

* :func:`check_layout` runs once on **every batch**, at the boundary that
  finishes it, and reads no value: it compares the batch's signature,
  ``{key: (shape, dtype)}``, with the one the layout gives once the dimensions
  are bound from ``ptr``, ``positions``, ``edge_index`` and the requirement
  fields' own dimensions. Only on a mismatch does it work out which key is
  missing, undeclared or misshapen, so the message names the key.
* The **per-sample value checks** run in
  :func:`~mace_core.graph.build.graph_sample`, on every structure, in the
  worker that builds it.
* :func:`check_batch_invariants` reads the index arrays: ``edge_index`` in
  range, ``ptr`` monotone from 0 to ``n_nodes``, ``batch`` consistent with
  ``ptr``, no edge between structures. Every value it reads is written by
  collation, padding or a provider, so it runs in their test suites and in a
  provider's conformance, and on a hand-built dict through ``validate=True``,
  never in the training loop.

Nothing here imports a framework. Shapes come from ``.shape`` and dtypes from
the name of ``.dtype``, so ``torch.float64`` and numpy's ``float64`` both read
as ``float64``. None of it runs inside a forward.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from mace_core.graph.info import GraphInfo
from mace_core.graph.layout import GraphLayout
from mace_core.graph.schema import (
    EDGE_KEYS,
    FIXED_DIMENSIONS,
    FLOAT,
    FieldSpec,
)

__all__ = [
    "GraphValidationError",
    "check_batch_invariants",
    "check_layout",
    "dtype_name",
    "host_array",
]


class GraphValidationError(ValueError):
    """A batch that does not satisfy its layout. The message names the key."""


def dtype_name(value: Any) -> str:
    """The dtype name of an array of any framework: ``torch.float64`` is
    ``float64``."""
    name = str(getattr(value, "dtype", type(value).__name__))
    return name.removeprefix("torch.")


def _shape(value: Any) -> tuple[int, ...] | None:
    shape = getattr(value, "shape", None)
    if shape is None:
        return None
    try:
        return tuple(int(n) for n in shape)
    except TypeError:
        return None


def _expected_signature(
    fields: Mapping[str, FieldSpec],
    keys: frozenset[str],
    sizes: Mapping[str, int],
    float_dtype: str,
) -> tuple[tuple[str, tuple[int, ...], str], ...]:
    """The signature of a batch with these keys and sizes, sorted by key."""
    signature = []
    for key in sorted(keys):
        spec = fields[key]
        shape = tuple(
            dimension if isinstance(dimension, int) else sizes[dimension]
            for dimension in spec.shape
        )
        dtype = float_dtype if spec.dtype == FLOAT else spec.dtype
        signature.append((key, shape, dtype))
    return tuple(signature)


def _actual_signature(
    graph: Mapping[str, Any],
) -> tuple[tuple[str, tuple[int, ...], str], ...]:
    return tuple(
        (key, _shape(graph[key]) or (), dtype_name(graph[key])) for key in sorted(graph)
    )


def check_layout(
    graph: Mapping[str, Any], layout: GraphLayout, info: GraphInfo
) -> None:
    """Check that ``graph`` carries exactly the keys ``layout`` declares, each
    with its shape and dtype, and agrees with ``info``. Reads no value.

    Required: the structural core and every declared input. The edge keys
    come all together or not at all, the latter while a device search has
    still to join its edges, and so do the fields of each batch requirement,
    which are built on the padded batch after collation. ``head`` and
    ``displacement`` may be present.

    Raises:
        GraphValidationError: naming the first key that breaks a rule.
    """
    fields = layout.graph_fields()
    keys = frozenset(graph)
    groups = layout.requirement_groups()
    if keys - set(fields) or not _required(fields, keys, groups) <= keys:
        _explain_keys(fields, keys, groups)
    sizes = _bound_sizes(graph, fields)
    expected = _expected_signature(fields, keys, sizes, layout.float_dtype)
    if _actual_signature(graph) != expected:
        _explain_signature(graph, fields, expected)
    if (info.num_graphs, info.num_nodes, info.num_edges) != (
        sizes["n_graphs"],
        sizes["n_nodes"],
        sizes["n_edges"],
    ):
        raise GraphValidationError(
            f"the batch has {sizes['n_graphs']} structures, {sizes['n_nodes']} "
            f"nodes and {sizes['n_edges']} edges, but its GraphInfo says "
            f"{info.num_graphs}, {info.num_nodes} and {info.num_edges}."
        )


def _required(
    fields: Mapping[str, FieldSpec],
    keys: frozenset[str],
    groups: tuple[frozenset[str], ...],
) -> set[str]:
    """The keys this batch must carry. The edge keys and each requirement's
    fields come as a group, all or none: none while a device search has still
    to join the edges, or before that requirement is built on the padded
    batch."""
    required = {key for key, spec in fields.items() if spec.required}
    for group in (EDGE_KEYS, *groups):
        if not keys & group:
            required -= group
    return required


def _bound_sizes(
    graph: Mapping[str, Any], fields: Mapping[str, FieldSpec]
) -> dict[str, int]:
    """Every symbolic dimension of the batch, bound from the arrays."""
    for key in ("ptr", "positions"):
        if key not in graph:
            raise GraphValidationError(
                f"the batch is missing the required key {key!r}."
            )
    ptr, positions = _shape(graph["ptr"]), _shape(graph["positions"])
    if ptr is None or len(ptr) != 1 or ptr[0] < 1:
        raise GraphValidationError(
            f"'ptr' has shape {ptr}; it holds n_graphs + 1 offsets."
        )
    if positions is None or len(positions) != 2:
        raise GraphValidationError(
            f"'positions' has shape {positions}; the layout gives [n_nodes, 3]."
        )
    edges = _shape(graph["edge_index"]) if "edge_index" in graph else (2, 0)
    if edges is None or len(edges) != 2:
        raise GraphValidationError(
            f"'edge_index' has shape {edges}; the layout gives [2, n_edges]."
        )
    sizes = {
        "n_graphs_plus_one": ptr[0],
        "n_graphs": ptr[0] - 1,
        "n_nodes": positions[0],
        "n_edges": edges[1],
    }
    for key, spec in fields.items():
        if key not in graph:
            continue
        shape = _shape(graph[key])
        if shape is None or len(shape) != len(spec.shape):
            raise GraphValidationError(
                f"{key!r} has shape {list(shape or ())}; the layout gives "
                f"{list(spec.shape)}."
            )
        for size, dimension in zip(shape, spec.shape, strict=True):
            if isinstance(dimension, str) and dimension not in FIXED_DIMENSIONS:
                sizes.setdefault(dimension, size)
    return sizes


def _explain_keys(
    fields: Mapping[str, FieldSpec],
    keys: frozenset[str],
    groups: tuple[frozenset[str], ...],
) -> None:
    for key in sorted(keys - set(fields)):
        raise GraphValidationError(
            f"{key!r} is not declared by the layout. Declare it as an input, a "
            f"feature or a requirement field, or leave it out of the batch."
        )
    present_edges = keys & EDGE_KEYS
    if present_edges and present_edges != EDGE_KEYS:
        raise GraphValidationError(
            f"the batch carries {sorted(present_edges)} but not "
            f"{sorted(EDGE_KEYS - present_edges)}. The edge keys come together."
        )
    missing = sorted(_required(fields, keys, groups) - keys)
    raise GraphValidationError(f"the batch is missing the required keys {missing}.")


def _explain_signature(
    graph: Mapping[str, Any],
    fields: Mapping[str, FieldSpec],
    expected: tuple[tuple[str, tuple[int, ...], str], ...],
) -> None:
    actual = {key: (shape, dtype) for key, shape, dtype in _actual_signature(graph)}
    for key, shape, dtype in expected:
        have_shape, have_dtype = actual[key]
        if have_shape != shape:
            raise GraphValidationError(
                f"{key!r} has shape {list(_shape(graph[key]) or ())}; the layout "
                f"gives {list(fields[key].shape)}, which is {list(shape)} in this "
                f"batch."
            )
        if have_dtype != dtype:
            raise GraphValidationError(
                f"{key!r} has dtype {have_dtype}; the layout gives {dtype}."
            )


def host_array(value: Any) -> np.ndarray:
    """A host numpy array of an array of any framework, for reading only.

    It shares memory with a numpy or CPU torch input and is copied only from
    a device or from a two-byte float tensor, which it widens to float32:
    numpy has no bfloat16, and float32 holds either half precision exactly.
    So never write into it. The batch checks read their values through it;
    a requirement is handed a copy instead
    (:func:`~mace_core.batch.batch_host_view`)."""
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if value.is_floating_point() and value.element_size() == 2:
            value = value.float()
    return np.asarray(value)


def check_batch_invariants(
    graph: Mapping[str, Any], info: GraphInfo | None = None
) -> None:
    """Check the values collation, padding and providers write. Copies the
    index arrays to the host, so it belongs in tests and at a hand-built
    boundary, never in the training loop.

    Raises:
        GraphValidationError: naming the array that breaks a rule.
    """
    ptr = host_array(graph["ptr"])
    n_nodes = len(host_array(graph["positions"]))
    if ptr[0] != 0 or ptr[-1] != n_nodes or np.any(np.diff(ptr) < 0):
        raise GraphValidationError(
            f"'ptr' is {ptr.tolist()}; it starts at 0, never decreases and ends "
            f"at n_nodes = {n_nodes}."
        )
    batch = host_array(graph["batch"])
    sizes = np.diff(ptr)
    if not np.array_equal(batch, np.repeat(np.arange(len(sizes)), sizes)):
        raise GraphValidationError(
            "'batch' does not match 'ptr': node n belongs to graph g exactly when "
            "ptr[g] <= n < ptr[g + 1]."
        )
    if "edge_index" in graph:
        edge_index = host_array(graph["edge_index"])
        if edge_index.size and (edge_index.min() < 0 or edge_index.max() >= n_nodes):
            raise GraphValidationError(
                f"'edge_index' holds values in [{int(edge_index.min())}, "
                f"{int(edge_index.max())}]; they must be in [0, {n_nodes})."
            )
        if edge_index.size and np.any(batch[edge_index[0]] != batch[edge_index[1]]):
            raise GraphValidationError(
                "'edge_index' has an edge between two structures; every edge "
                "joins two atoms of one structure."
            )
    if info is not None and tuple(sizes.tolist()) != info.structure_sizes:
        raise GraphValidationError(
            f"GraphInfo.structure_sizes is {list(info.structure_sizes)}; 'ptr' "
            f"gives {sizes.tolist()}."
        )
