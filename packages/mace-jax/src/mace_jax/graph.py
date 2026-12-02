"""Tensorize mace_core's graph batching contract as jax.Array.

The layout, the per-structure sample, the numpy collation and the padding
structures are :mod:`mace_core.graph`'s; this module only moves their arrays
into jax and appends padding the way one collation of the real and padding
structures would.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

import jax.numpy as jnp
import numpy as np
from ase import Atoms
from mace_core.data.configuration import Configuration
from mace_core.graph import (
    GraphInfo,
    GraphLayout,
    PaddingInfo,
    PaddingPolicy,
    collate,
    graph_layout,
    graph_sample,
    padding_budget,
    padding_samples,
    unpad_outputs,
)
from mace_core.graph.layout import FloatDtype
from mace_core.neighbors import get_neighborhood

from mace_jax.neighbors import resolve_neighbor_backend

__all__ = ["graph_from_atoms", "graph_layout_for", "pad_batch", "unpad_outputs"]


def graph_layout_for(
    *,
    elements: tuple[int, ...],
    cutoff: float,
    dtype: FloatDtype = "float64",
    head: str = "default",
) -> GraphLayout:
    """The layout of an inference graph: the model's element table and cutoff,
    one head, no inputs and no features."""
    return graph_layout(elements, cutoff=cutoff, heads=(head,), float_dtype=dtype)


def graph_from_atoms(
    structures: Atoms | list[Atoms],
    *,
    elements: tuple[int, ...],
    cutoff: float,
    dtype: FloatDtype = "float64",
    head: str = "default",
) -> dict[str, jnp.ndarray]:
    """One or more ASE structures -> unpadded flat graph, positions/cell in Å."""
    if isinstance(structures, Atoms):
        structures = [structures]
    layout = graph_layout_for(elements=elements, cutoff=cutoff, dtype=dtype, head=head)
    backend = resolve_neighbor_backend()
    samples = []
    for atoms in structures:
        configuration = Configuration(
            atomic_numbers=np.asarray(atoms.numbers),
            positions=np.asarray(atoms.positions),
            cell=np.asarray(atoms.cell),
            pbc=(bool(atoms.pbc[0]), bool(atoms.pbc[1]), bool(atoms.pbc[2])),
            head=head,
        )
        neighbors = get_neighborhood(
            configuration.positions,
            cutoff,
            pbc=configuration.pbc,
            cell=configuration.cell,
            backend=backend,
        )
        samples.append(graph_sample(configuration, neighbors, layout)[0])
    arrays, _ = collate(samples, layout)
    return {name: jnp.asarray(value) for name, value in arrays.items()}


def pad_batch(
    data: Mapping[str, Any], policy: PaddingPolicy, layout: GraphLayout
) -> tuple[dict[str, Any], GraphInfo]:
    """``data`` padded to the budget ``policy`` gives, and its info.

    The padding structures are :func:`~mace_core.graph.padding_samples`',
    appended after the real ones. Every key of ``data`` is one the layout
    declares; a key the padding structures do not carry, such as the caller's
    ``displacement``, is extended with zeros.

    Raises:
        PaddingOverflowError: for a fixed budget the batch does not fit, when
            the policy says ``error``.
        ValueError: for a key the layout does not declare.
    """
    ptr = np.asarray(data["ptr"])
    with_edges = "edge_index" in data
    info = GraphInfo(
        num_graphs=len(ptr) - 1,
        num_nodes=int(data["positions"].shape[0]),
        num_edges=int(data["edge_index"].shape[1]) if with_edges else 0,
        structure_sizes=tuple(int(n) for n in np.diff(ptr)),
    )
    real = PaddingInfo(
        n_real_nodes=info.num_nodes,
        n_real_edges=info.num_edges,
        n_real_graphs=info.num_graphs,
    )
    budget = padding_budget(
        policy, n_nodes=info.num_nodes, n_edges=info.num_edges, n_graphs=info.num_graphs
    )
    samples = (
        []
        if budget is None
        else padding_samples(budget, real, layout, with_edges=with_edges)
    )
    if not samples:
        return dict(data), dataclasses.replace(info, padding=real)
    padding, padding_info = collate(samples, layout, check=False)
    fields = layout.graph_fields()
    graphs = len(samples)
    padded: dict[str, Any] = {}
    for key, value in data.items():
        if key not in fields:
            raise ValueError(
                f"{key!r} is not declared by the layout, so pad_batch cannot tell "
                f"which dimension to pad."
            )
        extra = (
            padding[key]
            if key in padding
            else np.zeros((graphs, *value.shape[1:]), dtype=np.asarray(value).dtype)
        )
        if key == "edge_index":
            padded[key] = jnp.concatenate((value, extra + info.num_nodes), axis=1)
        elif key == "batch":
            padded[key] = jnp.concatenate((value, extra + info.num_graphs))
        elif key == "ptr":
            padded[key] = jnp.concatenate((value, extra[1:] + info.num_nodes))
        else:
            padded[key] = jnp.concatenate((value, extra.astype(value.dtype)))
    return padded, GraphInfo(
        num_graphs=info.num_graphs + graphs,
        num_nodes=info.num_nodes + padding_info.num_nodes,
        num_edges=info.num_edges + padding_info.num_edges,
        structure_sizes=info.structure_sizes + padding_info.structure_sizes,
        padding=real,
    )
