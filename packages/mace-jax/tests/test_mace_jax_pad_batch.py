"""Padding a jax batch: append-only, with inert padding structures."""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ase import Atoms
from mace_core.graph import FixedPadding, GraphInfo, NoPadding, PaddingInfo
from mace_jax.graph import graph_from_atoms, graph_layout_for, pad_batch, unpad_outputs
from mace_jax.nn.radial import polynomial_envelope


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_padding_is_append_only_and_uses_inert_last_atom_loops(dtype):
    jax.config.update("jax_enable_x64", True)
    layout = graph_layout_for(elements=(6, 8), cutoff=2.5, dtype=dtype)
    graph: dict[str, Any] = graph_from_atoms(
        Atoms("CO", positions=[[0, 0, 0], [1, 0, 0]]),
        elements=(6, 8),
        cutoff=2.5,
        dtype=dtype,
    )
    real = PaddingInfo(n_real_nodes=2, n_real_edges=2, n_real_graphs=1)

    natural, info = pad_batch(graph, NoPadding(), layout)
    assert natural.keys() == graph.keys()
    assert info == GraphInfo(
        num_graphs=1, num_nodes=2, num_edges=2, structure_sizes=(2,), padding=real
    )
    budget = FixedPadding(
        nodes_budget=5, edges_budget=7, graphs_budget=3, on_overflow="error"
    )
    padded, info = pad_batch(graph, budget, layout)
    for key, value in graph.items():
        if key == "edge_index":
            np.testing.assert_array_equal(padded[key][:, :2], value)
        else:
            np.testing.assert_array_equal(padded[key][: len(value)], value)
    assert info == GraphInfo(
        num_graphs=3, num_nodes=5, num_edges=7, structure_sizes=(2, 0, 3), padding=real
    )
    np.testing.assert_array_equal(padded["node_atomic_numbers"][2:], 0)
    np.testing.assert_array_equal(padded["edge_index"][:, 2:], 4)
    np.testing.assert_array_equal(padded["unit_shifts"][2:], [[1, 0, 0]] * 5)
    np.testing.assert_array_equal(padded["shifts"][2:], [[5, 0, 0]] * 5)
    np.testing.assert_array_equal(padded["cell"][1:], [5 * np.eye(3)] * 2)
    for key in ("pbc", "positions"):
        np.testing.assert_array_equal(padded[key][len(graph[key]) :], 0)
    np.testing.assert_array_equal(padded["batch"], [0, 0, 2, 2, 2])
    np.testing.assert_array_equal(padded["ptr"], [0, 2, 2, 5])
    src, dst = padded["edge_index"]
    vectors = padded["positions"][dst] - padded["positions"][src] + padded["shifts"]
    cutoff = jax.jit(
        lambda v: polynomial_envelope(jnp.linalg.norm(v, axis=-1), 2.5, 5)
    )(vectors)
    np.testing.assert_array_equal(cutoff[2:], 0)
    assert np.all(np.asarray(cutoff[:2]) > 0)
    out = unpad_outputs(
        {"forces": padded["positions"], "total_energy": padded["cell"][:, 0, 0]}, info
    )
    np.testing.assert_array_equal(out["forces"], graph["positions"])
    np.testing.assert_array_equal(out["total_energy"], graph["cell"][:, 0, 0])
    with pytest.raises(ValueError, match="unknown_label"):
        pad_batch(dict(graph, unknown_label=graph["positions"]), budget, layout)
