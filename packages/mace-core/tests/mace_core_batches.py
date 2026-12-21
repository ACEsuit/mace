"""The numpy reference of collate then pad, for the core tests.

A padded batch is the real structures and the padding structures collated
together, with the real sizes in its ``GraphInfo``: what ``pad_batch`` does in
torch.
"""

import dataclasses

from mace_core.graph import (
    PaddingInfo,
    check_padding_policy,
    collate,
    graph_sample,
    padding_budget,
    padding_samples,
    reserves_padding_atom,
)
from mace_core.neighbors import get_neighborhood


def padded_batch(structures, layout, policy, backend):
    """``structures`` searched with ``backend`` at the layout's cutoff,
    collated and padded under ``policy``, as numpy arrays and their info."""
    samples = [
        graph_sample(
            s,
            get_neighborhood(
                s.positions, layout.cutoff, s.pbc, s.cell, backend=backend
            ),
            layout,
        )[0]
        for s in structures
    ]
    check_padding_policy(policy, layout)
    graph, info = collate(samples, layout, check=False)
    real = PaddingInfo(info.num_nodes, info.num_edges, info.num_graphs, policy)
    budget = padding_budget(
        policy,
        n_nodes=info.num_nodes,
        n_edges=info.num_edges,
        n_graphs=info.num_graphs,
        reserve_padding_atom=reserves_padding_atom(layout, policy, with_edges=True),
    )
    if budget is not None:
        graph, info = collate(
            [*samples, *padding_samples(budget, real, layout)], layout, check=False
        )
    return graph, dataclasses.replace(info, padding=real)
