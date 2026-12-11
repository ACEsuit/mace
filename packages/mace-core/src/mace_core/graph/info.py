"""What a batch knows about itself, kept beside the graph dict on the host.

The graph dict holds arrays only. A value in it that a compiled region reads is
traced under ``jax.jit`` and guarded on by Dynamo, and per-structure sizes
change almost every batch, so carrying them in the dict, even as a static
leaf, would recompile almost every batch. They live here instead, and code
around the model reads them: unpadding, splitting results per structure,
per-structure metrics, and the builders of batch requirements.

A reader that needs a :class:`GraphInfo` and does not get one raises. None
falls back to reading the device, which would both synchronise and lose the
padding flags.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mace_core.graph.policy import AutoPadding, FixedPadding, NoPadding
from mace_core.neighbors.geometry import SearchGeometry

__all__ = ["GraphInfo", "PaddingInfo", "SearchInputs"]


@dataclass(frozen=True, eq=False)
class SearchInputs:
    """What a device search of a batch built without edges reads, kept on the
    host in float64: the positions and cells a host search would read, so the
    two find the same edges and measure the same shifts whatever the layout's
    floating dtype.

    Attributes:
        positions: ``[n_real_nodes, 3]`` float64 positions of the real
            structures, Angstrom. Read-only.
        cells: ``[n_real_graphs, 3, 3]`` float64 cell each real structure's
            graph carries, :func:`~mace_core.neighbors.graph_cell`; the shifts
            are measured in it. Read-only.
        geometries: One search geometry per real structure.
    """

    positions: np.ndarray
    cells: np.ndarray
    geometries: tuple[SearchGeometry, ...]


@dataclass(frozen=True)
class PaddingInfo:
    """The real sizes of a padded batch, and the policy it was padded under.
    Real slots come first in each.

    Attributes:
        n_real_nodes: Nodes before the first padding atom.
        n_real_edges: Edges before the first padding edge.
        n_real_graphs: Structures before the first padding structure.
        policy: The policy :func:`~mace_torch.graph.pad_batch` padded under,
            checked against the layout there. What is built on the batch
            afterwards, the edges a device search joins and the own
            dimensions of batch requirements, is padded under it too.
    """

    n_real_nodes: int
    n_real_edges: int
    n_real_graphs: int
    policy: NoPadding | FixedPadding | AutoPadding


@dataclass(frozen=True)
class GraphInfo:
    """The sizes of a batch, on the host.

    Attributes:
        num_graphs: ``len(ptr) - 1``, padding structures included.
        num_nodes: ``positions.shape[0]``, padding atoms included.
        num_edges: ``edge_index.shape[1]``, padding edges included; 0 for a
            batch whose edges a device search has not joined yet.
        structure_sizes: Atoms per structure, ``diff(ptr)``, one entry per
            structure, padding included.
        padding: The real sizes, once :func:`~mace_torch.graph.pad_batch` has
            run, whether or not it padded anything; ``None`` before.
        search: For a batch collated without edges, what its device search
            reads; ``None`` otherwise. Derived from the batch's own arrays, so
            it takes no part in comparing two infos.
    """

    num_graphs: int
    num_nodes: int
    num_edges: int
    structure_sizes: tuple[int, ...]
    padding: PaddingInfo | None = None
    search: SearchInputs | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if len(self.structure_sizes) != self.num_graphs:
            raise ValueError(
                f"structure_sizes has {len(self.structure_sizes)} entries for "
                f"{self.num_graphs} structures."
            )
        if sum(self.structure_sizes) != self.num_nodes:
            raise ValueError(
                f"structure_sizes sums to {sum(self.structure_sizes)} atoms for "
                f"{self.num_nodes} nodes."
            )
