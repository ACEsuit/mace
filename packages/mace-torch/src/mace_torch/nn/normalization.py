"""How a standard interaction block normalizes its message.

A message is a sum over an atom's neighbours, so it grows with their number.
Two ways to divide that out, each a module with the same call:

* :class:`AverageNeighbourNormalization` divides by the dataset's average
  neighbour count, one number fitted from the data and saved with the weights.
* :class:`LearnedDensityNormalization` divides by ``1 + sum over the edges of
  tanh(f(r)^2)``, ``f`` one linear map of the radial embedding: each atom's
  own count, softened and learned.

The nonlinear block's normalization, two trained scalars around a density that
also reads the elements, is that block's own.
"""

from __future__ import annotations

import torch
from mace_core.kernels.precision import Precision
from mace_core.kernels.specs import (
    EnvelopePlacement,
    KernelSpec,
    NormalizedSiluMLPSpec,
    SegmentReduceSpec,
)
from torch import Tensor, nn

from mace_torch.backends import require_built
from mace_torch.kernels.dtypes import TORCH_DTYPES
from mace_torch.nn.edges import EdgeInputs

__all__ = [
    "AverageNeighbourNormalization",
    "LearnedDensityNormalization",
    "Normalization",
]


class AverageNeighbourNormalization(nn.Module):
    """Divide by the dataset's average neighbour count.

    Args:
        avg_num_neighbors: The average, measured over the training data.
            ``None`` holds the placeholder 1, for a model whose saved state
            brings the count.
        precision: The dtype name the count is held in.
    """

    #: The average neighbour count, a scalar.
    neighbours: Tensor
    #: It builds no op, so it adds nothing to a fused span's members.
    kernel_specs: tuple[KernelSpec, ...] = ()

    def __init__(self, avg_num_neighbors: float | None, precision: Precision) -> None:
        super().__init__()
        self.precision: Precision = precision
        count = 1.0 if avg_num_neighbors is None else float(avg_num_neighbors)
        self.register_buffer(
            "neighbours", torch.tensor(count, dtype=TORCH_DTYPES[precision])
        )

    def forward(
        self, message: Tensor, edges: EdgeInputs, receiver: Tensor, num_nodes: int
    ) -> Tensor:
        """``message`` is ``[n_nodes, dim]``; the edges are not read."""
        return message / self.neighbours

    def to_canonical(self) -> dict[str, Tensor]:
        """The count, which comes from the data and not from the config, so
        it is saved with the weights."""
        return {"neighbours": self.neighbours.detach()}

    def load_canonical(self, state: dict[str, Tensor]) -> None:
        with torch.no_grad():
            self.neighbours.copy_(state["neighbours"])


class LearnedDensityNormalization(nn.Module):
    """Divide by a density learned per atom, ``1 + sum of tanh(f(r)^2)``.

    Args:
        backend: The kernel backend. Consulted at construction only.
        num_radial: The radial embedding's width, what ``f`` reads.
        envelope: Where the cutoff envelope is multiplied in, the placement
            of the block's own radial network: ``"basis"``, into what ``f``
            reads, or ``"output"``, into each edge's density, after the
            ``tanh``.
        precision: The dtype name the ops are built at.
    """

    def __init__(
        self,
        backend,
        num_radial: int,
        envelope: EnvelopePlacement,
        precision: Precision,
    ) -> None:
        super().__init__()
        self.precision: Precision = precision
        # One linear map of the radial embedding to one number per edge.
        density = NormalizedSiluMLPSpec(
            channels=(num_radial, 1), envelope=envelope, precision=precision
        )
        self.envelope: EnvelopePlacement = density.envelope
        #: The density network's specification, a member of the block's
        #: fused span.
        self.kernel_specs: tuple[KernelSpec, ...] = (density,)
        self.density_mlp = require_built(backend, density)
        self.reduce = backend.make_segment_reduce(
            SegmentReduceSpec(reduction="sum", num_features=1, precision=precision)
        )

    def forward(
        self, message: Tensor, edges: EdgeInputs, receiver: Tensor, num_nodes: int
    ) -> Tensor:
        """``message`` is ``[n_nodes, dim]``, ``receiver`` ``[n_edges]``."""
        on_output = self.envelope == "output"
        radial = edges.radial if on_output else edges.enveloped_radial
        edge_density = torch.tanh(self.density_mlp(radial) ** 2)
        if on_output:
            edge_density = edge_density * edges.envelope
        return message / (self.reduce(edge_density, receiver, num_nodes) + 1.0)


#: Either normalization of a standard block.
Normalization = AverageNeighbourNormalization | LearnedDensityNormalization
