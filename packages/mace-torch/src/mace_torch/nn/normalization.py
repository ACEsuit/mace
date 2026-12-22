"""How a standard interaction block normalizes its message.

A message is a sum over an atom's neighbours, so it grows with their number.
Two ways to divide that out, each a module with the same call:

* :class:`AverageNeighbourNormalization` divides by the dataset's average
  neighbour count, one number measured over the training data and saved with
  the weights.
* :class:`LearnedDensityNormalization` divides by ``1 + sum over the edges of
  tanh(f(r)^2)``, ``f`` one linear map of the radial embedding: each atom's
  own count, softened and learned.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import assert_never

import torch
from mace_core.kernels.precision import Precision
from mace_core.kernels.protocol import KernelBackend
from mace_core.kernels.specs import (
    EnvelopePlacement,
    KernelSpec,
    NormalizedSiluMLPSpec,
    SegmentReduceSpec,
)
from torch import Tensor, nn

from mace_torch.backends import require_built
from mace_torch.kernels.dtypes import TORCH_DTYPES
from mace_torch.nn.edges import EdgeInputs, envelope_of

__all__ = [
    "AverageNeighbourNormalization",
    "AverageNeighbours",
    "LearnedDensity",
    "LearnedDensityNormalization",
    "Normalization",
    "NormalizationChoice",
    "build_normalization",
]


@dataclass(frozen=True)
class AverageNeighbours:
    """Divide by the dataset's average neighbour count."""

    avg_num_neighbors: float


@dataclass(frozen=True)
class LearnedDensity:
    """Divide by a density learned per atom."""


#: Which normalization a standard block builds.
NormalizationChoice = AverageNeighbours | LearnedDensity


class AverageNeighbourNormalization(nn.Module):
    """Divide by the dataset's average neighbour count.

    Args:
        avg_num_neighbors: The average, measured over the training data.
        precision: The dtype name the count is held in.

    Raises:
        ValueError: If ``avg_num_neighbors`` is not finite and positive.
    """

    #: The average neighbour count, a scalar.
    neighbours: Tensor
    #: The kernel specifications it adds to the block's fused span.
    kernel_specs: tuple[KernelSpec, ...] = ()

    def __init__(self, avg_num_neighbors: float, precision: Precision) -> None:
        super().__init__()
        if not math.isfinite(avg_num_neighbors) or avg_num_neighbors <= 0:
            raise ValueError(
                f"avg_num_neighbors={avg_num_neighbors!r} divides every message; "
                f"it is a finite, positive neighbour count."
            )
        self.precision: Precision = precision
        self.register_buffer(
            "neighbours",
            torch.tensor(float(avg_num_neighbors), dtype=TORCH_DTYPES[precision]),
        )

    def forward(
        self, message: Tensor, edges: EdgeInputs, receiver: Tensor, num_nodes: int
    ) -> Tensor:
        """``message`` is ``[n_nodes, dim]``."""
        return message / self.neighbours

    def to_canonical(self) -> dict[str, Tensor]:
        """The count. It is measured over the training data, so it is saved."""
        return {"neighbours": self.neighbours.detach()}

    def load_canonical(self, state: dict[str, Tensor]) -> None:
        with torch.no_grad():
            self.neighbours.copy_(state["neighbours"])


class LearnedDensityNormalization(nn.Module):
    """Divide by a density learned per atom, ``1 + sum of tanh(f(r)^2)``.

    Args:
        backend: The kernel backend.
        num_radial: The radial embedding's width, what ``f`` reads.
        envelope: Where the cutoff envelope is multiplied in, the placement
            of the convolution this normalizes: ``"basis"``, into what ``f``
            reads, or ``"output"``, into each edge's density, after the
            ``tanh``. Recorded on the density network's specification.
        precision: The dtype name the ops are built at.
    """

    def __init__(
        self,
        backend: KernelBackend,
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
        self.envelope = envelope_of(density.envelope)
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
        network_output = self.density_mlp(self.envelope.network_input(edges))
        edge_density = self.envelope.cut(torch.tanh(network_output**2), edges)
        return message / (self.reduce(edge_density, receiver, num_nodes) + 1.0)


#: Either normalization of a standard block.
Normalization = AverageNeighbourNormalization | LearnedDensityNormalization


def build_normalization(
    choice: NormalizationChoice,
    *,
    backend: KernelBackend,
    num_radial: int,
    envelope: EnvelopePlacement,
    precision: Precision,
) -> Normalization:
    """The normalization ``choice`` names, for a convolution of this radial
    width, envelope placement and precision."""
    match choice:
        case AverageNeighbours(avg_num_neighbors=avg_num_neighbors):
            return AverageNeighbourNormalization(avg_num_neighbors, precision)
        case LearnedDensity():
            return LearnedDensityNormalization(backend, num_radial, envelope, precision)
        case _ as unreachable:
            assert_never(unreachable)
