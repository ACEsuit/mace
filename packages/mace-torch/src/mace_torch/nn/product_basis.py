"""The many-body product basis, on the kernel backend's contraction.

The contraction is one backend op over the reduced Clebsch-Gordan basis, with
its weights per element in the canonical flat ``[Z, A, mul]``; the block around
it is a linear and the residual add.
"""

from __future__ import annotations

import torch
from mace_core.clebsch_gordan.irreps import Irreps
from mace_core.kernels.precision import Precision
from mace_core.kernels.protocol import KernelBackend
from mace_core.kernels.specs import (
    ClebschGordanBasis,
    LinearSpec,
    SymmetricContractionSpec,
)
from torch import Tensor, nn

__all__ = ["EquivariantProductBasisBlock"]


class EquivariantProductBasisBlock(nn.Module):
    """The symmetric contraction, then a linear that mixes channels.

    The skip a residual interaction carries is added **after the linear**.

    Args:
        backend: The kernel backend.
        irreps_in: One channel's input, the interaction's message.
        irreps_out: One channel's output, one copy of each irrep.
        correlation: The body order.
        num_elements: How many elements the element table has.
        share_weights: Hold one set of contraction weights for every element
            instead of one set per element.
        num_features: The channel count.
        basis: The Clebsch-Gordan basis the weights are written against,
            passed to the contraction's kernel specification unchanged.
        precision: The dtype name every op is built at.
    """

    def __init__(
        self,
        backend: KernelBackend,
        *,
        irreps_in: str,
        irreps_out: str,
        correlation: int,
        num_elements: int,
        share_weights: bool,
        num_features: int,
        basis: ClebschGordanBasis,
        precision: Precision,
    ) -> None:
        super().__init__()
        self.precision: Precision = precision
        #: The message it reads and the node features it returns, with their
        #: channel count.
        self.irreps_in = Irreps.parse(irreps_in).with_channels(num_features)
        self.irreps_out = Irreps.parse(irreps_out).with_channels(num_features)
        #: Whether one set of contraction weights is shared by every element.
        self.shares_weights = share_weights
        out_flat = str(self.irreps_out)
        self.contraction = backend.make_symmetric_contraction(
            SymmetricContractionSpec(
                irreps_in=irreps_in,
                irreps_out=irreps_out,
                correlation=correlation,
                num_elements=1 if share_weights else num_elements,
                num_features=num_features,
                basis=basis,
                precision=precision,
            )
        )
        self.linear = backend.make_linear(
            LinearSpec(irreps_in=out_flat, irreps_out=out_flat, precision=precision)
        )

    def forward(
        self, message: Tensor, element: Tensor, skip: Tensor | None = None
    ) -> Tensor:
        """Grouped message in, grouped node features out.

        Args:
            message: ``[n_nodes, num_features * dim_in]``.
            element: ``[n_nodes]``, int64, each node's column of the element
                table, its row of contraction weights. A block that shares
                its weights across elements reads the one row for every node.
            skip: The carried skip at this block's output declaration, or
                ``None`` when the interaction applied its own.
        """
        if self.shares_weights:
            element = torch.zeros_like(element)
        features = self.linear(self.contraction(message, element))
        if skip is None:
            return features
        return features + skip
