"""The charge part of the dipole, ``sum_i q_i r_i``.

A dipole read out of the node features is the sum of atomic dipoles. A model
of charged atoms adds the dipole of its charges, taken from the structure's
own ``charges`` or from the ``charges`` observable. Predicted charges are
shifted first, every atom of a structure by one constant, so they sum to the
structure's ``total_charge``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, get_args

import torch
from mace_core.outputs import MACEOutput
from torch import Tensor, nn

from mace_torch.kernels import segment_sum

__all__ = ["ChargeDipole"]

#: Where the charges come from: the structure's own, or the ``charges``
#: observable.
ChargeSource = Literal["input", "predicted"]


class ChargeDipole(nn.Module):
    """Adds ``sum_i q_i r_i`` to each structure's dipole, as a correction of
    :class:`~mace_torch.models.outputs.MACEOutputs`.

    Args:
        source: Where the charges come from: ``"input"`` reads the
            structure's own ``charges``, ``"predicted"`` the ``charges``
            observable, which it replaces by the shifted charges.
        unit_factor: What ``sum_i q_i r_i`` in ``e*A`` is multiplied by to be
            in the dipole's unit.

    Raises:
        ValueError: If ``source`` is neither ``"input"`` nor ``"predicted"``.
    """

    def __init__(self, source: ChargeSource, *, unit_factor: float) -> None:
        super().__init__()
        if source not in get_args(ChargeSource):
            raise ValueError(
                f"source={source!r} is not one of {list(get_args(ChargeSource))}."
            )
        self.source: ChargeSource = source
        self.unit_factor = unit_factor

    def forward(
        self, output: MACEOutput[Tensor], graph: Mapping[str, Tensor], batch: Tensor
    ) -> None:
        """Change ``output`` in place.

        Args:
            output: Holds the ``dipole``, ``[n_graphs, 3]``, and for predicted
                charges the ``charges``, ``[n_nodes]``.
            graph: The flat dict. Reads ``positions``, and ``charges`` for
                input charges or ``total_charge`` for predicted ones.
            batch: ``[n_nodes]``, the structure of every atom.
        """
        dipole = output.get("dipole")
        assert dipole is not None, "the config declares the dipole"
        num_nodes, num_graphs = batch.shape[0], dipole.shape[0]
        if self.source == "predicted":
            predicted = output.get("charges")
            assert predicted is not None, "the config declares the charges"
            charges = _charges_summing_to_total(predicted, graph, batch, num_graphs)
            output.set("charges", charges)
        else:
            charges = graph["charges"][:num_nodes].to(dipole.dtype)
        positions = graph["positions"][:num_nodes].to(dipole.dtype)
        charge_dipoles = positions * charges.unsqueeze(-1) * self.unit_factor
        output.set("dipole", dipole + segment_sum(charge_dipoles, batch, num_graphs))


def _charges_summing_to_total(
    charges: Tensor, graph: Mapping[str, Tensor], batch: Tensor, num_graphs: int
) -> Tensor:
    """``[n_nodes]``: every atom of a structure shifted by one constant so the
    structure's charges sum to its ``total_charge``."""
    counts = segment_sum(torch.ones_like(charges), batch, num_graphs)
    total = graph["total_charge"].to(charges.dtype)
    excess = segment_sum(charges, batch, num_graphs) / counts - total / counts
    return charges - excess[batch]
