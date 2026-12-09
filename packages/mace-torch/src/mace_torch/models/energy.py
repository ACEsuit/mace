"""The energy head: isolated-atom energies, scale and shift, and two sums.

Everything between the per-layer site energies and the energy of a structure,
none of which the backbone sees. The frozen tree runs it inside the forward of
each energy model class; the classes differ in whether the pair repulsion is
scaled and in the dtype of the per-atom energies, and both become arguments
here.

The head is handed its dtypes, which
:func:`~mace_torch.kernels.dtypes.model_dtypes` resolves for the device the
model is built for, and keeps one rule of its own:

* **Two sums, then one add.** The isolated-atom energies and the interaction
  energies are summed over a structure's atoms separately and added per
  structure. Summed together, the small interaction energies lose their digits
  to the large isolated-atom ones (about 0.7 eV at a thousand atoms in
  float32, about 68 eV at ten thousand). The two sums of the total are taken
  at the per-atom energies' dtype and rounded to the model's once, so a
  float32 model with float64 per-atom energies, legacy ``ScaleShiftMACE``'s
  default, adds up its total in float64.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import SupportsIndex

import torch
from mace_core.heads import ResolvedE0s, ResolvedScaleShift
from torch import Tensor, nn

from mace_torch.kernels import segment_sum
from mace_torch.kernels.dtypes import ModelDtypes
from mace_torch.nn.embedding import element_table

__all__ = ["EnergyOutputHead", "EnergyTerms"]


@dataclass(frozen=True)
class EnergyTerms:
    """The energies of a batch, before any derivative is taken.

    Attributes:
        total_energy: ``[n_graphs]``, in the model's dtype, summed at the
            per-atom energies' dtype. The quantity a derivative engine
            differentiates.
        node_energies: ``[n_nodes]``, each atom's isolated-atom energy plus its
            interaction energy, in the head's ``node_energy_dtype``.
        interaction_energy: ``[n_graphs]``, in the model's dtype and summed
            in it: the total without the isolated-atom energies, summed apart
            from them. Taking
            the isolated-atom energies off the total afterwards does not give
            it back in float32, where the subtraction cancels the digits the
            separate sum kept.
    """

    total_energy: Tensor
    node_energies: Tensor
    interaction_energy: Tensor


class EnergyOutputHead(nn.Module):
    """Isolated-atom energies, scale and shift, and the two reductions.

    Args:
        e0s: The isolated-atom energies of every head.
        scale_shift: Every head's scale and shift. Its head order is the order
            a graph's ``head`` index counts, and the rows of the E0 table.
        atomic_numbers: The element embedding's table, ascending with each
            element once. Its order is the order of the E0 table's columns,
            which an atom's element index reads.
        zbl_in_scale_shift: Whether the pair repulsion is multiplied by the
            head's scale before it is added. The repulsion is already in eV,
            so ``False``, unscaled, is the physical choice. ``True``
            reproduces models trained by the frozen tree's
            ``ScaleShiftMACE`` and ``PolarMACE``, which scale it. A trained
            model fixes one of the two.
        dtypes: The model's dtypes on the device it is built for. The scale
            and shift are held at ``compute``, the table at
            ``isolated_atom_energies``, and the per-atom energies and the two
            sums of the total are added up at ``node_energies``. Each atom's
            isolated-atom energy is taken at ``compute`` first, as the frozen
            tree takes it; a wider ``node_energies`` keeps the digits the sums
            would round away.

    Raises:
        ValueError: If ``atomic_numbers`` is not an element table as the
            element embedding holds it.
        KeyError: If a head or an element has no isolated-atom energy.
    """

    e0_table: Tensor
    scale: Tensor
    shift: Tensor

    def __init__(
        self,
        e0s: ResolvedE0s,
        scale_shift: ResolvedScaleShift,
        atomic_numbers: Sequence[SupportsIndex] | Tensor,
        *,
        zbl_in_scale_shift: bool,
        dtypes: ModelDtypes,
    ) -> None:
        super().__init__()
        if isinstance(atomic_numbers, Tensor):
            atomic_numbers = atomic_numbers.tolist()
        columns = element_table(atomic_numbers)
        if list(columns) != [int(z) for z in atomic_numbers]:
            raise ValueError(
                f"atomic_numbers {list(atomic_numbers)} is not ascending with "
                f"each element once; pass the element embedding's table, "
                f"ElementEmbedding.atomic_numbers, whose order the E0 table's "
                f"columns follow."
            )
        self.zbl_in_scale_shift = zbl_in_scale_shift
        self.node_energy_dtype = dtypes.node_energies
        table = e0s.to_array(scale_shift.heads, columns)
        self.register_buffer(
            "e0_table", torch.tensor(table, dtype=dtypes.isolated_atom_energies)
        )
        self.register_buffer(
            "scale", torch.tensor(scale_shift.scale, dtype=dtypes.compute)
        )
        self.register_buffer(
            "shift", torch.tensor(scale_shift.shift, dtype=dtypes.compute)
        )

    def to_canonical(self) -> dict[str, Tensor]:
        """What a checkpoint keeps of this head.

        The table ``[n_heads, n_elements]``, the scale and the shift
        ``[n_heads]`` are fitted to the training data, not learned and not
        configured, so the model configuration cannot rebuild them and they
        are saved with the weights.
        """
        return {
            "e0_table": self.e0_table.detach(),
            "scale": self.scale.detach(),
            "shift": self.shift.detach(),
        }

    def load_canonical(self, state: Mapping[str, Tensor]) -> None:
        """Put a saved table, scale and shift back, each converted to the dtype
        this head holds it in."""
        with torch.no_grad():
            self.e0_table.copy_(state["e0_table"])
            self.scale.copy_(state["scale"])
            self.shift.copy_(state["shift"])

    def forward(
        self,
        node_energy_layers: Sequence[Tensor],
        pair_node_energy: Tensor | None,
        element_index: Tensor,
        node_head: Tensor,
        batch: Tensor,
        num_graphs: int,
    ) -> EnergyTerms:
        """The energies of a batch from its per-layer site energies.

        Args:
            node_energy_layers: One ``[n_nodes]`` tensor per layer read out, in
                the model's dtype.
            pair_node_energy: ``[n_nodes]``, each atom's pair repulsion, or
                ``None`` for a model without it.
            element_index: ``[n_nodes]``, each atom's column of the element
                table.
            node_head: ``[n_nodes]``, each atom's head.
            batch: ``[n_nodes]``, each atom's structure.
            num_graphs: How many structures.

        Raises:
            ValueError: If ``node_energy_layers`` is empty; a model reads out
                at least one layer.
        """
        if not node_energy_layers:
            raise ValueError(
                "node_energy_layers is empty; the head needs the site energies "
                "of at least one layer."
            )
        scale = self.scale[node_head]
        node_interaction = torch.stack(list(node_energy_layers)).sum(0)
        node_interaction = scale * node_interaction + self.shift[node_head]
        if pair_node_energy is not None:
            if self.zbl_in_scale_shift:
                pair_node_energy = scale * pair_node_energy
            node_interaction = node_interaction + pair_node_energy

        compute = node_interaction.dtype
        wide = self.node_energy_dtype
        node_e0 = self.e0_table[node_head, element_index].to(compute)
        interaction_energy = segment_sum(node_interaction, batch, num_graphs)
        wide_interaction_energy = interaction_energy
        if wide != compute:
            wide_interaction_energy = segment_sum(
                node_interaction.to(wide), batch, num_graphs
            )
        e0_energy = segment_sum(node_e0.to(wide), batch, num_graphs)
        total_energy = (e0_energy + wide_interaction_energy).to(compute)

        node_energies = node_e0.to(wide) + node_interaction.to(wide)
        return EnergyTerms(
            total_energy=total_energy,
            node_energies=node_energies,
            interaction_energy=interaction_energy,
        )
