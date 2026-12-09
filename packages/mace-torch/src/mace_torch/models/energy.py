"""The energy: its readout, the pair repulsion, the isolated-atom energies,
the scale and shift, and two sums.

Everything between the backbone's node features and the energy of a
structure. The frozen tree runs it inside the forward of each energy model
class; the classes differ in whether the pair repulsion is scaled and in the
dtype of the per-atom energies, and both become arguments here.

The observable is handed its dtypes, which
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
from typing import SupportsIndex

import torch
from mace_core.data import ResolvedE0s, ResolvedScaleShift
from mace_core.outputs import ENERGY, INTERACTION_ENERGY
from torch import Tensor, nn

from mace_torch.kernels import segment_sum
from mace_torch.kernels.dtypes import ModelDtypes
from mace_torch.nn.backbone import NodeFeatures
from mace_torch.nn.edges import edge_vectors
from mace_torch.nn.embedding import element_table
from mace_torch.nn.radial import ZBLBasis

__all__ = ["EnergyObservable"]


class EnergyObservable(nn.Module):
    """The energy of each structure, each atom's, and the interaction energy.

    Args:
        readout: What reads each layer's site energies out of the node
            features. Called with every layer's features and each node's
            head, it returns one ``[n_nodes, 1]`` tensor per layer it reads,
            in the model's dtype.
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
        pair_repulsion: The pair repulsion, for a model with one. It is
            computed from the graph's positions, so the forces and the stress
            see it with the rest of the energy, and is moved to ``compute``
            whatever dtype it was built in.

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
        readout: nn.Module,
        e0s: ResolvedE0s,
        scale_shift: ResolvedScaleShift,
        atomic_numbers: Sequence[SupportsIndex] | Tensor,
        *,
        zbl_in_scale_shift: bool,
        dtypes: ModelDtypes,
        pair_repulsion: ZBLBasis | None = None,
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
        self.readout = readout
        self.pair_repulsion = (
            None if pair_repulsion is None else pair_repulsion.to(dtypes.compute)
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
        """What a checkpoint keeps of the energy besides its readout.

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
        this observable holds it in."""
        with torch.no_grad():
            self.e0_table.copy_(state["e0_table"])
            self.scale.copy_(state["scale"])
            self.shift.copy_(state["shift"])

    def forward(
        self,
        graph: Mapping[str, Tensor],
        features: NodeFeatures,
        node_head: Tensor,
    ) -> dict[str, Tensor]:
        """The energies of a batch, by the name the output stores each under.

        Args:
            graph: The flat dict. Reads ``batch`` and ``ptr``, and for the
                pair repulsion ``positions``, ``shifts``, ``edge_index`` and
                ``node_atomic_numbers``.
            features: The backbone's output.
            node_head: ``[n_nodes]``, each node's head.

        Returns:
            ``energy``, ``[n_graphs]``, in the model's dtype and summed at the
            per-atom energies' dtype: the quantity a derivative engine
            differentiates. ``node_energies``, ``[n_nodes]``, each atom's
            isolated-atom energy plus its interaction energy, at the
            per-atom energies' dtype. ``interaction_energy``, ``[n_graphs]``,
            like ``energy`` without the isolated-atom energies, summed apart
            from them: taking them off the total afterwards does not give it
            back in float32, where the subtraction cancels the digits the
            separate sum kept.
        """
        site_energies = self.readout(features.layers, node_head)
        num_nodes = node_head.shape[0]
        scale = self.scale[node_head]
        node_interaction = torch.stack(list(site_energies)).sum(0).squeeze(-1)
        node_interaction = scale * node_interaction + self.shift[node_head]
        pair_node_energy = self._pair_node_energy(graph, num_nodes)
        if pair_node_energy is not None:
            if self.zbl_in_scale_shift:
                pair_node_energy = scale * pair_node_energy
            node_interaction = node_interaction + pair_node_energy

        compute = node_interaction.dtype
        wide = self.node_energy_dtype
        node_e0 = self.e0_table[node_head, features.element_index]
        node_e0 = node_e0.to(compute).to(wide)
        node_interaction = node_interaction.to(wide)
        batch = graph["batch"][:num_nodes]
        num_graphs = graph["ptr"].shape[0] - 1
        wide_interaction_energy = segment_sum(node_interaction, batch, num_graphs)
        e0_energy = segment_sum(node_e0, batch, num_graphs)
        return {
            ENERGY: (e0_energy + wide_interaction_energy).to(compute),
            "node_energies": node_e0 + node_interaction,
            INTERACTION_ENERGY: wide_interaction_energy.to(compute),
        }

    def _pair_node_energy(
        self, graph: Mapping[str, Tensor], num_nodes: int
    ) -> Tensor | None:
        """``[n_nodes]``, each atom's pair repulsion, or ``None`` without one."""
        if self.pair_repulsion is None:
            return None
        sender, receiver = graph["edge_index"][0], graph["edge_index"][1]
        lengths = edge_vectors(graph, sender, receiver).norm(dim=-1, keepdim=True)
        pair_node_energy = self.pair_repulsion(
            lengths, graph["node_atomic_numbers"], graph["edge_index"]
        )
        return pair_node_energy[:num_nodes]
