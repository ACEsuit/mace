"""The energy: its readout, the pair repulsion, the isolated-atom energies,
the scale and shift, and one sum per term.

Everything between the backbone's node features and the energy of a
structure. The frozen tree runs it inside the forward of each energy model
class; the classes differ in whether the pair repulsion is scaled and in the
dtype of the per-atom energies, and both become arguments here.

The observable is handed its dtypes, which
:func:`~mace_torch.kernels.dtypes.model_dtypes` resolves for the device the
model is built for, and keeps one rule of its own:

* **One sum per term, then the adds.** The isolated-atom energies, the
  energy read out of the node embedding when there is one, and the
  interaction energies are each summed over a structure's atoms and added per
  structure. Summed together, the small interaction energies lose their digits
  to the large isolated-atom ones (about 0.7 eV at a thousand atoms in
  float32, about 68 eV at ten thousand). The sums of the total are taken
  at the per-atom energies' dtype and rounded to the model's once, so a
  float32 model with float64 per-atom energies, legacy ``ScaleShiftMACE``'s
  default, adds up its total in float64.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from mace_core.data import ResolvedE0s, ResolvedScaleShift
from mace_core.observables import ObservableSpec
from mace_core.outputs import ENERGY, INTERACTION_ENERGY
from torch import Tensor, nn

from mace_torch.kernels import segment_sum
from mace_torch.kernels.dtypes import ModelDtypes
from mace_torch.models.readouts import ObservableModule
from mace_torch.nn.backbone import NodeFeatures
from mace_torch.nn.edges import edge_vectors
from mace_torch.nn.radial import ZBLBasis

__all__ = ["EnergyObservable"]


class EnergyObservable(ObservableModule):
    """The energy of each structure, each atom's, and the interaction energy.

    Args:
        declaration: The energy's declaration, one ``0e`` per structure.
        readout: Its readout, which gives each layer's site energies as
            ``[n_nodes, 1]``, or ``None`` when it is read out with other
            observables; see
            :class:`~mace_torch.models.readouts.ObservableModule`.
        e0s: The isolated-atom energies of every head.
        scale_shift: Every head's scale and shift. Its head order is the order
            a graph's ``head`` index counts, and the rows of the E0 table.
        atomic_numbers: The element embedding's table,
            :attr:`ElementEmbedding.atomic_numbers`: ``[n_elements]``, int64,
            ascending with each element once. The E0 table's columns are
            these elements in this order, which an atom's element index reads.
        zbl_in_scale_shift: Whether the pair repulsion is multiplied by the
            head's scale before it is added. The repulsion is already in eV,
            so ``False``, unscaled, is the physical choice. ``True``
            reproduces models trained by the frozen tree's
            ``ScaleShiftMACE`` and ``PolarMACE``, which scale it. A trained
            model fixes one of the two.
        dtypes: The model's dtypes on the device it is built for. The scale
            and shift are held at ``compute``, the table at
            ``isolated_atom_energies``, and the per-atom energies and the
            sums of the total are added up at ``node_energies``. Each atom's
            isolated-atom energy is taken at ``compute`` first, as the frozen
            tree takes it; a wider ``node_energies`` keeps the digits the sums
            would round away.
        pair_repulsion: The pair repulsion, for a model with one. It is
            computed from the graph's positions, so the forces and the stress
            see it with the rest of the energy, and is moved to ``compute``
            whatever dtype it was built in.
        embedding_readout: The energy read out of the node embedding, for a
            model with embedding features that asks for one: a readout of the one
            layer ``[n_nodes, num_channels]``, one scalar per head. It is
            added unscaled beside the isolated-atom energies, summed with
            them, and counted in each atom's energy.

    Raises:
        KeyError: If a head or an element has no isolated-atom energy.
    """

    e0_table: Tensor
    scale: Tensor
    shift: Tensor

    def __init__(
        self,
        declaration: ObservableSpec,
        readout: nn.Module | None,
        e0s: ResolvedE0s,
        scale_shift: ResolvedScaleShift,
        atomic_numbers: Tensor,
        *,
        zbl_in_scale_shift: bool,
        dtypes: ModelDtypes,
        pair_repulsion: ZBLBasis | None = None,
        embedding_readout: nn.Module | None = None,
    ) -> None:
        super().__init__(declaration, readout, dtype=dtypes.compute)
        columns = atomic_numbers.tolist()
        assert atomic_numbers.dtype == torch.int64 and columns == sorted(
            set(columns)
        ), (
            f"atomic_numbers {atomic_numbers} is not the element embedding's "
            f"table, which is int64 and ascending with each element once"
        )
        self.pair_repulsion = (
            None if pair_repulsion is None else pair_repulsion.to(dtypes.compute)
        )
        self.zbl_in_scale_shift = zbl_in_scale_shift
        self.embedding_readout = embedding_readout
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

    def values(
        self,
        graph: Mapping[str, Tensor],
        features: NodeFeatures,
        node_head: Tensor,
        contributions: Sequence[Tensor],
    ) -> dict[str, Tensor]:
        """The energies of a batch, by the name the output stores each under.

        Args:
            graph: The flat dict. Reads ``batch`` and ``ptr``, and for the
                pair repulsion ``positions``, ``shifts``, ``edge_index`` and
                ``node_atomic_numbers``.
            features: The backbone's output.
            node_head: ``[n_nodes]``, each node's head.
            contributions: The readout's site energies, ``[n_nodes, 1]`` per
                layer read.

        Returns:
            ``energy``, ``[n_graphs]``, in the model's dtype and summed at the
            per-atom energies' dtype: the quantity a derivative engine
            differentiates. ``node_energies``, ``[n_nodes]``, each atom's
            isolated-atom energy plus its interaction energy and, with an
            embedding readout, its embedding energy, at the per-atom
            energies' dtype. ``interaction_energy``, ``[n_graphs]``, like
            ``energy`` without the isolated-atom energies and the embedding
            energy, summed apart
            from them: taking them off the total afterwards does not give it
            back in float32, where the subtraction cancels the digits the
            separate sum kept.
        """
        num_nodes = node_head.shape[0]
        scale = self.scale[node_head]
        node_interaction = torch.stack(list(contributions)).sum(0).squeeze(-1)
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
        if self.embedding_readout is None:
            node_unscaled_energy, unscaled_energy = node_e0, e0_energy
        else:
            (node_embedding_energy,) = self.embedding_readout(
                [features.embedding], node_head
            )
            node_embedding_energy = node_embedding_energy.squeeze(-1).to(wide)
            embedding_energy = segment_sum(node_embedding_energy, batch, num_graphs)
            node_unscaled_energy = node_e0 + node_embedding_energy
            unscaled_energy = e0_energy + embedding_energy
        return {
            ENERGY: (unscaled_energy + wide_interaction_energy).to(compute),
            "node_energies": node_unscaled_energy + node_interaction,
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
