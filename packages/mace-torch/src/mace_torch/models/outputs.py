"""The output layer: every declared observable, read out, reduced and typed.

The second of the two layers the model is split into. The backbone returns
node features; this turns them into a :class:`~mace_core.outputs.MACEOutput`,
one :class:`~mace_torch.models.readouts.ObservableModule` per observable the
model declares. A new observable is a new declaration and no new code: its
irreps decide the readout, its ``per_atom`` whether the result is summed over
each structure, and its name the field of the output it fills, or the entry
of ``extras``. An observable with a single scalar component is reported
without a component axis, as the energy is. The energy is one such module,
which adds the isolated-atom energies, the scale and shift and the pair
repulsion.

Observables read out together share one readout (``readout.groups``), held
by an :class:`~mace_torch.models.readouts.ObservableGroup`: the frozen
dielectric model reads its charge, dipole and polarizability out of one map,
and its weights only convert to one map.

Three things follow a readout, each chosen in ``outputs``, none of them a
class of model:

* **The dipole's charge part**, ``sum_i q_i r_i``, from the structure's own
  charges or from the ``charges`` observable. Predicted charges are shifted
  first, every atom of a structure by one constant, so they sum to the
  structure's total charge.
* **A symmetric matrix** read out as its ``0e+2e`` components is reported as
  the ``3 x 3`` matrix too.
* **The per-atom values** of an observable of a structure, before the sum.

The energy also reads an energy out of the node embedding when
``readout.from_embedding`` asks for one.

No derivative is taken here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from mace_core.config import ModelConfig, ReadoutConfig
from mace_core.data import ResolvedE0s, ResolvedScaleShift
from mace_core.observables import ObservableSpec
from mace_core.outputs import ENERGY, MACEOutput
from mace_core.units import dipole_unit
from torch import Tensor, nn

from mace_torch.kernels import segment_sum
from mace_torch.kernels.dtypes import ModelDtypes
from mace_torch.models.energy import EnergyObservable
from mace_torch.models.readouts import (
    ObservableGroup,
    ObservableModule,
    ObservableReadout,
)
from mace_torch.nn.backbone import NodeFeatures
from mace_torch.nn.radial import ZBLBasis

__all__ = ["MACEOutputs"]

#: The energy read out of the node embedding: one linear map per head, as the
#: frozen tree's embedding readout is. The last layer of one is never gated;
#: the model's readout section is not used, since its "all_gated" would gate it.
_EMBEDDING_READOUT = ReadoutConfig(layers="last")


class MACEOutputs(nn.Module):
    """Every declared observable, read out of the backbone's node features.

    Args:
        backend: The kernel backend. Consulted at construction only.
        config: The model. Its observables are read out as its `readout`
            says, once per head of its `scale_shift`, and followed by what
            its `outputs` adds.
        layer_irreps: Each layer's node-feature declaration, as the backbone
            reports it in ``layer_irreps``.
        dtypes: The model's dtypes; every op is built at ``dtypes.compute``.
        atomic_numbers: The element embedding's table,
            :attr:`ElementEmbedding.atomic_numbers`, which the columns of
            the isolated-atom energies follow. Given exactly when the energy
            is declared, like ``e0s`` and ``scale_shift``.
        e0s: Every head's isolated-atom energies.
        scale_shift: Every head's scale and shift, its heads in the order of
            the config's `scale_shift`.
        pair_repulsion: The pair repulsion, for a model with one.
        zbl_in_scale_shift: Whether the pair repulsion is multiplied by the
            head's scale; see
            :class:`~mace_torch.models.energy.EnergyObservable`.

    ``observables`` holds one module per observable read out on its own, under
    its name, and one :class:`~mace_torch.models.readouts.ObservableGroup` per
    group, under its members' names joined by ``+``, in the order the first
    member of each is declared.

    Raises:
        ValueError: If the energy values are given without the energy
            declared or the other way round, if their heads are not the
            config's, or if an observable is named like an attribute of the
            module that holds them.
    """

    def __init__(
        self,
        backend,
        config: ModelConfig,
        layer_irreps: Sequence[str],
        dtypes: ModelDtypes,
        *,
        atomic_numbers: Tensor | None = None,
        e0s: ResolvedE0s | None = None,
        scale_shift: ResolvedScaleShift | None = None,
        pair_repulsion: ZBLBasis | None = None,
        zbl_in_scale_shift: bool = False,
    ) -> None:
        super().__init__()
        heads = tuple(config.scale_shift)
        declarations = {
            declaration.name: declaration
            for declaration in config.observables.observables
        }
        energy_values = {
            "atomic_numbers": atomic_numbers,
            "e0s": e0s,
            "scale_shift": scale_shift,
            "pair_repulsion": pair_repulsion,
            "zbl_in_scale_shift": zbl_in_scale_shift or None,
        }
        given = sorted(
            name for name, value in energy_values.items() if value is not None
        )
        if ENERGY not in declarations and given:
            raise ValueError(
                f"{given} was given and the observables {list(declarations)} "
                f"have no energy, the only one that reads them."
            )
        if scale_shift is not None and scale_shift.heads != heads:
            raise ValueError(
                f"the scale and shift are for the heads {list(scale_shift.heads)} "
                f"and the config's scale_shift names {list(heads)}; resolve them "
                f"from that config, which keeps its order."
            )
        for name in declarations:
            if hasattr(nn.ModuleDict(), name):
                raise ValueError(
                    f"the observable {name!r} is named like an attribute of the "
                    f"module holding the observables; declare it under another "
                    f"name."
                )
        outputs = config.outputs

        def module(
            declaration: ObservableSpec, readout: nn.Module | None
        ) -> ObservableModule:
            if declaration.name != ENERGY:
                return ObservableModule(
                    declaration,
                    readout,
                    dtype=dtypes.compute,
                    symmetric_matrix=declaration.name in outputs.symmetric_matrices,
                    per_atom_name=outputs.atomic_contributions.get(declaration.name),
                )
            if atomic_numbers is None or e0s is None or scale_shift is None:
                missing = [
                    name
                    for name in ("atomic_numbers", "e0s", "scale_shift")
                    if energy_values[name] is None
                ]
                raise ValueError(
                    f"the energy is declared and {missing} was not given; its "
                    f"isolated-atom energies, scale and shift are built from "
                    f"them."
                )
            return EnergyObservable(
                declaration,
                readout,
                e0s,
                scale_shift,
                atomic_numbers,
                zbl_in_scale_shift=zbl_in_scale_shift,
                dtypes=dtypes,
                pair_repulsion=pair_repulsion,
                embedding_readout=(
                    ObservableReadout(
                        backend,
                        [declaration],
                        [f"{config.num_channels}x0e"],
                        len(heads),
                        _EMBEDDING_READOUT,
                        precision=dtypes.precision,
                    )
                    if config.readout.from_embedding
                    else None
                ),
            )

        group_of = {name: group for group in config.readout.groups for name in group}
        observables: dict[str, nn.Module] = {}
        for name, declaration in declarations.items():
            group = group_of.get(name, (name,))
            key = "+".join(group)
            if key in observables:
                continue
            readout = ObservableReadout(
                backend,
                [declarations[member] for member in group],
                layer_irreps,
                len(heads),
                config.readout,
                precision=dtypes.precision,
            )
            if len(group) == 1:
                observables[key] = module(declaration, readout)
                continue
            observables[key] = ObservableGroup(
                readout,
                {member: module(declarations[member], None) for member in group},
            )
        self.observables = nn.ModuleDict(observables)
        self.dipole_charges = outputs.dipole_charges
        self.dipole_charge_factor = (
            1.0
            if outputs.dipole_charges == "none"
            else 1.0 / dipole_unit(declarations["dipole"].units)
        )

    def forward(
        self, graph: Mapping[str, Tensor], features: NodeFeatures
    ) -> MACEOutput[Tensor]:
        """The declared observables of a batch.

        Args:
            graph: The flat dict. Reads ``batch``, ``ptr`` and ``head``, an
                absent ``head`` being head 0 for every structure, and what the
                pair repulsion reads; with a dipole charge part,
                ``positions`` and the input it reads: ``charges`` for input
                charges, ``total_charge`` for predicted ones.
            features: The backbone's output.
        """
        num_nodes = features.element_index.shape[0]
        batch = graph["batch"][:num_nodes]
        head_index = graph.get("head")
        node_head = torch.zeros_like(batch) if head_index is None else head_index[batch]
        output: MACEOutput[Tensor] = MACEOutput()
        for observable in self.observables.values():
            for name, value in observable(graph, features, node_head).items():
                output.set(name, value)
        if self.dipole_charges != "none":
            self._add_charge_dipole(output, graph, batch)
        return output

    def _add_charge_dipole(
        self, output: MACEOutput[Tensor], graph: Mapping[str, Tensor], batch: Tensor
    ) -> None:
        """Add ``sum_i q_i r_i``, in the dipole's unit, to each structure's
        dipole, shifting predicted charges first so each structure's sum to
        its ``total_charge``."""
        dipole = output.get("dipole")
        assert dipole is not None, "the config declares the dipole"
        num_nodes, num_graphs = batch.shape[0], dipole.shape[0]
        if self.dipole_charges == "predicted":
            predicted = output.get("charges")
            assert predicted is not None, "the config declares the charges"
            charges = _charges_summing_to_total(predicted, graph, batch, num_graphs)
            output.set("charges", charges)
        else:
            charges = graph["charges"][:num_nodes].to(dipole.dtype)
        positions = graph["positions"][:num_nodes].to(dipole.dtype)
        charge_dipoles = positions * charges.unsqueeze(-1) * self.dipole_charge_factor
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
