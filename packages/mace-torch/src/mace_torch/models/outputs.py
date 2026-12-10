"""The output layer: every declared observable, read out, reduced and typed.

The second of the two layers the model is split into. The backbone returns
node features; this turns them into a :class:`~mace_core.outputs.MACEOutput`,
one :class:`~mace_torch.models.readouts.ObservableModule` per observable the
model declares. A new observable is a new declaration and no new code: its
irreps decide the readout, its ``per_atom`` whether the result is summed over
each structure, and its name the field of the output it fills, or the entry
of ``extras``. The energy is one such module, which adds the isolated-atom
energies, the scale and shift and the pair repulsion.

No derivative is taken here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from mace_core.config import ModelConfig
from mace_core.data import ResolvedE0s, ResolvedScaleShift
from mace_core.outputs import ENERGY, MACEOutput
from torch import Tensor, nn

from mace_torch.kernels.dtypes import ModelDtypes
from mace_torch.models.energy import EnergyObservable
from mace_torch.models.readouts import ObservableModule, ObservableReadout
from mace_torch.nn.backbone import NodeFeatures
from mace_torch.nn.radial import ZBLBasis

__all__ = ["MACEOutputs"]


class MACEOutputs(nn.Module):
    """Every declared observable, read out of the backbone's node features.

    Args:
        backend: The kernel backend. Consulted at construction only.
        config: The model. Its observables are read out as its `readout`
            says, once per head of its `scale_shift`.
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
        declared = [observable.name for observable in config.observables.observables]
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
        if ENERGY not in declared and given:
            raise ValueError(
                f"{given} was given and the observables {declared} have no "
                f"energy, the only one that reads them."
            )
        if scale_shift is not None and scale_shift.heads != heads:
            raise ValueError(
                f"the scale and shift are for the heads {list(scale_shift.heads)} "
                f"and the config's scale_shift names {list(heads)}; resolve them "
                f"from that config, which keeps its order."
            )
        observables: dict[str, ObservableModule] = {}
        for declaration in config.observables.observables:
            if hasattr(nn.ModuleDict(), declaration.name):
                raise ValueError(
                    f"the observable {declaration.name!r} is named like an "
                    f"attribute of the module holding the observables; declare "
                    f"it under another name."
                )
            readout = ObservableReadout(
                backend,
                declaration,
                layer_irreps,
                len(heads),
                config.readout,
                precision=dtypes.precision,
            )
            if declaration.name != ENERGY:
                observables[declaration.name] = ObservableModule(declaration, readout)
                continue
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
            observables[ENERGY] = EnergyObservable(
                declaration,
                readout,
                e0s,
                scale_shift,
                atomic_numbers,
                zbl_in_scale_shift=zbl_in_scale_shift,
                dtypes=dtypes,
                pair_repulsion=pair_repulsion,
            )
        self.observables = nn.ModuleDict(observables)

    def forward(
        self, graph: Mapping[str, Tensor], features: NodeFeatures
    ) -> MACEOutput[Tensor]:
        """The declared observables of a batch.

        Args:
            graph: The flat dict. Reads ``batch``, ``ptr`` and ``head``, an
                absent ``head`` being head 0 for every structure, and what the
                pair repulsion reads.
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
        return output
