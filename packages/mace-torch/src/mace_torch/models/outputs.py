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

The modules are built by :func:`~mace_torch.models.build.build_outputs`.

Two things follow a readout inside its module, each chosen in ``outputs``:
a symmetric matrix read out as its ``0e+2e`` components is reported as the
``3 x 3`` matrix too, and an observable of a structure can report its per-atom
values before the sum.

What combines several observables runs after every readout, as a correction:
a module that reads the output and the graph and changes the output, such as
:class:`~mace_torch.models.dipole.ChargeDipole`.

The energy also reads an energy out of the node embedding when
``readout.from_embedding`` asks for one.

No derivative is taken here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from mace_core.outputs import MACEOutput
from torch import Tensor, nn

from mace_torch.nn.backbone import NodeFeatures

__all__ = ["MACEOutputs"]


class MACEOutputs(nn.Module):
    """Every declared observable, read out of the backbone's node features.

    Args:
        observables: One built module per observable read out on its own,
            under its name, and one
            :class:`~mace_torch.models.readouts.ObservableGroup` per group,
            under its members' names joined by ``+``, in the order the first
            member of each is declared.
        corrections: Modules run in order after every readout. Each is called
            with the output, the graph and the ``[n_nodes]`` structure index
            of every atom, and changes the output in place.

    Raises:
        ValueError: If an observable is named like an attribute of the module
            that holds them.
    """

    def __init__(
        self,
        observables: Mapping[str, nn.Module],
        corrections: Sequence[nn.Module] = (),
    ) -> None:
        super().__init__()
        for name in observables:
            if hasattr(nn.ModuleDict(), name):
                raise ValueError(
                    f"the observable {name!r} is named like an attribute of the "
                    f"module holding the observables; declare it under another "
                    f"name."
                )
        self.observables = nn.ModuleDict(dict(observables))
        self.corrections = nn.ModuleList(corrections)

    def forward(
        self, graph: Mapping[str, Tensor], features: NodeFeatures
    ) -> MACEOutput[Tensor]:
        """The declared observables of a batch.

        Args:
            graph: The flat dict. Reads ``batch`` and ``head``, an absent
                ``head`` being head 0 for every structure, and what the
                observables and the corrections read.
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
        for correction in self.corrections:
            correction(output, graph, batch)
        return output
