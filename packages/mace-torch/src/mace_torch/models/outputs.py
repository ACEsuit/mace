"""The output layer: readouts, reductions, and the typed result.

The second of the two layers. The backbone produced node features; this turns
them into the declared observables and returns them as the typed dataclass, not
as a dict whose keys every consumer has to know by heart.

The point of the shape is what it makes cheap. Adding a new spherical-tensor
observable is a line of configuration: the spec drives the readout, the reduction
follows from ``per_atom``, and the value lands either on its own field of
:class:`~mace_core.outputs.MACEOutput` or in ``extras`` under its own name. No
file in this package is edited, and no new model class appears. The frozen tree
needs a model class per readout combination, which is why three of them exist
for the dipole cases alone.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, cast

from mace_core.clebsch_gordan.irreps import Irreps
from mace_core.kernels.precision import Precision
from mace_core.kernels.specs import LinearSpec
from mace_core.observables import ObservableSpec
from mace_core.outputs import CORE_FIELD_NAMES, FIELD_BY_OBSERVABLE, MACEOutput
from torch import Tensor, nn

from mace_torch.kernels import segment_sum
from mace_torch.models.energy import EnergyReadout
from mace_torch.models.readouts import ObservableReadout, per_head_irreps

if TYPE_CHECKING:
    from mace_torch.nn.backbone import NodeFeatures

__all__ = [
    "ENERGY_EXTRA_OBSERVABLES",
    "ENERGY_OBSERVABLE",
    "MACEOutputs",
    "fixed_charge_dipole",
]

#: The frozen dipole models' conversion, 1e-11 / c / e with exact SI constants.
#: It differs from ASE's Debye in the eighth digit; trained weights depend on it.
E_ANGSTROM_PER_DEBYE = 1e-11 / 299_792_458.0 / 1.602176634e-19


def fixed_charge_dipole(
    positions: Tensor, charges: Tensor | None, batch: Tensor, num_graphs: int
) -> Tensor:
    """Return ``[n_graphs, 3]`` fixed-charge dipoles in Debye.

    Positions are ``[n_atoms, 3]`` in Angstrom and charges ``[n_atoms]`` in e.
    The convention matches ``compute_fixed_charge_dipole`` in the frozen
    ``mace/modules/utils.py``. Missing charges mean zero. The result remains
    differentiable in both inputs.
    """
    if charges is None:
        return positions.new_zeros((num_graphs, 3))
    return (
        segment_sum(positions * charges.unsqueeze(-1), batch, num_graphs)
        / E_ANGSTROM_PER_DEBYE
    )


#: The one observable whose output is not a plain readout. Its site energies go
#: through the energy readout, which owns the isolated-atom energies, the scale and
#: shift, and the two-reduction structure.
ENERGY_OBSERVABLE = "energy"

#: Diagnostics share the same declarations as configured observable readouts.
ENERGY_EXTRA_OBSERVABLES = (
    ObservableSpec(name="interaction_energy", irreps="0e", per_atom=False, units="eV"),
    ObservableSpec(
        name="node_interaction_energy", irreps="0e", per_atom=True, units="eV"
    ),
)


class MACEOutputs(nn.Module):
    """Every declared observable, read out and reduced.

    Args:
        backend: The kernel backend. Consulted at construction only.
        observables: The declarations. One readout is built per entry.
        layer_irreps: One channel's node-feature declaration per layer, as the
            backbone reports them.
        num_features: The channel width.
        energy_readout: The energy readout, required when ``energy`` is declared and
            rejected when it is not.
        nonlinear: Whether each observable has a gated last-layer readout.
        readout_irreps: That gated readout's middle, as ``MLP_irreps``; an
            integer is that many scalars.
        precision: The dtype every op is built at.
        num_heads: How many levels of theory the model reads out. Every
            observable gets one readout per head, so what the heads share is
            the backbone and nothing after it.
        last_only: Read out only the last layer; see :class:`ObservableReadout`.
        biased: The biased gated readout on the last layer; see
            :class:`ObservableReadout`.
        embedding_irreps: One channel's declaration of the node embedding,
            when the energy also reads it out: a linear map to one scalar per
            head, added beside the isolated-atom energies. ``None`` for no
            such readout.
    """

    # RNG identities are numerical state, independent of API and checkpoint names.
    # Keep the readout draws stable when the Python container is renamed.
    _initialization_names: ClassVar[dict[str, str]] = {"readouts": "heads"}

    def __init__(
        self,
        backend,
        observables: Sequence[ObservableSpec],
        layer_irreps,
        num_features: int,
        energy_readout: EnergyReadout | None = None,
        nonlinear: bool = True,
        precision: Precision = "float64",
        readout_irreps: int | str = 16,
        num_heads: int = 1,
        last_only: bool = False,
        biased: bool = False,
        embedding_irreps: str | None = None,
        gate: str = "silu",
    ) -> None:
        super().__init__()
        names = [spec.name for spec in observables]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(
                f"{duplicates} are declared more than once. Each observable is "
                f"declared once, and its readout is built from that declaration."
            )
        wants_energy = ENERGY_OBSERVABLE in names
        if wants_energy and energy_readout is None:
            raise ValueError(
                f"{ENERGY_OBSERVABLE!r} is declared but no energy readout was "
                f"given. The isolated-atom energies and the scale and shift "
                f"live there, so the energy cannot be read out without it."
            )
        if energy_readout is not None and not wants_energy:
            raise ValueError(
                f"an energy readout was given but {ENERGY_OBSERVABLE!r} is not "
                f"declared. The declarations are {names}."
            )

        if energy_readout is not None and energy_readout.e0_table.shape[0] != num_heads:
            raise ValueError(
                f"the energy readout carries isolated-atom energies for "
                f"{energy_readout.e0_table.shape[0]} heads and the readouts are "
                f"built for {num_heads}. A head is one row of each, so the two "
                f"counts are the same number or the rows do not line up."
            )

        self.specs = list(observables)
        self.energy_readout = energy_readout
        self.fixed_charge_dipole = wants_energy and "dipole" in names
        self.num_heads = num_heads
        self.normalization = nn.ModuleDict()
        self.readouts = nn.ModuleDict(
            {
                spec.name: ObservableReadout(
                    backend,
                    spec,
                    layer_irreps=layer_irreps,
                    num_features=num_features,
                    nonlinear=nonlinear,
                    readout_irreps=readout_irreps,
                    precision=precision,
                    num_heads=num_heads,
                    last_only=last_only,
                    biased=biased,
                    gate=gate,
                )
                for spec in observables
            }
        )
        if embedding_irreps is not None and energy_readout is None:
            raise ValueError(
                "an embedding readout was asked for and no energy is declared. "
                "It reads out an energy, so declare one or leave it out."
            )
        self.embedding_readout = (
            backend.make_linear(
                LinearSpec(
                    irreps_in=str(
                        Irreps.parse(embedding_irreps).with_channels(num_features)
                    ),
                    irreps_out=per_head_irreps("0e", num_heads),
                    precision=precision,
                )
            )
            if embedding_irreps is not None
            else None
        )

    def _embedding_energy(
        self, embedding: Tensor | None, node_head: Tensor | None
    ) -> Tensor | None:
        """``[n_atoms]``: each atom's own head's readout of the embedding."""
        if self.embedding_readout is None:
            return None
        if embedding is None:
            raise ValueError(
                "the model reads out an energy from the node embedding and was "
                "not given one."
            )
        values = self.embedding_readout(embedding)
        if node_head is not None:
            values = values.gather(1, node_head.unsqueeze(1))
        return values.squeeze(-1)

    def required_property_keys(self) -> tuple[str, ...]:
        """The data keys a training run has to supply, one per observable."""
        return tuple(spec.name for spec in self.specs)

    def check_data(self, available: Sequence[str]) -> None:
        """Fail now if a declared observable has no data behind it.

        Args:
            available: The property keys the dataset actually carries.

        Raises:
            KeyError: Naming both the observable and the key that is missing.
                Without this the run trains a readout against nothing and reports
                a loss that looks fine, because the term is simply absent.
        """
        present = set(available)
        missing = [spec.name for spec in self.specs if spec.name not in present]
        if missing:
            raise KeyError(
                f"observable(s) {missing} are declared but the data carries no "
                f"such key. The keys available are {sorted(present)}. Either "
                f"drop the declaration or supply the property."
            )

    def forward(
        self,
        graph: Mapping[str, Any],
        node_features: NodeFeatures,
        zbl_node_energy: Tensor | None = None,
        embedding: Tensor | None = None,
    ) -> MACEOutput[Tensor]:
        """The declared observables, typed.

        Args:
            graph: The flat dict. Read and never written to.
            node_features: What the backbone returned: one
                ``[n_atoms, channels * width]`` tensor per layer, and each
                node's column of the element table.
            zbl_node_energy: The short-range pair repulsion per atom, if the
                model has one.
            embedding: The node features before the first interaction, when
                the energy has a readout of them.
        """
        features = list(node_features.layers)
        batch = graph["batch"]
        num_graphs = int(graph["ptr"].shape[0] - 1)
        # Gathered once, since every observable's readout reads it.
        node_head = graph["head"][batch] if self.num_heads > 1 else None
        fields: dict[str, Tensor] = {}
        extras: dict[str, Tensor] = {}

        for spec in self.specs:
            readout = cast(ObservableReadout, self.readouts[spec.name])
            if spec.name == ENERGY_OBSERVABLE:
                assert self.energy_readout is not None
                terms = self.energy_readout(
                    [
                        value.squeeze(-1)
                        for value in readout.per_layer(features, node_head)
                    ],
                    zbl_node_energy,
                    node_features.element_index,
                    graph["head"],
                    batch,
                    num_graphs,
                    self._embedding_energy(embedding, node_head),
                )
                fields["total_energy"] = terms.total_energy
                fields["node_energies"] = terms.node_energy
                extras["interaction_energy"] = terms.interaction_energy
                extras["node_interaction_energy"] = terms.node_interaction_energy
                if terms.contributions is not None:
                    extras["contributions"] = terms.contributions
                continue

            value = readout(features, node_head)
            if not spec.per_atom:
                value = segment_sum(value, batch, num_graphs)
            if spec.name in self.normalization:
                value = self.normalization[spec.name](
                    value, graph["head"], batch, graph["ptr"]
                )
            if self.fixed_charge_dipole and spec.name == "dipole":
                # Normalize the learned residual, never the physical q*r term.
                value = value + fixed_charge_dipole(
                    graph["positions"], graph.get("charges"), batch, num_graphs
                )
            field = FIELD_BY_OBSERVABLE.get(spec.name, spec.name)
            if field in CORE_FIELD_NAMES:
                fields[field] = value
            else:
                extras[spec.name] = value

        return MACEOutput(**fields, extras=extras)

    def canonical_components(self) -> dict[str, nn.Module | None]:
        """Stable checkpoint roles, independent of implementation attributes."""
        return {
            "energy_readout": self.energy_readout,
            "readouts": self.readouts,
            "normalization": self.normalization,
            "embedding_readout": self.embedding_readout,
        }
