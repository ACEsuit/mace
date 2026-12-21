"""Live legacy models, and the v1 pieces that stand for them, for the parity
suites.

The live models share one small architecture, so a test states only what it
changes: the class, the irreps, the heads, a flag.
"""

import numpy as np
import torch
from e3nn import o3
from mace import modules
from mace_core.config import (
    AgnosticInteractionConfig,
    BesselBasisConfig,
    InteractionConfig,
    LayerConfig,
    ModelConfig,
    PolynomialCutoffConfig,
    ScaleShiftConfig,
    ZBLPairRepulsionConfig,
)
from mace_core.data import ResolvedE0s, ResolvedScaleShift
from mace_core.observables import DEFAULT_CATALOGUE
from mace_torch.backends.reference import ReferenceBackend
from mace_torch.kernels.dtypes import model_dtypes
from mace_torch.models import EnergyObservable, MACEOutputs
from mace_torch.models.build import build_backbone, build_outputs
from mace_torch.nn.radial import ZBLBasis
from torch import nn

from tests.parity.legacy_weights import (
    carry_embedding_readout,
    carry_joint_embedding,
    carry_readout,
    carry_weights,
)

#: The elements of the fixtures the parity suites run on.
ELEMENTS = (1, 6, 8)

#: Isolated-atom energies of the live models, one per element.
ATOMIC_ENERGIES = (-1.5, -5.25, -8.75)

#: The four agnostic interactions, under the names of the legacy blocks.
PLAIN = AgnosticInteractionConfig(residual=False)
RESIDUAL = AgnosticInteractionConfig()
DENSITY = AgnosticInteractionConfig(density=True, residual=False)
DENSITY_RESIDUAL = AgnosticInteractionConfig(density=True)


def layers(
    *interactions: InteractionConfig, correlation: int = 3
) -> tuple[LayerConfig, ...]:
    """One layer per interaction, first to last, all of one correlation."""
    return tuple(
        LayerConfig(interaction=interaction, correlation=correlation)
        for interaction in interactions
    )


#: The committed anchors' backbone: the plain interaction first and the
#: residual one after.
ANCHOR_CONFIG = {
    "r_max": 3.5,
    "layers": layers(PLAIN, RESIDUAL),
    "num_channels": 16,
    "max_L": 1,
    "max_ell": 2,
    "radial_basis": BesselBasisConfig(num_basis=8),
    "cutoff": PolynomialCutoffConfig(polynomial_order=5),
}

BACKEND = ReferenceBackend()


def live_model(
    model_class,
    *,
    seed: int,
    hidden_irreps: str = "8x0e + 8x1o",
    mlp_irreps: str = "8x0e",
    correlation: int = 2,
    num_interactions: int = 2,
    atomic_energies=ATOMIC_ENERGIES,
    **extra,
):
    """A float64 legacy model of the shared small architecture.

    Two layers unless told otherwise, the plain interaction first and the
    residual one after, a cutoff of 3.5 A, eight Bessel functions. ``extra``
    reaches the class's constructor as it is.
    """
    torch.manual_seed(seed)
    return model_class(
        r_max=3.5,
        num_bessel=8,
        num_polynomial_cutoff=5,
        max_ell=2,
        interaction_cls=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        interaction_cls_first=modules.interaction_classes[
            "RealAgnosticInteractionBlock"
        ],
        num_interactions=num_interactions,
        num_elements=len(ELEMENTS),
        hidden_irreps=o3.Irreps(hidden_irreps),
        MLP_irreps=o3.Irreps(mlp_irreps),
        gate=torch.nn.functional.silu,
        atomic_energies=np.asarray(atomic_energies),
        avg_num_neighbors=3.0,
        atomic_numbers=list(ELEMENTS),
        correlation=correlation,
        **extra,
    ).double()


def heads_of(legacy) -> list[str]:
    """The legacy model's heads. The dipole classes keep none, and have one."""
    return list(getattr(legacy, "heads", ["Default"]))


def resolved_e0s(legacy, heads) -> ResolvedE0s:
    """The legacy model's isolated-atom energies, one row per head."""
    table = torch.atleast_2d(legacy.atomic_energies_fn.atomic_energies).double()
    atomic_numbers = [int(z) for z in legacy.atomic_numbers]
    return ResolvedE0s(
        values={
            head: dict(zip(atomic_numbers, row.tolist(), strict=True))
            for head, row in zip(heads, table, strict=True)
        },
        provenance=dict.fromkeys(heads, "table"),
    )


def perturb(model, seed: int, size: float = 0.1):
    """``model`` with every parameter moved by a seeded normal of ``size``,
    so that none sits at the value it was initialized to."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(size * torch.randn(parameter.shape, generator=generator))
    return model


def energy_values_from(legacy, precision: str = "float64") -> dict:
    """The legacy model's energy constants and its pair repulsion, as the
    keyword arguments :func:`~mace_torch.models.build.build_outputs` builds
    the energy from.

    A `ScaleShiftMACE` places the pair repulsion inside its scale and shift
    and accumulates the per-atom energies in float64; a plain `MACE` has no
    scale or shift of its own and keeps its own dtype.
    """
    heads = heads_of(legacy)
    scale_shift = hasattr(legacy, "scale_shift")
    if scale_shift:
        scale = _per_head(legacy.scale_shift.scale, len(heads))
        shift = _per_head(legacy.scale_shift.shift, len(heads))
    else:
        scale, shift = [1.0] * len(heads), [0.0] * len(heads)
    pair_repulsion = None
    if hasattr(legacy, "pair_repulsion_fn"):
        pair_repulsion = ZBLBasis(
            polynomial_order=int(legacy.pair_repulsion_fn.p), precision=precision
        )
    return {
        "e0s": resolved_e0s(legacy, heads),
        "scale_shift": ResolvedScaleShift(heads=heads, scale=scale, shift=shift),
        "atomic_numbers": torch.tensor(sorted(int(z) for z in legacy.atomic_numbers)),
        "zbl_in_scale_shift": scale_shift,
        "dtypes": model_dtypes(
            precision, "float64" if scale_shift else precision, "cpu"
        ),
        "pair_repulsion": pair_repulsion,
    }


def energy_observable_from(
    legacy, readout: nn.Module, precision: str = "float64"
) -> EnergyObservable:
    """The v1 energy observable holding the legacy model's constants, its
    pair repulsion, and ``readout``."""
    return EnergyObservable(
        DEFAULT_CATALOGUE.observables[0],
        readout,
        **energy_values_from(legacy, precision),
    )


def _per_head(value, num_heads: int) -> list[float]:
    values = torch.atleast_1d(value).double().tolist()
    return values * num_heads if len(values) == 1 else values


def v1_graph(legacy, graph: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The legacy model's graph as v1 has it: the atomic numbers in place of
    the element one-hot, which the backbone forms itself, and one cell per
    structure."""
    table = torch.tensor([int(z) for z in legacy.atomic_numbers])
    ours = {key: value for key, value in graph.items() if key != "node_attrs"}
    ours["node_atomic_numbers"] = table[graph["node_attrs"].argmax(dim=-1)]
    ours["cell"] = graph["cell"].view(-1, 3, 3)
    return ours


def _energy_observable(outputs: MACEOutputs) -> EnergyObservable | None:
    """The energy observable of ``outputs``, read out alone or in a group."""
    for module in outputs.observables.values():
        members = getattr(module, "members", {"": module})
        for member in members.values():
            if isinstance(member, EnergyObservable):
                return member
    return None


class V1Model:
    """A v1 backbone and output layer holding a legacy model's weights, its
    feature embedding and embedding readout included.

    Args:
        legacy: The legacy model.
        config: The v1 configuration of the same architecture. Its
            `scale_shift` is set to the legacy model's heads.
    """

    def __init__(self, legacy, config: ModelConfig) -> None:
        names = [spec.name for spec in config.observables.observables]
        config = ModelConfig.model_validate(
            config.model_dump()
            | {"scale_shift": {head: ScaleShiftConfig() for head in heads_of(legacy)}}
        )
        self.backbone = build_backbone(
            config,
            [int(z) for z in legacy.atomic_numbers],
            avg_num_neighbors=float(legacy.interactions[0].avg_num_neighbors),
            precision="float64",
            backend=BACKEND,
        )
        carry_weights(legacy, self.backbone)
        if "energy" in names:
            values = energy_values_from(legacy)
        else:
            heads = heads_of(legacy)
            table = self.backbone.element_embedding.atomic_numbers.tolist()
            values = {
                "e0s": ResolvedE0s(
                    values={head: dict.fromkeys(table, 0.0) for head in heads},
                    provenance=dict.fromkeys(heads, "table"),
                ),
                "scale_shift": ResolvedScaleShift(
                    heads=heads, scale=[1.0] * len(heads), shift=[0.0] * len(heads)
                ),
            }
        values.pop("atomic_numbers", None)
        dtypes = values.pop("dtypes", model_dtypes("float64", "float64", "cpu"))
        scaled = values.pop("zbl_in_scale_shift", False)
        if values.pop("pair_repulsion", None) is not None:
            config = config.model_copy(
                update={"pair_repulsion": ZBLPairRepulsionConfig(scaled=scaled)}
            )
        self.outputs = build_outputs(
            config,
            self.backbone.layer_irreps,
            self.backbone.element_embedding.atomic_numbers,
            backend=BACKEND,
            dtypes=dtypes,
            **values,
        )
        for observable in self.outputs.observables.values():
            carry_readout(legacy, observable.readout)
        if self.backbone.feature_embedding is not None:
            carry_joint_embedding(
                legacy.joint_embedding, self.backbone.feature_embedding
            )
        energy = _energy_observable(self.outputs)
        if energy is not None and energy.embedding_readout is not None:
            carry_embedding_readout(
                legacy.embedding_readout.linear, energy.embedding_readout
            )
        self.legacy = legacy

    def __call__(self, legacy_graph):
        """The output of the legacy model's graph, and the positions it was
        taken at, ready to be differentiated against."""
        graph = v1_graph(self.legacy, legacy_graph)
        positions = graph["positions"].clone().requires_grad_(True)
        graph["positions"] = positions
        return self.outputs(graph, self.backbone(graph)), positions


def forces(energy: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """``-dE/dr``, the energies of a batch summed."""
    (gradient,) = torch.autograd.grad(energy.sum(), positions)
    return -gradient
