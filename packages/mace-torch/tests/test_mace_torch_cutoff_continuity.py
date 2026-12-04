"""Energy and forces are continuous where a neighbour crosses the cutoff.

A neighbour list drops a pair as soon as its distance reaches ``r_max``, so a
model is continuous only if every edge's contribution, and its derivative,
vanish there. Checked for every interaction kind and every ``apply_cutoff``
the config accepts, by moving one atom across ``r_max`` and comparing both
sides at the float64 row of the tolerance table. A legacy checkpoint
that steps there is refused by the converter.
"""

from typing import Any, get_args

import numpy as np
import pytest
import torch
from conftest import assert_close, fp64_only
from mace_core.config import InteractionKind, ModelConfig
from mace_core.weights.neutral_format import NeutralArtifact, NeutralSidecar
from mace_torch.backends.reference import ReferenceBackend
from mace_torch.deploy.neutral_io import NeutralImportError, resolved_config
from mace_torch.kernels import initialize_model_weights
from mace_torch.nn.backbone import MACEBackbone

ELEMENTS = (1, 6, 8)
R_MAX = 3.0
#: How far either side of ``r_max`` the crossing pair is evaluated, in Angstrom.
STEP = 1e-6

#: Every interaction kind with every ``apply_cutoff`` the config accepts for it.
ACCEPTED = [
    (kind, apply_cutoff)
    for kind in get_args(InteractionKind)
    for apply_cutoff in (True, False)
    if not (kind == "nonlinear" and apply_cutoff)
]


def _config(kind: str, apply_cutoff: bool, validate: bool = True) -> ModelConfig:
    """Every layer of ``kind``. Without ``validate``, ``apply_cutoff`` is set
    on the fields of a validated config by ``model_construct``, which builds
    what the config refuses."""
    options: dict[str, Any] = {
        "r_max": R_MAX,
        "num_interactions": 2,
        "num_channels": 4,
        "max_L": 1,
        "max_ell": 2,
        "correlation": 2,
        "radial_mlp": (8, 8),
        "interaction_first": kind,
        "interaction": kind,
    }
    if validate:
        return ModelConfig(**options, apply_cutoff=apply_cutoff)
    fields: dict[str, Any] = {
        **dict(ModelConfig(**options)),
        "apply_cutoff": apply_cutoff,
    }
    return ModelConfig.model_construct(**fields)


def _backbone(config: ModelConfig) -> MACEBackbone:
    """Weights moved off their start, so that biases, the density scalars and
    every other parameter that starts at zero takes part."""
    model = MACEBackbone(ReferenceBackend(), config, ELEMENTS, avg_num_neighbors=2.0)
    initialize_model_weights(model, 0)
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.1 * torch.randn(parameter.shape, generator=generator))
    return model


def _energy_and_forces(
    model: MACEBackbone, separation: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """An invariant energy of the backbone and its forces, ``[3, 3]`` eV/A.

    An oxygen at the origin bonded to a carbon 1.2 A along y, and a hydrogen
    at ``separation`` along -x. The hydrogen and the carbon are farther apart
    than ``r_max`` at any separation near it, so the oxygen-hydrogen pair is
    the only edge that changes. The energy is a fixed linear map of every
    layer's scalar channels, summed over the atoms.
    """
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 1.2, 0.0], [-separation, 0.0, 0.0]],
        requires_grad=True,
    )
    coordinates = positions.detach().numpy()
    distances = np.linalg.norm(coordinates[:, None] - coordinates[None], axis=-1)
    sender, receiver = np.nonzero((distances < R_MAX) & (distances > 0.0))
    graph = {
        "positions": positions,
        "node_atomic_numbers": torch.tensor([8, 6, 1]),
        "edge_index": torch.tensor(np.stack([sender, receiver])),
        "shifts": torch.zeros(len(sender), 3),
    }
    features = model(graph)
    generator = torch.Generator().manual_seed(3)
    energy = sum(
        (
            layer[:, : model.num_features]
            @ torch.randn(model.num_features, generator=generator)
        ).sum()
        for layer in features.layers
    )
    assert isinstance(energy, torch.Tensor)
    (gradient,) = torch.autograd.grad(energy, positions)
    return energy.detach(), -gradient


@fp64_only
@pytest.mark.parametrize(("kind", "apply_cutoff"), ACCEPTED)
def test_energy_and_forces_are_continuous_across_the_cutoff(kind, apply_cutoff):
    model = _backbone(_config(kind, apply_cutoff))
    inside_energy, inside_forces = _energy_and_forces(model, R_MAX - STEP)
    outside_energy, outside_forces = _energy_and_forces(model, R_MAX + STEP)
    assert_close(inside_energy, outside_energy, "energy")
    assert_close(inside_forces, outside_forces, "forces")


@fp64_only
def test_a_nonlinear_block_with_the_envelope_on_the_basis_alone_jumps():
    """The combination the config refuses: the element embeddings keep the
    radial and density networks' outputs finite at ``r_max``. The step is
    orders of magnitude above what the continuity test tolerates, which is
    what shows that test can fail."""
    model = _backbone(_config("nonlinear", apply_cutoff=True, validate=False))
    inside_energy, _ = _energy_and_forces(model, R_MAX - STEP)
    outside_energy, _ = _energy_and_forces(model, R_MAX + STEP)
    assert abs(inside_energy - outside_energy) > 1e-6


# ---------------------------------------------------------------------------
# Legacy checkpoints
# ---------------------------------------------------------------------------

#: The recorded settings of a small legacy model, as the neutral converter
#: writes them: one nonlinear layer after a plain first one.
LEGACY_SETTINGS: dict[str, Any] = {
    "MLP_irreps": "8x0e",
    "apply_cutoff": True,
    "atomic_energies": [-1.5, -5.25, -8.75],
    "atomic_numbers": [1, 6, 8],
    "avg_num_neighbors": 8.0,
    "correlation": 3,
    "cueq_config": None,
    "distance_transform": None,
    "edge_irreps": None,
    "embedding_specs": None,
    "gate": "silu",
    "heads": ["Default"],
    "hidden_irreps": "16x0e+16x1o",
    "interaction_cls": "RealAgnosticResidualNonLinearInteractionBlock",
    "interaction_cls_first": "RealAgnosticInteractionBlock",
    "max_ell": 2,
    "num_bessel": 8,
    "num_elements": 3,
    "num_interactions": 2,
    "num_polynomial_cutoff": 5,
    "pair_repulsion": False,
    "r_max": 3.5,
    "radial_MLP": [64, 64, 64],
    "radial_type": "bessel",
    "readout_cls": "NonLinearReadoutBlock",
    "use_agnostic_product": False,
    "use_edge_irreps_first": False,
    "use_embedding_readout": False,
    "use_last_readout_only": False,
    "use_reduced_cg": False,
    "use_so3": False,
}


def _legacy_artifact(**settings: Any) -> NeutralArtifact:
    sidecar = NeutralSidecar.model_validate(
        {
            "format": "mace-neutral",
            "version": "1.0",
            "provenance": {
                "source_file": "model.model",
                "source_sha256": "0" * 64,
                "source_class": "Example",
                "source_version": "0.3.17",
                "converter_version": "1.0",
                "headless": False,
            },
            "family": "plain",
            "config": {**LEGACY_SETTINGS, **settings},
            "heads": ["Default"],
            "dtype": "float64",
            "ops": {},
        }
    )
    return NeutralArtifact(sidecar=sidecar, tensors={})


@fp64_only
@pytest.mark.parametrize(
    "settings",
    [
        {},
        {
            "interaction_cls_first": "RealAgnosticResidualNonLinearInteractionBlock",
            "interaction_cls": "RealAgnosticResidualInteractionBlock",
        },
    ],
    ids=["later-layer", "first-layer"],
)
def test_a_legacy_nonlinear_model_with_the_envelope_on_the_basis_is_refused(
    settings,
):
    """It steps at ``r_max``, and moving the envelope after its networks would
    change what its weights compute, so it is not converted at all."""
    with pytest.raises(NeutralImportError, match="retrain the model"):
        resolved_config(_legacy_artifact(**settings))
