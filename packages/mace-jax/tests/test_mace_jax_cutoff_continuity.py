"""Energy and forces are continuous where a neighbour crosses the cutoff.

The JAX backbone builds every interaction kind but `nonlinear`. Each is
checked with every `apply_cutoff` by moving one atom across `r_max` and
comparing both sides at the closed-form float64 row of the tolerance table.
A config that skipped validation leaves `apply_cutoff` unresolved and is
refused.
"""

from typing import get_args

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mace_core.config import InteractionKind, ModelConfig
from mace_jax.kernels.reference import ReferenceBackend
from mace_jax.nn.backbone import MACEBackbone

from tests.golden import harness

ELEMENTS = (1, 6, 8)
R_MAX = 3.0
#: How far either side of `r_max` the crossing pair is evaluated, in Angstrom.
STEP = 1e-6

CASES = [
    (kind, apply_cutoff)
    for kind in get_args(InteractionKind)
    if kind != "nonlinear"
    for apply_cutoff in (True, False)
]


@pytest.fixture(autouse=True)
def float64():
    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


def _backbone(kind: InteractionKind, apply_cutoff: bool) -> MACEBackbone:
    """Every layer of `kind`, and every weight but the radial basis's moved
    off its start, so that biases and the other weights that start at zero
    take part."""
    config = ModelConfig(
        r_max=R_MAX,
        num_interactions=2,
        num_channels=4,
        max_L=1,
        max_ell=2,
        correlation=2,
        radial_mlp=(8, 8),
        interaction_first=kind,
        interaction=kind,
        apply_cutoff=apply_cutoff,
    )
    model = MACEBackbone(ReferenceBackend(), config, len(ELEMENTS), "float64")
    generator = np.random.default_rng(1)
    for name, component in sorted(model.canonical_components().items()):
        if ".radial_embedding." in name:
            continue
        component.load_canonical(
            {
                key: value + 0.1 * generator.standard_normal(value.shape)
                if jnp.issubdtype(value.dtype, jnp.floating)
                else value
                for key, value in component.to_canonical().items()
            }
        )
    return model


def _energy_and_forces(
    model: MACEBackbone, separation: float
) -> tuple[np.ndarray, np.ndarray]:
    """An energy of the backbone and its forces, `[3, 3]` eV/A.

    An oxygen at the origin bonded to a carbon 1.2 A along y, and a hydrogen
    at `separation` along -x. The hydrogen and the carbon are farther apart
    than `r_max` at any separation near it, so the oxygen-hydrogen pair is
    the only edge that changes. The energy is a fixed linear map of every
    layer's scalar channels, summed over the atoms.
    """
    coordinates = np.array([[0.0, 0.0, 0.0], [0.0, 1.2, 0.0], [-separation, 0.0, 0.0]])
    distances = np.linalg.norm(coordinates[:, None] - coordinates[None], axis=-1)
    sender, receiver = np.nonzero((distances < R_MAX) & (distances > 0.0))
    numbers = jnp.array([8, 6, 1])
    channels = model.config.num_channels
    readout = np.random.default_rng(3).standard_normal(
        (len(model.layer_irreps), channels)
    )

    def energy(positions):
        graph = {
            "positions": positions,
            "node_atomic_numbers": numbers,
            "node_attrs": jax.nn.one_hot(
                jnp.searchsorted(jnp.array(ELEMENTS), numbers),
                len(ELEMENTS),
                dtype=positions.dtype,
            ),
            "edge_index": jnp.array(np.stack([sender, receiver])),
            "shifts": jnp.zeros((len(sender), 3)),
        }
        layers, _ = model(graph)
        return sum(
            (layer[:, :channels] @ weights).sum()
            for layer, weights in zip(layers, readout, strict=True)
        )

    value, gradient = jax.value_and_grad(energy)(jnp.asarray(coordinates))
    return np.asarray(value), -np.asarray(gradient)


@pytest.mark.parametrize(("kind", "apply_cutoff"), CASES)
def test_energy_and_forces_are_continuous_across_the_cutoff(kind, apply_cutoff):
    model = _backbone(kind, apply_cutoff)
    inside_energy, inside_forces = _energy_and_forces(model, R_MAX - STEP)
    outside_energy, outside_forces = _energy_and_forces(model, R_MAX + STEP)
    row = harness.CLOSED_FORM_FP64
    np.testing.assert_allclose(
        inside_energy, outside_energy, atol=row.atol, rtol=row.rtol
    )
    np.testing.assert_allclose(
        inside_forces, outside_forces, atol=row.atol, rtol=row.rtol
    )


def test_a_config_built_without_validation_is_refused_unresolved():
    with pytest.raises(ValueError, match="apply_cutoff is None"):
        MACEBackbone(
            ReferenceBackend(), ModelConfig.model_construct(), len(ELEMENTS), "float64"
        )
