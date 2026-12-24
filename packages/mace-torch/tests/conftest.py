"""Shared fixtures and the one comparison helper of the mace-torch test suite."""

from typing import Any

import numpy as np
import pytest
import torch
from mace_core.clebsch_gordan.irreps import Irreps
from mace_core.config import (
    AgnosticInteractionConfig,
    InteractionConfig,
    LayerConfig,
    ModelConfig,
)
from mace_core.data import ModelConstants, ResolvedE0s, ResolvedScaleShift
from mace_core.kernels.precision import Precision
from mace_torch.backends.harmonics import spherical_harmonics
from mace_torch.backends.reference import ReferenceBackend
from mace_torch.kernels import initialize_model_weights
from mace_torch.kernels.dtypes import model_dtypes
from mace_torch.models.build import build

#: Tolerance per dtype, `(atol, rtol)`. Each mirrors a row of
#: `tests/golden/harness.py`, which this package cannot import: the packages
#: are installed and tested without the repository's `tests/` tree on the
#: path. A change here is a tolerance change and goes through its own reviewed
#: PR.
#:
#: * float64 mirrors `closed_form_fp64`: an implementation against the closed
#:   form it implements, in one process, where the two sides differ only in
#:   the order of the arithmetic.
#: * float32 mirrors `fp32`: the same fp64 literals evaluated in fp32.
#:   Relative, with an absolute floor for values legitimately near zero.
TOLERANCES = {
    torch.float64: (1e-12, 1e-12),
    torch.float32: (5e-5, 1e-3),
}


@pytest.fixture(
    params=[torch.float32, torch.float64], ids=["float32", "float64"], autouse=True
)
def dtype(request):
    """Every test in this suite runs once per supported dtype, which
    :func:`precision` names for the modules it builds. The process default
    is set to it too, for the tensors a test makes itself."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(request.param)
    try:
        yield request.param
    finally:
        torch.set_default_dtype(previous)


#: Restricts a test to fp64 by overriding the `dtype` parametrization, so the
#: test generates one case rather than a skip. For claims whose *method* needs
#: fp64: `gradcheck` and finite-difference slopes compare against difference
#: quotients that are rounding noise at fp32.
fp64_only = pytest.mark.parametrize(
    "dtype", [torch.float64], ids=["float64"], indirect=True
)

#: Restricts a test to fp32, for claims about a model that is not float64.
fp32_only = pytest.mark.parametrize(
    "dtype", [torch.float32], ids=["float32"], indirect=True
)

#: The precision name of each dtype the suite runs at.
PRECISIONS: dict[torch.dtype, Precision] = {
    torch.float64: "float64",
    torch.float32: "float32",
}


def precision() -> Precision:
    """The precision name of the active default dtype."""
    return PRECISIONS[torch.get_default_dtype()]


def assert_close(actual, expected, what: str = "") -> None:
    """`|actual - expected| <= atol + rtol * |expected|` at the row of the
    active default dtype."""
    atol, rtol = TOLERANCES[torch.get_default_dtype()]
    actual = np.asarray(
        actual.detach().cpu().numpy() if torch.is_tensor(actual) else actual,
        dtype=float,
    )
    expected = np.asarray(expected, dtype=float)
    assert actual.shape == expected.shape, f"{what}: {actual.shape} vs {expected.shape}"
    deviation = np.abs(actual - expected)
    bound = atol + rtol * np.abs(expected)
    worst = int(np.argmax(deviation - bound)) if deviation.size else 0
    assert np.all(deviation <= bound), (
        f"{what}: worst deviation {deviation.ravel()[worst]:.3e} at index {worst} "
        f"exceeds the {torch.get_default_dtype()} bound"
    )


@pytest.fixture
def no_gradients():
    """For a module whose tests read values and differentiate nothing:
    ``pytestmark = pytest.mark.usefixtures("no_gradients")``."""
    with torch.no_grad():
        yield


# ---------------------------------------------------------------------------
# Graphs and rotations
# ---------------------------------------------------------------------------

#: The elements of the test structures.
ELEMENTS = (1, 6, 8)

#: The cutoff the test graphs are built at.
R_MAX = 3.0

#: The isolated-atom energies of :data:`ELEMENTS`, in eV.
E0S = {1: -13.6, 6: -1030.0, 8: -2041.3}


def graph_of(structures) -> dict[str, torch.Tensor]:
    """Aperiodic structures batched into the flat graph dict.

    Every ordered pair of atoms of one structure closer than the cutoff is an
    edge, which is what any neighbour list returns for a cluster with no
    cell, so the shifts are zero.
    """
    dtype = torch.get_default_dtype()
    positions, numbers, senders, receivers, batch, ptr = [], [], [], [], [], [0]
    for index, (atomic_numbers, coordinates) in enumerate(structures):
        offset = ptr[-1]
        coordinates = np.asarray(coordinates, dtype=float)
        distances = np.linalg.norm(coordinates[:, None] - coordinates[None], axis=-1)
        sender, receiver = np.nonzero((distances < R_MAX) & (distances > 0.0))
        senders.append(sender + offset)
        receivers.append(receiver + offset)
        positions.append(coordinates)
        numbers.extend(atomic_numbers)
        batch.extend([index] * len(atomic_numbers))
        ptr.append(offset + len(atomic_numbers))
    atomic_numbers = torch.tensor(numbers, dtype=torch.int64)
    edge_index = torch.tensor(
        np.stack([np.concatenate(senders), np.concatenate(receivers)]),
        dtype=torch.int64,
    )
    return {
        "positions": torch.tensor(np.concatenate(positions), dtype=dtype),
        "node_atomic_numbers": atomic_numbers,
        "edge_index": edge_index,
        "shifts": torch.zeros(edge_index.shape[1], 3, dtype=dtype),
        "batch": torch.tensor(batch, dtype=torch.int64),
        "ptr": torch.tensor(ptr, dtype=torch.int64),
    }


def clusters(*seeds: int, n_atoms: int = 6) -> dict[str, torch.Tensor]:
    """Small aperiodic clusters batched, one per seed, every pair within the
    cutoff an edge."""
    structures = []
    for seed in seeds:
        positions = np.random.default_rng(seed).uniform(-1.2, 1.2, size=(n_atoms, 3))
        structures.append(([8, 1, 1, 6, 1, 8, 1, 6][:n_atoms], positions))
    return graph_of(structures)


def cluster(seed: int = 0, n_atoms: int = 6) -> dict[str, torch.Tensor]:
    """One small aperiodic cluster, every pair within the cutoff an edge."""
    return clusters(seed, n_atoms=n_atoms)


def wigner_d(degree: int, rotation: torch.Tensor) -> torch.Tensor:
    """``D^l(R)`` in this project's real basis, read off the harmonics.

    ``Y(R x) = D(R) Y(x)`` for every direction, solved over enough random
    directions to fix it. The harmonics define the basis the features are in,
    so this is the matrix the features must transform by.
    """
    points = torch.randn(
        64, 3, generator=torch.Generator().manual_seed(3), dtype=torch.float64
    )
    start, stop = degree**2, (degree + 1) ** 2
    original = spherical_harmonics(points, degree)[:, start:stop]
    rotated = spherical_harmonics(points @ rotation.T, degree)[:, start:stop]
    return torch.linalg.lstsq(original, rotated).solution.T


def transform_features(features: torch.Tensor, irreps: str, rotation, parity: int):
    """Apply ``D(R)`` and the parity to grouped features."""
    pieces, start = [], 0
    for mul, irrep in Irreps.parse(irreps).terms:
        width = mul * irrep.dimension
        block = features[:, start : start + width].reshape(-1, mul, irrep.dimension)
        matrix = wigner_d(irrep.degree, rotation).to(features.dtype)
        sign = irrep.parity**1 if parity == -1 else 1
        pieces.append((sign * block @ matrix.T).reshape(-1, width))
        start += width
    return torch.cat(pieces, dim=-1)


def rotation_matrix(seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    rotation, _ = torch.linalg.qr(
        torch.randn(3, 3, generator=generator, dtype=torch.float64)
    )
    return rotation if torch.det(rotation) > 0 else -rotation


#: The four agnostic interactions, under the names of what they do.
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


def small_config(**overrides: Any) -> ModelConfig:
    """A two-layer residual model section of four channels, small enough to
    build in every test, with ``overrides`` in place of its settings."""
    settings: dict[str, Any] = {
        "r_max": R_MAX,
        "layers": layers(RESIDUAL, RESIDUAL, correlation=2),
        "num_channels": 4,
        "max_L": 2,
        "max_ell": 3,
        "radial_mlp": (8,),
    }
    return ModelConfig(**(settings | overrides))


def tiny_config(heads=("Default",), **overrides: Any) -> ModelConfig:
    """The two-layer energy model section of :func:`tiny_model`."""
    settings: dict[str, Any] = {
        "max_L": 1,
        "max_ell": 2,
        "scale_shift": {head: {} for head in heads},
    }
    return small_config(**(settings | overrides))


def tiny_constants(heads=("Default",), e0s=None, **values) -> ModelConstants:
    """What a data stage would hand :func:`build` for the elements of ``e0s``
    and ``heads``: four neighbours, a scale of 0.5 and no shift."""
    e0s = dict(e0s or E0S)
    settings: dict[str, Any] = {
        "elements": frozenset(e0s),
        "avg_num_neighbors": 4.0,
        "e0s": ResolvedE0s(
            values={head: dict(e0s) for head in heads},
            provenance=dict.fromkeys(heads, "table"),
        ),
        "scale_shift": ResolvedScaleShift(
            heads=heads, scale=(0.5,) * len(heads), shift=(0.0,) * len(heads)
        ),
    }
    return ModelConstants(**(settings | values))


def tiny_dtypes(device="cpu"):
    """The active precision, with per-atom energies added up in float64."""
    return model_dtypes(precision(), node_energy_dtype="float64", device=device)


def tiny_model(seed: int = 0, heads=("Default",), device="cpu"):
    """A two-layer energy model built the way a training run builds one."""
    model = build(
        tiny_config(heads),
        tiny_constants(heads),
        backend=ReferenceBackend(),
        dtypes=tiny_dtypes(device),
    )
    initialize_model_weights(model, seed)
    return model
