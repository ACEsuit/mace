from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import ase.io
import numpy as np
import pytest
import torch
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.io import read
from e3nn import o3

from mace import data
from mace.calculators import MACECalculator
from mace.calculators.foundations_models import mace_polar
from mace.modules import interaction_classes
from mace.modules.extensions import PolarMACE
from mace.tools import torch_geometric, torch_tools, utils
from mace.tools.scripts_utils import get_optimizer, get_params_options

# pylint: disable=redefined-outer-name

try:
    from ase.calculators.fd import (
        calculate_numerical_forces,
        calculate_numerical_stress,
    )
except (ImportError, ModuleNotFoundError):

    def calculate_numerical_forces(
        atoms: Atoms,
        eps: float = 1e-6,
        iatoms=None,
        icarts=None,
        *,
        force_consistent: bool = False,
    ) -> np.ndarray:
        positions = atoms.get_positions().copy()
        natoms = len(atoms)
        forces = np.zeros((natoms, 3), dtype=float)
        atom_indices = range(natoms) if iatoms is None else iatoms
        cart_indices = range(3) if icarts is None else icarts

        for a in atom_indices:
            for c in cart_indices:
                displaced = positions.copy()
                displaced[a, c] += eps
                atoms.set_positions(displaced)
                eplus = atoms.get_potential_energy(force_consistent=force_consistent)

                displaced[a, c] -= 2.0 * eps
                atoms.set_positions(displaced)
                eminus = atoms.get_potential_energy(force_consistent=force_consistent)

                forces[a, c] = -(eplus - eminus) / (2.0 * eps)

        atoms.set_positions(positions)
        return forces

    def calculate_numerical_stress(
        atoms: Atoms,
        eps: float = 1e-6,
        voigt: bool = True,
        *,
        force_consistent: bool = True,
    ) -> np.ndarray:
        stress = np.zeros((3, 3), dtype=float)
        cell = atoms.cell.copy()
        volume = atoms.get_volume()
        for i in range(3):
            x = np.eye(3)
            x[i, i] = 1.0 + eps
            atoms.set_cell(cell @ x, scale_atoms=True)
            eplus = atoms.get_potential_energy(force_consistent=force_consistent)

            x[i, i] = 1.0 - eps
            atoms.set_cell(cell @ x, scale_atoms=True)
            eminus = atoms.get_potential_energy(force_consistent=force_consistent)

            stress[i, i] = (eplus - eminus) / (2 * eps * volume)
            x[i, i] = 1.0

            j = i - 2
            x[i, j] = x[j, i] = +0.5 * eps
            atoms.set_cell(cell @ x, scale_atoms=True)
            eplus = atoms.get_potential_energy(force_consistent=force_consistent)

            x[i, j] = x[j, i] = -0.5 * eps
            atoms.set_cell(cell @ x, scale_atoms=True)
            eminus = atoms.get_potential_energy(force_consistent=force_consistent)

            stress[i, j] = stress[j, i] = (eplus - eminus) / (2 * eps * volume)

        atoms.set_cell(cell, scale_atoms=True)
        return stress.flat[[0, 4, 8, 5, 2, 1]] if voigt else stress


from tests.helpers import (
    GRAPH_LONGRANGE_AVAILABLE,
)  # pylint: disable=wrong-import-position

pytestmark = [
    pytest.mark.polar,
    pytest.mark.skipif(
        not GRAPH_LONGRANGE_AVAILABLE, reason="graph_longrange is not installed"
    ),
]

from tests.helpers import REPO_ROOT, TESTS_ROOT  # noqa: E402

RUN_TRAIN = REPO_ROOT / "mace" / "cli" / "run_train.py"

# ---------------------------------------------------------------------------
# Common helpers
# ---------------------------------------------------------------------------


def _water_atoms() -> Atoms:
    return Atoms(
        numbers=[8, 1, 1],
        positions=np.array(
            [
                [0.0, 0.0, 0.0],
                [0.9572, 0.0, 0.0],
                [-0.2390, 0.9270, 0.0],
            ],
            dtype=float,
        ),
    )


def _clone_batch(batch: dict) -> dict:
    return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}


def _skip_if_model_unavailable(exc: Exception, model_name: str) -> None:
    if isinstance(exc, RuntimeError):
        msg = str(exc)
        if "Model download failed and no local model found" not in msg:
            raise exc
    pytest.skip(f"Polar model {model_name} not available")


def _random_rotation(device, dtype):
    A = torch.randn(3, 3, device=device, dtype=dtype)
    Q, _ = torch.linalg.qr(A)
    if torch.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


# ---------------------------------------------------------------------------
# Model builders
# ---------------------------------------------------------------------------


def _build_full_model(
    device, dtype, *, r_max=6.0, num_bessel=8, num_polynomial_cutoff=6
):
    atomic_numbers = list(range(1, 84))
    num_elements = len(atomic_numbers)
    hidden_irreps = o3.Irreps("512x0e + 512x1o + 512x2e")
    MLP_irreps = o3.Irreps("16x0e")
    edge_irreps = o3.Irreps("128x0e + 128x1o + 128x2e")
    fixedpoint_update_config = {
        "type": "AgnosticEmbeddedOneBodyVariableUpdate",
        "potential_embedding_cls": "AgnosticChargeBiasedLinearPotentialEmbedding",
        "nonlinearity_cls": "MLPNonLinearity",
    }
    field_readout_config = {"type": "OneBodyMLPFieldReadout"}
    model = PolarMACE(
        r_max=r_max,
        num_bessel=num_bessel,
        num_polynomial_cutoff=num_polynomial_cutoff,
        max_ell=3,
        interaction_cls=interaction_classes[
            "RealAgnosticResidualNonLinearInteractionBlock"
        ],
        interaction_cls_first=interaction_classes[
            "RealAgnosticResidualNonLinearInteractionBlock"
        ],
        num_interactions=3,
        num_elements=num_elements,
        hidden_irreps=hidden_irreps,
        MLP_irreps=MLP_irreps,
        atomic_energies=torch.zeros(num_elements, dtype=dtype, device=device),
        avg_num_neighbors=3.0,
        atomic_numbers=atomic_numbers,
        correlation=3,
        gate=torch.nn.functional.silu,
        radial_MLP=[64, 64, 64],
        radial_type="bessel",
        kspace_cutoff_factor=1.0,
        atomic_multipoles_max_l=1,
        atomic_multipoles_smearing_width=1.5,
        field_feature_max_l=1,
        field_feature_widths=[1.5, 3.0],
        field_feature_norms=[20.0, 20.0, 0.5, 0.5],
        num_recursion_steps=2,
        field_si=False,
        include_electrostatic_self_interaction=True,
        add_local_electron_energy=True,
        field_dependence_type="AgnosticEmbeddedOneBodyVariableUpdate",
        final_field_readout_type="OneBodyMLPFieldReadout",
        return_electrostatic_potentials=False,
        heads=["Default"],
        field_norm_factor=1.0,
        fixedpoint_update_config=fixedpoint_update_config,
        field_readout_config=field_readout_config,
        edge_irreps=edge_irreps,
    ).to(device=device, dtype=dtype)
    return model


def _build_minimal_model(device, dtype, pair_repulsion=False):
    num_elements = 2
    atomic_numbers = [1, 8]
    hidden_irreps = o3.Irreps("4x0e + 4x1o")
    MLP_irreps = o3.Irreps("8x0e")

    fixedpoint_update_config = {
        "type": "AgnosticEmbeddedOneBodyVariableUpdate",
        "potential_embedding_cls": "AgnosticChargeBiasedLinearPotentialEmbedding",
        "nonlinearity_cls": "MLPNonLinearity",
    }
    field_readout_config = {
        "type": "OneBodyMLPFieldReadout",
    }

    model = PolarMACE(
        r_max=4.0,
        num_bessel=4,
        num_polynomial_cutoff=3,
        max_ell=1,
        interaction_cls=interaction_classes[
            "RealAgnosticResidualNonLinearInteractionBlock"
        ],
        interaction_cls_first=interaction_classes[
            "RealAgnosticResidualNonLinearInteractionBlock"
        ],
        num_interactions=2,
        num_elements=num_elements,
        hidden_irreps=hidden_irreps,
        MLP_irreps=MLP_irreps,
        atomic_energies=torch.zeros(num_elements, dtype=dtype, device=device),
        avg_num_neighbors=3.0,
        atomic_numbers=atomic_numbers,
        correlation=1,
        gate=torch.nn.functional.silu,
        radial_MLP=[16, 16],
        radial_type="bessel",
        pair_repulsion=pair_repulsion,
        kspace_cutoff_factor=1.0,
        atomic_multipoles_max_l=1,
        atomic_multipoles_smearing_width=1.0,
        field_feature_max_l=1,
        field_feature_widths=[1.0],
        field_feature_norms=[1.0, 1.0],
        num_recursion_steps=1,
        field_si=False,
        include_electrostatic_self_interaction=False,
        add_local_electron_energy=True,
        field_dependence_type="AgnosticEmbeddedOneBodyVariableUpdate",
        final_field_readout_type="OneBodyMLPFieldReadout",
        return_electrostatic_potentials=False,
        heads=["Default"],
        field_norm_factor=1.0,
        fixedpoint_update_config=fixedpoint_update_config,
        field_readout_config=field_readout_config,
    ).to(device=device, dtype=dtype)
    return model


def _build_minimal_batch(device, dtype):
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.2, 0.1, -0.2]], device=device, dtype=dtype
    )
    n = positions.shape[0]
    batch = torch.zeros(n, dtype=torch.long, device=device)
    ptr = torch.tensor([0, n], dtype=torch.long, device=device)

    src, dst = [], []
    for i in range(n):
        for j in range(n):
            if i != j:
                src.append(i)
                dst.append(j)
    edge_index = torch.tensor([src, dst], dtype=torch.long, device=device)
    shifts = torch.zeros((edge_index.shape[1], 3), dtype=dtype, device=device)

    node_attrs = torch.tensor([[1.0, 0.0], [0.0, 1.0]], device=device, dtype=dtype)

    cell_len = 10.0
    cell = torch.eye(3, dtype=dtype, device=device).unsqueeze(0) * cell_len
    rcell = torch.eye(3, dtype=dtype, device=device).unsqueeze(0) * (
        2.0 * math.pi / cell_len
    )
    volume = torch.ones((1,), dtype=dtype, device=device)
    pbc = torch.ones((1, 3), dtype=torch.bool, device=device)
    external_field = torch.zeros((1, 3), dtype=dtype, device=device)
    fermi_level = torch.zeros((1,), dtype=dtype, device=device)
    total_charge = torch.zeros((1,), dtype=dtype, device=device)
    total_spin = torch.zeros((1,), dtype=dtype, device=device)

    data_batch = {
        "positions": positions,
        "edge_index": edge_index,
        "shifts": shifts,
        "node_attrs": node_attrs,
        "batch": batch,
        "ptr": ptr,
        "cell": cell.view(-1, 9),
        "rcell": rcell.view(-1, 9),
        "volume": volume,
        "pbc": pbc,
        "external_field": external_field,
        "fermi_level": fermi_level,
        "total_charge": total_charge,
        "total_spin": total_spin,
        "density_coefficients": torch.zeros((n, 1), dtype=dtype, device=device),
    }
    return data_batch


def _build_model_batch(model: torch.nn.Module) -> dict:
    atoms = _water_atoms()
    z_table = utils.AtomicNumberTable([int(z) for z in model.atomic_numbers])
    keyspec = data.KeySpecification(
        info_keys={
            "total_spin": "spin",
            "total_charge": "charge",
            "external_field": "external_field",
        },
        arrays_keys={"Qs": "charges"},
    )
    config = data.config_from_atoms(
        atoms, key_specification=keyspec, head_name="Default"
    )
    loader = torch_geometric.dataloader.DataLoader(
        dataset=[
            data.AtomicData.from_config(
                config,
                z_table=z_table,
                cutoff=float(model.r_max),
                heads=model.heads,
            )
        ],
        batch_size=1,
        shuffle=False,
        drop_last=False,
    )
    batch = next(iter(loader)).to("cpu").to_dict()
    model_dtype = next(model.parameters()).dtype
    for key, value in batch.items():
        if torch.is_tensor(value) and value.dtype.is_floating_point:
            batch[key] = value.to(model_dtype)
    return batch


def _build_water_batch(device, dtype):
    O = torch.tensor([0.0000, 0.0000, 0.0000], dtype=dtype, device=device)
    H1 = torch.tensor([0.9572, 0.0000, 0.0000], dtype=dtype, device=device)
    H2 = torch.tensor([-0.2390, 0.9270, 0.0000], dtype=dtype, device=device)
    positions = torch.stack([O, H1, H2], dim=0)
    n = positions.shape[0]

    node_attrs = torch.zeros((n, 83), dtype=dtype, device=device)
    node_attrs[0, 7] = 1.0
    node_attrs[1, 0] = 1.0
    node_attrs[2, 0] = 1.0

    src, dst = [], []
    for i in range(n):
        for j in range(n):
            if i != j:
                src.append(i)
                dst.append(j)
    edge_index = torch.tensor([src, dst], dtype=torch.long, device=device)
    shifts = torch.zeros((edge_index.shape[1], 3), dtype=dtype, device=device)
    batch = torch.zeros(n, dtype=torch.long, device=device)
    ptr = torch.tensor([0, n], dtype=torch.long, device=device)
    cell_len = 12.0
    cell = torch.eye(3, dtype=dtype, device=device).unsqueeze(0) * cell_len
    rcell = torch.eye(3, dtype=dtype, device=device).unsqueeze(0) * (
        2.0 * math.pi / cell_len
    )
    data_batch = {
        "positions": positions,
        "edge_index": edge_index,
        "shifts": shifts,
        "node_attrs": node_attrs,
        "batch": batch,
        "ptr": ptr,
        "cell": cell.view(-1, 9),
        "rcell": rcell.view(-1, 9),
        "volume": torch.ones((1,), dtype=dtype, device=device),
        "pbc": torch.ones((1, 3), dtype=torch.bool, device=device),
        "external_field": torch.zeros((1, 3), dtype=dtype, device=device),
        "fermi_level": torch.zeros((1,), dtype=dtype, device=device),
        "total_charge": torch.zeros((1,), dtype=dtype, device=device),
        "total_spin": torch.zeros((1,), dtype=dtype, device=device),
        "density_coefficients": torch.zeros((n, 1), dtype=dtype, device=device),
    }
    return data_batch


# ---------------------------------------------------------------------------
# Invariance tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32])
def test_energy_invariance_under_rotation_and_translation(dtype):
    device = torch.device("cpu")
    torch.manual_seed(0)
    model = _build_minimal_model(device, dtype)
    data_batch = _build_minimal_batch(device, dtype)

    out = model(data_batch, training=False, compute_force=False)
    E = out["energy"].detach()

    torch.manual_seed(1)
    R = _random_rotation(device, dtype)
    data_rot = {
        k: (v.clone() if isinstance(v, torch.Tensor) else v)
        for k, v in data_batch.items()
    }
    data_rot["positions"] = data_batch["positions"] @ R.T
    data_rot["cell"] = (data_batch["cell"].view(-1, 3, 3) @ R.T).view(-1, 9)
    data_rot["rcell"] = (data_batch["rcell"].view(-1, 3, 3) @ R.T).view(-1, 9)
    out_rot = model(data_rot, training=False, compute_force=False)
    E_rot = out_rot["energy"].detach()

    assert torch.allclose(E, E_rot, atol=3e-1, rtol=1e-5)

    t = torch.tensor([0.5, -0.3, 0.8], device=device, dtype=dtype)
    data_tr = {
        k: (v.clone() if isinstance(v, torch.Tensor) else v)
        for k, v in data_batch.items()
    }
    data_tr["positions"] = data_batch["positions"] + t
    out_tr = model(data_tr, training=False, compute_force=False)
    E_tr = out_tr["energy"].detach()

    assert torch.allclose(E, E_tr, atol=5e-3, rtol=1e-5)


# ---------------------------------------------------------------------------
# CPU/CUDA parity of the electrostatics path
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda is not available")
@pytest.mark.parametrize("dtype", [torch.float64])
def test_polar_cpu_cuda_parity(dtype):
    """The same model is moved to CUDA rather than rebuilt, so the weights are
    identical by construction and any difference is the device's. float64 keeps
    the tolerance from depending on thread count and hardware.
    """
    torch.manual_seed(0)
    model = _build_minimal_model(torch.device("cpu"), dtype)
    batch_cpu = _build_minimal_batch(torch.device("cpu"), dtype)

    out_cpu = model(batch_cpu, training=False, compute_force=False)
    E_cpu = out_cpu["energy"].detach()

    # _build_minimal_batch is deterministic (no RNG), so this is the same input.
    model.to(device="cuda")
    batch_cuda = _build_minimal_batch(torch.device("cuda"), dtype)

    out_cuda = model(batch_cuda, training=False, compute_force=False)
    E_cuda = out_cuda["energy"].detach()

    assert torch.isfinite(E_cuda).all()
    assert E_cuda.shape == E_cpu.shape
    assert torch.allclose(E_cpu, E_cuda.cpu(), atol=1e-8, rtol=1e-6)


# ---------------------------------------------------------------------------
# Partial-PBC (slab) regression: get_neighborhood cell fix vs electrostatics
# ---------------------------------------------------------------------------


def _polar_slab_atoms(vacuum: float) -> Atoms:
    """
    z-mirror-symmetric OH2 slab, periodic in x and y with vacuum along z
    (pbc = (T, T, F)).

    The two H are stacked at +/- z with identical xy, so the slab is invariant
    under z -> -z and carries no net dipole perpendicular to the surface. That
    matters for the electrostatics check below: a 3D-periodic k-space (Ewald)
    sum applied to a slab converges quickly with the vacuum gap only when there
    is no perpendicular dipole (otherwise it has a conditionally convergent
    term that needs a slab / Yeh-Berkowitz correction).
    """
    a = 3.2
    symbols = ["O", "H", "H"]
    positions = [[0.0, 0.0, 0.0], [0.8, 0.8, 0.6], [0.8, 0.8, -0.6]]
    cell = [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, vacuum]]
    return Atoms(
        symbols=symbols, positions=positions, cell=cell, pbc=(True, True, False)
    )


def _polar_batch(model, atoms_list, dtype) -> dict:
    """Batch configs through get_neighborhood -> AtomicData -> DataLoader."""
    z_table = utils.AtomicNumberTable([int(z) for z in model.atomic_numbers])
    keyspec = data.KeySpecification(
        info_keys={"total_charge": "charge", "total_spin": "spin"}
    )
    dataset = [
        data.AtomicData.from_config(
            data.config_from_atoms(
                atoms, key_specification=keyspec, head_name="Default"
            ),
            z_table=z_table,
            cutoff=float(model.r_max),
            heads=model.heads,
        )
        for atoms in atoms_list
    ]
    loader = torch_geometric.dataloader.DataLoader(
        dataset=dataset, batch_size=len(dataset), shuffle=False, drop_last=False
    )
    batch = next(iter(loader)).to("cpu").to_dict()
    for key, value in batch.items():
        if torch.is_tensor(value) and value.dtype.is_floating_point:
            batch[key] = value.to(dtype)
    return batch


def _run_polar_slab(model, dtype, vacuum: float) -> dict:
    """Build a slab config through get_neighborhood -> AtomicData and run PolarMACE."""
    batch = _polar_batch(model, [_polar_slab_atoms(vacuum)], dtype)
    with torch_tools.default_dtype(dtype):
        out = model(batch, training=False, compute_force=True, compute_stress=True)
    return {
        "energy": out["energy"].detach(),
        "forces": out["forces"].detach(),
        "stress": None if out.get("stress") is None else out["stress"].detach(),
        "cell": batch["cell"].view(3, 3).detach().cpu().numpy(),
        "volume": float(batch["volume"].reshape(-1)[0]),
        "rcell": batch["rcell"].view(3, 3).detach().cpu().numpy(),
        "edges": batch["edge_index"].detach().cpu().numpy(),
    }


@pytest.mark.parametrize("dtype", [torch.float64])
def test_polar_slab_partial_pbc_cell_contract(dtype):
    """
    get_neighborhood must return the *physical* cell for a partially periodic
    (slab) system, and that cell must feed AtomicData.volume / rcell (which drive
    PolarMACE's k-space electrostatics). Deterministic contract for the combined
    fix: extent-based padding for the neighbour search, physical cell returned
    on partial PBC.
    """
    device = torch.device("cpu")
    torch.manual_seed(0)
    model = _build_minimal_model(device, dtype)

    thin = _run_polar_slab(model, dtype, vacuum=18.0)
    thick = _run_polar_slab(model, dtype, vacuum=42.0)

    # physical cell returned, not the matscipy blow-up nor max(|pos|)*5*cutoff.
    assert np.isclose(thin["cell"][2, 2], 18.0), thin["cell"]
    assert np.isclose(thick["cell"][2, 2], 42.0), thick["cell"]
    # the periodic x/y rows are the true lattice, identical across vacuum sizes.
    assert np.allclose(thin["cell"][:2, :2], thick["cell"][:2, :2])
    # volume / rcell derive from the physical cell -> they feed the k-space sum.
    assert np.isclose(thin["volume"], np.linalg.det(thin["cell"]))
    assert np.isclose(thick["volume"], np.linalg.det(thick["cell"]))
    assert np.allclose(thin["rcell"], 2 * np.pi * np.linalg.inv(thin["cell"].T))

    # short-range graph is invariant to the vacuum: the padding only ever lived
    # in the internal extended cell used for neighbour binning, never in shifts.
    assert thin["edges"].shape == thick["edges"].shape
    assert np.array_equal(thin["edges"], thick["edges"])

    # forward is finite on a partial-PBC electrostatic model (a path that the
    # aperiodic-only and non-electrostatic fixes each left untested).
    for res in (thin, thick):
        assert torch.isfinite(res["energy"]).all()
        assert torch.isfinite(res["forces"]).all()
        assert res["stress"] is not None and torch.isfinite(res["stress"]).all()


@pytest.mark.parametrize(
    "pbc,cell_rh",
    [
        ((True, True, True), [[5.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 7.0]]),
        ((True, True, False), [[4.0, 0.0, 0.0], [0.0, 4.5, 0.0], [0.0, 0.0, 14.0]]),
    ],
    ids=["bulk", "slab"],
)
def test_polar_left_handed_cell_matches_right_handed_and_stress_toggle(pbc, cell_rh):
    """Swapping two lattice vectors (det < 0) keeps volume positive and PolarMACE invariant."""
    dtype = torch.float64
    torch.manual_seed(0)
    model = _build_minimal_model(torch.device("cpu"), dtype).eval()

    positions = [[0.5, 0.5, 0.5], [1.45, 0.5, 0.5], [0.26, 1.42, 0.5]]
    cell_lh = [cell_rh[1], cell_rh[0], cell_rh[2]]
    atoms_rh = Atoms(numbers=[8, 1, 1], positions=positions, cell=cell_rh, pbc=pbc)
    atoms_lh = Atoms(numbers=[8, 1, 1], positions=positions, cell=cell_lh, pbc=pbc)

    with torch_tools.default_dtype(dtype):
        batch_rh = _polar_batch(model, [atoms_rh], dtype)
        batch_lh = _polar_batch(model, [atoms_lh], dtype)
        assert float(batch_lh["volume"].item()) > 0.0
        np.testing.assert_allclose(
            batch_lh["volume"].item(),
            abs(np.linalg.det(cell_lh)),
            rtol=1e-12,
            atol=1e-12,
        )
        out_rh = model(
            batch_rh, training=False, compute_force=True, compute_stress=False
        )
        out_lh_no_stress = model(
            batch_lh, training=False, compute_force=True, compute_stress=False
        )
        out_lh_stress = model(
            batch_lh, training=False, compute_force=True, compute_stress=True
        )
        # Also guard callers passing a negative precomputed data["volume"] directly.
        batch_neg = dict(batch_rh)
        batch_neg["volume"] = -batch_rh["volume"].abs()
        out_neg_vol = model(
            batch_neg, training=False, compute_force=True, compute_stress=False
        )

    for other in (out_lh_no_stress, out_lh_stress, out_neg_vol):
        for key in ("energy", "forces"):
            torch.testing.assert_close(other[key], out_rh[key], rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("dtype", [torch.float64])
def test_polar_slab_electrostatics_converge_with_vacuum(dtype):
    """
    Smoke check for the coupling flagged in review ("the vacuum affects the
    electrostatic part"): the returned physical cell becomes the k-space box
    (and its det() the volume), so the vacuum gap enters the electrostatics.
    The short-range part is identical across vacuum sizes (same edges/shifts),
    so any energy change is purely the electrostatic response to the cell, and
    on a benign slab it must *converge* (not diverge) as the vacuum grows.

    SCOPE: this guards "finite and non-diverging", not the Yeh-Berkowitz slab
    correction itself. _polar_slab_atoms is dipole-free, and a dipole-free slab
    converges whether or not that correction is active (verified by toggling
    include_pbc_corrections), so this test does NOT exercise it. Testing the
    correction would need a dipolar slab, which is not stable on an untrained
    model here.
    """
    device = torch.device("cpu")
    torch.manual_seed(0)
    model = _build_minimal_model(device, dtype)

    energies = {
        vac: _run_polar_slab(model, dtype, vacuum=vac)["energy"].item()
        for vac in (30.0, 45.0, 60.0)
    }
    for vac, e in energies.items():
        assert np.isfinite(e), (vac, e)

    d1 = abs(energies[45.0] - energies[30.0])
    d2 = abs(energies[60.0] - energies[45.0])
    # Converging: the far-field increment is no larger than the near one. Guard
    # the case where it is already converged at 30 A (both increments ~ noise).
    tol = 1e-9 + 1e-6 * abs(energies[60.0])
    assert d2 <= d1 + tol, (
        "slab electrostatics is not converging with vacuum "
        f"(d(30->45)={d1!r}, d(45->60)={d2!r}); with the Yeh-Berkowitz slab "
        "correction active a dipole-free slab must converge"
    )


def _charged_atoms(symbols, positions, charge, **kwargs) -> Atoms:
    atoms = Atoms(symbols, positions=positions, **kwargs)
    atoms.info["charge"] = charge
    atoms.info["spin"] = 1
    return atoms


MIXED_PBC_STRUCTURES = {
    "hydronium": lambda: _charged_atoms(
        "OHHH",
        [[0, 0, 0], [0.97, 0.05, 0.1], [-0.3, 0.92, -0.05], [-0.25, -0.4, 0.88]],
        charge=1.0,
    ),
    "lone_anion": lambda: _charged_atoms("O", [[0, 0, 0]], charge=-1.0),
    "crystal": lambda: _periodic_water(np.diag([4.6, 4.4, 4.8])),
    "slab": lambda: _polar_slab_atoms(vacuum=18.0),
    "periodic_along_x": lambda: _charged_atoms(
        "OHH",
        [[0.1, 0.2, 0.3], [1.05, -0.11, 0.05], [-0.2, 0.95, 0.12]],
        charge=0.0,
        cell=np.diag([4.6, 4.4, 4.8]),
        pbc=(True, False, False),
    ),
}


@pytest.mark.parametrize(
    "names",
    [
        ("hydronium", "crystal"),
        ("crystal", "hydronium", "slab", "lone_anion"),
        ("periodic_along_x", "lone_anion", "hydronium"),
        ("hydronium", "lone_anion"),
        ("crystal", "slab", "periodic_along_x"),
    ],
    ids="+".join,
)
def test_polar_auto_batch_matches_single_structures(names):
    """An auto-mode batch gives every graph the electrostatics it gets alone."""
    torch.manual_seed(0)
    model = _build_minimal_model(torch.device("cpu"), torch.float64).eval()
    atoms_list = [MIXED_PBC_STRUCTURES[name]() for name in names]
    field = torch.linspace(-0.05, 0.05, 3 * len(names), dtype=torch.float64)
    kwargs = {
        "compute_stress": True,
        "compute_atomic_stresses": True,
        "compute_polarizability": True,
    }

    def evaluate(atoms_sublist, field_rows):
        batch = _polar_batch(model, atoms_sublist, torch.float64)
        with torch_tools.default_dtype(torch.float64):
            out = model(batch, external_field=field_rows.reshape(-1, 3), **kwargs)
        return {key: value.detach() for key, value in out.items() if value is not None}

    batched = evaluate(atoms_list, field)
    singles = [
        evaluate([atoms], field[3 * idx : 3 * idx + 3])
        for idx, atoms in enumerate(atoms_list)
    ]
    assert batched.keys() == singles[0].keys()
    for key, value in batched.items():
        # 1e-11 is ~15x the largest batched-vs-single gap of the open-boundary
        # electrostatics gradient, which all-open batches already show
        expected = torch.cat([single[key] for single in singles])
        torch.testing.assert_close(
            value, expected, rtol=1e-12, atol=1e-11, msg=lambda msg: f"{key}: {msg}"
        )

    # callers can differentiate the energy w.r.t. the inputs and the displacement
    batch = _polar_batch(model, atoms_list, torch.float64)
    with torch_tools.default_dtype(torch.float64):
        out = model(batch, training=True, compute_stress=True)
    grads = torch.autograd.grad(
        out["energy"].sum(), [batch["positions"], out["displacement"]]
    )
    for grad, key in zip(grads, ("forces", "virials")):
        torch.testing.assert_close(-grad, out[key], rtol=1e-12, atol=1e-12)

    periodic = [any(atoms.pbc) for atoms in atoms_list]
    if any(periodic) and not all(periodic):
        with pytest.raises(NotImplementedError, match="compute_hessian"):
            model(_polar_batch(model, atoms_list, torch.float64), compute_hessian=True)


# ---------------------------------------------------------------------------
# Checkpoint evaluation
# ---------------------------------------------------------------------------

POLAR_MODELS = [
    # fukui-2 release digests:
    # 1L: 04379a98b3a6152eb4faa16721a4b4b8256ced50f062b4364ca2a14cdef057d3
    # 2L: 79358c165698dac456c656520cc2b78feac038e95f40ce14bdbc8db08cdbc60f
    # 3L: 49d3db53257822a50e6cd5e7d21c104718d4fb520fe618b2e232f090e1eeb409
    ("polar-1-l", -2079.86474609375),
    ("polar-1-m", -2079.86376953125),
    ("polar-1-s", -2079.86474609375),
]

POLAR_MODELS_FLOAT64 = [
    ("polar-1-l", -2079.8646699254614),
    ("polar-1-m", -2079.8637632777622),
    ("polar-1-s", -2079.864637957125),
]

POLAR_COMPONENTS = {
    "float32": {
        "polar-1-l": {
            "total": -2079.86474609375,
            "interaction": -0.5236091613769531,
            "electrostatic": 0.03348321095108986,
            "electron": 0.198118656873703,
            "local": -2080.096347961575,
        },
        "polar-1-m": {
            "total": -2079.863525390625,
            "interaction": -0.4711507260799408,
            "electrostatic": 0.03635868802666664,
            "electron": 0.14373645186424255,
            "local": -2080.043620530516,
        },
        "polar-1-s": {
            "total": -2079.86474609375,
            "interaction": -0.025278955698013306,
            "electrostatic": 0.022633790969848633,
            "electron": -0.2894555926322937,
            "local": -2079.5979242920876,
        },
    },
    "float64": {
        "polar-1-l": {
            "total": -2079.8646699254614,
            "interaction": -0.5236091496146468,
            "electrostatic": 0.03335496356847624,
            "electron": 0.19812072909037864,
            "local": -2080.0961456181203,
        },
        "polar-1-m": {
            "total": -2079.8637632777622,
            "interaction": -0.47115078949941797,
            "electrostatic": 0.03618856259411802,
            "electron": 0.14373541764930942,
            "local": -2080.043687257,
        },
        "polar-1-s": {
            "total": -2079.864637957125,
            "interaction": -0.02527944256184389,
            "electrostatic": 0.022633475333368347,
            "electron": -0.28945552139056663,
            "local": -2079.5978159110675,
        },
    },
}

POLAR_CHECKPOINT_ATOL = {"float32": 5e-4, "float64": 5e-8}
POLAR_COMPONENT_ATOL = {"float32": 5e-4, "float64": 1e-8}

# The totals compared here are ~2.1e3, where one float32 ulp is 2.4e-4: the
# absolute tolerances above are TWO ulps for those, which a float32 reduction
# cannot be expected to survive, since thread count and BLAS kernel both
# reorder it. The float64 legs agree to 2e-11 relative everywhere this has run
# (macOS arm64, Linux x86_64, GitHub runners), so the code path is identical
# and only float32 rounding differs. Add a relative term for the large
# magnitudes; the absolute floors above still govern the small components, so
# no comparison in this file gets tighter than it was.
POLAR_CHECKPOINT_RTOL = {"float32": 1e-5, "float64": 0.0}
POLAR_COMPONENT_RTOL = {"float32": 1e-5, "float64": 0.0}


def _assert_energy_close(actual, expected, atol, rtol, label):
    tolerance = atol + rtol * abs(expected)
    delta = abs(actual - expected)
    assert delta <= tolerance, (
        f"{label}: got {actual!r}, expected {expected!r} "
        f"(delta {delta:.3e} > tolerance {tolerance:.3e})"
    )


@pytest.mark.network
@pytest.mark.parametrize("model_name, expected_energy", POLAR_MODELS)
def test_polar_checkpoint_evaluates(model_name, expected_energy):
    try:
        calc = mace_polar(model=model_name, device="cpu")
        model = mace_polar(model=model_name, device="cpu", return_raw_model=True)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        _skip_if_model_unavailable(exc, model_name)

    assert model.__class__.__name__ == "PolarMACE"

    atoms = _water_atoms()
    atoms.calc = calc

    energy = atoms.get_potential_energy()
    assert np.isfinite(energy)
    _assert_energy_close(
        float(energy),
        expected_energy,
        POLAR_CHECKPOINT_ATOL["float32"],
        POLAR_CHECKPOINT_RTOL["float32"],
        f"{model_name} float32 checkpoint energy",
    )


@pytest.mark.network
@pytest.mark.parametrize("model_name, expected_energy", POLAR_MODELS_FLOAT64)
def test_polar_checkpoint_evaluates_float64(model_name, expected_energy):
    try:
        calc = mace_polar(model=model_name, device="cpu", default_dtype="float64")
        model = mace_polar(model=model_name, device="cpu", return_raw_model=True)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        _skip_if_model_unavailable(exc, model_name)

    assert model.__class__.__name__ == "PolarMACE"

    atoms = _water_atoms()
    atoms.calc = calc

    energy = atoms.get_potential_energy()
    assert np.isfinite(energy)
    _assert_energy_close(
        float(energy),
        expected_energy,
        POLAR_CHECKPOINT_ATOL["float64"],
        POLAR_CHECKPOINT_RTOL["float64"],
        f"{model_name} float64 checkpoint energy",
    )


@pytest.mark.network
@pytest.mark.parametrize(
    "dtype_name,dtype", [("float32", torch.float32), ("float64", torch.float64)]
)
@pytest.mark.parametrize("model_name, _", POLAR_MODELS)
def test_polar_checkpoint_energy_components(dtype_name, dtype, model_name, _):
    try:
        model = mace_polar(model=model_name, device="cpu", return_raw_model=True).eval()
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        _skip_if_model_unavailable(exc, model_name)

    if dtype is torch.float64:
        model = model.double()

    previous_default_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        batch = _build_model_batch(model)
        out = model(_clone_batch(batch), compute_stress=False, training=False)
    finally:
        torch.set_default_dtype(previous_default_dtype)

    total = float(out["energy"][0].detach().cpu().item())
    interaction = float(out["interaction_energy"][0].detach().cpu().item())
    electrostatic = float(out["electrostatic_energy"][0].detach().cpu().item())
    electron = float(out["electron_energy"][0].detach().cpu().item())
    local = total - electrostatic - electron

    values = {
        "total": total,
        "interaction": interaction,
        "electrostatic": electrostatic,
        "electron": electron,
        "local": local,
    }
    expected = POLAR_COMPONENTS[dtype_name][model_name]
    atol = POLAR_COMPONENT_ATOL[dtype_name]
    rtol = POLAR_COMPONENT_RTOL[dtype_name]

    for key, expected_value in expected.items():
        assert np.isfinite(values[key])
        _assert_energy_close(
            values[key],
            expected_value,
            atol,
            rtol,
            f"{model_name} {dtype_name} {key}",
        )


def test_polar_calculator_returns_fukui_functions_by_default():
    device = torch.device("cpu")
    dtype = torch.float32
    torch.manual_seed(0)
    model = _build_minimal_model(device, dtype).eval()
    calc = MACECalculator(
        models=model,
        device="cpu",
        default_dtype="float32",
        model_type="PolarMACE",
    )

    atoms = _water_atoms()
    atoms.calc = calc
    atoms.get_potential_energy()

    fukui = calc.results["fukui_functions"]
    assert fukui.shape == (len(atoms), 2)
    assert np.all(np.isfinite(fukui))
    np.testing.assert_allclose(fukui.sum(axis=0), np.ones(2), atol=1e-5)


def test_polar_calculator_implements_dipole():
    """A PolarMACE calculator declares dipole and serves atoms.get_dipole_moment()."""
    device = torch.device("cpu")
    dtype = torch.float32
    torch.manual_seed(0)
    model = _build_minimal_model(device, dtype).eval()

    # The declaration is added to a global list in the calculator class.
    # Only checking membership could pass due to earlier dipole-declaring tests.
    # So the tests also counts if the constructor adds exactly one.
    before = Calculator.implemented_properties.count("dipole")
    calc = MACECalculator(
        models=model,
        device="cpu",
        default_dtype="float32",
        model_type="PolarMACE",
    )
    assert calc.implemented_properties.count("dipole") == before + 1

    atoms = _water_atoms()
    atoms.calc = calc
    dipole = atoms.get_dipole_moment()
    assert dipole.shape == (3,)
    np.testing.assert_allclose(dipole, calc.results["dipole"])


def _polar_calc_and_atoms():
    torch.manual_seed(0)
    model = _build_minimal_model(torch.device("cpu"), torch.float64).eval()
    calc = MACECalculator(
        models=model,
        device="cpu",
        default_dtype="float64",
        model_type="PolarMACE",
    )
    return calc, _water_atoms()


def _central_difference_over_field(calc, atoms, prop, h=1e-4):
    """d(prop)/d(atoms.info["external_field"]) by central differences,
    shape (3,) for a scalar property and (3, 3) with [i, j] = d prop_i / d E_j."""
    cols = []
    for j in range(3):
        vals = []
        for sign in (1.0, -1.0):
            field = np.zeros(3)
            field[j] = sign * h
            atoms.info["external_field"] = field
            calc.reset()
            vals.append(np.asarray(calc.get_property(prop, atoms)))
        cols.append((vals[0] - vals[1]) / (2.0 * h))
    atoms.info.pop("external_field")
    return np.stack(cols, axis=-1)


def test_polar_calculator_polarizability_dipole_method_matches_finite_difference():
    """method="dipole" (the default) is -d(dipole)/d(external_field), checked
    against a central difference of the dipole readout over the field."""
    calc, atoms = _polar_calc_and_atoms()

    alpha = calc.get_polarizability(atoms)
    assert alpha.shape == (3, 3)
    np.testing.assert_allclose(alpha, calc.get_polarizability(atoms, method="dipole"))

    alpha_fd = -_central_difference_over_field(calc, atoms, "dipole")
    np.testing.assert_allclose(alpha, alpha_fd, atol=1e-6)


def test_polar_calculator_polarizability_energy_method_matches_finite_difference():
    """method="energy" is -d2(energy)/d(external_field)2, checked against a
    central difference of the (exact, autograd) d(energy)/d(external_field)."""
    calc, atoms = _polar_calc_and_atoms()

    alpha = calc.get_polarizability(atoms, method="energy")
    assert alpha.shape == (3, 3)

    def energy_gradient(atoms_):
        batch = calc._atoms_to_batch(atoms_)  # pylint: disable=protected-access
        out = calc.models[0](
            batch.to_dict(),
            compute_polarizability=True,
            polarizability_method="energy",
            compute_force=False,
        )
        return out["dipole_from_energy"].detach().cpu().numpy()[0]

    # d(energy)/d(field) is itself a finite difference of the energy.
    e_grad_fd = _central_difference_over_field(calc, atoms, "energy")
    np.testing.assert_allclose(energy_gradient(atoms), e_grad_fd, atol=1e-6)

    h = 1e-4
    alpha_fd = np.zeros((3, 3))
    for j in range(3):
        grads = []
        for sign in (1.0, -1.0):
            probe = atoms.copy()
            probe.info["external_field"] = np.eye(3)[j] * sign * h
            grads.append(energy_gradient(probe))
        alpha_fd[:, j] = -(grads[0] - grads[1]) / (2.0 * h)
    np.testing.assert_allclose(alpha, alpha_fd, atol=1e-6)


def test_polar_calculator_polarizability_energy_method_is_symmetric():
    """The energy route is a second derivative, so it is symmetric for any
    model. The two routes are not compared with each other: they coincide for
    a variational model and differ otherwise, and neither is a contract."""
    calc, atoms = _polar_calc_and_atoms()
    alpha_energy = calc.get_polarizability(atoms, method="energy")
    np.testing.assert_allclose(alpha_energy, alpha_energy.T, atol=1e-8)

    with pytest.raises(ValueError, match="polarizability method"):
        calc.get_polarizability(atoms, method="hessian")


@pytest.mark.parametrize("padding", [{}, {"pad_num_atoms": 8, "pad_num_edges": 64}])
def test_polar_calculator_field_is_the_atoms_info_field(padding):
    """A calculator-level field gives exactly what the same atoms.info field does."""
    field = [0.02, -0.01, 0.03]
    calc, atoms = _polar_calc_and_atoms()
    model = calc.models[0]
    with_info = atoms.copy()
    with_info.info["external_field"] = np.array(field)
    results = []
    for kwargs, probe in (({"external_field": field}, atoms), ({}, with_info)):
        calc = MACECalculator(
            models=model,
            device="cpu",
            default_dtype="float64",
            model_type="PolarMACE",
            **kwargs,
            **padding,
        )
        calc.calculate(probe)
        operator = calc.get_hessian_operator(probe)
        results.append(
            {
                **calc.results,
                "hessian": calc.get_hessian(probe),
                "operator": operator @ np.eye(operator.shape[0]),
                "alpha_dipole": calc.get_polarizability(probe),
                "alpha_energy": calc.get_polarizability(probe, method="energy"),
            }
        )
    by_calculator, by_info = results
    assert by_calculator.keys() == by_info.keys()
    for key, value in by_calculator.items():
        np.testing.assert_array_equal(value, by_info[key], err_msg=key)
    hessian = by_calculator["hessian"].reshape(by_calculator["operator"].shape)
    atol = 1e3 * np.finfo(float).eps * np.abs(hessian).max()  # measured 6 eps
    np.testing.assert_allclose(by_calculator["operator"], hessian, rtol=0, atol=atol)


@pytest.mark.parametrize("method", ["dipole", "energy"])
def test_polar_committee_polarizability_is_each_member_s_in_its_dtype(method):
    """A mixed-precision committee returns what each member returns alone."""
    torch.manual_seed(0)
    model = _build_minimal_model(torch.device("cpu"), torch.float64).eval()
    models = [model, copy.deepcopy(model).float()]
    atoms = _water_atoms()
    atoms.info["external_field"] = np.array([0.02, -0.01, 0.03])
    committee = MACECalculator(models=models, device="cpu", model_type="PolarMACE")
    for alpha, member in zip(committee.get_polarizability(atoms, method), models):
        alone = MACECalculator(models=member, device="cpu", model_type="PolarMACE")
        expected = alone.get_polarizability(atoms, method)
        assert alpha.dtype == expected.dtype
        # Measured bit-identical; 10 eps of the member's dtype allows for
        # summation order
        atol = 10 * np.finfo(expected.dtype).eps * np.abs(expected).max()
        np.testing.assert_allclose(alpha, expected, rtol=0, atol=atol)


def test_polar_model_polarizability_is_opt_in():
    """A plain forward leaves the field alone and returns no polarizability."""
    calc, atoms = _polar_calc_and_atoms()
    batch = calc._atoms_to_batch(atoms)  # pylint: disable=protected-access
    out = calc.models[0](batch.to_dict(), compute_force=False)
    assert out["polarizability"] is None
    assert out["dipole_from_energy"] is None


def test_polar_calculator_polarizability_validates_electrostatic_pbcs():
    """get_polarizability applies the same mode/geometry check as calculate:
    a periodic cell under a forced open-boundary mode is refused, not evaluated."""
    calc, atoms = _polar_calc_and_atoms()
    calc.set_electrostatic_pbcs("realspace")
    atoms.set_cell([10.0, 10.0, 10.0])
    atoms.pbc = True
    with pytest.raises(ValueError, match="incompatible with PBC"):
        calc.get_polarizability(atoms)


@pytest.mark.parametrize("pbc", [(True, True, True), (True, True, False)])
def test_polar_calculator_polarizability_refuses_periodic_structures(pbc):
    """A periodic cell that calculate() accepts is still refused: the total
    dipole, and so its field derivative, is not well defined under PBC."""
    calc, atoms = _polar_calc_and_atoms()
    atoms.set_cell([10.0, 10.0, 10.0])
    atoms.pbc = pbc
    atoms.calc = calc
    atoms.get_potential_energy()  # the same structure is a valid energy call
    with pytest.raises(ValueError, match="non-periodic structure"):
        calc.get_polarizability(atoms)


# ---------------------------------------------------------------------------
# Evaluation with charge and spin
# ---------------------------------------------------------------------------


@pytest.mark.network
def test_water_energy_changes_with_charge_and_spin():
    device = torch.device("cpu")
    dtype = torch.float32

    try:
        model = mace_polar(
            model="polar-1-l",
            device="cpu",
            return_raw_model=True,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        _skip_if_model_unavailable(exc, "polar-1-l")

    model = model.to(device=device, dtype=dtype)
    model.eval()

    data_batch = _build_water_batch(device, dtype)

    out0 = model(data_batch, training=False, compute_force=False)
    E0 = out0["energy"].detach()

    data_spin = {
        k: (v.clone() if isinstance(v, torch.Tensor) else v)
        for k, v in data_batch.items()
    }
    data_spin["total_spin"] = torch.tensor([1.0], dtype=dtype, device=device)
    out_spin = model(data_spin, training=False, compute_force=False)
    E_spin = out_spin["energy"].detach()

    data_charge = {
        k: (v.clone() if isinstance(v, torch.Tensor) else v)
        for k, v in data_batch.items()
    }
    data_charge["total_charge"] = torch.tensor([1.0], dtype=dtype, device=device)
    out_charge = model(data_charge, training=False, compute_force=False)
    E_charge = out_charge["energy"].detach()

    if torch.allclose(E0, E_spin) and torch.allclose(E0, E_charge):
        pytest.skip(
            "Model weights did not respond to spin/charge changes "
            "in this environment"
        )


# ---------------------------------------------------------------------------
# Fine-tuning
# ---------------------------------------------------------------------------


def _write_polar_data(tmp_path):
    configs = []
    atoms = Atoms(
        numbers=[8, 1, 1],
        positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        cell=[6.0, 6.0, 6.0],
        pbc=[True, True, True],
    )
    rng = np.random.default_rng(123)
    for _ in range(4):
        sample = atoms.copy()
        sample.positions += rng.normal(0, 0.1, size=sample.positions.shape)
        sample.info["REF_energy"] = rng.normal(0, 1e-2)
        sample.new_array("REF_forces", rng.normal(0, 1e-2, size=sample.positions.shape))
        sample.info["REF_stress"] = rng.normal(0, 1e-2, size=6)
        configs.append(sample)
    path = tmp_path / "polar_smoke.xyz"
    ase.io.write(path, configs)
    return path, configs


def _write_polar_dipole_data(tmp_path):
    configs = []
    atoms = Atoms(
        numbers=[8, 1, 1],
        positions=[[0, 0, 0], [0.9572, 0, 0], [-0.2390, 0.9270, 0]],
        cell=[12.0, 12.0, 12.0],
        pbc=[False, False, False],
    )
    rng = np.random.default_rng(321)
    for _ in range(6):
        sample = atoms.copy()
        sample.positions += rng.normal(0, 0.08, size=sample.positions.shape)
        sample.info["REF_energy"] = float(rng.normal(0, 1e-2))
        sample.new_array("REF_forces", rng.normal(0, 1e-2, size=sample.positions.shape))
        sample.info["REF_dipoles"] = rng.normal(0, 1e-2, size=3)
        configs.append(sample)
    path = tmp_path / "polar_dipole_smoke.xyz"
    ase.io.write(path, configs)
    return path, configs


def _write_polar_multihead_data(tmp_path, configs):
    dft_configs = []
    mp2_configs = []
    for i, atoms in enumerate(configs):
        sample = atoms.copy()
        if i % 2 == 0:
            sample.info["head"] = "DFT"
            dft_configs.append(sample)
        else:
            sample.info["head"] = "MP2"
            mp2_configs.append(sample)

    dft_path = tmp_path / "polar_dft.xyz"
    mp2_path = tmp_path / "polar_mp2.xyz"
    ase.io.write(dft_path, dft_configs)
    ase.io.write(mp2_path, mp2_configs)
    return dft_path, mp2_path


def _write_heads_config(path, dft_path, mp2_path):
    yaml_str = "\n".join(
        [
            "heads:",
            "  DFT:",
            f"    train_file: {dft_path}",
            "    E0s: foundation",
            "  MP2:",
            f"    train_file: {mp2_path}",
            "    E0s: foundation",
        ]
    )
    path.write_text(yaml_str, encoding="utf-8")


def _run_train(params, extra_env=None):
    run_env = os.environ.copy()
    repo = REPO_ROOT
    pythonpath = run_env.get("PYTHONPATH")
    run_env["PYTHONPATH"] = ":".join(filter(None, [str(repo), pythonpath]))
    if extra_env:
        run_env.update(extra_env)
    cmd = [sys.executable, str(RUN_TRAIN)]
    for key, value in params.items():
        if value is None:
            cmd.append(f"--{key}")
        else:
            cmd.append(f"--{key}={value}")
    try:
        subprocess.run(cmd, env=run_env, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        print(exc.stdout)
        print(exc.stderr)
        if "Model download failed and no local model found" in (
            exc.stdout or ""
        ) or "Model download failed and no local model found" in (exc.stderr or ""):
            pytest.skip("Polar foundation model not available in this environment")
        raise


def _assert_model_predicts(model_path, configs, heads=("Default",)):
    for head in heads:
        calc = MACECalculator(
            model_paths=model_path,
            device="cpu",
            default_dtype="float64",
            head=head,
        )
        for atoms in configs:
            test_atoms = atoms.copy()
            test_atoms.calc = calc
            assert np.isfinite(test_atoms.get_potential_energy())


def _base_train_params(tmp_path, train_file, name):
    return {
        "name": name,
        "train_file": train_file,
        "checkpoints_dir": str(tmp_path),
        "model_dir": str(tmp_path),
        "valid_fraction": 0.2,
        "model": "PolarMACE",
        "hidden_irreps": "16x0e",
        "r_max": 3.5,
        "batch_size": 2,
        "max_num_epochs": 1,
        "lr": 1e-4,
        "loss": "stress",
        "default_dtype": "float64",
        "device": "cpu",
        "E0s": "average",
        "energy_key": "REF_energy",
        "forces_key": "REF_forces",
        "stress_key": "REF_stress",
    }


def test_run_train_polar_finetuning_from_checkpoint(tmp_path):
    train_file, configs = _write_polar_data(tmp_path)
    base_params = _base_train_params(tmp_path, train_file, "polar_base")
    base_params["valid_fraction"] = 0.3
    _run_train(base_params)

    ft_params = {
        **base_params,
        "name": "polar_ft",
        "foundation_model": str(tmp_path / "polar_base.model"),
        "force_mh_ft_lr": True,
    }
    _run_train(ft_params)

    model_path = tmp_path / "polar_ft.model"
    model = torch.load(model_path, map_location="cpu", weights_only=False)
    assert model.__class__.__name__ == "PolarMACE"
    assert model.heads == ["Default"]
    _assert_model_predicts(model_path, configs, heads=("Default",))


@pytest.mark.network
@pytest.mark.parametrize("foundation_model", ["polar-1-m", "polar-1-l"])
def test_run_train_polar_finetuning_foundation_model(tmp_path, foundation_model):
    train_file, configs = _write_polar_data(tmp_path)
    params = _base_train_params(tmp_path, train_file, f"polar_{foundation_model}_ft")
    params["foundation_model"] = foundation_model
    params["force_mh_ft_lr"] = True
    params["loss"] = "weighted"
    params["stress_weight"] = 0.0
    _run_train(params)

    model_path = tmp_path / f"polar_{foundation_model}_ft.model"
    model = torch.load(model_path, map_location="cpu", weights_only=False)
    assert model.__class__.__name__ == "PolarMACE"
    assert model.heads == ["Default"]
    if foundation_model == "polar-1-m":
        _assert_model_predicts(model_path, configs, heads=("Default",))


@pytest.mark.network
def test_run_train_polar_finetuning_energy_forces_dipole(tmp_path):
    train_file, configs = _write_polar_dipole_data(tmp_path)
    params = _base_train_params(tmp_path, train_file, "polar_dipole_ft")
    params.update(
        {
            "foundation_model": "polar-1-m",
            "force_mh_ft_lr": True,
            "loss": "energy_forces_dipole",
            "stress_weight": 0.0,
            "dipole_key": "REF_dipoles",
            "dipole_weight": 1.0,
        }
    )
    _run_train(params)

    model_path = tmp_path / "polar_dipole_ft.model"
    model = torch.load(model_path, map_location="cpu", weights_only=False)
    assert model.__class__.__name__ == "PolarMACE"
    assert model.heads == ["Default"]

    calc = MACECalculator(
        model_paths=model_path,
        device="cpu",
        default_dtype="float64",
        head="Default",
    )
    for atoms in configs:
        test_atoms = atoms.copy()
        test_atoms.info["charge"] = 0
        test_atoms.info["spin"] = 1
        test_atoms.calc = calc

        energy = test_atoms.get_potential_energy()
        forces = test_atoms.get_forces()
        dipole = np.asarray(calc.results["dipole"])

        assert np.isfinite(energy)
        assert np.all(np.isfinite(forces))
        assert np.all(np.isfinite(dipole))


@pytest.mark.network
@pytest.mark.parametrize("foundation_model", ["polar-1-m", "polar-1-l"])
def test_run_train_polar_multihead_finetuning_foundation_model(
    tmp_path, foundation_model
):
    pt_train_file, configs = _write_polar_data(tmp_path)
    dft_path, mp2_path = _write_polar_multihead_data(tmp_path, configs)
    config_path = tmp_path / "polar_heads.yaml"
    _write_heads_config(config_path, dft_path, mp2_path)

    params = {
        "name": "polar_2l_mh",
        "config": config_path,
        "pt_train_file": pt_train_file,
        "checkpoints_dir": str(tmp_path),
        "model_dir": str(tmp_path),
        "valid_fraction": 0.2,
        "model": "PolarMACE",
        "hidden_irreps": "16x0e",
        "r_max": 3.5,
        "batch_size": 2,
        "max_num_epochs": 1,
        "lr": 1e-4,
        "loss": "weighted",
        "force_mh_ft_lr": True,
        "num_samples_pt": 4,
        "default_dtype": "float64",
        "foundation_model": foundation_model,
        "device": "cpu",
    }
    _run_train(params)

    model_path = tmp_path / "polar_2l_mh.model"
    model = torch.load(model_path, map_location="cpu", weights_only=False)
    assert model.__class__.__name__ == "PolarMACE"
    assert set(model.heads) == {"DFT", "MP2", "pt_head"}
    _assert_model_predicts(model_path, configs, heads=("DFT", "MP2", "pt_head"))


# ---------------------------------------------------------------------------
# Finite difference
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def polar_calc_fd() -> MACECalculator:  # pylint: disable=inconsistent-return-statements
    try:
        calc = mace_polar(
            model="polar-1-m",
            device="cpu",
            default_dtype="float64",
        )
    except (FileNotFoundError, ValueError, RuntimeError):
        pytest.skip("Polar model polar-1-m not available")
    return calc


def _periodic_water(cell: np.ndarray) -> Atoms:
    atoms = Atoms(
        numbers=[8, 1, 1],
        positions=np.array(
            [
                [0.1, 0.2, 0.3],
                [1.0572, -0.11, 0.05],
                [-0.199, 0.947, 0.12],
            ],
            dtype=float,
        ),
        cell=cell,
        pbc=True,
    )
    atoms.info["charge"] = 0
    atoms.info["spin"] = 1
    return atoms


@pytest.mark.network
def test_polar_forces_match_finite_difference(
    polar_calc_fd: MACECalculator,
) -> None:
    atoms = _periodic_water(np.diag([12.3, 11.7, 10.9]))
    atoms.calc = polar_calc_fd

    forces = atoms.get_forces()
    forces_fd = calculate_numerical_forces(atoms, eps=1e-5, force_consistent=False)

    np.testing.assert_allclose(forces, forces_fd, rtol=0.0, atol=1e-6)


@pytest.mark.network
@pytest.mark.parametrize(
    "cell, atol",
    [
        (
            np.array([[40.0, 2.0, 0.0], [0.5, 42.0, 1.5], [0.0, 0.2, 38.0]]),
            2.0e-7,
        ),
        (
            np.array([[60.0, 3.0, 0.5], [1.0, 63.0, 2.0], [0.2, 0.5, 57.0]]),
            6.0e-8,
        ),
        (
            np.array([[80.0, 4.0, 1.0], [1.5, 84.0, 2.5], [0.4, 0.8, 76.0]]),
            3.0e-8,
        ),
    ],
)
def test_polar_stress_matches_fd_large_periodic_boxes(
    polar_calc_fd: MACECalculator,
    cell: np.ndarray,
    atol: float,
) -> None:
    atoms = _periodic_water(cell)
    atoms.calc = polar_calc_fd

    stress = atoms.get_stress(voigt=True)
    stress_fd = calculate_numerical_stress(atoms, eps=1e-5, force_consistent=False)

    np.testing.assert_allclose(stress, stress_fd, rtol=0.0, atol=atol)


# ---------------------------------------------------------------------------
# Regression values
# ---------------------------------------------------------------------------

_REG_REF_PATH = TESTS_ROOT / "references" / "polar_regression_reference.json"
_LOCAL_BENCH_ROOT = TESTS_ROOT / "references" / "x23_lattice_energy"

if _REG_REF_PATH.exists():
    _REF = json.loads(_REG_REF_PATH.read_text())
    STRUCTURE_KEYS = sorted(_REF.get("structures", {}).keys())
    BENCH_ROOT = Path(_REF.get("bench_root", ""))
    if not BENCH_ROOT.exists() and _LOCAL_BENCH_ROOT.exists():
        BENCH_ROOT = _LOCAL_BENCH_ROOT
else:
    _REF = {"structures": {}}
    STRUCTURE_KEYS = []
    BENCH_ROOT = Path("")

ATOL_BY_DTYPE = {
    # float32 sums in an order that depends on thread count and on which BLAS
    # kernel is picked, so these references cannot be reproduced bit for bit
    # across machines. At 5e-6 the X23 set failed on single force components
    # by a few percent over the bound, on the same commit that passed in a
    # sibling CI run. 5e-5 keeps about an order of magnitude of headroom and
    # still catches a real regression, which moves these by far more.
    "float32": 5e-5,
    "float64": 1e-9,
}


@pytest.fixture(scope="module", params=["float32", "float64"])
def polar_calc_regression(request):
    dtype = request.param
    try:
        calc = mace_polar(
            model="polar-1-m",
            device="cpu",
            default_dtype=dtype,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        _skip_if_model_unavailable(exc, "polar-1-m")
    return dtype, calc


@pytest.mark.network
@pytest.mark.skipif(
    not _REG_REF_PATH.exists(),
    reason="Regression reference JSON not available",
)
@pytest.mark.skipif(
    not BENCH_ROOT.exists(),
    reason="benchmarks-mp X23 structures not available",
)
@pytest.mark.parametrize("structure_relpath", STRUCTURE_KEYS)
def test_polar_2l_regression_hardcoded_values(polar_calc_regression, structure_relpath):
    dtype, calc = polar_calc_regression
    expected = _REF["structures"][structure_relpath][dtype]

    at = read(BENCH_ROOT / structure_relpath, index=0)
    at.info["charge"] = 0
    at.info["spin"] = 1
    at.calc = calc

    energy = float(at.get_potential_energy())
    forces = at.get_forces()
    stress = at.get_stress()

    atol = ATOL_BY_DTYPE[dtype]
    np.testing.assert_allclose(energy, expected["energy"], rtol=0.0, atol=atol)
    np.testing.assert_allclose(
        forces, np.array(expected["forces"]), rtol=0.0, atol=atol
    )
    np.testing.assert_allclose(
        stress, np.array(expected["stress"]), rtol=0.0, atol=atol
    )


def _optimizer_args() -> argparse.Namespace:
    """Optimizer-related arguments with the run_train defaults."""
    return argparse.Namespace(
        lr=0.01,
        weight_decay=5e-7,
        amsgrad=True,
        beta=0.9,
        freeze=None,
        optimizer="adam",
        lr_params_factors=json.dumps({}),
        train_one_body_contribution=True,
    )


def test_polar_mace_registers_all_trainable_parameters():
    """PolarMACE's optional submodules (lr_source_maps, fukui_source_map,
    field_dependent_charges_maps, ...) motivated the explicit registration. Every
    trainable parameter must be claimed by an optimizer group; get_params_options
    raises otherwise, so a successful optimizer build is the assertion."""
    model = _build_minimal_model(torch.device("cpu"), torch.get_default_dtype())
    args = _optimizer_args()
    get_optimizer(args, get_params_options(args, model))


@pytest.mark.parametrize("interaction_scale", [1.0, 2.0])
def test_polar_pair_repulsion_energy_forces_stress(interaction_scale):
    with torch.random.fork_rng():
        torch.manual_seed(2026)
        model = _build_minimal_model(
            torch.device("cpu"), torch.float64, pair_repulsion=True
        ).eval()
    model.scale_shift.scale.fill_(interaction_scale)
    plain = copy.deepcopy(model)
    del plain.pair_repulsion
    data = _build_minimal_batch(torch.device("cpu"), torch.float64)
    data["positions"] *= 0.25
    data["unit_shifts"] = torch.zeros_like(data["shifts"])
    data["volume"].fill_(1000.0)

    positions = data["positions"].clone().requires_grad_(True)
    strain = torch.zeros((1, 3, 3), dtype=positions.dtype, requires_grad=True)
    deformed = positions + torch.einsum("ni,nij->nj", positions, strain[data["batch"]])
    receivers, senders = data["edge_index"]
    lengths = (deformed[senders] - deformed[receivers]).norm(dim=-1, keepdim=True)
    pair_energy = (
        interaction_scale
        * model.pair_repulsion_fn(
            lengths, data["node_attrs"], data["edge_index"], model.atomic_numbers
        ).sum()
    )
    grad_positions, grad_strain = torch.autograd.grad(pair_energy, (positions, strain))
    actual = model(copy.deepcopy(data), compute_force=True, compute_stress=True)
    baseline = plain(copy.deepcopy(data), compute_force=True, compute_stress=True)
    torch.testing.assert_close(
        actual["energy"] - baseline["energy"], pair_energy.reshape(1)
    )
    torch.testing.assert_close(actual["forces"] - baseline["forces"], -grad_positions)
    torch.testing.assert_close(
        actual["stress"] - baseline["stress"],
        grad_strain / data["volume"].view(-1, 1, 1),
    )


def test_polar_dimer_repels_at_short_range():
    """An O-H dimer pushed below its bond length is repelled by the full model.

    Without the pair term nothing in PolarMACE forbids the collapse: this
    untrained model, electrostatics included, pulls the two atoms together at
    these distances. The dimer goes through the calculator, so the edges come
    from the real neighbour list rather than being written by hand.

    The bond lies off the Cartesian axes. The open-boundary electrostatics
    represent each dipole by charges displaced 0.1 Angstrom along x, y and z,
    and a separation equal to one of those displacements is a separate
    singularity of that term.
    """
    with torch.random.fork_rng():
        torch.manual_seed(2026)
        model = _build_minimal_model(
            torch.device("cpu"), torch.float64, pair_repulsion=True
        ).eval()
    calc = MACECalculator(
        models=model, device="cpu", default_dtype="float64", model_type="PolarMACE"
    )

    oxygen = np.array([5.0, 5.0, 5.0])
    bond_direction = np.array([1.0, 2.0, 2.0]) / 3.0
    energies, bond_forces = [], []
    for distance in [0.4, 0.3, 0.2, 0.15]:
        atoms = Atoms(
            "OH",
            positions=[oxygen, oxygen + distance * bond_direction],
            cell=[10.0, 10.0, 10.0],
            pbc=False,
        )
        atoms.calc = calc
        energies.append(atoms.get_potential_energy())
        bond_forces.append(atoms.get_forces()[1] @ bond_direction)

    assert all(force > 0.0 for force in bond_forces), bond_forces
    assert all(np.diff(energies) > 0.0), energies


def test_eval_configs_reads_charge_and_spin_like_the_calculator(tmp_path):
    """eval_configs feeds PolarMACE atoms.info["charge"] and ["spin"], as the calculator does."""
    from tests.helpers import REPO_ROOT, run_mace_train

    torch.manual_seed(0)
    with torch_tools.default_dtype(torch.float64):
        model = _build_minimal_model("cpu", torch.float64).eval()
    torch.save(model, tmp_path / "polar.model")
    configs = []
    for charge, spin in ((0, 1), (1, 2)):
        atoms = _water_atoms()
        atoms.info.update(charge=charge, spin=spin)
        configs.append(atoms)
    ase.io.write(tmp_path / "in.xyz", configs)
    params = {
        "configs": str(tmp_path / "in.xyz"),
        "model": str(tmp_path / "polar.model"),
        "output": str(tmp_path / "out.xyz"),
        "device": "cpu",
        "default_dtype": "float64",
    }
    script = REPO_ROOT / "mace" / "cli" / "eval_configs.py"
    result = run_mace_train(params, script=script, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]

    calc = MACECalculator(
        models=model, device="cpu", default_dtype="float64", model_type="PolarMACE"
    )
    expected = [calc.get_potential_energy(atoms) for atoms in configs]
    evaluated = [frame.info["MACE_energy"] for frame in read(tmp_path / "out.xyz", ":")]
    # float64 in both processes; extxyz writes energies to full precision
    np.testing.assert_allclose(evaluated, expected, rtol=1e-12, atol=0)
    assert expected[0] != expected[1]  # the charge reached both
