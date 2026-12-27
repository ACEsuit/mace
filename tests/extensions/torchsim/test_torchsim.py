"""Tests for the MACE TorchSim model interface.

Uses factory functions (mirrored from the torch-sim test conftest) to build
model/calculator consistency tests and ``validate_model_outputs`` tests from
fixture names.  Unlike the upstream factories we feed them sim_state *fixtures*
(built from ASE atoms) instead of the ``SIMSTATE_GENERATORS`` registry, which
keeps the inputs hermetic to this repo and avoids needing torch-sim's bulk
crystal generators at consistency-test time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tests.helpers import (
    CUET_AVAILABLE,
    GRAPH_LONGRANGE_AVAILABLE,
    TORCHSIM_AVAILABLE,
    run_mace_train,
)

if TORCHSIM_AVAILABLE:
    import torch_sim as ts

pytestmark = [
    pytest.mark.torchsim,
    pytest.mark.skipif(not TORCHSIM_AVAILABLE, reason="torch-sim not installed"),
]

DEVICE = torch.device("cpu")
DTYPE = torch.float64
POLAR_MODEL_NAME = "polar-1-s"

pytest_mace_dir = Path(__file__).parent.parent


def make_model_calculator_consistency_test(
    test_name: str,
    model_fixture_name: str,
    calculator_fixture_name: str,
    sim_state_fixture_names: tuple[str, ...],
    *,
    energy_rtol: float = 1e-5,
    energy_atol: float = 1e-5,
    force_rtol: float = 1e-5,
    force_atol: float = 1e-5,
    stress_rtol: float = 1e-5,
    stress_atol: float = 1e-5,
):
    """Build a parametrized consistency test between a model and a calculator.

    Adapted from the torch-sim conftest factory; takes sim_state *fixtures*
    rather than entries of ``SIMSTATE_GENERATORS``.
    """

    @pytest.mark.parametrize("sim_state_fixture_name", sim_state_fixture_names)
    def _test(sim_state_fixture_name: str, request: pytest.FixtureRequest) -> None:
        from torch_sim.testing import assert_model_calculator_consistency

        model = request.getfixturevalue(model_fixture_name)
        calculator = request.getfixturevalue(calculator_fixture_name)
        sim_state = request.getfixturevalue(sim_state_fixture_name)
        assert_model_calculator_consistency(
            model=model,
            calculator=calculator,
            sim_state=sim_state,
            energy_rtol=energy_rtol,
            energy_atol=energy_atol,
            force_rtol=force_rtol,
            force_atol=force_atol,
            stress_rtol=stress_rtol,
            stress_atol=stress_atol,
        )

    _test.__name__ = f"test_{test_name}_consistency"
    return _test


def make_validate_model_outputs_test(
    model_fixture_name: str,
    *,
    device: torch.device = DEVICE,
    dtype: torch.dtype = DTYPE,
    check_detached: bool = True,
    state_modifier=None,
):
    """Build a ``validate_model_outputs`` test for a model fixture."""

    def _test(request: pytest.FixtureRequest) -> None:
        from torch_sim.models.interface import validate_model_outputs

        model = request.getfixturevalue(model_fixture_name)
        validate_model_outputs(
            model,
            device,
            dtype,
            check_detached=check_detached,
            state_modifier=state_modifier,
        )

    _test.__name__ = f"test_{model_fixture_name}_output_validation"
    return _test


def _ensure_periodic_cell(state, box_size: float = 20.0):
    """Force PBC and replace any zero-volume cell with a cubic *box_size* box.

    Used as a ``state_modifier`` when running ``validate_model_outputs`` on
    PolarMACE: the validator probes the model on a non-periodic benzene
    molecule (zero cell) which makes graph_longrange's k-space code blow up.
    Wrapping it in a big PBC box keeps the chemistry effectively molecular
    while giving the long-range code a well-defined reciprocal lattice.
    """
    state = state.clone()
    state.pbc = torch.tensor([True, True, True])
    cell = state.cell.clone()
    volumes = torch.linalg.det(cell).abs()
    eye = torch.eye(3, device=cell.device, dtype=cell.dtype) * box_size
    for i, vol in enumerate(volumes):
        if vol < 1e-6:
            cell[i] = eye
    state.cell = cell
    return state


@pytest.fixture(scope="module")
def trained_model_path(tmp_path_factory):
    """Train a minimal MACE model and return the path to the model file."""
    from ase.atoms import Atoms

    from ase.build import bulk, molecule

    water = Atoms(
        numbers=[8, 1, 1],
        positions=[[0, -2.0, 0], [1, 0, 0], [0, 1, 0]],
        cell=[4] * 3,
        pbc=[True] * 3,
    )
    isolated_energies = {1: -0.5, 8: 1.0, 6: -1.3, 14: -0.7, 12: -0.2, 26: -2.1}
    fit_configs = []
    for z, e0 in isolated_energies.items():
        atom = Atoms(numbers=[z], positions=[[0, 0, 0]], cell=[6] * 3)
        atom.info["REF_energy"] = e0
        atom.info["config_type"] = "IsolatedAtom"
        fit_configs.append(atom)

    np.random.seed(42)

    def _rattled(atoms_template):
        c = atoms_template.copy()
        c.positions += np.random.normal(0.1, size=c.positions.shape)
        c.info["REF_energy"] = np.random.normal(0.1)
        c.new_array("REF_forces", np.random.normal(0.1, size=c.positions.shape))
        c.info["REF_stress"] = np.random.normal(0.1, size=6)
        return c

    extra_templates = [
        bulk("Si", "diamond", a=5.43, cubic=True),
        bulk("Mg", "hcp", a=3.21, c=5.21),
        bulk("Fe", "bcc", a=2.87, cubic=True),
        molecule("C6H6", vacuum=4.0),
    ]
    extra_templates[-1].pbc = [True] * 3  # MACE stress training requires PBC
    templates = [water, *extra_templates]
    for template in templates:
        for _ in range(3):
            fit_configs.append(_rattled(template))

    tmp_path = tmp_path_factory.mktemp("torchsim_model_")
    import ase.io

    ase.io.write(tmp_path / "fit.xyz", fit_configs)

    mace_params = {
        "name": "MACE",
        "valid_fraction": 0.05,
        "energy_weight": 1.0,
        "forces_weight": 10.0,
        "stress_weight": 1.0,
        "model": "MACE",
        "hidden_irreps": "32x0e",
        "r_max": 3.5,
        "batch_size": 5,
        "max_num_epochs": 5,
        "device": "cpu",
        "seed": 42,
        "loss": "stress",
        "energy_key": "REF_energy",
        "forces_key": "REF_forces",
        "stress_key": "REF_stress",
        "eval_interval": 2,
        "checkpoints_dir": str(tmp_path),
        "model_dir": str(tmp_path),
        "train_file": str(tmp_path / "fit.xyz"),
    }

    p = run_mace_train(mace_params)
    assert p.returncode == 0
    return tmp_path / "MACE.model"


@pytest.fixture(scope="module")
def water_atoms():
    from ase.atoms import Atoms

    atoms = Atoms(
        numbers=[8, 1, 1],
        positions=[[0, -2.0, 0], [1, 0, 0], [0, 1, 0]],
        cell=[4] * 3,
        pbc=[True] * 3,
    )
    return atoms


@pytest.fixture(scope="module")
def water_batched_atoms(water_atoms):
    rng = np.random.default_rng(seed=0)
    w1, w2 = water_atoms.copy(), water_atoms.copy()
    w2.positions += rng.normal(0.01, size=w2.positions.shape)
    return [w1, w2]


@pytest.fixture(scope="module")
def water_sim_state(water_atoms):
    return ts.io.atoms_to_state(water_atoms, device=DEVICE, dtype=DTYPE)


@pytest.fixture(scope="module")
def water_batched_sim_state(water_batched_atoms):
    return ts.io.atoms_to_state(water_batched_atoms, device=DEVICE, dtype=DTYPE)


@pytest.fixture(scope="module")
def mace_model(trained_model_path):
    from mace.calculators.mace_torchsim import MaceTorchSimModel

    return MaceTorchSimModel(
        model=trained_model_path,
        device=DEVICE,
        dtype=DTYPE,
        compute_forces=True,
        compute_stress=True,
    )


@pytest.fixture(scope="module")
def mace_calculator(trained_model_path):
    from mace.calculators.mace import MACECalculator

    return MACECalculator(
        model_paths=trained_model_path, device=DEVICE.type, default_dtype="float64"
    )


test_mace_water = make_model_calculator_consistency_test(
    test_name="mace_water",
    model_fixture_name="mace_model",
    calculator_fixture_name="mace_calculator",
    sim_state_fixture_names=("water_sim_state",),
)

test_mace_output_validation = make_validate_model_outputs_test(
    model_fixture_name="mace_model",
    check_detached=True,
)


def test_mace_torchsim_basic(mace_model, water_sim_state, water_atoms):
    """Smoke test: forward pass returns the expected keys/shapes."""
    results = mace_model(water_sim_state)
    assert "energy" in results
    assert "forces" in results
    assert "stress" in results
    assert results["energy"].shape == (1,)
    assert results["forces"].shape == (len(water_atoms), 3)


def test_mace_torchsim_no_stress(trained_model_path, water_sim_state):
    from mace.calculators.mace_torchsim import MaceTorchSimModel

    model = MaceTorchSimModel(
        model=trained_model_path,
        device=DEVICE,
        dtype=DTYPE,
        compute_forces=True,
        compute_stress=False,
    )
    results = model(water_sim_state)
    assert "energy" in results
    assert "forces" in results


def _padding_scenario_states(scenario):
    from ase import Atoms
    from ase.build import bulk

    def to_state(atoms_list):
        return ts.io.atoms_to_state(atoms_list, device=DEVICE, dtype=DTYPE)

    def si_clusters(n_systems, n_atoms, box):
        positions = [[2.3 * idx, 0, 0] for idx in range(n_atoms)]
        atoms = Atoms(f"Si{n_atoms}", positions=positions, cell=[box] * 3, pbc=True)
        return to_state([atoms] * n_systems)

    if scenario == "shrinking_edges":  # stale tail edges of the 1st state
        crystals = [bulk("Si", "diamond", a=5.43, cubic=True) for _ in range(2)]
        for seed, atoms in enumerate(crystals):
            atoms.rattle(0.05, seed=seed)
        return [to_state(crystals), to_state(crystals[:1])]
    if scenario == "full_system_budget":  # 2nd state fills the 64 systems exactly
        return [si_clusters(51, 3, box=10.0), si_clusters(64, 2, box=10.0)]
    # 2nd state fills the 64 atoms exactly, in cells shorter than r_max
    return [si_clusters(40, 1, box=3.0), si_clusters(64, 1, box=3.0)]


@pytest.mark.parametrize(
    ("scenario", "compute_stress"),
    [
        ("shrinking_edges", True),  # stale unit_shifts
        ("shrinking_edges", False),  # stale shifts
        ("full_system_budget", True),
        ("full_atom_budget", True),
    ],
)
def test_mace_torchsim_padding_matches_unpadded(
    trained_model_path, mace_model, scenario, compute_stress
):
    """Padded inputs match unpadded ones after edges shrink and at full budgets."""
    from mace.calculators.mace_torchsim import MaceTorchSimModel

    padded = MaceTorchSimModel(
        model=trained_model_path,
        device=DEVICE,
        dtype=DTYPE,
        compute_stress=compute_stress,
    )
    padded._use_compile = True  # pylint: disable=protected-access  # pad, run eager
    seen = []
    padded.model.register_forward_hook(
        lambda _module, args, output: seen.append((args[0]["pbc"], output))
    )
    for state in _padding_scenario_states(scenario):
        ref, out = mace_model(state), padded(state)
        for key in out:
            torch.testing.assert_close(out[key], ref[key], rtol=0, atol=1e-10)
        pbc, padded_out = seen[-1]
        # padding systems are non-periodic and contribute no nan
        budget = padded._system_budget  # pylint: disable=protected-access
        assert pbc.shape == (budget, 3)
        assert pbc[: state.n_systems].all() and not pbc[state.n_systems :].any()
        assert torch.isfinite(padded_out["energy"]).all()


@pytest.mark.usefixtures("cpu_inductor")
def test_mace_torchsim_compiled_matches_eager(
    trained_model_path, mace_model, water_batched_sim_state
):
    """A loaded model compiles to the same energies, forces and stress as eager."""
    from mace.calculators.mace_torchsim import MaceTorchSimModel

    compiled = MaceTorchSimModel(
        model=trained_model_path, device=DEVICE, dtype=DTYPE, compile_mode="default"
    )
    ref, out = mace_model(water_batched_sim_state), compiled(water_batched_sim_state)
    for key in ("energy", "forces", "stress"):
        torch.testing.assert_close(out[key], ref[key], rtol=0, atol=1e-10)


def test_mace_torchsim_pins_buggy_cpu_compile(monkeypatch, trained_model_path):
    """MaceTorchSimModel compiles with the Inductor thread pin on affected torch versions."""
    from mace.calculators.mace_torchsim import MaceTorchSimModel

    calls = []
    monkeypatch.setattr(torch, "__version__", "2.13.0")
    monkeypatch.setattr(torch, "compile", lambda model, **kw: calls.append(kw) or model)
    MaceTorchSimModel(model=trained_model_path, device="cpu", compile_mode="default")
    assert calls[0]["options"]["cpp.threads"] == 1


@pytest.fixture(scope="module")
def mace_cueq_model(trained_model_path):
    if not CUET_AVAILABLE:
        pytest.skip("cuequivariance not installed")
    from mace.calculators.mace_torchsim import MaceTorchSimModel

    return MaceTorchSimModel(
        model=trained_model_path,
        device=DEVICE,
        dtype=DTYPE,
        compute_forces=True,
        compute_stress=True,
        enable_cueq=True,
    )


test_mace_cueq_water = pytest.mark.cueq(
    make_model_calculator_consistency_test(
        test_name="mace_cueq_water",
        model_fixture_name="mace_cueq_model",
        calculator_fixture_name="mace_calculator",
        sim_state_fixture_names=("water_sim_state",),
    )
)

test_mace_cueq_output_validation = pytest.mark.cueq(
    make_validate_model_outputs_test(
        model_fixture_name="mace_cueq_model",
        check_detached=True,
    )
)


def _skip_if_polar_unavailable(exc, model_name):
    msg = str(exc).lower()
    if "no such file" in msg or "not found" in msg or "download" in msg:
        pytest.skip(f"Missing Polar foundation model file: {model_name}")
    raise exc


@pytest.fixture(scope="module")
def polar_raw_model():
    """Load the smallest pre-trained PolarMACE foundation model."""
    if not GRAPH_LONGRANGE_AVAILABLE:
        pytest.skip("graph_longrange is not installed")
    from mace.calculators.foundations_models import mace_polar

    try:
        return mace_polar(
            model=POLAR_MODEL_NAME, device=DEVICE.type, return_raw_model=True
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        _skip_if_polar_unavailable(exc, POLAR_MODEL_NAME)


@pytest.fixture(scope="module")
def polar_model(polar_raw_model):
    from mace.calculators.mace_torchsim import MaceTorchSimModel

    return MaceTorchSimModel(
        model=polar_raw_model,
        device=DEVICE,
        dtype=DTYPE,
        compute_forces=True,
        compute_stress=True,
    )


@pytest.fixture(scope="module")
def polar_calculator():
    if not GRAPH_LONGRANGE_AVAILABLE:
        pytest.skip("graph_longrange is not installed")
    from mace.calculators.foundations_models import mace_polar

    try:
        return mace_polar(
            model=POLAR_MODEL_NAME, device=DEVICE.type, default_dtype="float64"
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        _skip_if_polar_unavailable(exc, POLAR_MODEL_NAME)


@pytest.fixture(scope="module")
def water_sim_state_polar(water_sim_state):
    """Single water with spin=1.0 to match ASE's AtomicData default."""
    state = water_sim_state.clone()
    state.spin = torch.tensor([1.0], dtype=DTYPE)
    return state


@pytest.fixture(scope="module")
def water_batched_sim_state_polar(water_batched_sim_state):
    state = water_batched_sim_state.clone()
    state.spin = torch.tensor([1.0, 1.0], dtype=DTYPE)
    return state


@pytest.fixture(scope="module")
def water_sim_state_with_extras(water_sim_state):
    state = water_sim_state.clone()
    state.external_E_field = torch.tensor([[0.1, 0.0, 0.0]], dtype=DTYPE)
    state.charge = torch.tensor([0.0], dtype=DTYPE)
    state.spin = torch.tensor([1.0], dtype=DTYPE)
    return state


@pytest.fixture(scope="module")
def water_batched_sim_state_with_extras(water_batched_sim_state):
    state = water_batched_sim_state.clone()
    state.external_E_field = torch.tensor(
        [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0]], dtype=DTYPE
    )
    state.charge = torch.tensor([0.0, 0.0], dtype=DTYPE)
    state.spin = torch.tensor([1.0, 1.0], dtype=DTYPE)
    return state


test_polar_water = pytest.mark.polar(
    pytest.mark.network(
        make_model_calculator_consistency_test(
            test_name="polar_water",
            model_fixture_name="polar_model",
            calculator_fixture_name="polar_calculator",
            sim_state_fixture_names=("water_sim_state_polar",),
        )
    )
)

test_polar_output_validation = pytest.mark.polar(
    pytest.mark.network(
        make_validate_model_outputs_test(
            model_fixture_name="polar_model",
            check_detached=True,
            state_modifier=_ensure_periodic_cell,  # needed because default benzene is non-periodic
        )
    )
)


@pytest.mark.polar
@pytest.mark.network
def test_polar_torchsim_basic(polar_model, water_sim_state):
    """Forward pass with PolarMACE using defaults (no extras)."""
    results = polar_model(water_sim_state)
    assert results["energy"].shape == (1,)
    assert results["forces"].shape == (3, 3)
    assert results["stress"].shape == (1, 3, 3)
    assert "charges" in results
    assert "dipole" in results
    assert "density_coefficients" in results


@pytest.mark.polar
@pytest.mark.network
def test_polar_torchsim_with_extras(polar_model, water_sim_state_with_extras):
    results = polar_model(water_sim_state_with_extras)
    assert results["energy"].shape == (1,)
    assert "charges" in results
    assert "dipole" in results
    assert "density_coefficients" in results


@pytest.mark.polar
@pytest.mark.network
def test_polar_torchsim_no_extras_vs_zero_extras(polar_model, water_sim_state):
    """Defaults (no extras) should match explicitly passing zeros."""
    results_no_extras = polar_model(water_sim_state)
    state_zero_extras = water_sim_state.clone()
    state_zero_extras.external_E_field = torch.zeros(1, 3, dtype=DTYPE)
    results_zero_extras = polar_model(state_zero_extras)
    np.testing.assert_allclose(
        results_no_extras["energy"].detach().cpu().numpy(),
        results_zero_extras["energy"].detach().cpu().numpy(),
        atol=1e-10,
    )


@pytest.mark.polar
@pytest.mark.network
def test_polar_torchsim_batched(polar_model, water_batched_sim_state):
    results = polar_model(water_batched_sim_state)
    assert results["energy"].shape == (2,)
    assert results["forces"].shape == (6, 3)
    assert "dipole" in results
    assert results["dipole"].shape[0] == 2


@pytest.mark.polar
@pytest.mark.network
def test_polar_torchsim_batched_with_extras(
    polar_model, water_batched_sim_state_with_extras
):
    results = polar_model(water_batched_sim_state_with_extras)
    assert results["energy"].shape == (2,)
    assert results["forces"].shape == (6, 3)
    assert "dipole" in results
    assert results["dipole"].shape[0] == 2


@pytest.mark.polar
@pytest.mark.usefixtures("cpu_inductor")
def test_polar_model_is_detected_when_compiled():
    """PolarMACE is detected as polar even though torch.compile wraps it."""
    from mace.calculators.mace_torchsim import MaceTorchSimModel
    from tests.extensions.polar.test_polar_models import _build_minimal_model

    sim_model = MaceTorchSimModel(
        model=_build_minimal_model(DEVICE, DTYPE),
        device=DEVICE,
        dtype=DTYPE,
        compile_mode="default",
    )
    # polar inputs (charges, spin, k-space data) are only built when this is set
    assert sim_model._is_polar  # pylint: disable=protected-access


def _maceles_case():
    from tests.golden import harness, maceles_surfaces

    atoms = harness.load_fixtures(["triclinic_bulk"])["triclinic_bulk"]
    return maceles_surfaces.load_anchor(), [atoms, atoms.copy()]


def _polar_case():
    from tests.extensions.polar.test_polar_models import (
        _build_minimal_model,
        _water_atoms,
    )

    torch.manual_seed(0)
    return _build_minimal_model(DEVICE, DTYPE).eval(), [_water_atoms()] * 2


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(_maceles_case, marks=pytest.mark.les, id="maceles"),
        pytest.param(_polar_case, marks=pytest.mark.polar, id="polar"),
    ],
)
def test_long_range_padding_matches_unpadded(case):
    """Padding atoms and empty systems leave every long-range result unchanged."""
    from mace.calculators.mace_torchsim import MaceTorchSimModel

    model, atoms_list = case()
    # concatenated states hold a non-contiguous row-vector cell
    states = [ts.io.atoms_to_state(at, device=DEVICE, dtype=DTYPE) for at in atoms_list]
    state = ts.concatenate_states(states)
    results = []
    for padded in (False, True):
        sim_model = MaceTorchSimModel(
            model=model, device=DEVICE, dtype=DTYPE, compute_stress=True
        )
        sim_model._use_compile = padded  # pylint: disable=protected-access
        results.append(sim_model(state))
    plain, padded = results
    assert plain.keys() == padded.keys()
    scales = {key: value.abs().max().item() for key, value in plain.items()}
    if "charges" in plain:  # near-zero sums: their round-off is their terms'
        scales["total_charge"] = plain["charges"].abs().sum().item()
        # 33 eps * its own size with 1 thread, 0.01 eps * energy (measured)
        scales["electron_energy"] = scales["energy"]
    for key, value in plain.items():
        assert padded[key].shape == value.shape, key
        # Measured up to 13 eps * scale: padding changes the row count, and with
        # it the summation order of matmuls and scatters, never which atoms count
        atol = 100 * torch.finfo(DTYPE).eps * scales[key]
        torch.testing.assert_close(
            padded[key],
            value,
            rtol=0,
            atol=atol,
            msg=lambda msg, key=key: f"{key}: {msg}",
        )


@pytest.mark.parametrize("sim_dtype", [DTYPE, None])
def test_float64_results_ignore_a_float32_process_default(sim_dtype):
    """A float64 model gives the calculator's results under a float32 default dtype."""
    from mace.calculators import MACECalculator
    from mace.calculators.mace_torchsim import MaceTorchSimModel
    from mace.tools import torch_tools
    from tests.golden import harness
    from tests.golden.anchors import load_anchor

    atoms = harness.load_fixtures(["dimer_short"])["dimer_short"]
    model = load_anchor("tiny_scaleshift")
    calc = MACECalculator(models=model, device="cpu", default_dtype="float64")
    calc.calculate(atoms)
    # dtype=None keeps the model's own precision
    sim_model = MaceTorchSimModel(model=model, device=DEVICE, dtype=sim_dtype)
    with torch_tools.default_dtype(torch.float32):
        out = sim_model(ts.io.atoms_to_state(atoms, device=DEVICE, dtype=DTYPE))
    # Measured identical; unscoped, the energy was 1e-7 off (float32 constants)
    eps = np.finfo(np.float64).eps
    for key, value in (("energy", out["energy"][0]), ("forces", out["forces"])):
        expected = calc.results[key]
        atol = 100 * eps * np.abs(expected).max()
        np.testing.assert_allclose(value.numpy(), expected, rtol=0, atol=atol)


@pytest.mark.polar
def test_polar_torchsim_left_handed_cell_volume_and_stress_toggle():
    """MaceTorchSimModel uses |det(cell)| so left-handed cells match right-handed ones."""
    from ase import Atoms

    from mace.calculators.mace_torchsim import MaceTorchSimModel

    model, _ = _polar_case()
    positions = [[0.5, 0.5, 0.5], [1.45, 0.5, 0.5], [0.26, 1.42, 0.5]]
    cell_rh = [[5.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 7.0]]
    cell_lh = [cell_rh[1], cell_rh[0], cell_rh[2]]
    atoms_rh = Atoms(numbers=[8, 1, 1], positions=positions, cell=cell_rh, pbc=True)
    atoms_lh = Atoms(numbers=[8, 1, 1], positions=positions, cell=cell_lh, pbc=True)

    state_rh = ts.io.atoms_to_state(atoms_rh, device=DEVICE, dtype=DTYPE)
    state_lh = ts.io.atoms_to_state(atoms_lh, device=DEVICE, dtype=DTYPE)

    sim_no_stress = MaceTorchSimModel(
        model=model, device=DEVICE, dtype=DTYPE, compute_stress=False
    )
    sim_stress = MaceTorchSimModel(
        model=model, device=DEVICE, dtype=DTYPE, compute_stress=True
    )
    cell_t = torch.tensor([cell_lh], device=DEVICE, dtype=DTYPE)
    polar_data = sim_no_stress._build_polar_data(  # pylint: disable=protected-access
        state_lh, cell_t, n_systems=1, n_atoms=3
    )
    assert polar_data["volume"].item() > 0.0
    np.testing.assert_allclose(
        polar_data["volume"].item(), abs(np.linalg.det(cell_lh)), rtol=1e-12, atol=1e-12
    )

    out_rh = sim_no_stress(state_rh)
    out_lh_no_stress = sim_no_stress(state_lh)
    out_lh_stress = sim_stress(state_lh)
    for other in (out_lh_no_stress, out_lh_stress):
        for key in ("energy", "forces"):
            torch.testing.assert_close(other[key], out_rh[key], rtol=1e-11, atol=1e-11)
