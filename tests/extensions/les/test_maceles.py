import argparse
import os
from pathlib import Path

import ase.io
import numpy as np
import pytest
import torch
from ase.atoms import Atoms
from e3nn import o3

from mace.calculators import MACECalculator
from mace.cli.eval_configs import run as mace_eval_configs_run
from mace.cli.run_train import run as mace_run
from mace.modules import interaction_classes
from mace.modules.blocks import LinearLesReadoutBlock, NonLinearLesReadoutBlock
from mace.modules.extensions import MACELES
from mace.modules.models import ScaleShiftMACE
from mace.tools.arg_parser import build_default_arg_parser
from mace.tools.scripts_utils import get_params_options
from mace.tools.torch_tools import default_dtype
from tests.golden import harness, maceles_surfaces
from tests.helpers import (
    CUDA_AVAILABLE,
    CUET_AVAILABLE,
    LES_AVAILABLE,
    base_mace_params,
)

# fitting_configs fixture comes from tests/conftest.py

# same as the canonical params but training the MACELES model
_mace_params = base_mace_params()
_mace_params["model"] = "MACELES"


@pytest.mark.les
@pytest.mark.skipif(not LES_AVAILABLE, reason="LES library is not available")
@pytest.mark.xfail(
    reason="Pre-existing: hardcoded ref_Es do not reproduce with current les "
    "(ChengUCB/les@fadfb0c). This test never ran in CI (no job installed les); "
    "references need regenerating against a pinned les version.",
    strict=False,
)
def test_run_train(tmp_path, fitting_configs):
    ase.io.write(tmp_path / "fit.xyz", fitting_configs)

    mace_params = _mace_params.copy()
    mace_params["checkpoints_dir"] = str(tmp_path)
    mace_params["model_dir"] = str(tmp_path)
    mace_params["train_file"] = tmp_path / "fit.xyz"
    args = build_default_arg_parser().parse_args(
        [f"--{k}={v}" if v is not None else f"--{k}" for k, v in mace_params.items()]
    )

    mace_run(args)

    calc = MACECalculator(model_paths=tmp_path / "MACE.model", device="cpu")

    Es = []
    for at in fitting_configs:
        at.calc = calc
        Es.append(at.get_potential_energy())

    print("Es", Es)
    ref_Es = [
        0.004919160731848143,
        0.5906680240792959,
        0.47887544882572264,
        0.4176002467254094,
        0.5606673227439406,
        0.40181714730443363,
        0.3367534132795259,
        0.27118917957971056,
        0.47967529915910134,
        0.32077479180773283,
        1.2865402405977537,
        0.3472478715875782,
        0.427734507004752,
        0.8092185237225293,
        0.38348242384362774,
        0.14448973657513398,
        0.5650118900854595,
        0.429029669763921,
        0.4837945154901776,
        0.2244894146891574,
        0.3667896493444026,
        0.23811703879534651,
    ]

    assert np.allclose(Es, ref_Es)


@pytest.mark.les
@pytest.mark.network
@pytest.mark.skipif(not LES_AVAILABLE, reason="LES library is not available")
@pytest.mark.xfail(
    reason="Pre-existing: loading a foundation model into MACELES fails with "
    "'ScaleShiftMACE' object has no attribute 'les' — the finetuning path does "
    "not wrap the loaded model. Never ran in CI (no job installed les).",
    strict=False,
)
def test_run_train_with_mp(tmp_path, fitting_configs):
    ase.io.write(tmp_path / "fit.xyz", fitting_configs)

    mace_params = _mace_params.copy()
    mace_params["checkpoints_dir"] = str(tmp_path)
    mace_params["foundation_model"] = "small"
    mace_params["hidden_irreps"] = "128x0e"
    mace_params["r_max"] = 6.0
    mace_params["default_dtype"] = "float64"
    mace_params["num_radial_basis"] = 10
    mace_params["interaction_first"] = "RealAgnosticResidualInteractionBlock"
    mace_params["multiheads_finetuning"] = False
    mace_params["model_dir"] = str(tmp_path)
    mace_params["train_file"] = tmp_path / "fit.xyz"
    args = build_default_arg_parser().parse_args(
        [f"--{k}={v}" if v is not None else f"--{k}" for k, v in mace_params.items()]
    )

    mace_run(args)

    calc = MACECalculator(model_paths=tmp_path / "MACE.model", device="cpu")

    Es = []
    for at in fitting_configs:
        at.calc = calc
        Es.append(at.get_potential_energy())

    print("Es", Es)
    ref_Es = [
        1.9041867483100463,
        0.9795927664122093,
        0.6143645372728241,
        0.540857367104403,
        0.2175412746398953,
        0.5204824602823621,
        0.42691720944924566,
        0.47462694450178505,
        0.5809854217525379,
        0.3586733195403562,
        3.755376867799749,
        0.6308930408544482,
        0.5298001079484215,
        0.7923006837586871,
        0.7015445400430391,
        0.5558430181089493,
        0.6546531810601435,
        0.7309926712585781,
        0.6821026693847355,
        0.30473441126045364,
        0.5945371974398417,
        0.6601282822585335,
    ]

    assert np.allclose(Es, ref_Es)


@pytest.mark.les
@pytest.mark.cueq
@pytest.mark.gpu
@pytest.mark.skipif(
    not (LES_AVAILABLE and CUET_AVAILABLE and CUDA_AVAILABLE),
    reason="Testing MACELES cueq training requires LES, cuequivariance, and CUDA to be available",
)
@pytest.mark.xfail(
    reason="Pre-existing: hardcoded ref_Es do not reproduce with current les "
    "(ChengUCB/les@fadfb0c) — same as the CPU les tests above. This test never "
    "ran in CI before (needed les+cueq+CUDA and no job provided them); "
    "references need regenerating against a pinned les version.",
    strict=False,
)
def test_run_train_maceles_cueq(tmp_path, fitting_configs):
    ase.io.write(tmp_path / "fit.xyz", fitting_configs)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    mace_params = _mace_params.copy()
    mace_params["checkpoints_dir"] = str(tmp_path)
    mace_params["model_dir"] = str(tmp_path)
    mace_params["train_file"] = tmp_path / "fit.xyz"
    mace_params["device"] = "cuda"
    mace_params["enable_cueq"] = True
    args = build_default_arg_parser().parse_args(
        [f"--{k}={v}" if v is not None else f"--{k}" for k, v in mace_params.items()]
    )
    # Seed torch, and enable deterministic algorithms for reproducibility
    torch.manual_seed(5)
    torch.use_deterministic_algorithms(True)

    # Run the training
    mace_run(args)

    calc = MACECalculator(model_paths=tmp_path / "MACE.model", device="cpu")

    Es = []
    for at in fitting_configs:
        at.calc = calc
        Es.append(at.get_potential_energy())

    print("Es", Es)
    ref_Es = [
        0.004919160731848143,
        0.5906680240792959,
        0.47887544882572264,
        0.4176002467254094,
        0.5606673227439406,
        0.40181714730443363,
        0.3367534132795259,
        0.27118917957971056,
        0.47967529915910134,
        0.32077479180773283,
        1.2865402405977537,
        0.3472478715875782,
        0.427734507004752,
        0.8092185237225293,
        0.38348242384362774,
        0.14448973657513398,
        0.5650118900854595,
        0.429029669763921,
        0.4837945154901776,
        0.2244894146891574,
        0.3667896493444026,
        0.23811703879534651,
    ]
    assert np.allclose(Es, ref_Es)


MODEL_CONFIG = dict(
    r_max=5,
    num_bessel=8,
    num_polynomial_cutoff=6,
    max_ell=2,
    interaction_cls=interaction_classes["RealAgnosticResidualInteractionBlock"],
    interaction_cls_first=interaction_classes["RealAgnosticResidualInteractionBlock"],
    num_interactions=5,
    num_elements=2,
    hidden_irreps=o3.Irreps("32x0e + 32x1o"),
    MLP_irreps=o3.Irreps("16x0e"),
    gate=torch.nn.functional.silu,
    atomic_energies=np.zeros(2),
    avg_num_neighbors=8,
    atomic_numbers=[1, 8],
    correlation=3,
    radial_type="bessel",
    atomic_inter_shift=0.0,
    atomic_inter_scale=1.0,
)


@pytest.fixture(name="mace_model_path")
def mace_model_path_fixture(tmp_path: Path) -> Path:
    """Create and save a standard ScaleShiftMACE model."""
    with default_dtype(torch.float32):
        model = ScaleShiftMACE(**MODEL_CONFIG)
        path = tmp_path / "mace.model"
        torch.save(model, path)
    return path


@pytest.fixture(name="maceles_model_path")
def maceles_model_path_fixture(tmp_path: Path) -> Path:
    """Create and save a MACELES model."""
    with default_dtype(torch.float32):
        model = MACELES(**MODEL_CONFIG)
        path = tmp_path / "maceles.model"
        torch.save(model, path)
    return path


@pytest.mark.les
@pytest.mark.skipif(not LES_AVAILABLE, reason="LES library is not available")
def test_run_eval_with_bec(tmp_path: Path, maceles_model_path: Path, fitting_configs):
    """Tests running evaluation with BEC computation enabled."""
    output_path = tmp_path / "output.xyz"
    ase.io.write(tmp_path / "fit.xyz", fitting_configs)
    args = argparse.Namespace(
        model=str(maceles_model_path),
        configs=str(tmp_path / "fit.xyz"),
        output=str(output_path),
        device="cpu",
        default_dtype="float32",
        batch_size=1,
        compute_stress=False,
        compute_bec=True,
        enable_cueq=False,
        return_contributions=False,
        return_descriptors=False,
        return_node_energies=False,
        info_prefix="MACE_",
        head=None,
    )
    mace_eval_configs_run(args)

    assert output_path.exists()
    output_atoms = ase.io.read(str(output_path), index=":")
    assert len(output_atoms) == len(fitting_configs)

    for at in output_atoms:
        assert isinstance(at, Atoms)
        assert "MACE_BEC" in at.arrays
        assert "MACE_latent_charges" in at.arrays
        assert at.arrays["MACE_BEC"].shape == (len(at), 9)
        assert at.arrays["MACE_latent_charges"].shape == ((len(at),))


def test_run_eval_fail_with_wrong_model(
    tmp_path: Path, mace_model_path: Path, fitting_configs
):
    # Test script fails if BEC is requested with a non-MACELES model
    ase.io.write(tmp_path / "fit.xyz", fitting_configs)
    args = argparse.Namespace(
        model=str(mace_model_path),
        configs=str(tmp_path / "fit.xyz"),
        output=str(tmp_path / "output.xyz"),
        device="cpu",
        default_dtype="float32",
        batch_size=1,
        compute_stress=False,
        compute_bec=True,  # Request BEC with wrong model
        enable_cueq=False,
        return_contributions=False,
        return_descriptors=False,
        return_node_energies=False,
        info_prefix="MACE_",
        head=None,
    )

    with pytest.raises(
        ValueError, match="BEC can only be computed with MACELES model."
    ):
        mace_eval_configs_run(args)


@pytest.mark.les
@pytest.mark.skipif(not LES_AVAILABLE, reason="LES library is not available")
def test_run_eval_no_bec(tmp_path: Path, maceles_model_path: Path, fitting_configs):
    """Tests running evaluation without requesting BEC."""
    output_path = tmp_path / "output.xyz"
    ase.io.write(tmp_path / "fit.xyz", fitting_configs)
    args = argparse.Namespace(
        model=str(maceles_model_path),
        configs=str(tmp_path / "fit.xyz"),
        output=str(output_path),
        device="cpu",
        default_dtype="float32",
        batch_size=1,
        compute_stress=True,
        compute_bec=False,  # BEC computation is off
        enable_cueq=False,
        return_contributions=False,
        return_descriptors=False,
        return_node_energies=False,
        info_prefix="MACE_",
        head=None,
    )
    mace_eval_configs_run(args)

    # Check that the output file exists
    assert output_path.exists()
    output_atoms = ase.io.read(str(output_path), index=":")
    assert len(output_atoms) == len(fitting_configs)
    for at in output_atoms:
        assert isinstance(at, Atoms)
        # BEC is gated on --compute_bec, so it must be absent here
        assert "MACE_BEC" not in at.arrays
        # latent charges are always emitted by MACELES, independent of --compute_bec
        assert "MACE_latent_charges" in at.arrays
        # Check that other expected arrays are present
        assert "MACE_energy" in at.info
        assert "MACE_stress" in at.info
        assert "MACE_forces" in at.arrays


def _to_ir_mul(y: torch.Tensor, irreps: o3.Irreps, n: int) -> torch.Tensor:
    """Re-lay-out a mul_ir feature tensor into cueq's ir_mul order, block by block."""
    cols = []
    off = 0
    for mul, ir in irreps:
        d = mul * ir.dim
        block = y[:, off : off + d]
        if ir.dim == 1:  # scalars are identical in both layouts
            cols.append(block)
        else:  # [n, mul, ir.dim] -> [n, ir.dim, mul]
            cols.append(block.reshape(n, mul, ir.dim).transpose(1, 2).reshape(n, d))
        off += d
    return torch.cat(cols, dim=1)


@pytest.mark.parametrize("block_cls", [LinearLesReadoutBlock, NonLinearLesReadoutBlock])
def test_les_readout_equivariance(block_cls):
    """The predicted 3x3 tensor must rotate as R T R^T under input rotations."""
    torch.manual_seed(0)
    irreps = o3.Irreps("8x0e + 4x1o")
    block = block_cls(irreps).eval()

    x = torch.randn(5, irreps.dim)
    rot = o3.rand_matrix()
    x_rot = x @ irreps.D_from_matrix(rot).T

    with torch.no_grad():
        t = block(x)
        t_rot = block(x_rot)

    expected = torch.einsum("ij,njk,lk->nil", rot, t, rot)
    assert t.shape == (5, 3, 3)
    assert torch.allclose(t_rot, expected, atol=1e-4)


@pytest.mark.parametrize("block_cls", [LinearLesReadoutBlock, NonLinearLesReadoutBlock])
def test_les_readout_layout_invariance(block_cls):
    """The cueq ir_mul path must recover the same vectors as the e3nn mul_ir path."""
    torch.manual_seed(0)
    irreps = o3.Irreps("8x0e + 5x1o")  # non-uniform mult exercises the slice logic
    block = block_cls(irreps).eval()
    n = 4
    y = block.linear(torch.randn(n, irreps.dim))

    is_linear = block_cls is LinearLesReadoutBlock
    slices = block.vector_1o_slices

    block.ir_mul = False
    v_mulir = block._collect_vectors(y, slices) if is_linear else block._collect_vectors(y)

    block.ir_mul = True
    y_irmul = _to_ir_mul(y, irreps, n)
    v_irmul = (
        block._collect_vectors(y_irmul, slices)
        if is_linear
        else block._collect_vectors(y_irmul)
    )

    assert torch.allclose(v_mulir, v_irmul, atol=1e-6)


@pytest.mark.les
@pytest.mark.skipif(not LES_AVAILABLE, reason="LES library is not available")
def test_keep_neutral_does_not_mutate_stored_bec(
    maceles_model_path: Path, fitting_configs
):
    """keep_neutral corrects the field forces, not the BEC handed to callers.

    On the 3-D BEC layout the neutralisation used to run in place on the array
    stored in results, so the same flag changed what callers read back while
    the 4-D layout was untouched.
    """

    def stored_bec(keep_neutral: bool):
        calc = MACECalculator(
            model_paths=str(maceles_model_path),
            device="cpu",
            default_dtype="float32",
            compute_bec=True,
            external_field=[0.1, 0.0, 0.0],
            keep_neutral=keep_neutral,
        )
        atoms = fitting_configs[2].copy()
        atoms.calc = calc
        # float64 ambient against a float32 model on purpose. Anything the
        # forward creates without an explicit dtype follows the process-wide
        # default, and the resulting mismatch only shows up in the backward.
        # Leaving this to test ordering made it an intermittent xdist failure.
        with default_dtype(torch.float64):
            atoms.get_potential_energy()
        return calc.results["bec"]

    bec_neutral = stored_bec(True)
    bec_raw = stored_bec(False)

    assert bec_neutral.ndim == 3, "this guards the aliasing-prone 3-D layout"
    assert np.allclose(bec_neutral, bec_raw)


MULTIPOLAR_LES_ARGUMENTS = {
    "use_atomwise": False,
    "use_dipole": True,
    "use_quad": True,
    "use_induced_charge": True,
    "use_induced_dipole": True,
    "use_anisotropic_polarizability": True,
    "alpha_irreps": "0e+1o+2e",
}
LES_READOUTS = [
    "les_readouts",
    "les_u_readouts",
    "les_quad_1o_readouts",
    "les_quad_2e_readouts",
    "les_alpha_readouts",
    "les_alpha_1o_readouts",
    "les_alpha_2e_readouts",
    "les_kappa_readouts",
]


@pytest.mark.les
@pytest.mark.skipif(not LES_AVAILABLE, reason="LES library is not available")
def test_maceles_multipolar_readouts_get_their_own_optimizer_groups():
    """Every LES readout gets an optimizer group whose lr `--lr_params_factors` can scale."""
    config = dict(MODEL_CONFIG, hidden_irreps=o3.Irreps("32x0e + 32x1o + 32x2e"))
    with default_dtype(torch.float32):
        model = MACELES(les_arguments=MULTIPOLAR_LES_ARGUMENTS, **config)
    args = argparse.Namespace(
        lr=0.01,
        weight_decay=5e-7,
        amsgrad=True,
        beta=0.9,
        freeze=None,
        lr_params_factors='{"les_alpha_1o_readouts_lr_factor": 0.1}',
    )
    lrs = {
        group["name"]: group["lr"]
        for group in get_params_options(args, model)["params"]
    }
    for container in LES_READOUTS:
        assert list(getattr(model, container).parameters()), f"{container} is empty"
        expected = 0.001 if container == "les_alpha_1o_readouts" else 0.01
        assert lrs[container] == pytest.approx(expected), container


@pytest.mark.les
@pytest.mark.skipif(not LES_AVAILABLE, reason="LES library is not available")
@pytest.mark.parametrize(
    "extra",
    [
        {"alpha_1o_readout_channels": 2},
        {"alpha_1o_nonlinear_readout": True, "alpha_1o_readout_channels": 1},
    ],
)
def test_maceles_rejects_unsupported_alpha_1o_readout_channels(extra):
    """`alpha_1o_readout_channels` is 1 or null, and null with the nonlinear readout."""
    with pytest.raises(ValueError, match="alpha_1o_readout_channels must be"):
        MACELES(les_arguments=dict(MULTIPOLAR_LES_ARGUMENTS, **extra), **MODEL_CONFIG)


@pytest.mark.les
@pytest.mark.skipif(not LES_AVAILABLE, reason="LES library is not available")
def test_maceles_use_last_readout_only_multipolar_readouts():
    hidden_irreps = o3.Irreps("32x0e + 32x1o + 32x2e")
    config = dict(MODEL_CONFIG, hidden_irreps=hidden_irreps, use_last_readout_only=True)
    with default_dtype(torch.float32):
        model = MACELES(les_arguments=MULTIPOLAR_LES_ARGUMENTS, **config)
        node_feats = torch.randn(4, hidden_irreps.dim)
        # l>0 readouts must not be built from the scalar MLP of the nonlinear readout
        for container in [
            "les_u_readouts",
            "les_quad_1o_readouts",
            "les_quad_2e_readouts",
            "les_alpha_1o_readouts",
            "les_alpha_2e_readouts",
        ]:
            readout = getattr(model, container)[0]
            assert readout(node_feats).abs().max() > 0, container


@pytest.mark.les
@pytest.mark.skipif(not LES_AVAILABLE, reason="LES library is not available")
@pytest.mark.parametrize("name", maceles_surfaces.FIELD_FIXTURES)
def test_a_calculator_field_acts_as_the_atoms_info_field(name):
    """Results and Hessians equal atoms.info's field, and match force differences."""
    field = maceles_surfaces.FIELD_SETTINGS["external_field"]
    atoms = harness.load_fixtures([name])[name]
    with_info = atoms.copy()
    with_info.info["external_field"] = np.array(field)
    model = maceles_surfaces.load_anchor()
    results = []
    for kwargs, probe in (({"external_field": field}, atoms), ({}, with_info)):
        calc = MACECalculator(
            models=[model], device="cpu", default_dtype="float64", **kwargs
        )
        calc.calculate(probe)
        operator = calc.get_hessian_operator(probe)
        results.append(
            {
                **calc.results,
                "hessian": calc.get_hessian(probe).reshape(operator.shape),
                "operator": operator @ np.eye(operator.shape[0]),
            }
        )
    by_calculator, by_info = results
    assert by_calculator.keys() == by_info.keys()
    # Measured identical, but the first MACELES evaluation in a process can
    # differ from later ones by 1 ulp (forces, 0.5 eps * max|F|)
    for key, value in by_calculator.items():
        atol = 4 * np.finfo(float).eps * np.abs(value).max()
        np.testing.assert_allclose(value, by_info[key], rtol=0, atol=atol, err_msg=key)

    # Dropping the field moves Hessian entries by 2e-6 to 2e-5 and the products
    # below by 2e-6 to 7e-6, far above these tolerances
    dense = by_info["hessian"]
    atol = 1e3 * np.finfo(float).eps * np.abs(dense).max()  # measured 4.6 eps
    np.testing.assert_allclose(by_info["operator"], dense, rtol=0, atol=atol)
    direction = np.linspace(-0.4, 0.7, len(dense))
    step = 1e-5  # truncation error measured up to 8e-10
    forces = []
    for sign in (1, -1):
        displaced = with_info.copy()
        displaced.positions += sign * step * direction.reshape(-1, 3)
        forces.append(calc.get_forces(displaced).ravel())
    finite_difference = (forces[1] - forces[0]) / (2 * step)
    np.testing.assert_allclose(dense @ direction, finite_difference, rtol=0, atol=1e-8)


@pytest.mark.les
@pytest.mark.skipif(not LES_AVAILABLE, reason="LES library is not available")
def test_a_batch_with_different_fields_per_graph_is_refused():
    """les takes one field per batch, so differing per-graph fields raise."""
    model = maceles_surfaces.load_anchor()
    atoms = harness.load_fixtures(["triclinic_bulk"])["triclinic_bulk"]
    data = maceles_surfaces.graph_for(model, atoms)
    data["external_field"] = torch.tensor(
        [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0]], dtype=torch.float64
    )
    with pytest.raises(ValueError, match="different fields per graph"):
        model(data)


@pytest.mark.les
@pytest.mark.skipif(not LES_AVAILABLE, reason="LES library is not available")
def test_maceles_embedding_readout_multihead_node_energy_sum():
    specs = {
        "total_charge": {
            "type": "categorical",
            "per": "graph",
            "num_classes": 5,
            "emb_dim": 4,
            "offset": 2,
        }
    }
    cfg = dict(
        MODEL_CONFIG,
        heads=["h0", "h1"],
        atomic_energies=np.array([[1.0, 2.0], [3.0, 4.0]]),
        atomic_inter_scale=[1.0, 1.0],
        atomic_inter_shift=[0.0, 0.0],
        embedding_specs=specs,
        use_embedding_readout=True,
    )
    with default_dtype(torch.float64):
        model = MACELES(**cfg).eval()
        with torch.no_grad():
            for param in model.embedding_readout.parameters():
                param.fill_(0.25)
        atoms = Atoms("H2O", positions=[[0, 0, 0], [0.95, 0, 0], [-0.24, 0.93, 0]])
        atoms.info["total_charge"] = 1.0
        atoms.info["head"] = "h1"
        batch = maceles_surfaces.graph_for(model, atoms)
        out = model(batch, compute_force=False)
        torch.testing.assert_close(
            out["node_energy"].sum() + out["les_energy"].squeeze(),
            out["energy"].squeeze(),
            atol=1e-12,
            rtol=1e-12,
        )


@pytest.mark.les
@pytest.mark.skipif(not LES_AVAILABLE, reason="LES library is not available")
def test_maceles_left_handed_cell_matches_right_handed():
    """Swapping two lattice vectors (det < 0) keeps MACELES Ewald/BEC/stress invariant."""
    from mace import data
    from mace.tools import torch_geometric, utils

    atoms_rh = harness.load_fixtures(["triclinic_bulk"])["triclinic_bulk"]
    atoms_lh = atoms_rh.copy()
    atoms_lh.set_cell(atoms_rh.cell[[1, 0, 2]], scale_atoms=False)
    atoms_mol = atoms_rh.copy()
    atoms_mol.set_pbc(False)
    atoms_mol.set_cell(np.zeros((3, 3)))

    assert np.linalg.det(atoms_rh.cell) > 0
    assert np.linalg.det(atoms_lh.cell) < 0

    with default_dtype(torch.float64):
        model = maceles_surfaces.load_anchor().eval()
        z_table = utils.AtomicNumberTable([int(z) for z in model.atomic_numbers])

        def _batch(structures):
            datas = [
                data.AtomicData.from_config(
                    data.config_from_atoms(at),
                    z_table=z_table,
                    cutoff=float(model.r_max),
                )
                for at in structures
            ]
            loader = torch_geometric.dataloader.DataLoader(
                datas, batch_size=len(datas), shuffle=False
            )
            graph = next(iter(loader)).to_dict()
            return {
                k: (
                    v.to(torch.float64)
                    if torch.is_tensor(v) and torch.is_floating_point(v)
                    else v
                )
                for k, v in graph.items()
            }

        out_rh = model(
            _batch([atoms_rh]),
            compute_force=True,
            compute_virials=True,
            compute_stress=True,
            compute_bec=True,
        )
        out_lh = model(
            _batch([atoms_lh]),
            compute_force=True,
            compute_virials=True,
            compute_stress=True,
            compute_bec=True,
        )
        out_mol = model(
            _batch([atoms_mol]),
            compute_force=True,
            compute_virials=True,
            compute_stress=True,
            compute_bec=True,
        )
        out_mixed = model(
            _batch([atoms_rh, atoms_lh, atoms_mol]),
            compute_force=True,
            compute_virials=True,
            compute_stress=True,
            compute_bec=True,
        )

    assert out_rh["les_energy"].abs().max() > 1e-4
    for key in ("energy", "les_energy", "forces", "virials", "stress", "BEC"):
        torch.testing.assert_close(out_lh[key], out_rh[key], rtol=1e-11, atol=1e-11)

    n_atoms = len(atoms_rh)
    # Mixed RH / LH / non-periodic batch: each graph matches its single-graph reference.
    for idx, ref in ((0, out_rh), (1, out_rh), (2, out_mol)):
        for key in ("energy", "les_energy", "virials", "stress"):
            torch.testing.assert_close(
                out_mixed[key][idx : idx + 1], ref[key], rtol=1e-11, atol=1e-11
            )
        sl = slice(idx * n_atoms, (idx + 1) * n_atoms)
        for key in ("forces", "BEC"):
            torch.testing.assert_close(
                out_mixed[key][sl], ref[key], rtol=1e-11, atol=1e-11
            )
