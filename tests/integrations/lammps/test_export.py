"""Export CLI contract: mace_create_lammps_model produces loadable artifacts.

Contract tier — no LAMMPS binary. The libtorch format is plain TorchScript;
the mliap format additionally converts the model to the cueq layout (hence the
cueq capability marker on that test).
"""

import copy
import shutil

import numpy as np
import pytest
import torch
from ase import Atoms
from e3nn import o3

from mace import modules
from mace.calculators import LAMMPS_MACE
from mace.modules.gate import GatedEquivariantBlock
from tests.helpers import REPO_ROOT, run_mace_train
from tests.integrations.lammps._harness import lammps_style_cluster, model_batch

CREATE_LAMMPS_MODEL = REPO_ROOT / "mace" / "cli" / "create_lammps_model.py"


@pytest.fixture(name="model_copy")
def fixture_model_copy(trained_tiny_model_path, tmp_path):
    # The CLI writes its artifact NEXT TO the input model; copy into tmp_path
    # so parallel tests do not race on the session-scoped model directory.
    dest = tmp_path / "tiny.model"
    shutil.copy(trained_tiny_model_path, dest)
    return dest


def test_export_libtorch(model_copy):
    run_mace_train({}, extra_argv=[str(model_copy)], script=CREATE_LAMMPS_MODEL)
    artifact = model_copy.parent / (model_copy.name + "-lammps.pt")
    assert artifact.exists(), "libtorch export artifact missing"

    torch.set_default_dtype(torch.float64)
    loaded = torch.jit.load(artifact, map_location="cpu")
    eager = torch.load(model_copy, map_location="cpu", weights_only=False).double()
    batch, local_or_ghost, _, _ = lammps_style_cluster(eager, n_repeat=3)
    out = loaded(batch, local_or_ghost)
    assert out["total_energy_local"] is not None
    assert torch.isfinite(out["total_energy_local"]).all()
    assert torch.isfinite(out["forces"]).all()


def test_export_libtorch_float32(model_copy):
    run_mace_train(
        {"dtype": "float32"},
        extra_argv=[str(model_copy)],
        script=CREATE_LAMMPS_MODEL,
    )
    artifact = model_copy.parent / (model_copy.name + "-lammps.pt")
    assert artifact.exists()
    loaded = torch.jit.load(artifact, map_location="cpu")
    assert next(loaded.parameters()).dtype == torch.float32


def test_export_libtorch_nonlinear_matches_eager(tmp_path):
    """A gated (nonlinear-block) model pickled by 0.3.17 exports and matches eager exactly (#1713)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1713)
        model = modules.ScaleShiftMACE(
            r_max=3.0,
            num_bessel=4,
            num_polynomial_cutoff=5,
            max_ell=2,
            interaction_cls=modules.RealAgnosticResidualNonLinearInteractionBlock,
            interaction_cls_first=modules.RealAgnosticInteractionBlock,
            num_interactions=2,
            num_elements=2,
            hidden_irreps=o3.Irreps("8x0e + 8x1o"),
            MLP_irreps=o3.Irreps("4x0e"),
            gate=torch.nn.functional.silu,
            atomic_energies=np.array([-1.0, -5.0]),
            avg_num_neighbors=3.0,
            atomic_numbers=[1, 6],
            correlation=2,
            atomic_inter_scale=1.0,
            atomic_inter_shift=0.0,
        ).double()
    gates = [m for m in model.modules() if isinstance(m, GatedEquivariantBlock)]
    assert gates, "the model must contain the gate that failed to script"
    atoms = Atoms(
        numbers=[6, 1, 1], positions=[[0, 0, 0], [0.8, 0.3, 0], [-0.3, 0.9, 0.2]]
    )
    batch = model_batch(model, atoms)
    mask = torch.ones(len(atoms), dtype=torch.float64)
    expected = LAMMPS_MACE(copy.deepcopy(model))(copy.deepcopy(batch), mask, True)

    for gate in gates:  # 0.3.17 pickled the gate without these flags
        del gate._has_act_scalar, gate._has_act_gate
    checkpoint = tmp_path / "nonlinear.model"
    torch.save(model, checkpoint)
    run_mace_train({}, extra_argv=[str(checkpoint)], script=CREATE_LAMMPS_MODEL)

    exported = torch.jit.load(str(checkpoint) + "-lammps.pt")
    actual = exported(copy.deepcopy(batch), mask, True)
    for key in ("total_energy_local", "node_energy", "forces", "virials"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)


@pytest.mark.cueq
def test_export_mliap(model_copy):
    run_mace_train(
        {"format": "mliap"},
        extra_argv=[str(model_copy)],
        script=CREATE_LAMMPS_MODEL,
    )
    artifact = model_copy.parent / (model_copy.name + "-mliap_lammps.pt")
    assert artifact.exists(), "mliap export artifact missing"
    # mliap artifacts are pickled modules (not TorchScript). LAMMPS_MLIAP_MACE
    # wraps the converted model as .model (MACEEdgeForcesWrapper) whose .model
    # carries the flag the ML-IAP runtime dispatches on.
    loaded = torch.load(artifact, map_location="cpu", weights_only=False)
    assert loaded.element_types, "element_types must be populated for ML-IAP"
    assert getattr(loaded.model.model, "lammps_mliap", False) is True
