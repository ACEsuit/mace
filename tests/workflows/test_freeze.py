import ase.io
import numpy as np
import pytest
import torch

from mace.calculators import MACECalculator
from tests.helpers import CUET_AVAILABLE, base_mace_params, run_mace_train  # noqa: F401  # pylint: disable=unused-import

pytestmark = [pytest.mark.network]

device = "cuda" if torch.cuda.is_available() else "cpu"
# device = "cpu"

# fitting_configs / pretraining_configs fixtures come from tests/conftest.py

# same as the canonical params except: fewer epochs, GPU if available, and
# no explicit use_reduced_cg flag (this file never passed it)
_mace_params = base_mace_params()
_mace_params["max_num_epochs"] = 2
_mace_params["device"] = device
del _mace_params["use_reduced_cg"]


def test_run_train_freeze(tmp_path, fitting_configs):
    ase.io.write(tmp_path / "fit.xyz", fitting_configs)

    mace_params = _mace_params.copy()
    mace_params["checkpoints_dir"] = str(tmp_path)
    mace_params["model_dir"] = str(tmp_path)
    mace_params["train_file"] = tmp_path / "fit.xyz"
    mace_params["loss"] = "weighted"
    mace_params["foundation_model"] = "small"
    mace_params["hidden_irreps"] = "128x0e"
    mace_params["r_max"] = 6.0
    mace_params["default_dtype"] = "float64"
    mace_params["num_radial_basis"] = 10
    mace_params["interaction_first"] = "RealAgnosticResidualInteractionBlock"
    mace_params["multiheads_finetuning"] = False
    mace_params["freeze"] = 6

    p = run_mace_train(mace_params)
    assert p.returncode == 0

    calc = MACECalculator(
        model_paths=tmp_path / "MACE.model", device=device, default_dtype="float64"
    )

    Es = []
    for at in fitting_configs:
        at.calc = calc
        Es.append(at.get_potential_energy())

    print("Es", Es)

    # train() validates the last epoch as well, so with two epochs and
    # eval_interval 2 the saved model is the better of epochs 0 and 1.
    ref_Es = [
        5.265358132915614,
        2.380610617357389,
        8.348033389280168,
        7.547208747079895,
        5.66351891266018,
        8.848410699881896,
        8.470176605421779,
        7.990714507930161,
        7.882031942327112,
        8.430594586698335,
        12.097859627536192,
        6.763154151606721,
        8.091677084767772,
        5.23815470612165,
        7.151787132959626,
        5.852946188739537,
        8.790394090184234,
        7.28884074226053,
        5.688903184915168,
        6.811711778025326,
        6.789620219454573,
        6.614690550059687,
    ]

    assert np.allclose(Es, ref_Es)


def test_run_train_soft_freeze(tmp_path, fitting_configs):
    ase.io.write(tmp_path / "fit.xyz", fitting_configs)

    mace_params = _mace_params.copy()
    mace_params["checkpoints_dir"] = str(tmp_path)
    mace_params["model_dir"] = str(tmp_path)
    mace_params["train_file"] = tmp_path / "fit.xyz"
    mace_params["loss"] = "weighted"
    mace_params["foundation_model"] = "small"
    mace_params["hidden_irreps"] = "128x0e"
    mace_params["r_max"] = 6.0
    mace_params["default_dtype"] = "float64"
    mace_params["num_radial_basis"] = 10
    mace_params["interaction_first"] = "RealAgnosticResidualInteractionBlock"
    mace_params["multiheads_finetuning"] = False
    mace_params["lr_params_factors"] = (
        '{"embedding_lr_factor": 0.0, "interactions_lr_factor": 1.0, "products_lr_factor": 1.0, "readouts_lr_factor": 1.0}'
    )

    p = run_mace_train(mace_params)
    assert p.returncode == 0

    calc = MACECalculator(
        model_paths=tmp_path / "MACE.model", device=device, default_dtype="float64"
    )

    Es = []
    for at in fitting_configs:
        at.calc = calc
        Es.append(at.get_potential_energy())

    print("Es", Es)

    # train() validates the last epoch as well, so with two epochs and
    # eval_interval 2 the saved model is the better of epochs 0 and 1.
    ref_Es = [
        3.253242895148361,
        1.5830298504843627,
        3.8629906419356854,
        3.820042080351193,
        3.485576347337747,
        3.9757498998432483,
        3.9453106018977646,
        2.9765054073763824,
        3.8411284333315274,
        3.9742650608920282,
        10.120201968471552,
        3.820187175137935,
        3.8111548476944774,
        3.532089763531825,
        3.844665492821451,
        3.7182520563330144,
        4.011016506251441,
        3.8620977485888286,
        3.645073294599808,
        3.783265224154872,
        3.740115108491386,
        3.7103218086779655,
    ]

    assert np.allclose(Es, ref_Es)
