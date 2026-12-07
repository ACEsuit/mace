"""A rebuilt MACELES must keep its LES settings, which are not in the state dict."""

import numpy as np
import pytest
import torch
from ase.build import molecule
from e3nn import o3

from mace import data, modules
from mace.modules.extensions import MACELES
from mace.tools import AtomicNumberTable, torch_geometric, torch_tools
from mace.tools.arg_parser import build_default_arg_parser
from mace.tools.model_script_utils import configure_model
from mace.tools.scripts_utils import extract_model, remove_pt_head
from tests.helpers import LES_AVAILABLE

pytestmark = [
    pytest.mark.les,
    pytest.mark.skipif(not LES_AVAILABLE, reason="LES library is not available"),
]

Z_TABLE = AtomicNumberTable([1, 8])
# None of these are the defaults
LES_ARGUMENTS = {
    "make_kappa_positive": True,
    "sigma": 1.5,
    "dl": 1.5,
    "remove_self_interaction": False,
    "output_scale": 0.5,
}


@pytest.fixture(autouse=True)
def float64():
    with torch_tools.default_dtype("float64"):
        yield


def _build(heads=("Default",), hidden_irreps="8x0e+8x1o"):
    torch.manual_seed(0)
    interaction = modules.interaction_classes["RealAgnosticResidualInteractionBlock"]
    return MACELES(
        les_arguments=LES_ARGUMENTS,
        r_max=5.0,
        num_bessel=8,
        num_polynomial_cutoff=5,
        max_ell=2,
        interaction_cls=interaction,
        interaction_cls_first=interaction,
        num_interactions=2,
        num_elements=len(Z_TABLE),
        atomic_numbers=Z_TABLE.zs,
        atomic_energies=np.zeros((len(heads), len(Z_TABLE))),
        hidden_irreps=o3.Irreps(hidden_irreps),
        MLP_irreps=o3.Irreps("8x0e"),
        gate=torch.nn.functional.silu,
        avg_num_neighbors=4.0,
        correlation=2,
        atomic_inter_scale=[1.0] * len(heads),
        atomic_inter_shift=[0.0] * len(heads),
        heads=list(heads),
    )


def _energy(model):
    atoms = molecule("H2O") + molecule("H2O")
    atoms.positions[3:] += [3.0, 0.5, 0.0]
    configuration = data.config_from_atoms(
        atoms,
        key_specification=data.KeySpecification(info_keys={}, arrays_keys={}),
        head_name=model.heads[-1],
    )
    graph = data.AtomicData.from_config(
        configuration, z_table=Z_TABLE, cutoff=5.0, heads=model.heads
    )
    batch = torch_geometric.Batch.from_data_list([graph])
    return model(batch.to_dict(), compute_force=False)["energy"].item()


def _settings(model):
    return {
        "make_kappa_positive": model.make_kappa_positive,
        "sigma": model.les.sigma,
        "dl": model.les.dl,
        "remove_self_interaction": model.les.remove_self_interaction,
        "output_scale": model.les_output_scale,
    }


@pytest.mark.parametrize(
    "heads, rebuild",
    [(["Default"], extract_model), (["pt_head", "ft"], lambda model: remove_pt_head(model, "ft"))],
    ids=["extract_model", "remove_pt_head"],
)
def test_rebuilt_model_keeps_the_les_settings(heads, rebuild):
    # Same weights and settings in float64, so energies agree to a few eps
    model = _build(heads)
    rebuilt = rebuild(model)
    assert _settings(rebuilt) == LES_ARGUMENTS
    assert _energy(rebuilt) == pytest.approx(_energy(model), abs=1e-12)


def test_model_saved_without_scales_is_rebuilt_with_unit_scales():
    model = _build()
    scales = ("les_output_scale", "les_kappa_scale", "les_alpha_scale")
    for name in scales:
        delattr(model, name)
    energy = _energy(model)  # forward() fills in 1.0 for the missing scales
    for name in scales:
        delattr(model, name)
    assert _energy(extract_model(model)) == pytest.approx(energy, abs=1e-12)


@pytest.mark.parametrize(
    "model_type, les_arguments, expected",
    [
        ("MACELES", None, LES_ARGUMENTS),  # inherits the foundation's
        ("MACELES", {"sigma": 0.5}, {**LES_ARGUMENTS, "sigma": 0.5}),  # overrides one
        ("ScaleShiftMACE", None, None),  # a model without LES drops them
    ],
)
def test_finetuning_from_an_les_foundation_model(model_type, les_arguments, expected):
    args = build_default_arg_parser().parse_args(
        ["--name=test", f"--model={model_type}", "--mean=0.0", "--std=1.0"]
    )
    args.les_arguments = les_arguments
    args.compute_energy = True
    args.compute_dipole = args.compute_polarizability = args.compute_magforces = False
    model, _ = configure_model(
        args,
        train_loader=None,
        atomic_energies=np.zeros(len(Z_TABLE)),
        # Scalar features only: the foundation weight loader needs them for MACELES
        model_foundation=_build(hidden_irreps="8x0e"),
        heads=["Default"],
        z_table=Z_TABLE,
    )
    assert (_settings(model) if hasattr(model, "les") else None) == expected
