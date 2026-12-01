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
from mace.tools.scripts_utils import (
    extract_config_mace_model,
    extract_model,
    remove_pt_head,
)
from tests.helpers import LES_AVAILABLE

pytestmark = [
    pytest.mark.les,
    pytest.mark.skipif(not LES_AVAILABLE, reason="LES library is not available"),
]

Z_TABLE = AtomicNumberTable([1, 8])
# None of these are the defaults
LES_ARGUMENTS = {
    "use_atomwise": False,
    "sigma": 1.5,
    "dl": 1.5,
    "output_scale": 0.5,
    "remove_self_interaction": False,
}


@pytest.fixture(autouse=True)
def float64():
    with torch_tools.default_dtype("float64"):
        yield


def _build(heads=("Default",), hidden_irreps="8x0e+8x1o"):
    torch.manual_seed(0)
    interaction = modules.interaction_classes["RealAgnosticResidualInteractionBlock"]
    return MACELES(
        les_arguments=dict(LES_ARGUMENTS),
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
    return (
        model.les.sigma,
        model.les.dl,
        model.les.remove_self_interaction,
        model.les_output_scale,
    )


def test_extract_model_keeps_the_les_settings():
    model = _build()
    copy = extract_model(model)
    assert _settings(copy) == (1.5, 1.5, False, 0.5)
    assert _energy(copy) == pytest.approx(_energy(model), abs=1e-10)


def test_remove_pt_head_keeps_the_les_settings():
    model = _build(heads=("pt_head", "ft"))
    single = remove_pt_head(model, "ft")
    assert _settings(single) == _settings(model)
    assert _energy(single) == pytest.approx(_energy(model), abs=1e-10)


def test_model_saved_without_scales_is_rebuilt_with_unit_scales():
    model = _build()
    del model.les_output_scale, model.les_kappa_scale, model.les_alpha_scale
    energy = _energy(model)  # the forward pass fills in 1.0
    del model.les_output_scale, model.les_kappa_scale, model.les_alpha_scale

    les_arguments = extract_config_mace_model(model)["les_arguments"]
    assert les_arguments["output_scale"] == 1.0
    assert _energy(extract_model(model)) == pytest.approx(energy, abs=1e-10)


def _finetune(model_type, les_arguments=None):
    """Builds a model the way a training from an LES foundation model does."""
    # Scalar features only: the foundation weight loader needs them for MACELES
    foundation = _build(hidden_irreps="8x0e")
    args = build_default_arg_parser().parse_args(
        ["--name=test", f"--model={model_type}", "--mean=0.0", "--std=1.0"]
    )
    args.les_arguments = les_arguments
    args.compute_energy = True
    args.compute_dipole = False
    args.compute_polarizability = False
    args.compute_magforces = False
    model, _ = configure_model(
        args,
        train_loader=None,
        atomic_energies=np.zeros(len(Z_TABLE)),
        model_foundation=foundation,
        heads=["Default"],
        z_table=Z_TABLE,
    )
    return model


def test_finetuning_inherits_the_les_settings_of_the_foundation_model():
    model = _finetune("MACELES")
    assert _settings(model) == (1.5, 1.5, False, 0.5)


def test_finetuning_with_new_les_arguments_replaces_the_foundation_ones():
    model = _finetune("MACELES", les_arguments={"sigma": 0.5})
    assert _settings(model) == (0.5, 2.0, True, 0.1)


def test_a_model_without_les_can_be_finetuned_from_an_les_foundation():
    model = _finetune("ScaleShiftMACE")
    assert model.__class__.__name__ == "ScaleShiftMACE"
