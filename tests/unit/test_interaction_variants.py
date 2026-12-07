"""The attention-residual interaction, which `--interaction` offers and nothing built.

`RealAgnosticAttResidualInteractionBlock` is in `interaction_classes` and in the
`--interaction` choices, so a user can train with it today. Nothing in the tree
constructed it, which the functionality inventory surfaced as a gap: a block
reachable from the command line that no test has ever run.

It does work. This pins that, and pins it in the two ways that can fail
separately -- the layers really are that class (a wiring mistake would silently
give the default residual block), and the forward produces finite energies and
forces of the right shape.

It and the nonlinear residual block also feed node features into their radial
MLPs, which therefore stay finite at r_max even when the radial basis carries
the cutoff envelope. Their models default to `apply_cutoff=False`, so the block
applies the envelope to the MLP outputs and the energy is continuous at r_max.
"""

import numpy as np
import pytest
import torch
from ase import Atoms
from e3nn import o3

from mace import data, modules
from mace.modules.utils import get_edge_vectors_and_lengths
from mace.tools import AtomicNumberTable, torch_geometric
from mace.tools.arg_parser import build_default_arg_parser
from mace.tools.scatter import scatter_sum
from mace.tools.scripts_utils import extract_model
from mace.tools.torch_tools import default_dtype

ATT_RESIDUAL = "RealAgnosticAttResidualInteractionBlock"
NONLINEAR_RESIDUAL = "RealAgnosticResidualNonLinearInteractionBlock"
PLAIN_RESIDUAL = "RealAgnosticResidualInteractionBlock"
DEFERRED_CUTOFF_BLOCKS = [NONLINEAR_RESIDUAL, ATT_RESIDUAL]
R_MAX = 5.0


@pytest.fixture(name="water_batch")
def water_batch_fixture():
    table = AtomicNumberTable([1, 8])
    atoms = Atoms("OH2", positions=[[0.0, 0.0, 0.0], [0.95, 0.0, 0.0], [-0.3, 0.9, 0.0]])
    config = data.Configuration(
        atomic_numbers=atoms.numbers,
        positions=atoms.positions,
        properties={"energy": 0.0, "forces": np.zeros((len(atoms), 3))},
        property_weights={"energy": 1.0, "forces": 1.0},
    )
    atomic_data = data.AtomicData.from_config(config, z_table=table, cutoff=5.0)
    loader = torch_geometric.dataloader.DataLoader([atomic_data], batch_size=1)
    return next(iter(loader)), table, len(atoms)


def _model(name, table, first_name=None, model_cls=modules.MACE, **kwargs):
    torch.manual_seed(0)
    kwargs.setdefault("atomic_energies", np.array([1.0, 3.0]))
    return model_cls(
        r_max=R_MAX,
        num_bessel=8,
        num_polynomial_cutoff=6,
        max_ell=2,
        interaction_cls=modules.interaction_classes[name],
        interaction_cls_first=modules.interaction_classes[first_name or name],
        num_interactions=2,
        num_elements=2,
        hidden_irreps=o3.Irreps("16x0e + 16x1o"),
        MLP_irreps=o3.Irreps("8x0e"),
        gate=torch.nn.functional.silu,
        avg_num_neighbors=8,
        atomic_numbers=table.zs,
        correlation=3,
        **kwargs,
    )


def test_the_attention_residual_interaction_builds_and_runs(water_batch):
    batch, table, num_atoms = water_batch
    model = _model(ATT_RESIDUAL, table)

    wanted = modules.interaction_classes[ATT_RESIDUAL]
    assert [type(layer) for layer in model.interactions] == [wanted, wanted], (
        "the model was built with something other than the block under test, so "
        "this test would pass for the default residual block too"
    )

    out = model(batch.to_dict(), training=False)
    energy = out["energy"]
    forces = out["forces"]
    assert energy.shape == (1,)
    assert forces.shape == (num_atoms, 3)
    assert torch.isfinite(energy).all() and torch.isfinite(forces).all()


def test_the_attention_residual_interaction_is_not_the_plain_one(water_batch):
    """Same seed, same shapes, different numbers.

    Both blocks are residual and both accept the same arguments, so a mix-up
    between them changes no shape and raises nothing. The energies have to
    differ, or `--interaction` is offering two names for one model.
    """
    batch, table, _ = water_batch
    att = _model(ATT_RESIDUAL, table)(batch.to_dict(), training=False)["energy"]
    plain = _model(PLAIN_RESIDUAL, table)(batch.to_dict(), training=False)["energy"]
    assert not torch.allclose(att, plain), (
        f"the attention-residual block reproduced the plain residual energy "
        f"({float(att[0]):.12f}), so it is not doing anything of its own"
    )


def _batch(positions, table):
    config = data.Configuration(
        atomic_numbers=np.array([8] + [1] * (len(positions) - 1)),
        positions=np.array(positions),
        properties={},
        property_weights={},
    )
    atomic_data = data.AtomicData.from_config(config, z_table=table, cutoff=R_MAX)
    loader = torch_geometric.dataloader.DataLoader([atomic_data], batch_size=1)
    return next(iter(loader)).to_dict()


def _water_and_far_hydrogen(distance, table):
    """A water molecule and an H at `distance` from its O, along z."""
    water = [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]
    return _batch(water + [[0.0, 0.0, distance]], table)


def _activate_density_normalisation(model):
    # beta starts at 0, which hides the edge density from the energy
    for interaction in model.interactions:
        if hasattr(interaction, "beta"):
            interaction.beta.data.fill_(0.5)


@pytest.mark.parametrize(
    "first_name,rest_name",
    [
        (NONLINEAR_RESIDUAL, NONLINEAR_RESIDUAL),
        (ATT_RESIDUAL, ATT_RESIDUAL),
        (NONLINEAR_RESIDUAL, PLAIN_RESIDUAL),
        (PLAIN_RESIDUAL, NONLINEAR_RESIDUAL),
        (ATT_RESIDUAL, PLAIN_RESIDUAL),
        (PLAIN_RESIDUAL, ATT_RESIDUAL),
    ],
)
def test_energy_and_forces_are_continuous_at_r_max(first_name, rest_name):
    """Default models have no energy or force step as a neighbour crosses r_max."""
    table = AtomicNumberTable([1, 8])
    with default_dtype(torch.float64):
        model = _model(rest_name, table, first_name=first_name)
        _activate_density_normalisation(model)
        inside = model(_water_and_far_hydrogen(R_MAX - 1e-6, table), training=False)
        outside = model(_water_and_far_hydrogen(R_MAX + 1e-6, table), training=False)

    # The envelope is flat to third order at r_max, so 1e-6 A from it the
    # energies agree to a few ulps of ~10 eV. Without the fix they step by
    # 1e-3 to 1e-1 eV and the forces by 1e-4 to 1e-2 eV/A.
    for key in ("energy", "forces"):
        np.testing.assert_allclose(
            inside[key].detach().numpy(),
            outside[key].detach().numpy(),
            rtol=0.0,
            atol=1e-12,
            err_msg=f"{key} steps at r_max",
        )


@pytest.mark.parametrize("block_name", DEFERRED_CUTOFF_BLOCKS)
def test_the_envelope_is_applied_once(block_name):
    """The edge basis goes without the envelope, the convolution weights and the
    edge density get it once."""
    table = AtomicNumberTable([1, 8])
    seen = {}

    def keep(key, position=None):
        def hook(module, args, output=None):  # pylint: disable=unused-argument
            value = output if position is None else args[position]
            seen.setdefault(key, []).append(value)

        return hook

    with default_dtype(torch.float64):
        model = _model(block_name, table)
        _activate_density_normalisation(model)
        positions = [[0.0, 0.0, 0.0], [2.5, 0.4, 0.0], [R_MAX - 0.5, -0.3, 0.2]]
        batch = _batch(positions, table)
        for inter in model.interactions:
            inter.register_forward_pre_hook(
                lambda module, args, kwargs: seen.setdefault("call", []).append(kwargs),
                with_kwargs=True,
            )
            inter.conv_tp_weights.register_forward_hook(keep("weights"))
            inter.conv_tp.register_forward_pre_hook(keep("weights_used", 2))
            if block_name == NONLINEAR_RESIDUAL:
                inter.density_fn.register_forward_hook(keep("density_fn"))
                inter.linear_1.register_forward_hook(keep("linear_1_out"))
                inter.linear_res.register_forward_hook(keep("linear_res_out"))
                inter.equivariant_nonlin.register_forward_pre_hook(keep("nonlin_in", 0))
        model(batch, training=False)

        _, lengths = get_edge_vectors_and_lengths(
            batch["positions"], batch["edge_index"], batch["shifts"]
        )
        envelope = model.radial_embedding.cutoff_fn(lengths)
        bare = model.radial_embedding.bessel_fn(lengths)

    assert len(seen["call"]) == 2
    assert torch.all(envelope < 0.99) and torch.all(envelope > 0.0)
    for layer, call in enumerate(seen["call"]):
        torch.testing.assert_close(call["edge_feats"], bare, rtol=0, atol=0)
        torch.testing.assert_close(call["cutoff"], envelope, rtol=0, atol=0)
        torch.testing.assert_close(
            seen["weights_used"][layer], seen["weights"][layer] * envelope
        )
        if block_name == NONLINEAR_RESIDUAL:
            inter = model.interactions[layer]
            density = scatter_sum(
                torch.tanh(seen["density_fn"][layer] ** 2) * envelope,
                index=batch["edge_index"][1],
                dim=0,
                dim_size=batch["positions"].shape[0],
            )
            expected = (
                seen["linear_1_out"][layer] / (density * inter.beta + inter.alpha)
                + seen["linear_res_out"][layer]
            )
            torch.testing.assert_close(seen["nonlin_in"][layer], expected)


@pytest.mark.parametrize(
    "model_cls,atomic_energies",
    [
        (modules.MACE, np.array([1.0, 3.0])),
        (modules.AtomicDipolesMACE, None),
        (modules.AtomicDielectricMACE, None),
        (modules.EnergyDipolesMACE, np.array([1.0, 3.0])),
    ],
)
@pytest.mark.parametrize(
    "block_name,apply_cutoff,expected",
    [
        (NONLINEAR_RESIDUAL, None, False),
        (ATT_RESIDUAL, None, False),
        (PLAIN_RESIDUAL, None, True),
        (NONLINEAR_RESIDUAL, True, True),
        (PLAIN_RESIDUAL, False, False),
    ],
)
def test_apply_cutoff_defaults_per_block_and_keeps_explicit_values(
    model_cls, atomic_energies, block_name, apply_cutoff, expected
):
    """`None` (the CLI default) defers the envelope for the deferred-cutoff blocks
    only, an explicit value is kept."""
    assert build_default_arg_parser().get_default("apply_cutoff") is None
    model = _model(
        block_name,
        AtomicNumberTable([1, 8]),
        model_cls=model_cls,
        atomic_energies=atomic_energies,
        apply_cutoff=apply_cutoff,
    )
    assert model.apply_cutoff is expected
    assert model.radial_embedding.apply_cutoff is expected


@pytest.mark.parametrize("block_name", DEFERRED_CUTOFF_BLOCKS)
@pytest.mark.parametrize("trained_apply_cutoff", [True, False])
def test_a_rebuilt_model_keeps_the_trained_apply_cutoff(
    block_name, trained_apply_cutoff
):
    """`extract_model` reproduces the trained model, including checkpoints pickled
    with the envelope in the radial basis before these blocks deferred it."""
    table = AtomicNumberTable([1, 8])
    with default_dtype(torch.float64):
        model = _model(
            block_name,
            table,
            model_cls=modules.ScaleShiftMACE,
            atomic_inter_scale=1.3,
            atomic_inter_shift=0.1,
        )
        # the two attributes that differ between such checkpoints
        model.apply_cutoff = trained_apply_cutoff
        model.radial_embedding.apply_cutoff = trained_apply_cutoff
        rebuilt = extract_model(model)
        batch = _water_and_far_hydrogen(R_MAX - 1.0, table)
        trained = model(dict(batch), training=False)
        reproduced = rebuilt(dict(batch), training=False)

    assert rebuilt.apply_cutoff is trained_apply_cutoff
    for key in ("energy", "forces"):
        torch.testing.assert_close(reproduced[key], trained[key], rtol=0, atol=0)
