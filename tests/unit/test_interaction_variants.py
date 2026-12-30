"""The attention-residual interaction, which `--interaction` offers and nothing built.

`RealAgnosticAttResidualInteractionBlock` is in `interaction_classes` and in the
`--interaction` choices, so a user can train with it today. Nothing in the tree
constructed it, which the functionality inventory surfaced as a gap: a block
reachable from the command line that no test has ever run.

It does work. This pins that, and pins it in the two ways that can fail
separately -- the layers really are that class (a wiring mistake would silently
give the default residual block), and the forward produces finite energies and
forces of the right shape.

It and the nonlinear residual block also feed node information into their radial
MLPs, which therefore stay finite at r_max even when the radial basis carries
the cutoff envelope. By default their models leave the envelope to the block,
which applies it to the MLP outputs, so the energy is continuous at r_max.
"""

from collections import defaultdict

import numpy as np
import pytest
import torch
from e3nn import o3

from mace import data, modules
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
TABLE = AtomicNumberTable([1, 8])
WATER = [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]
MODEL_CLASSES = pytest.mark.parametrize(
    "model_cls",
    [
        modules.MACE,
        modules.AtomicDipolesMACE,
        modules.AtomicDielectricMACE,
        modules.EnergyDipolesMACE,
    ],
)
# one layer builds only interaction_cls_first
ONLY_A_PLAIN_FIRST_LAYER = dict(first_name=PLAIN_RESIDUAL, num_interactions=1)


def _batch(positions):
    config = data.Configuration(
        atomic_numbers=np.array([8] + [1] * (len(positions) - 1)),
        positions=np.array(positions),
        properties={},
        property_weights={},
    )
    atomic_data = data.AtomicData.from_config(config, z_table=TABLE, cutoff=R_MAX)
    loader = torch_geometric.dataloader.DataLoader([atomic_data], batch_size=1)
    return next(iter(loader)).to_dict()


def _water_and_far_hydrogen(distance):
    """A water molecule and an H at `distance` from its O, along z."""
    return _batch(WATER + [[0.0, 0.0, distance]])


def _model(name, first_name=None, model_cls=modules.MACE, **kwargs):
    torch.manual_seed(0)
    no_energy = model_cls in (modules.AtomicDipolesMACE, modules.AtomicDielectricMACE)
    kwargs.setdefault("atomic_energies", None if no_energy else np.array([1.0, 3.0]))
    kwargs.setdefault("num_interactions", 2)
    model = model_cls(
        r_max=R_MAX,
        num_bessel=8,
        num_polynomial_cutoff=6,
        max_ell=2,
        interaction_cls=modules.interaction_classes[name],
        interaction_cls_first=modules.interaction_classes[first_name or name],
        num_elements=2,
        hidden_irreps=o3.Irreps("16x0e + 16x1o"),
        MLP_irreps=o3.Irreps("8x0e"),
        gate=torch.nn.functional.silu,
        avg_num_neighbors=8,
        atomic_numbers=TABLE.zs,
        correlation=3,
        **kwargs,
    )
    # beta starts at 0, which hides the nonlinear block's edge density
    for interaction in model.interactions:
        if hasattr(interaction, "beta"):
            interaction.beta.data.fill_(0.5)
    return model


def test_the_attention_residual_interaction_builds_and_runs():
    model = _model(ATT_RESIDUAL)

    wanted = modules.interaction_classes[ATT_RESIDUAL]
    assert [type(layer) for layer in model.interactions] == [wanted, wanted], (
        "the model was built with something other than the block under test, so "
        "this test would pass for the default residual block too"
    )

    out = model(_batch(WATER), training=False)
    energy = out["energy"]
    forces = out["forces"]
    assert energy.shape == (1,)
    assert forces.shape == (len(WATER), 3)
    assert torch.isfinite(energy).all() and torch.isfinite(forces).all()


def test_the_attention_residual_interaction_is_not_the_plain_one():
    """Same seed, same shapes, different numbers.

    Both blocks are residual and both accept the same arguments, so a mix-up
    between them changes no shape and raises nothing. The energies have to
    differ, or `--interaction` is offering two names for one model.
    """
    att = _model(ATT_RESIDUAL)(_batch(WATER), training=False)["energy"]
    plain = _model(PLAIN_RESIDUAL)(_batch(WATER), training=False)["energy"]
    assert not torch.allclose(att, plain), (
        f"the attention-residual block reproduced the plain residual energy "
        f"({float(att[0]):.12f}), so it is not doing anything of its own"
    )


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
@MODEL_CLASSES
def test_outputs_are_continuous_at_r_max(model_cls, first_name, rest_name):
    """Default models have no output step as a neighbour crosses r_max."""
    with default_dtype(torch.float64):
        model = _model(rest_name, first_name=first_name, model_cls=model_cls)
        inside = model(_water_and_far_hydrogen(R_MAX - 1e-7), training=False)
        outside = model(_water_and_far_hydrogen(R_MAX + 1e-7), training=False)

    # The envelope is flat to third order at r_max, so 1e-7 A from it the
    # outputs agree to a few ulps of ~10 (measured <= 4e-15). With the envelope
    # in the radial basis they step by 1e-3 to 4e-1. The total dipole is left
    # out: its charge-times-position term moves by ~1e-7 with the atom.
    keys = ("energy", "forces", "atomic_dipoles", "charges", "polarizability")
    for key in [key for key in keys if inside.get(key) is not None]:
        np.testing.assert_allclose(
            inside[key].detach().numpy(),
            outside[key].detach().numpy(),
            rtol=0.0,
            atol=1e-12,
            err_msg=f"{key} steps at r_max",
        )


@pytest.mark.parametrize("block_name", DEFERRED_CUTOFF_BLOCKS)
def test_the_envelope_is_applied_once(block_name):
    """The radial basis comes bare, the convolution weights and the nonlinear
    block's edge density get the envelope once."""
    seen = defaultdict(list)

    def record(key, arg_idx=None):  # works as forward hook and as pre-hook
        return lambda _module, args, out=None: seen[key].append(
            out if arg_idx is None else args[arg_idx]
        )

    def record_radial(module, args, out):
        seen["radial"] = (*out, module.bessel_fn(args[0]), module.cutoff_fn(args[0]))

    with default_dtype(torch.float64):
        model = _model(block_name)
        model.radial_embedding.register_forward_hook(record_radial)
        for inter in model.interactions:
            inter.conv_tp_weights.register_forward_hook(record("weights"))
            inter.conv_tp.register_forward_pre_hook(record("weights_used", 2))
            if block_name == NONLINEAR_RESIDUAL:
                inter.density_fn.register_forward_hook(record("density_fn"))
                inter.linear_1.register_forward_hook(record("linear_1"))
                inter.linear_res.register_forward_hook(record("linear_res"))
                inter.equivariant_nonlin.register_forward_pre_hook(
                    record("nonlin_in", 0)
                )
        batch = _water_and_far_hydrogen(R_MAX - 0.5)
        model(batch, training=False)

        radial, envelope, bare, expected_envelope = seen["radial"]
        assert torch.equal(radial, bare)
        assert torch.equal(envelope, expected_envelope)
        assert torch.all((envelope > 0.0) & (envelope < 1.0))
        assert len(seen["weights_used"]) == 2
        for layer, inter in enumerate(model.interactions):
            assert torch.equal(
                seen["weights_used"][layer], seen["weights"][layer] * envelope
            )
            if block_name == NONLINEAR_RESIDUAL:
                density = scatter_sum(
                    torch.tanh(seen["density_fn"][layer] ** 2) * envelope,
                    index=batch["edge_index"][1],
                    dim=0,
                    dim_size=len(batch["positions"]),
                )
                expected = (
                    seen["linear_1"][layer] / (density * inter.beta + inter.alpha)
                    + seen["linear_res"][layer]
                )
                torch.testing.assert_close(seen["nonlin_in"][layer], expected)


@MODEL_CLASSES
@pytest.mark.parametrize(
    "block_name,apply_cutoff,expected,layout",
    [
        (NONLINEAR_RESIDUAL, None, False, {}),
        (ATT_RESIDUAL, None, False, {}),
        (PLAIN_RESIDUAL, None, True, {}),
        (NONLINEAR_RESIDUAL, True, True, {}),
        (PLAIN_RESIDUAL, False, False, {}),
        (NONLINEAR_RESIDUAL, None, True, ONLY_A_PLAIN_FIRST_LAYER),
    ],
)
def test_apply_cutoff_defaults_per_block_and_keeps_explicit_values(
    model_cls, block_name, apply_cutoff, expected, layout
):
    """`None` (the CLI default) defers the envelope for models that build a
    deferred-cutoff block, an explicit value is kept."""
    assert build_default_arg_parser().get_default("apply_cutoff") is None
    model = _model(block_name, model_cls=model_cls, apply_cutoff=apply_cutoff, **layout)
    assert model.apply_cutoff is expected
    assert model.radial_embedding.apply_cutoff is expected


@pytest.mark.parametrize("later", [PLAIN_RESIDUAL, NONLINEAR_RESIDUAL])
def test_rebuild_after_attention_keeps_later_radial_mlp(later):
    with default_dtype(torch.float64):
        model = _model(
            later,
            first_name=ATT_RESIDUAL,
            model_cls=modules.ScaleShiftMACE,
            radial_MLP=[16, 12],
            atomic_inter_scale=1.3,
            atomic_inter_shift=0.1,
        )
        rebuilt = extract_model(model)
        batch = _batch(WATER)
        trained = model(dict(batch), training=False)
        reproduced = rebuilt(dict(batch), training=False)

    for key in ("energy", "forces"):
        torch.testing.assert_close(reproduced[key], trained[key], rtol=0, atol=1e-12)


@pytest.mark.parametrize("trained_apply_cutoff", [True, False])
def test_a_rebuilt_model_keeps_the_trained_apply_cutoff(trained_apply_cutoff):
    """`extract_model` reproduces the trained model, including checkpoints pickled
    with the envelope in the radial basis before these blocks deferred it."""
    with default_dtype(torch.float64):
        model = _model(
            NONLINEAR_RESIDUAL,
            model_cls=modules.ScaleShiftMACE,
            atomic_inter_scale=1.3,
            atomic_inter_shift=0.1,
        )
        # the two attributes that differ between such checkpoints
        model.apply_cutoff = trained_apply_cutoff
        model.radial_embedding.apply_cutoff = trained_apply_cutoff
        rebuilt = extract_model(model)
        batch = _water_and_far_hydrogen(R_MAX - 1.0)
        trained = model(dict(batch), training=False)
        reproduced = rebuilt(dict(batch), training=False)

    assert rebuilt.apply_cutoff is trained_apply_cutoff
    for key in ("energy", "forces"):
        torch.testing.assert_close(reproduced[key], trained[key], rtol=0, atol=0)
