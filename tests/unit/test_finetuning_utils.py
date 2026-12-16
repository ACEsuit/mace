"""Unit tests for mace/tools/finetuning_utils.py.

Builds two small ScaleShiftMACE models in-process (no network, no
pretrained checkpoints): a "foundation" over elements [1, 6, 8] and a
target over the subset [1, 8]. Checks that load_foundations_elements
transfers weights (element-subselected embeddings, scale/shift,
avg_num_neighbors) and leaves a usable model, and that load_foundations
does a shape-matched state-dict copy that skips readouts by default.
"""

import math

import numpy as np
import pytest
import torch
import torch.nn.functional
from e3nn import o3

from mace import data, modules, tools
from mace.tools import build_default_arg_parser, torch_geometric, torch_tools
from mace.tools.finetuning_utils import (
    load_foundations,
    load_foundations_elements,
    load_foundations_mdp,
)
from mace.tools.model_script_utils import configure_model


@pytest.fixture(scope="module", autouse=True)
def fixture_float64_default():
    """Build every model here in float64, whatever earlier tests left as default.

    Module-scoped so it is in place before the module-scoped models are built.
    """
    with torch_tools.default_dtype("float64"):
        yield


FOUNDATION_ZS = [1, 6, 8]
TARGET_ZS = [1, 8]
R_MAX = 5.0


def build_scale_shift_mace(
    zs,
    seed,
    r_max=R_MAX,
    scale=1.0,
    shift=0.0,
    avg_num_neighbors=None,
    atomic_energies=None,
    interaction="RealAgnosticResidualInteractionBlock",
    hidden_irreps="16x0e + 16x1o",
    keep_last_layer_irreps=False,
):
    torch.manual_seed(seed)
    table = tools.AtomicNumberTable(zs)
    model_config = dict(
        r_max=r_max,
        num_bessel=8,
        num_polynomial_cutoff=6,
        max_ell=3,
        interaction_cls=modules.interaction_classes[interaction],
        interaction_cls_first=modules.interaction_classes[interaction],
        num_interactions=2,
        num_elements=len(zs),
        hidden_irreps=o3.Irreps(hidden_irreps),
        MLP_irreps=o3.Irreps("16x0e"),
        gate=torch.nn.functional.silu,
        atomic_energies=np.zeros(len(zs))
        if atomic_energies is None
        else np.asarray(atomic_energies, dtype=float),
        # distinct per model by default, so the transfer is observable
        avg_num_neighbors=(
            avg_num_neighbors if avg_num_neighbors is not None else 3.0 + seed
        ),
        atomic_numbers=table.zs,
        correlation=3,
        radial_type="bessel",
        atomic_inter_scale=scale,
        atomic_inter_shift=shift,
        use_reduced_cg=False,
        keep_last_layer_irreps=keep_last_layer_irreps,
    )
    return modules.ScaleShiftMACE(**model_config), table


def water_batch(table, cutoff):
    positions = [[0.0, -2.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    return molecule_batch(table, cutoff, [8, 1, 1], positions)


def molecule_batch(table, cutoff, numbers, positions):
    config = data.Configuration(
        atomic_numbers=np.array(numbers),
        positions=np.array(positions, dtype=float),
        properties={"energy": -1.5, "forces": np.zeros((len(numbers), 3))},
        property_weights={"energy": 1.0, "forces": 1.0},
    )
    atomic_data = data.AtomicData.from_config(config, z_table=table, cutoff=cutoff)
    loader = torch_geometric.dataloader.DataLoader(
        dataset=[atomic_data], batch_size=1, shuffle=False, drop_last=False
    )
    return next(iter(loader))


@pytest.fixture(scope="module", name="loaded_pair")
def fixture_loaded_pair():
    """Foundation ([1,6,8]) + target ([1,8]) after load_foundations_elements."""
    foundation, _ = build_scale_shift_mace(FOUNDATION_ZS, seed=1, scale=0.5, shift=0.2)
    target, target_table = build_scale_shift_mace(TARGET_ZS, seed=2)
    target = load_foundations_elements(
        target,
        foundation,
        table=target_table,
        load_readout=True,
        use_shift=True,
        use_scale=True,
    )
    return foundation, target, target_table


def test_load_foundations_elements_node_embedding_rows(loaded_pair):
    foundation, target, _ = loaded_pair
    n_found = len(FOUNDATION_ZS)
    n_target = len(TARGET_ZS)
    fw = foundation.node_embedding.linear.weight.view(n_found, -1)
    tw = target.node_embedding.linear.weight.view(n_target, -1)
    # target zs [1, 8] map to foundation rows [0, 2] (foundation zs [1, 6, 8]),
    # rescaled by 1/sqrt(n_found / n_target)
    expected = fw[[0, 2], :] / math.sqrt(n_found / n_target)
    assert torch.allclose(tw, expected)
    # rows are genuinely element-selected: row for O differs from row for H
    assert not torch.allclose(tw[0], tw[1])


def test_load_foundations_elements_scale_shift_and_neighbors(loaded_pair):
    foundation, target, _ = loaded_pair
    assert torch.allclose(target.scale_shift.scale, foundation.scale_shift.scale)
    assert torch.allclose(target.scale_shift.shift, foundation.scale_shift.shift)
    for i in range(int(target.num_interactions)):
        assert (
            target.interactions[i].avg_num_neighbors
            == foundation.interactions[i].avg_num_neighbors
        )


def test_load_foundations_elements_hyperparams_coherent(loaded_pair):
    foundation, target, _ = loaded_pair
    assert float(target.r_max) == float(foundation.r_max)
    assert int(target.num_interactions) == int(foundation.num_interactions)
    # element tables stay those of the target subset
    assert target.atomic_numbers.tolist() == TARGET_ZS
    assert foundation.atomic_numbers.tolist() == FOUNDATION_ZS
    # shared-shape weights were copied verbatim
    assert torch.allclose(
        target.interactions[0].linear_up.weight,
        foundation.interactions[0].linear_up.weight,
    )
    assert torch.allclose(
        target.radial_embedding.bessel_fn.bessel_weights,
        foundation.radial_embedding.bessel_fn.bessel_weights,
    )


def test_load_foundations_elements_model_is_usable(loaded_pair):
    _, target, target_table = loaded_pair
    batch = water_batch(target_table, cutoff=R_MAX)
    out = target(batch.to_dict(), training=False, compute_force=True)
    assert out["energy"].shape == (1,)
    assert torch.isfinite(out["energy"]).all()
    assert out["forces"].shape == (3, 3)
    assert torch.isfinite(out["forces"]).all()


def test_load_foundations_elements_r_max_mismatch_raises():
    foundation, _ = build_scale_shift_mace(FOUNDATION_ZS, seed=1)
    target, target_table = build_scale_shift_mace(TARGET_ZS, seed=2, r_max=4.0)
    with pytest.raises(AssertionError):
        load_foundations_elements(target, foundation, table=target_table)


def test_load_foundations_copies_matching_shapes_and_skips_readouts():
    foundation, _ = build_scale_shift_mace(TARGET_ZS, seed=3)
    target, _ = build_scale_shift_mace(TARGET_ZS, seed=4)
    # models differ before loading
    assert not torch.allclose(
        target.node_embedding.linear.weight, foundation.node_embedding.linear.weight
    )
    readout_before = target.readouts[0].linear.weight.clone()
    target = load_foundations(target, foundation)  # include_readouts=False
    assert torch.allclose(
        target.node_embedding.linear.weight, foundation.node_embedding.linear.weight
    )
    assert torch.allclose(
        target.interactions[0].skip_tp.weight, foundation.interactions[0].skip_tp.weight
    )
    # readouts untouched by default
    assert torch.allclose(target.readouts[0].linear.weight, readout_before)
    assert not torch.allclose(
        target.readouts[0].linear.weight, foundation.readouts[0].linear.weight
    )


def test_load_foundations_include_readouts():
    foundation, _ = build_scale_shift_mace(TARGET_ZS, seed=5, avg_num_neighbors=3.0)
    target, target_table = build_scale_shift_mace(
        TARGET_ZS, seed=6, avg_num_neighbors=9.0
    )
    target = load_foundations(target, foundation, include_readouts=True)
    assert torch.allclose(
        target.readouts[0].linear.weight, foundation.readouts[0].linear.weight
    )
    for target_interaction, foundation_interaction in zip(
        target.interactions, foundation.interactions
    ):
        assert torch.equal(
            target_interaction.avg_num_neighbors,
            foundation_interaction.avg_num_neighbors,
        )
    # identical architecture + full copy => identical predictions
    batch = water_batch(target_table, cutoff=R_MAX)
    out_t = target(batch.to_dict(), training=False, compute_force=False)
    out_f = foundation(batch.to_dict(), training=False, compute_force=False)
    assert torch.allclose(out_t["energy"], out_f["energy"])


def test_avg_num_neighbors_is_checkpointed_and_cast():
    model, _ = build_scale_shift_mace(TARGET_ZS, seed=7, avg_num_neighbors=4.25)

    # Conversion utilities may copy this value from legacy models as a float.
    model.interactions[0].set_avg_num_neighbors(6.5)
    state_dict = model.state_dict()
    for index in range(int(model.num_interactions)):
        key = f"interactions.{index}.avg_num_neighbors"
        assert key in state_dict
        expected = 6.5 if index == 0 else 4.25
        assert state_dict[key].item() == pytest.approx(expected)

    model.float()
    for interaction in model.interactions:
        assert interaction.avg_num_neighbors.dtype == torch.float32


def test_legacy_state_dict_without_avg_num_neighbors_loads_strictly():
    source, _ = build_scale_shift_mace(TARGET_ZS, seed=8, avg_num_neighbors=3.0)
    legacy_state_dict = {
        key: value
        for key, value in source.state_dict().items()
        if not key.endswith("avg_num_neighbors")
    }
    target, _ = build_scale_shift_mace(TARGET_ZS, seed=9, avg_num_neighbors=7.0)

    incompatible = target.load_state_dict(legacy_state_dict, strict=True)

    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []
    for interaction in target.interactions:
        assert interaction.avg_num_neighbors.item() == pytest.approx(7.0)


# --- fine-tuning with joint embeddings (embedding_specs) -----------------------
#
# GenericJointEmbedding concatenates every spec's embedding in insertion order
# and feeds the result to project[0], so a spec's weight columns sit at the
# cumulative offset over ALL of that model's specs. The cases below pin down
# what load_foundations_elements must do when the two models' specs differ.


def spec_continuous(emb_dim):
    return {"type": "continuous", "per": "atom", "in_dim": 1, "emb_dim": emb_dim}


def build_mace_with_embeddings(zs, seed, embedding_specs, num_channels=16):
    torch.manual_seed(seed)
    table = tools.AtomicNumberTable(zs)
    model = modules.ScaleShiftMACE(
        r_max=R_MAX,
        num_bessel=8,
        num_polynomial_cutoff=6,
        max_ell=3,
        interaction_cls=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        interaction_cls_first=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        num_interactions=2,
        num_elements=len(zs),
        hidden_irreps=o3.Irreps(f"{num_channels}x0e + {num_channels}x1o"),
        MLP_irreps=o3.Irreps("16x0e"),
        gate=torch.nn.functional.silu,
        atomic_energies=np.zeros(len(zs), dtype=float),
        avg_num_neighbors=3.0,
        atomic_numbers=table.zs,
        correlation=3,
        radial_type="bessel",
        atomic_inter_scale=1.0,
        atomic_inter_shift=0.0,
        use_reduced_cg=False,
        embedding_specs=embedding_specs,
    )
    return model, table


def paint_head_columns(model, marker_per_spec):
    """Set each spec's block of project[0].weight to a distinct marker value."""
    start = 0
    weight = model.joint_embedding.project[0].weight.data
    for name, spec in model.joint_embedding.specs.items():
        dim = spec["emb_dim"]
        weight[:, start : start + dim] = marker_per_spec[name]
        start += dim


def head_columns_for(model, name):
    """The project[0] columns actually belonging to `name` in `model`."""
    start = 0
    for spec_name, spec in model.joint_embedding.specs.items():
        dim = spec["emb_dim"]
        if spec_name == name:
            return model.joint_embedding.project[0].weight.data[:, start : start + dim]
        start += dim
    raise KeyError(name)


def test_joint_embedding_head_columns_follow_the_model_layout():
    """A non-matching spec before a matching one must not shift the copy.

    The foundation supplies "shared"; the target's own "extra" sits before it,
    so "shared" lives at columns 8:12 of the target head, not 0:4.
    """
    shared = spec_continuous(4)
    foundation, _ = build_mace_with_embeddings(
        FOUNDATION_ZS, seed=1, embedding_specs={"dropped": spec_continuous(8), "shared": shared}
    )
    target, target_table = build_mace_with_embeddings(
        TARGET_ZS, seed=2, embedding_specs={"extra": spec_continuous(8), "shared": shared}
    )
    paint_head_columns(foundation, {"dropped": 1.0, "shared": 2.0})

    load_foundations_elements(
        target, foundation, table=target_table, load_readout=False
    )

    shared_cols = head_columns_for(target, "shared")
    assert torch.allclose(shared_cols, torch.full_like(shared_cols, 2.0)), (
        "the shared embedding's head columns did not receive the foundation's "
        "weights for that same embedding"
    )
    # the target-only embedding keeps its fresh init, never the foundation's
    extra_cols = head_columns_for(target, "extra")
    assert not torch.any(extra_cols == 1.0)
    assert not torch.any(extra_cols == 2.0)


def spec_categorical(emb_dim):
    return {"type": "categorical", "per": "graph", "num_classes": 5, "emb_dim": emb_dim}


@pytest.mark.parametrize(
    "spec_fn, foundation_extra, target_extra, copied",
    [
        (spec_continuous, {"num_hidden_layers": 3}, {"num_hidden_layers": 3}, True),
        # optional keys count with their defaults (foundations saved before
        # num_hidden_layers existed omit it)
        (spec_continuous, {}, {"num_hidden_layers": 1}, True),
        # the data key a feature is read from does not change its embedder
        (spec_continuous, {"key": "temp_dft"}, {"key": "temp"}, True),
        (spec_continuous, {"num_hidden_layers": 2}, {}, False),
        # MACE-OMOL spells out in_dim 1 and offset 0 on its categorical specs
        (spec_categorical, {"in_dim": 1, "offset": 0}, {}, True),
        (spec_categorical, {"offset": 2}, {}, False),
    ],
)
def test_joint_embedding_matching_spec_weights_are_copied(
    spec_fn, foundation_extra, target_extra, copied
):
    """Embedder parameters (all hidden layers) are copied for matching specs and re-initialised otherwise."""
    foundation, _ = build_mace_with_embeddings(
        FOUNDATION_ZS, seed=3, embedding_specs={"shared": {**spec_fn(4), **foundation_extra}, "dropped": spec_continuous(8)}
    )
    target, target_table = build_mace_with_embeddings(
        TARGET_ZS, seed=4, embedding_specs={"shared": {**spec_fn(4), **target_extra}, "extra": spec_continuous(8)}
    )
    paint_head_columns(foundation, {"dropped": 1.0, "shared": 2.0})
    foundation_shared = {
        name: param.detach().clone()
        for name, param in foundation.joint_embedding.embedders["shared"].named_parameters()
    }
    target_extra_before = {
        name: param.detach().clone()
        for name, param in target.joint_embedding.embedders["extra"].named_parameters()
    }

    load_foundations_elements(
        target, foundation, table=target_table, load_readout=False
    )

    target_shared = dict(target.joint_embedding.embedders["shared"].named_parameters())
    if copied:
        assert list(target_shared) == list(foundation_shared)
    for name, param in target_shared.items():
        same = name in foundation_shared and torch.equal(param.data, foundation_shared[name])
        assert same == copied, name
    shared_cols = head_columns_for(target, "shared")
    assert torch.all(shared_cols == 2.0) == copied
    # "extra" has no counterpart, so it is re-initialised rather than left alone
    for name, param in target.joint_embedding.embedders["extra"].named_parameters():
        assert not torch.allclose(param.data, target_extra_before[name])


def test_joint_embedding_survives_the_blanket_state_dict_copy():
    """The spec-by-spec head transfer must win over the shape-matched state-dict copy.

    Both heads here are [16, 12], so a copy applied after the transfer would
    overwrite the carefully sliced columns with the foundation's raw column order.
    """
    shared = spec_continuous(4)
    foundation, _ = build_mace_with_embeddings(
        FOUNDATION_ZS,
        seed=9,
        embedding_specs={"dropped": spec_continuous(8), "shared": shared},
    )
    target, target_table = build_mace_with_embeddings(
        TARGET_ZS,
        seed=10,
        embedding_specs={"extra": spec_continuous(8), "shared": shared},
    )
    assert (
        foundation.joint_embedding.project[0].weight.shape
        == target.joint_embedding.project[0].weight.shape
    ), "this test is only meaningful while the two heads have equal shapes"
    paint_head_columns(foundation, {"dropped": 1.0, "shared": 2.0})

    load_foundations_elements(
        target, foundation, table=target_table, load_readout=False
    )

    # "extra" has no counterpart in the foundation, so it must keep its own init
    # rather than inherit whatever sat in those column positions ("dropped").
    extra_cols = head_columns_for(target, "extra")
    assert not torch.any(extra_cols == 1.0)


def test_joint_embedding_foundation_without_embeddings_initialises():
    """A foundation with no joint embedding leaves the target freshly initialised."""
    foundation, _ = build_scale_shift_mace(FOUNDATION_ZS, seed=7)
    assert not hasattr(foundation, "joint_embedding")
    target, target_table = build_mace_with_embeddings(
        TARGET_ZS, seed=8, embedding_specs={"shared": spec_continuous(4)}
    )

    load_foundations_elements(
        target, foundation, table=target_table, load_readout=False
    )

    assert torch.all(torch.isfinite(target.joint_embedding.project[0].weight.data))


def test_target_atomic_energies_survive_a_same_shape_foundation():
    """The target keeps its own E0s when the foundation's have the same shape."""
    target_e0s = [[-13.6, -1029.0, -2042.0]]
    foundation, _ = build_scale_shift_mace(
        FOUNDATION_ZS, seed=11, atomic_energies=[[-1.0, -38.0, -75.0]]
    )
    target, table = build_scale_shift_mace(
        FOUNDATION_ZS, seed=12, atomic_energies=target_e0s
    )
    load_foundations_elements(target, foundation, table=table)
    assert target.atomic_energies_fn.atomic_energies.tolist() == target_e0s


@pytest.mark.parametrize(
    "use_scale,use_shift", [(False, False), (False, True), (True, False)]
)
def test_use_scale_and_use_shift_are_honoured(use_scale, use_shift):
    """use_scale=False and use_shift=False keep the target's own scale and shift."""
    foundation, _ = build_scale_shift_mace(
        FOUNDATION_ZS, seed=13, scale=2.5, shift=-0.75
    )
    target, table = build_scale_shift_mace(TARGET_ZS, seed=14, scale=1.25, shift=0.35)
    load_foundations_elements(
        target,
        foundation,
        table=table,
        use_scale=use_scale,
        use_shift=use_shift,
    )
    assert target.scale_shift.scale.item() == (2.5 if use_scale else 1.25)
    assert target.scale_shift.shift.item() == (-0.75 if use_shift else 0.35)


@pytest.mark.parametrize(
    "interaction,hidden_irreps,keep_last_layer_irreps",
    [
        ("RealAgnosticResidualInteractionBlock", "16x0e + 16x1o", False),
        ("RealAgnosticResidualNonLinearInteractionBlock", "16x0e + 16x1o", False),
        # an L=2 model has a contraction per output irrep up to L=2
        ("RealAgnosticResidualInteractionBlock", "16x0e + 16x1o + 16x2e", False),
        # the last layer keeps its L>0 irreps: more contractions, a wider skip_tp
        ("RealAgnosticResidualInteractionBlock", "16x0e + 16x1o", True),
    ],
)
def test_reordered_elements_predict_like_the_foundation(
    interaction, hidden_irreps, keep_last_layer_irreps
):
    """A foundation storing elements [8, 1, 6] loaded into a target over [1, 6, 8] predicts the same."""
    model_kwargs = dict(
        interaction=interaction,
        hidden_irreps=hidden_irreps,
        keep_last_layer_irreps=keep_last_layer_irreps,
    )
    foundation, foundation_table = build_scale_shift_mace(
        [8, 1, 6], seed=15, atomic_energies=[-75.0, -1.5, -38.0], **model_kwargs
    )
    target, table = build_scale_shift_mace(
        [1, 6, 8], seed=16, atomic_energies=[-1.5, -38.0, -75.0], **model_kwargs
    )
    if interaction == "RealAgnosticResidualNonLinearInteractionBlock":
        # distinct rows per element, so an unreordered copy changes the prediction
        with torch.no_grad():
            for idx, block in enumerate(foundation.interactions):
                rows = torch.tensor([[1.0], [-2.0], [3.5]]) * (idx + 1)
                block.source_embedding.weight.copy_(rows.repeat(1, 16).flatten())
                block.target_embedding.weight.copy_((-0.5 * rows).repeat(1, 16).flatten())

    load_foundations_elements(
        target, foundation, table=table, load_readout=True
    )

    assert target.atomic_numbers.tolist() == [1, 6, 8]
    # a shared skip_tp would let fine-tuning write into the foundation's weights
    assert (
        target.interactions[0].skip_tp.weight.data_ptr()
        != foundation.interactions[0].skip_tp.weight.data_ptr()
    )
    positions = [[0, 0, 0], [0, 1.21, 0], [0.94, -0.54, 0], [-0.94, -0.54, 0]]
    out_foundation, out_target = (
        model(
            molecule_batch(z_table, R_MAX, [6, 8, 1, 1], positions).to_dict(),
            compute_force=True,
        )
        for model, z_table in ((foundation, foundation_table), (target, table))
    )
    for key in ("energy", "forces"):
        torch.testing.assert_close(
            out_target[key], out_foundation[key], rtol=0, atol=1e-10
        )


class _ExtraBlock(torch.nn.Module):
    """An extension block with an element embedding, like PolarMACE's field blocks."""

    def __init__(self, num_species, num_channels):
        super().__init__()
        self.source_embedding = torch.nn.Module()
        self.source_embedding.weight = torch.nn.Parameter(
            torch.zeros(num_species * num_channels)
        )
        self.extra_scale = torch.nn.Parameter(torch.tensor(0.0))


def test_extra_block_embeddings_are_reordered_and_other_weights_copied():
    """An extension block's element embedding is reordered and its other weights copied."""
    foundation, _ = build_scale_shift_mace([8, 1, 6], seed=17)
    target, table = build_scale_shift_mace([1, 6, 8], seed=18)
    foundation.extra_maps = torch.nn.ModuleList([_ExtraBlock(3, 16)])
    target.extra_maps = torch.nn.ModuleList([_ExtraBlock(3, 16)])
    with torch.no_grad():
        rows = torch.tensor([[80.0], [10.0], [60.0]])  # one marker per element 8, 1, 6
        foundation.extra_maps[0].source_embedding.weight.copy_(rows.repeat(1, 16).flatten())
        foundation.extra_maps[0].extra_scale.fill_(4.25)

    load_foundations_elements(target, foundation, table=table)

    transferred = target.extra_maps[0].source_embedding.weight.view(3, 16)
    assert transferred[:, 0].tolist() == [10.0, 60.0, 80.0]
    assert target.extra_maps[0].extra_scale.item() == 4.25


def test_configure_model_with_foundation_elements_sorts_them_and_keeps_e0s():
    """--foundation_model_elements builds a sorted element table and keeps the requested E0s."""
    foundation, _ = build_scale_shift_mace(
        [8, 1, 6], seed=19, atomic_energies=[-75.0, -1.0, -38.0]
    )
    # E0s over the sorted elements [1, 6, 8], as run_train builds them
    atomic_energies = np.array([[-13.6, 0.0, -2042.0]])
    args = build_default_arg_parser().parse_args(
        [
            "--name=ft",
            "--train_file=unused.xyz",
            "--foundation_model_elements=True",
            "--default_dtype=float64",
        ]
    )
    args.compute_energy, args.compute_dipole = True, False
    args.compute_polarizability, args.compute_magforces = False, False
    args.mean, args.std = 0.0, 1.0  # so configure_model reads no training data

    model, _ = configure_model(
        args,
        train_loader=None,
        atomic_energies=atomic_energies,
        model_foundation=foundation,
        heads=["Default"],
        z_table=tools.AtomicNumberTable([1, 8]),
    )

    assert model.atomic_numbers.tolist() == [1, 6, 8]
    assert model.atomic_energies_fn.atomic_energies.tolist() == atomic_energies.tolist()


def _build_multihead_scale_shift_mace(heads, seed):
    torch.manual_seed(seed)
    table = tools.AtomicNumberTable(TARGET_ZS)
    model = modules.ScaleShiftMACE(
        r_max=R_MAX,
        num_bessel=8,
        num_polynomial_cutoff=6,
        max_ell=2,
        interaction_cls=modules.interaction_classes["RealAgnosticResidualInteractionBlock"],
        interaction_cls_first=modules.interaction_classes["RealAgnosticInteractionBlock"],
        num_interactions=2,
        num_elements=len(TARGET_ZS),
        hidden_irreps=o3.Irreps("8x0e + 8x1o"),
        MLP_irreps=o3.Irreps("8x0e"),
        gate=torch.nn.functional.silu,
        atomic_energies=np.zeros((len(heads), len(TARGET_ZS))),
        avg_num_neighbors=4.0,
        atomic_numbers=table.zs,
        correlation=2,
        atomic_inter_scale=[1.0 + i for i in range(len(heads))],
        atomic_inter_shift=[0.1 * i for i in range(len(heads))],
        heads=heads,
    )
    return model, table


@pytest.mark.parametrize(
    "foundation_heads,target_heads",
    [
        (["h1", "h2"], ["h1", "h2"]),
        (["Default"], ["h1", "h2"]),
    ],
)
def test_load_foundations_elements_multihead_readout_parity(
    foundation_heads, target_heads
):
    """Loading 1- or N-head foundations into matching/multi-head targets preserves shapes and energies."""
    foundation, table = _build_multihead_scale_shift_mace(foundation_heads, seed=31)
    target, _ = _build_multihead_scale_shift_mace(target_heads, seed=32)

    load_foundations_elements(
        target, foundation, table=table, load_readout=True, use_scale=True, use_shift=True
    )

    assert target.scale_shift.scale.shape == (len(target_heads),)
    batch = water_batch(table, cutoff=R_MAX)
    for head_idx in range(len(target_heads)):
        d_f = batch.to_dict()
        d_f["head"] = torch.tensor([0 if len(foundation_heads) == 1 else head_idx])
        d_t = batch.to_dict()
        d_t["head"] = torch.tensor([head_idx])
        torch.testing.assert_close(
            target(d_t, compute_force=True)["energy"],
            foundation(d_f, compute_force=True)["energy"],
            rtol=0,
            atol=1e-10,
        )


def test_load_foundations_elements_mismatched_multihead_readout_raises():
    """Mapping 2 foundation heads onto 1 target head raises when transferring head-indexed weights, but succeeds without."""
    foundation, table = _build_multihead_scale_shift_mace(["h1", "h2"], seed=33)
    target, _ = _build_multihead_scale_shift_mace(["Default"], seed=34)

    with pytest.raises(ValueError, match="Cannot map 2 foundation heads onto 1 target heads"):
        load_foundations_elements(target, foundation, table=table, load_readout=True)

    load_foundations_elements(
        target, foundation, table=table, load_readout=False, use_scale=False, use_shift=False
    )
    out = target(water_batch(table, cutoff=R_MAX).to_dict(), compute_force=False)
    assert torch.isfinite(out["energy"]).all()


@pytest.mark.parametrize(
    "load",
    [
        lambda target, foundation, table: load_foundations_elements(
            target, foundation, table=table, load_readout=True
        ),
        lambda target, foundation, table: load_foundations_mdp(
            target, foundation, table=table
        ),
    ],
    ids=["elements", "mdp"],
)
def test_load_foundations_att_residual_block(load):
    """RealAgnosticAttResidualInteractionBlock uses skip_linear instead of skip_tp."""
    foundation, _ = build_scale_shift_mace(
        FOUNDATION_ZS,
        seed=21,
        interaction="RealAgnosticAttResidualInteractionBlock",
    )
    target, target_table = build_scale_shift_mace(
        TARGET_ZS,
        seed=22,
        interaction="RealAgnosticAttResidualInteractionBlock",
    )

    load(target, foundation, target_table)

    for tgt_block, src_block in zip(target.interactions, foundation.interactions):
        torch.testing.assert_close(tgt_block.skip_linear.weight, src_block.skip_linear.weight)
        assert tgt_block.skip_linear.weight.data_ptr() != src_block.skip_linear.weight.data_ptr()
        torch.testing.assert_close(tgt_block.linear_down.weight, src_block.linear_down.weight)

    batch = water_batch(target_table, cutoff=R_MAX)
    out = target(batch.to_dict(), training=False, compute_force=True)
    assert out["energy"].shape == (1,)
    assert torch.isfinite(out["energy"]).all()
    assert out["forces"].shape == (3, 3)
    assert torch.isfinite(out["forces"]).all()
