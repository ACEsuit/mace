import types

import numpy as np
import pytest
import torch
from ase import build
from e3nn import o3

from mace import data as mace_data
from mace import modules
from mace.calculators.lammps_mliap_mace import LAMMPS_MLIAP_MACE, MACEEdgeForcesWrapper
from mace.modules import blocks
from mace.modules.blocks import (
    RealAgnosticDensityResidualInteractionBlock,
    RealAgnosticResidualNonLinearInteractionBlock,
)
from mace.tools import AtomicNumberTable, torch_geometric
from tests.integrations.lammps._harness import (
    StubMACE,
    lammps_style_cluster,
    model_batch,
    water_unit_cell,
)


class DummyMP(
    torch.autograd.Function
):  # pylint: disable=abstract-method,arguments-differ
    calls = 0
    last_shape = None

    @staticmethod
    def forward(_ctx, x, lammps_class):
        DummyMP.calls += 1
        DummyMP.last_shape = x.shape
        expected_total = lammps_class.expected_total
        assert x.shape[0] == expected_total
        n_real = lammps_class.n_real
        out = x.clone()
        if expected_total > n_real:
            out[n_real:] = 7.0
        return out


def _make_block_inputs(n_real, _n_ghost, node_feat_dim, node_attr_dim, num_edges):
    node_feats = torch.randn(n_real, node_feat_dim)
    node_attrs = torch.randn(n_real, node_attr_dim)
    edge_attrs = torch.randn(num_edges, 1)
    edge_feats = torch.randn(num_edges, 1)
    senders = torch.tensor([0, n_real + 0, 1], dtype=torch.int64)
    receivers = torch.tensor([1, 2, 3], dtype=torch.int64)
    edge_index = torch.stack([senders, receivers], dim=0)
    return node_attrs, node_feats, edge_attrs, edge_feats, edge_index


def _make_irreps(node_feat_dim, node_attr_dim):
    node_feats_irreps = o3.Irreps(f"{node_feat_dim}x0e")
    node_attrs_irreps = o3.Irreps(f"{node_attr_dim}x0e")
    edge_attrs_irreps = o3.Irreps("1x0e")
    edge_feats_irreps = o3.Irreps("1x0e")
    target_irreps = o3.Irreps(f"{node_feat_dim}x0e")
    hidden_irreps = o3.Irreps(f"{node_feat_dim}x0e")
    return (
        node_attrs_irreps,
        node_feats_irreps,
        edge_attrs_irreps,
        edge_feats_irreps,
        target_irreps,
        hidden_irreps,
    )


def test_mliap_exchange_residual_nonlinear(monkeypatch):
    monkeypatch.setattr(blocks, "LAMMPS_MP", DummyMP)
    DummyMP.calls = 0
    DummyMP.last_shape = None

    n_real, n_ghost = 4, 2
    node_feat_dim, node_attr_dim = 2, 2
    node_attrs, node_feats, edge_attrs, edge_feats, edge_index = _make_block_inputs(
        n_real, n_ghost, node_feat_dim, node_attr_dim, num_edges=3
    )

    irreps = _make_irreps(node_feat_dim, node_attr_dim)
    block = RealAgnosticResidualNonLinearInteractionBlock(
        *irreps,
        avg_num_neighbors=1.0,
    )

    lammps_class = types.SimpleNamespace(n_real=n_real, expected_total=n_real + n_ghost)
    out, sc = block(
        node_attrs=node_attrs,
        node_feats=node_feats,
        edge_attrs=edge_attrs,
        edge_feats=edge_feats,
        edge_index=edge_index,
        lammps_class=lammps_class,
        lammps_natoms=(n_real, n_ghost),
        first_layer=False,
    )

    assert DummyMP.calls == 1
    assert DummyMP.last_shape == (n_real + n_ghost, node_feat_dim + node_attr_dim)
    assert out.shape[0] == n_real
    assert sc.shape[0] == n_real


def test_mliap_exchange_density_residual(monkeypatch):
    monkeypatch.setattr(blocks, "LAMMPS_MP", DummyMP)
    DummyMP.calls = 0
    DummyMP.last_shape = None

    n_real, n_ghost = 4, 2
    node_feat_dim, node_attr_dim = 2, 2
    node_attrs, node_feats, edge_attrs, edge_feats, edge_index = _make_block_inputs(
        n_real, n_ghost, node_feat_dim, node_attr_dim, num_edges=3
    )

    irreps = _make_irreps(node_feat_dim, node_attr_dim)
    block = RealAgnosticDensityResidualInteractionBlock(
        *irreps,
        avg_num_neighbors=1.0,
    )

    lammps_class = types.SimpleNamespace(n_real=n_real, expected_total=n_real + n_ghost)
    out, sc = block(
        node_attrs=node_attrs,
        node_feats=node_feats,
        edge_attrs=edge_attrs,
        edge_feats=edge_feats,
        edge_index=edge_index,
        lammps_class=lammps_class,
        lammps_natoms=(n_real, n_ghost),
        first_layer=False,
    )

    assert DummyMP.calls == 1
    assert DummyMP.last_shape == (n_real + n_ghost, node_feat_dim)
    assert out.shape[0] == n_real
    assert sc.shape[0] == n_real


def _mliap_data(**attrs):
    """A stand-in for LAMMPS's MLIAPDataPy, with only the attributes named."""
    return types.SimpleNamespace(elems=torch.zeros(3, dtype=torch.int64), **attrs)


@pytest.mark.parametrize("num_interactions", [2, 3])
def test_multilayer_without_forward_exchange_is_actionable(num_interactions):
    # conda-forge's CPU LAMMPS builds with PKG_KOKKOS=OFF, so its MLIAPDataPy
    # has no forward_exchange and a >1-layer model used to die on a bare
    # AttributeError three frames deep in the second interaction block.
    unified = LAMMPS_MLIAP_MACE(StubMACE(num_interactions))
    data = _mliap_data()

    with pytest.raises(RuntimeError, match="PKG_KOKKOS"):
        unified._check_ghost_exchange_support(data)  # pylint: disable=protected-access


def test_single_layer_needs_no_forward_exchange():
    # One layer never leaves the local atoms, which is what makes a stock
    # non-KOKKOS build usable at all -- and what the real tier relies on.
    unified = LAMMPS_MLIAP_MACE(StubMACE(1))
    unified._check_ghost_exchange_support(
        _mliap_data()
    )  # pylint: disable=protected-access


def test_multilayer_with_forward_exchange_is_accepted():
    unified = LAMMPS_MLIAP_MACE(StubMACE(2))
    data = _mliap_data(forward_exchange=lambda *_: None)
    unified._check_ghost_exchange_support(data)  # pylint: disable=protected-access


def _build_embedding_model(
    model_cls,
    num_interactions: int = 2,
    heads=None,
    use_embedding_readout: bool = True,
):
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        table = AtomicNumberTable([1, 8])
        heads = ["Default"] if heads is None else heads
        specs = {
            "total_charge": {
                "type": "categorical",
                "per": "graph",
                "num_classes": 11,
                "emb_dim": 8,
                "offset": 5,
            },
            "total_spin": {
                "type": "categorical",
                "per": "graph",
                "num_classes": 11,
                "emb_dim": 8,
                "offset": 0,
            },
        }
        block = modules.interaction_classes["RealAgnosticResidualInteractionBlock"]
        torch.manual_seed(0)
        kwargs = {
            "r_max": 3.5,
            "num_bessel": 6,
            "num_polynomial_cutoff": 5,
            "max_ell": 2,
            "interaction_cls": block,
            "interaction_cls_first": block,
            "num_interactions": num_interactions,
            "num_elements": 2,
            "hidden_irreps": o3.Irreps("8x0e + 8x1o"),
            "MLP_irreps": o3.Irreps("8x0e"),
            "gate": torch.nn.functional.silu,
            "atomic_energies": np.full((len(heads), 2), [-3.0, -1.0]),
            "avg_num_neighbors": 3.0,
            "atomic_numbers": table.zs,
            "correlation": 2,
            "heads": heads,
            "embedding_specs": specs,
            "use_embedding_readout": use_embedding_readout,
        }
        if issubclass(model_cls, modules.ScaleShiftMACE):
            kwargs["atomic_inter_scale"] = np.ones(len(heads))
            kwargs["atomic_inter_shift"] = np.zeros(len(heads))
        return model_cls(**kwargs)
    finally:
        torch.set_default_dtype(prev_dtype)


@pytest.mark.parametrize(
    ("model_cls", "heads"),
    [
        (modules.ScaleShiftMACE, None),
        (modules.ScaleShiftMACE, ["h0", "h1"]),
        (modules.MACE, None),
    ],
)
def test_mliap_wrapper_handles_embedding_specs_isolated(model_cls, heads):
    """MACEEdgeForcesWrapper runs on models with graph-level embedding_specs (#1870)."""
    model = _build_embedding_model(model_cls, num_interactions=1, heads=heads)
    head_name = heads[-1] if heads else "Default"
    z_table = AtomicNumberTable([int(z) for z in model.atomic_numbers])
    atoms = build.molecule("H2O")
    ad = mace_data.AtomicData.from_config(
        mace_data.config_from_atoms(atoms),
        z_table=z_table,
        cutoff=float(model.r_max),
        heads=heads or ["Default"],
        head=head_name,
    )
    batch = torch_geometric.Batch.from_data_list([ad]).to_dict()
    batch = {
        k: v.to(torch.float64) if torch.is_tensor(v) and v.is_floating_point() else v
        for k, v in batch.items()
    }
    charge = torch.tensor([1.0], dtype=torch.float64)
    spin = torch.tensor([2.0], dtype=torch.float64)
    batch["total_charge"] = charge
    batch["total_spin"] = spin

    with torch.no_grad():
        ref_energy = model(batch, training=False, compute_force=False)["energy"][0]

    ei = batch["edge_index"]
    pos = batch["positions"].detach()
    wrapper = MACEEdgeForcesWrapper(
        model, total_charge=charge, total_spin=spin, head=head_name
    )
    total_energy, node_energy, pair_forces = wrapper(
        {
            "vectors": pos[ei[1]] - pos[ei[0]],
            "node_attrs": batch["node_attrs"],
            "edge_index": ei,
            "batch": torch.zeros(len(atoms), dtype=torch.long),
            "lammps_class": None,
            "natoms": (len(atoms), 0),
        }
    )
    assert torch.allclose(total_energy, ref_energy, atol=1e-10, rtol=1e-10)
    assert node_energy.shape == (len(atoms),)
    assert pair_forces.shape == (ei.shape[1], 3)


@pytest.mark.parametrize("use_embedding_readout", [False, True])
@pytest.mark.parametrize("num_interactions", [1, 2])
@pytest.mark.parametrize("heads", [None, ["h0", "h1"]])
def test_mliap_embedding_specs_with_ghosts_matches_periodic(
    monkeypatch, num_interactions, heads, use_embedding_readout
):
    """LAMMPS_MLIAP_MACE matches periodic energies and folded forces with embedding_specs and ghosts."""
    model = _build_embedding_model(
        modules.ScaleShiftMACE,
        num_interactions=num_interactions,
        heads=heads,
        use_embedding_readout=use_embedding_readout,
    )
    head_name = heads[-1] if heads else "Default"
    charge = torch.tensor([1.0], dtype=torch.float64)
    spin = torch.tensor([2.0], dtype=torch.float64)

    unit_atoms = water_unit_cell()
    head_idx = (heads or ["Default"]).index(head_name)
    unit_batch = model_batch(model, unit_atoms)
    unit_batch["head"] = torch.tensor([head_idx], dtype=torch.long)
    unit_batch["total_charge"] = charge
    unit_batch["total_spin"] = spin
    ref = model(unit_batch, training=False, compute_force=True)
    ref_energy = ref["energy"][0].detach()
    ref_forces = ref["forces"].detach()

    # Build a periodic cluster laid out like LAMMPS ML-IAP: [local..., ghost...]
    n_repeat = 5 if num_interactions == 2 else 3
    cluster_batch, local_or_ghost, image_of, _ = lammps_style_cluster(
        model, n_repeat=n_repeat
    )
    local_mask = local_or_ghost > 0.5
    perm = torch.cat(
        [
            torch.nonzero(local_mask, as_tuple=False).squeeze(-1),
            torch.nonzero(~local_mask, as_tuple=False).squeeze(-1),
        ]
    )
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(perm.numel())

    n_real = int(local_mask.sum().item())
    n_total = int(perm.numel())
    perm_image_of = image_of[perm.numpy()]
    perm_z = torch.argmax(cluster_batch["node_attrs"][perm], dim=-1).numpy()

    ei_perm = inv_perm[cluster_batch["edge_index"]]
    senders_all, receivers_all = ei_perm[0], ei_perm[1]
    local_edges = receivers_all < n_real
    pair_j = senders_all[local_edges]
    pair_i = receivers_all[local_edges]
    pos_perm = cluster_batch["positions"][perm].detach()
    rij = (pos_perm[pair_i] - pos_perm[pair_j]).numpy()

    class _PeriodicMP(
        torch.autograd.Function
    ):  # pylint: disable=abstract-method,arguments-differ
        @staticmethod
        def forward(_ctx, x, _lammps_class):
            out = x.clone()
            out[n_real:] = out[perm_image_of[n_real:]]
            return out

        @staticmethod
        def backward(_ctx, grad_out):
            grad_x = grad_out.clone()
            grad_x[n_real:] = 0
            src_idx = torch.as_tensor(
                perm_image_of[n_real:], dtype=torch.long, device=grad_out.device
            )
            grad_x.index_add_(0, src_idx, grad_out[n_real:])
            return grad_x, None

    monkeypatch.setattr(blocks, "LAMMPS_MP", _PeriodicMP)

    class _PeriodicMLIAPData:
        def __init__(self):
            self.nlocal = n_real
            self.ntotal = n_total
            self.npairs = int(local_edges.sum().item())
            self.elems = perm_z
            self.pair_i = pair_i.numpy()
            self.pair_j = pair_j.numpy()
            self.rij = rij
            self.eatoms_written = None
            self.energy = None
            self.forces_written = None

        def forward_exchange(self, *_):
            return None

        def _set_eatoms(self, val):
            self.eatoms_written = val.copy()

        eatoms = property(fget=None, fset=_set_eatoms)

        def update_pair_forces(self, fij):
            self.forces_written = fij.copy()

    mliap_data = _PeriodicMLIAPData()
    unified = LAMMPS_MLIAP_MACE(
        model, total_charge=charge, total_spin=spin, head=head_name
    )
    unified.compute_forces(mliap_data)

    assert mliap_data.energy == pytest.approx(ref_energy.item(), abs=1e-8)
    assert np.sum(mliap_data.eatoms_written) == pytest.approx(
        ref_energy.item(), abs=1e-8
    )

    folded_forces = torch.zeros_like(ref_forces)
    fij_t = torch.from_numpy(mliap_data.forces_written)
    pair_i_img = torch.as_tensor(perm_image_of[pair_i.numpy()], dtype=torch.long)
    pair_j_img = torch.as_tensor(perm_image_of[pair_j.numpy()], dtype=torch.long)
    folded_forces.index_add_(0, pair_i_img, -fij_t)
    folded_forces.index_add_(0, pair_j_img, fij_t)
    assert torch.allclose(
        folded_forces, ref_forces, atol=1e-8
    ), f"max |dF| = {(folded_forces - ref_forces).abs().max().item():.3e}"
