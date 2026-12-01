"""Tests for graph padding utilities and padded calculator inference."""

import numpy as np
import pytest
import torch
from ase import build

from mace.data import AtomicData
from mace.data.padding_tools import build_fake_padding_graph
from mace.tools import torch_geometric, utils


@pytest.fixture(scope="module")
def water_graph():
    water = build.molecule("H2O")
    water.cell = [6.0] * 3
    water.pbc = True
    z_table = utils.AtomicNumberTable([1, 8])
    from mace import data as mace_data

    keyspec = mace_data.KeySpecification(info_keys={}, arrays_keys={})
    config = mace_data.config_from_atoms(water, key_specification=keyspec)
    graph = AtomicData.from_config(config, z_table=z_table, cutoff=3.5)
    return graph


class TestBuildFakePaddingGraph:
    def test_basic_shape(self, water_graph):
        pad_atoms = 10
        pad_edges = 32
        fake = build_fake_padding_graph(water_graph, pad_atoms, pad_edges, r_max=3.5)
        assert fake["node_attrs"].shape[0] == pad_atoms
        assert fake["edge_index"].shape[1] == pad_edges
        assert fake["positions"].shape == (pad_atoms, 3)

    def test_edge_index_within_bounds(self, water_graph):
        pad_atoms = 5
        pad_edges = 20
        fake = build_fake_padding_graph(water_graph, pad_atoms, pad_edges, r_max=3.5)
        assert fake["edge_index"].max() < pad_atoms
        assert fake["edge_index"].min() >= 0

    def test_zero_edges(self, water_graph):
        fake = build_fake_padding_graph(
            water_graph, num_atoms=3, num_edges=0, r_max=3.5
        )
        assert fake["edge_index"].shape[1] == 0
        assert fake["node_attrs"].shape[0] == 3

    def test_raises_on_zero_atoms(self, water_graph):
        with pytest.raises(ValueError, match="at least one fake atom"):
            build_fake_padding_graph(water_graph, num_atoms=0, num_edges=10, r_max=3.5)

    def test_cell_scale(self, water_graph):
        r_max = 5.0
        fake = build_fake_padding_graph(
            water_graph, num_atoms=2, num_edges=4, r_max=r_max
        )
        expected_scale = max(r_max * 2.0, 1.0)
        assert torch.allclose(
            fake["cell"],
            torch.eye(3, dtype=fake["cell"].dtype) * expected_scale,
        )

    def test_pbc_disabled(self, water_graph):
        fake = build_fake_padding_graph(
            water_graph, num_atoms=2, num_edges=4, r_max=3.5
        )
        assert not fake["pbc"].any()

    def test_batch_collation(self, water_graph):
        """Padding graph can be batched with the real graph."""
        fake = build_fake_padding_graph(
            water_graph, num_atoms=5, num_edges=16, r_max=3.5
        )
        batch = torch_geometric.Batch.from_data_list([water_graph, fake])
        total_atoms = water_graph["node_attrs"].shape[0] + 5
        total_edges = water_graph["edge_index"].shape[1] + 16
        assert batch["node_attrs"].shape[0] == total_atoms
        assert batch["edge_index"].shape[1] == total_edges
        assert batch["batch"].shape[0] == total_atoms

    def test_node_attrs_first_species_set(self, water_graph):
        fake = build_fake_padding_graph(
            water_graph, num_atoms=4, num_edges=8, r_max=3.5
        )
        assert (fake["node_attrs"][:, 0] == 1.0).all()


class TestSliceRealOutputs:
    """Padding must be stripped from every per-atom key the calculator surfaces."""

    N_REAL = 4
    N_PAD = 9

    def _out(self):
        n = self.N_PAD
        return {
            "energy": torch.zeros(2),
            "forces": torch.zeros(n, 3),
            "node_energy": torch.zeros(n),
            "BEC": torch.zeros(n, 3, 3),
            "latent_alphas": torch.zeros(n),
            "latent_kappas": torch.zeros(n),
            "latent_charges": torch.zeros(n),
            "latent_dipoles": torch.zeros(n, 3),
            "latent_quads": torch.zeros(n, 3, 3),
        }

    @pytest.mark.parametrize(
        "key",
        [
            "forces",
            "node_energy",
            "BEC",
            "latent_alphas",
            "latent_kappas",
            "latent_charges",
            "latent_dipoles",
            "latent_quads",
        ],
    )
    def test_atom_level_keys_are_sliced(self, key):
        from mace.calculators.mace import MACECalculator

        sliced = MACECalculator._slice_real_outputs(self._out(), self.N_REAL)
        assert sliced[key].shape[0] == self.N_REAL

    def test_bec_forces_are_addable(self):
        """forces += forces_bec broadcasts only if BEC was sliced like forces."""
        from mace.calculators.mace import MACECalculator

        sliced = MACECalculator._slice_real_outputs(self._out(), self.N_REAL)
        forces = sliced["forces"].numpy()
        forces_bec = np.einsum(
            "nij,i->nj", sliced["BEC"].numpy(), np.array([0.1, 0.0, 0.0])
        )
        forces += forces_bec
        assert forces.shape == (self.N_REAL, 3)


def _make_torchsim_padding_harness():
    from e3nn import o3

    from mace import modules
    from mace.calculators.mace_torchsim import MaceTorchSimModel

    torch.manual_seed(0)
    raw_model = modules.ScaleShiftMACE(
        r_max=4.0,
        num_bessel=8,
        num_polynomial_cutoff=5,
        max_ell=2,
        interaction_cls=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        interaction_cls_first=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        num_interactions=2,
        num_elements=2,
        hidden_irreps=o3.Irreps("8x0e + 8x1o"),
        MLP_irreps=o3.Irreps("8x0e"),
        atomic_energies=torch.tensor([-0.5, -1.3], dtype=torch.float64),
        avg_num_neighbors=3.0,
        atomic_numbers=[1, 8],
        correlation=2,
        gate=torch.nn.functional.silu,
        atomic_inter_scale=1.0,
        atomic_inter_shift=0.0,
    ).to(dtype=torch.float64)

    wrapper = object.__new__(MaceTorchSimModel)
    torch.nn.Module.__init__(wrapper)
    wrapper.model = raw_model.eval()
    wrapper._device = torch.device("cpu")
    wrapper._dtype = torch.float64
    wrapper.r_max = 4.0
    wrapper._n_elements = 2
    wrapper._head_index = 0
    wrapper._atom_budget = 0
    wrapper._edge_budget = 0
    wrapper._system_budget = 0
    wrapper._budgets_ready = False
    return wrapper, raw_model


class TestTorchSimPaddedBuffers:
    """Invariants of MaceTorchSimModel._ensure_budgets and _fill_padded_data."""

    def test_batched_pbc_pads_tail_with_false_and_matches_unpadded_stress(self):
        from mace.tools.torch_tools import default_dtype

        with default_dtype(torch.float64):
            wrapper, model = _make_torchsim_padding_harness()
            pos = torch.tensor(
                [
                    [0.0, 0.0, 0.0],
                    [1.1, 0.2, 0.0],
                    [0.0, 0.0, 0.0],
                    [1.3, -0.1, 0.0],
                ],
                requires_grad=True,
            )
            data_dict = {
                "ptr": torch.tensor([0, 2, 4], dtype=torch.long),
                "node_attrs": torch.tensor(
                    [[0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
                ),
                "batch": torch.tensor([0, 0, 1, 1], dtype=torch.long),
                "head": torch.zeros(2, dtype=torch.long),
                "pbc": torch.tensor([[True, True, True], [False, False, False]]),
                "cell": torch.stack([torch.eye(3) * 8.0, torch.zeros(3, 3)]),
                "positions": pos,
                "edge_index": torch.tensor(
                    [[0, 1, 2, 3], [1, 0, 3, 2]], dtype=torch.long
                ),
                "unit_shifts": torch.zeros((4, 3)),
                "shifts": torch.zeros((4, 3)),
            }
            ref = model(
                dict(data_dict), compute_force=True, compute_stress=True, training=True
            )

            pos_pad = pos.detach().clone().requires_grad_(True)
            wrapper._ensure_budgets(4, 4, 2)
            padded = wrapper._fill_padded_data(
                {**data_dict, "positions": pos_pad}, 4, 4, 2
            )

            assert padded["pbc"].shape == (wrapper._system_budget, 3)
            assert torch.equal(padded["pbc"][:2], data_dict["pbc"])
            assert not padded["pbc"][2:].any()

            out = model(padded, compute_force=True, compute_stress=True, training=True)
            torch.testing.assert_close(
                out["energy"][:2], ref["energy"], atol=1e-12, rtol=0
            )
            torch.testing.assert_close(
                out["forces"][:4], ref["forces"], atol=1e-12, rtol=0
            )
            torch.testing.assert_close(
                out["stress"][:2], ref["stress"], atol=1e-12, rtol=0
            )
            assert torch.equal(out["stress"][1], torch.zeros(3, 3))

            # 1D shared pbc (shape [3]) also expands across real systems only.
            padded_1d = wrapper._fill_padded_data(
                {**data_dict, "pbc": torch.tensor([True, False, True])}, 4, 4, 2
            )
            assert torch.equal(
                padded_1d["pbc"][:2],
                torch.tensor([[True, False, True], [True, False, True]]),
            )
            assert not padded_1d["pbc"][2:].any()

    def test_shrinking_edge_atoms_and_systems_reset_padding_tails(self):
        from mace.tools.torch_tools import default_dtype

        with default_dtype(torch.float64):
            wrapper, model = _make_torchsim_padding_harness()
            # Step 1: 4 atoms, 6 intra-cell edges (shifts=0), 2 zero-cell systems.
            step1 = {
                "ptr": torch.tensor([0, 2, 4], dtype=torch.long),
                "node_attrs": torch.tensor([[0.0, 1.0]] * 4),
                "batch": torch.tensor([0, 0, 1, 1], dtype=torch.long),
                "head": torch.zeros(2, dtype=torch.long),
                "pbc": torch.zeros((2, 3), dtype=torch.bool),
                "cell": torch.zeros((2, 3, 3)),
                "positions": torch.tensor(
                    [
                        [0.0, 0.0, 0.0],
                        [1.0, 0.0, 0.0],
                        [0.0, 1.1, 0.0],
                        [1.0, 1.1, 0.0],
                    ],
                    requires_grad=True,
                ),
                "edge_index": torch.tensor(
                    [[0, 1, 0, 2, 2, 3], [1, 0, 2, 0, 3, 2]], dtype=torch.long
                ),
                "unit_shifts": torch.zeros((6, 3)),
                "shifts": torch.zeros((6, 3)),
            }
            wrapper._ensure_budgets(4, 6, 2)
            _ = model(
                wrapper._fill_padded_data(step1, 4, 6, 2),
                compute_force=True,
                compute_stress=True,
                training=True,
            )

            # Step 2: shrink to 3 atoms, 2 edges, 1 periodic system without reallocating.
            pos2 = torch.tensor(
                [[0.0, 0.0, 0.0], [1.05, 0.0, 0.0], [0.0, 2.5, 0.0]],
                requires_grad=True,
            )
            step2 = {
                "ptr": torch.tensor([0, 3], dtype=torch.long),
                "node_attrs": torch.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 0.0]]),
                "batch": torch.zeros(3, dtype=torch.long),
                "head": torch.zeros(1, dtype=torch.long),
                "pbc": torch.ones((1, 3), dtype=torch.bool),
                "cell": torch.eye(3).unsqueeze(0) * 10.0,
                "positions": pos2,
                "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
                "unit_shifts": torch.zeros((2, 3)),
                "shifts": torch.zeros((2, 3)),
            }
            ref = model(
                dict(step2), compute_force=True, compute_stress=True, training=True
            )

            pos2_pad = pos2.detach().clone().requires_grad_(True)
            wrapper._ensure_budgets(3, 2, 1)
            padded2 = wrapper._fill_padded_data(
                {**step2, "positions": pos2_pad}, 3, 2, 1
            )

            expected_scale = wrapper.r_max * 2.0
            assert torch.all(padded2["shifts"][2:, 0] == expected_scale)
            assert torch.all(padded2["shifts"][2:, 1:] == 0.0)
            assert torch.all(padded2["unit_shifts"][2:, 0] == 1.0)
            assert torch.all(padded2["unit_shifts"][2:, 1:] == 0.0)
            assert torch.all(padded2["node_attrs"][3:, 0] == 1.0)
            assert torch.all(padded2["node_attrs"][3:, 1:] == 0.0)
            assert torch.allclose(
                padded2["cell"][1:],
                torch.eye(3).unsqueeze(0) * expected_scale,
            )

            out2 = model(
                padded2, compute_force=True, compute_stress=True, training=True
            )
            assert torch.isfinite(out2["energy"]).all()
            assert torch.isfinite(out2["forces"]).all()
            assert torch.isfinite(out2["stress"]).all()
            torch.testing.assert_close(
                out2["energy"][:1], ref["energy"], atol=1e-12, rtol=0
            )
            torch.testing.assert_close(
                out2["forces"][:3], ref["forces"], atol=1e-12, rtol=0
            )
            torch.testing.assert_close(
                out2["stress"][:1], ref["stress"], atol=1e-12, rtol=0
            )

    def test_budget_boundary_always_reserves_dummy_atom_and_system(self):
        from mace.tools.torch_tools import default_dtype

        with default_dtype(torch.float64):
            wrapper, model = _make_torchsim_padding_harness()
            wrapper._ensure_budgets(64, 20, 1)
            first_atom_budget = wrapper._atom_budget
            first_sys_budget = wrapper._system_budget
            assert first_atom_budget == 128
            assert first_sys_budget == 64

            # Hitting the exact previous budgets (128 atoms, 64 systems) must still
            # leave at least one dummy atom and one dummy system.
            wrapper._ensure_budgets(128, 10, 64)
            assert wrapper._atom_budget > 128
            assert wrapper._system_budget > 64

            pos = (
                torch.arange(128 * 3, dtype=torch.float64).reshape(128, 3) * 3.0
            ).requires_grad_(True)
            batch_idx = torch.arange(64, dtype=torch.long).repeat_interleave(2)
            step = {
                "ptr": torch.arange(0, 129, 2, dtype=torch.long),
                "node_attrs": torch.tensor([[0.0, 1.0], [1.0, 0.0]] * 64),
                "batch": batch_idx,
                "head": torch.zeros(64, dtype=torch.long),
                "pbc": torch.ones((64, 3), dtype=torch.bool),
                "cell": torch.eye(3).unsqueeze(0).repeat(64, 1, 1) * 30.0,
                "positions": pos,
                "edge_index": torch.stack(
                    [torch.arange(0, 20, 2), torch.arange(1, 20, 2)]
                ),
                "unit_shifts": torch.zeros((10, 3)),
                "shifts": torch.zeros((10, 3)),
            }
            ref = model(
                dict(step), compute_force=True, compute_stress=True, training=True
            )

            pos_pad = pos.detach().clone().requires_grad_(True)
            padded = wrapper._fill_padded_data(
                {**step, "positions": pos_pad}, 128, 10, 64
            )
            out = model(padded, compute_force=True, compute_stress=True, training=True)
            torch.testing.assert_close(
                out["energy"][:64], ref["energy"], atol=1e-12, rtol=0
            )
            torch.testing.assert_close(
                out["forces"][:128], ref["forces"], atol=1e-12, rtol=0
            )
            torch.testing.assert_close(
                out["stress"][:64], ref["stress"], atol=1e-12, rtol=0
            )
