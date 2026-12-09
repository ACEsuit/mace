"""Tests for graph padding utilities and padded calculator inference."""

import numpy as np
import pytest
import torch
from ase import build

from mace.data import AtomicData, KeySpecification, config_from_atoms
from mace.data.padding_tools import ATOM_LEVEL_INPUTS, build_fake_padding_graph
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
            water_graph, num_atoms=3, num_edges=4, r_max=r_max
        )
        expected_scale = max(r_max * 2.0, 1.0)
        assert torch.allclose(
            fake["cell"],
            torch.eye(3, dtype=fake["cell"].dtype) * expected_scale,
        )
        # Fake atoms at one point made a long-range real-space sum 0/0
        assert torch.pdist(fake["positions"]).min() >= expected_scale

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

    @pytest.mark.parametrize("formula", ["H2O", "H"])
    def test_graph_level_keys_keep_their_shape(self, formula):
        """Per-graph inputs stay per graph when their length equals the atom count (rcell for 3 atoms, external_field for 1); named per-atom extras get a row per fake atom."""
        atoms = build.molecule(formula)
        atoms.info["external_field"] = np.array([0.1, -0.2, 0.3])
        atoms.info["field"] = np.arange(len(atoms), dtype=float)
        atoms.new_array("site", np.ones(len(atoms)))
        keyspec = KeySpecification(
            info_keys={"external_field": "external_field", "field": "field"},
            arrays_keys={"site": "site"},
        )
        config = config_from_atoms(atoms, key_specification=keyspec)
        graph = AtomicData.from_config(
            config, z_table=utils.AtomicNumberTable([1, 8]), cutoff=3.5
        )
        fake = build_fake_padding_graph(
            graph, num_atoms=5, num_edges=3, r_max=3.5, atom_level_keys=["site"]
        )
        for key in ("rcell", "external_field", "field"):
            assert fake[key].shape == graph[key].shape
        torch.testing.assert_close(fake["external_field"], graph["external_field"])
        assert fake["site"].shape[0] == 5

    def test_atom_level_inputs_are_atomic_datas_per_atom_fields(self):
        """A per-atom AtomicData field missing from ATOM_LEVEL_INPUTS would keep the real graph's rows in the padding graph."""
        methane = build.molecule("CH4")  # 5 atoms: no per-graph field has 5 rows
        config = config_from_atoms(methane, key_specification=KeySpecification())
        graph = AtomicData.from_config(
            config, z_table=utils.AtomicNumberTable([1, 6]), cutoff=3.5
        )
        per_atom = {
            key
            for key, value in graph.to_dict().items()
            if torch.is_tensor(value) and value.dim() > 0 and value.shape[0] == 5
        }
        assert per_atom == ATOM_LEVEL_INPUTS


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
