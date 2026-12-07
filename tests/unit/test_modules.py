import numpy as np
import pytest
import torch
import torch.nn.functional
from e3nn import o3

from mace.data import AtomicData, Configuration
from mace.modules import (
    AtomicEnergiesBlock,
    BesselBasis,
    PolynomialCutoff,
    SymmetricContraction,
    WeightedEnergyForcesLoss,
    WeightedHuberEnergyForcesStressLoss,
    compute_mean_rms_energy_forces,
    compute_statistics,
)
from mace.modules.embeddings import GenericJointEmbedding
from mace.modules.symmetric_contraction import Contraction
from mace.tools import AtomicNumberTable, scatter, to_numpy, torch_geometric
from mace.tools.scripts_utils import dict_to_array


@pytest.fixture(name="config")
def _config():
    return Configuration(
        atomic_numbers=np.array([8, 1, 1]),
        positions=np.array(
            [
                [0.0, -2.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        ),
        properties={
            "forces": np.array(
                [
                    [0.0, -1.3, 0.0],
                    [1.0, 0.2, 0.0],
                    [0.0, 1.1, 0.3],
                ]
            ),
            "energy": -1.5,
            "stress": np.array([1.0, 0.0, 0.5, 0.0, -1.0, 0.0]),
        },
        property_weights={
            "forces": 1.0,
            "energy": 1.0,
            "stress": 1.0,
        },
    )


@pytest.fixture(name="table")
def _table():
    return AtomicNumberTable([1, 8])


@pytest.fixture(name="config1")
def _config1():
    return Configuration(
        atomic_numbers=np.array([8, 1, 1]),
        positions=np.array(
            [
                [0.0, -2.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        ),
        properties={
            "forces": np.array(
                [
                    [0.0, -1.3, 0.0],
                    [1.0, 0.2, 0.0],
                    [0.0, 1.1, 0.3],
                ]
            ),
            "energy": -1.5,
        },
        property_weights={
            "forces": 1.0,
            "energy": 1.0,
        },
        head="DFT",
    )


@pytest.fixture(name="config2")
def _config2():
    return Configuration(
        atomic_numbers=np.array([8, 1, 1]),
        positions=np.array(
            [
                [0.1, -1.9, 0.1],
                [1.1, 0.1, 0.1],
                [0.1, 1.1, 0.1],
            ]
        ),
        properties={
            "forces": np.array(
                [
                    [0.1, -1.2, 0.1],
                    [1.1, 0.3, 0.1],
                    [0.1, 1.2, 0.4],
                ]
            ),
            "energy": -1.4,
        },
        property_weights={
            "forces": 1.0,
            "energy": 1.0,
        },
        head="MP2",
    )


@pytest.fixture(name="atomic_data")
def _atomic_data(config1, config2, table):
    atomic_data1 = AtomicData.from_config(
        config1, z_table=table, cutoff=3.0, heads=["DFT", "MP2"]
    )
    atomic_data2 = AtomicData.from_config(
        config2, z_table=table, cutoff=3.0, heads=["DFT", "MP2"]
    )
    return [atomic_data1, atomic_data2]


@pytest.fixture(name="data_loader")
def _data_loader(atomic_data):
    return torch_geometric.dataloader.DataLoader(
        dataset=atomic_data,
        batch_size=2,
        shuffle=False,
        drop_last=False,
    )


@pytest.fixture(name="atomic_energies")
def _atomic_energies():
    atomic_energies_dict = {
        "DFT": np.array([0.0, 0.0]),
        "MP2": np.array([0.1, 0.1]),
    }
    return dict_to_array(atomic_energies_dict, ["DFT", "MP2"])


@pytest.fixture(autouse=True)
def _set_torch_default_dtype():
    torch.set_default_dtype(torch.float64)


def test_weighted_loss(config, table):
    loss1 = WeightedEnergyForcesLoss(energy_weight=1, forces_weight=10)
    loss2 = WeightedHuberEnergyForcesStressLoss(energy_weight=1, forces_weight=10)
    data = AtomicData.from_config(config, z_table=table, cutoff=3.0)
    data_loader = torch_geometric.dataloader.DataLoader(
        dataset=[data, data],
        batch_size=2,
        shuffle=True,
        drop_last=False,
    )
    batch = next(iter(data_loader))
    pred = {
        "energy": batch.energy,
        "forces": batch.forces,
        "stress": batch.stress,
    }
    out1 = loss1(batch, pred)
    assert out1 == 0.0
    out2 = loss2(batch, pred)
    assert out2 == 0.0


def test_symmetric_contraction():
    operation = SymmetricContraction(
        irreps_in=o3.Irreps("16x0e + 16x1o + 16x2e"),
        irreps_out=o3.Irreps("16x0e + 16x1o"),
        correlation=3,
        num_elements=2,
    )
    torch.manual_seed(123)
    features = torch.randn(30, 16, 9)
    one_hots = torch.nn.functional.one_hot(torch.arange(0, 30) % 2).to(
        torch.get_default_dtype()
    )
    out = operation(features, one_hots)
    assert out.shape == (30, 64)
    assert operation.contractions[0].weights_max.shape == (2, 11, 16)


def test_symmetric_contraction_zeroes_the_unreachable_correlation_order():
    """The zeroed weight slot must be the one forward() pairs with the empty U.

    path_weight is built ascending (index i is correlation order nu = i + 1) but
    self.weights is built descending, so the flag has to be remapped. Getting it
    wrong zeroes a valid correlation order and leaves the dead one trainable,
    which changes trained numbers without any error. Reachable whenever
    hidden_irreps asks for an l that nu = 1 cannot produce, e.g. max_ell=1 with
    max_L=2, which is what irreps_in/irrep_out model here.
    """
    contraction = Contraction(
        irreps_in=o3.Irreps("4x0e + 4x1o"),
        irrep_out=o3.Irreps("2e"),
        correlation=3,
        num_elements=2,
    )
    buffers = dict(contraction.named_buffers())
    # nu = 1 cannot reach 2e from {0e, 1o}, so only that order is empty
    assert torch.all(buffers["U_matrix_1"] == 0)
    assert not torch.all(buffers["U_matrix_2"] == 0)
    assert not torch.all(buffers["U_matrix_3"] == 0)

    for i, weight in enumerate(contraction.weights):
        nu = contraction.correlation - i - 1  # the pairing forward() uses
        assert bool(torch.all(weight == 0)) == (nu == 1), (
            f"weights[{i}] pairs with nu={nu}: expected "
            f"{'zeroed' if nu == 1 else 'trainable'}"
        )
        assert weight.requires_grad == (nu != 1)
        assert bool(buffers[f"weights_{i}_zeroed"]) == (nu == 1)


def test_bessel_basis():
    d = torch.linspace(start=0.5, end=5.5, steps=10)
    bessel_basis = BesselBasis(r_max=6.0, num_basis=5)
    output = bessel_basis(d.unsqueeze(-1))
    assert output.shape == (10, 5)


def test_polynomial_cutoff():
    d = torch.linspace(start=0.5, end=5.5, steps=10)
    cutoff_fn = PolynomialCutoff(r_max=5.0)
    output = cutoff_fn(d)
    assert output.shape == (10,)


def test_atomic_energies(config, table):
    energies_block = AtomicEnergiesBlock(atomic_energies=np.array([1.0, 3.0]))
    data = AtomicData.from_config(config, z_table=table, cutoff=3.0)
    data_loader = torch_geometric.dataloader.DataLoader(
        dataset=[data, data],
        batch_size=2,
        shuffle=True,
        drop_last=False,
    )
    batch = next(iter(data_loader))
    energies = energies_block(batch.node_attrs).squeeze(-1)
    out = scatter.scatter_sum(src=energies, index=batch.batch, dim=-1, reduce="sum")
    out = to_numpy(out)
    assert np.allclose(out, np.array([5.0, 5.0]))


def test_atomic_energies_multireference(config, table):
    energies_block = AtomicEnergiesBlock(
        atomic_energies=np.array([[1.0, 3.0], [2.0, 4.0]])
    )
    config.head = "MP2"
    data = AtomicData.from_config(
        config, z_table=table, cutoff=3.0, heads=["DFT", "MP2"]
    )
    data_loader = torch_geometric.dataloader.DataLoader(
        dataset=[data, data],
        batch_size=2,
        shuffle=True,
        drop_last=False,
    )
    batch = next(iter(data_loader))
    num_atoms_arange = torch.arange(batch["positions"].shape[0])
    node_heads = (
        batch["head"][batch["batch"]]
        if "head" in batch
        else torch.zeros_like(batch["batch"])
    )
    energies = energies_block(batch.node_attrs).squeeze(-1)
    energies = energies[num_atoms_arange, node_heads]
    out = scatter.scatter_sum(src=energies, index=batch.batch, dim=-1, reduce="sum")
    out = to_numpy(out)
    assert np.allclose(out, np.array([8.0, 8.0]))


def test_compute_mean_rms_energy_forces_multi_head(data_loader, atomic_energies):
    mean, rms = compute_mean_rms_energy_forces(data_loader, atomic_energies)
    assert isinstance(mean, np.ndarray)
    assert isinstance(rms, np.ndarray)
    assert mean.shape == (2,)
    assert rms.shape == (2,)
    assert np.all(rms >= 0)
    assert rms[0] != rms[1]


def test_compute_statistics(data_loader, atomic_energies):
    avg_num_neighbors, mean, std = compute_statistics(data_loader, atomic_energies)
    assert isinstance(avg_num_neighbors, float)
    assert isinstance(mean, np.ndarray)
    assert isinstance(std, np.ndarray)
    assert mean.shape == (2,)
    assert std.shape == (2,)
    assert avg_num_neighbors > 0
    assert np.all(mean != 0)
    assert np.all(std > 0)
    assert mean[0] != mean[1]
    assert std[0] != std[1]


def continuous_spec(per, in_dim=2, **extra):
    return {"type": "continuous", "per": per, "in_dim": in_dim, "emb_dim": 4, **extra}


@pytest.mark.parametrize("per", ["atom", "graph"])
@pytest.mark.parametrize("num_hidden_layers", [0, 1, 3])
def test_generic_joint_embedding_depth(per, num_hidden_layers):
    """Each continuous feature gets its own depth; output shape holds and every weight gets a gradient."""
    specs = {
        "deep": continuous_spec(per, num_hidden_layers=num_hidden_layers),
        "default": continuous_spec(per),
        "charge": {"type": "categorical", "per": "graph", "num_classes": 3, "emb_dim": 2},
    }
    embedding = GenericJointEmbedding(base_dim=8, embedding_specs=specs)
    linear_counts = {
        name: sum(isinstance(layer, torch.nn.Linear) for layer in embedder)
        for name, embedder in embedding.embedders.items()
        if name != "charge"
    }
    assert linear_counts == {"deep": num_hidden_layers + 1, "default": 2}

    batch = torch.tensor([0, 0, 0, 1, 1])
    feature_shape = (len(batch) if per == "atom" else 2, 2)
    features = {
        "deep": torch.randn(feature_shape),
        "default": torch.randn(feature_shape),
        "charge": torch.tensor([0.0, 2.0]),
    }
    out = embedding(batch, features, num_graphs=2)
    assert out.shape == (len(batch), 8)
    out.square().sum().backward()
    for name, param in embedding.named_parameters():
        assert param.grad is not None and param.grad.abs().sum() > 0, name


def test_generic_joint_embedding_default_layout_unchanged():
    """Without num_hidden_layers the embedder is the original Linear-SiLU-Linear, weights included."""
    torch.manual_seed(0)
    embedding = GenericJointEmbedding(
        base_dim=8, embedding_specs={"temp": continuous_spec("graph", in_dim=1)}
    )
    torch.manual_seed(0)
    original = torch.nn.Sequential(
        torch.nn.Linear(1, 4), torch.nn.SiLU(), torch.nn.Linear(4, 4)
    )
    state = embedding.embedders["temp"].state_dict()
    original_state = original.state_dict()
    assert list(state) == ["0.weight", "0.bias", "2.weight", "2.bias"]
    assert list(state) == list(original_state)
    for key, tensor in original_state.items():
        assert torch.equal(state[key], tensor), key


CATEGORICAL_SPEC = {"type": "categorical", "per": "graph", "num_classes": 3, "emb_dim": 2}


@pytest.mark.parametrize(
    "spec, match",
    [
        (continuous_spec("graph", num_hidden_layers=-1), "num_hidden_layers .* >= 0, got -1"),
        (continuous_spec("graph", num_hidden_layers=2.0), "num_hidden_layers .* >= 0, got 2.0"),
        (continuous_spec("graph", num_hidden_layers="2"), "num_hidden_layers .* >= 0, got '2'"),
        (continuous_spec("graph", num_hidden_layers=True), "num_hidden_layers .* >= 0, got True"),
        (continuous_spec("graph", num_hidden_layers=None), "num_hidden_layers .* >= 0, got None"),
        (continuous_spec("graph", in_dim=0), "in_dim .* >= 1, got 0"),
        (continuous_spec("graph", emb_dim=0), "emb_dim .* >= 1, got 0"),
        (continuous_spec("bond"), "per of feature feature must be atom or graph"),
        (continuous_spec("graph", num_hidden_layer=2), r"\['num_hidden_layer'\] do not apply to continuous"),
        (continuous_spec("graph", offset=1), r"\['offset'\] do not apply to continuous"),
        ({**CATEGORICAL_SPEC, "num_hidden_layers": 2}, r"\['num_hidden_layers'\] do not apply to categorical"),
        ({**CATEGORICAL_SPEC, "in_dim": 2}, "categorical feature feature takes in_dim 1"),
        ({**CATEGORICAL_SPEC, "num_classes": 0}, "num_classes .* >= 1, got 0"),
        ({"type": "continuous", "per": "atom", "emb_dim": 4}, r"missing \['in_dim'\]"),
        ({"type": "ordinal", "per": "atom"}, "Unknown type 'ordinal'"),
        (continuous_spec("graph", use_bias="false"), "use_bias .* must be a bool or 0/1, got 'false'"),
        (continuous_spec("graph", use_bias=2), "use_bias .* must be a bool or 0/1, got 2"),
        ({**CATEGORICAL_SPEC, "offset": 1.5}, "offset .* must be an integer, got 1.5"),
        ({**CATEGORICAL_SPEC, "offset": "1"}, "offset .* must be an integer, got '1'"),
        ({**CATEGORICAL_SPEC, "offset": True}, "offset .* must be an integer, got True"),
        ({**CATEGORICAL_SPEC, "key": 3}, "key .* must be a string, got 3"),
    ],
)
def test_generic_joint_embedding_rejects_bad_specs(spec, match):
    """Invalid, missing or misplaced spec keys fail at construction."""
    with pytest.raises(ValueError, match=match):
        GenericJointEmbedding(base_dim=8, embedding_specs={"feature": spec})


@pytest.mark.parametrize(
    "spec",
    [
        continuous_spec("graph", use_bias=0, num_hidden_layers=np.int64(2)),
        continuous_spec("atom", in_dim=np.int32(3), use_bias=1),
        {**CATEGORICAL_SPEC, "num_classes": np.int64(3), "offset": np.int64(-1)},
    ],
)
def test_generic_joint_embedding_accepts_integral_spec_values(spec):
    """0/1 bias flags of older configs and numpy integers build a working embedder."""
    embedding = GenericJointEmbedding(base_dim=8, embedding_specs={"feature": spec})
    if "use_bias" in spec:
        linears = [layer for layer in embedding.embedders["feature"] if isinstance(layer, torch.nn.Linear)]
        assert {layer.bias is not None for layer in linears} == {bool(spec["use_bias"])}
    num_rows = 2 if spec["per"] == "graph" else 3
    # ones: class 1 shifted by offset -1 is class 0
    features = {"feature": torch.ones(num_rows, spec.get("in_dim", 1))}
    assert embedding(torch.tensor([0, 0, 1]), features, 2).shape == (3, 8)


@pytest.mark.parametrize(
    "per, in_dim, values",
    [
        ("atom", 1, np.array([0.5, -1.0, 2.0])),
        ("atom", 3, np.arange(9.0).reshape(3, 3)),
        ("graph", 1, 0.5),
        # extxyz parses temp=300 as an int
        ("graph", 1, 300),
        # as many values as water has atoms, so shape alone can't tell it per-graph
        ("graph", 3, np.array([1.0, -2.0, 3.0])),
        ("graph", 4, np.arange(4.0).reshape(2, 2)),
    ],
)
def test_generic_joint_embedding_reads_features_of_any_in_dim(per, in_dim, values):
    """Features loaded from atoms.info/arrays and batched embed exactly like hand-built [rows, in_dim] tensors."""
    from ase.build import molecule

    from mace.data import KeySpecification, config_from_atoms
    from mace.data.utils import update_keyspec_from_kwargs

    specs = {
        "feature": continuous_spec(per, in_dim=in_dim),
        "charge": {**CATEGORICAL_SPEC, "key": "charge_state"},
    }
    keyspec = update_keyspec_from_kwargs(
        KeySpecification(), {"embedding_specs": specs}
    )
    graphs, expected = [], {"feature": [], "charge": []}
    for graph_idx in range(2):
        water = molecule("H2O")
        feature = np.asarray(values) * (graph_idx + 1)
        if per == "atom":
            water.new_array("feature", feature)
        else:
            water.info["feature"] = feature.item() if feature.ndim == 0 else feature
        water.info["charge_state"] = graph_idx + 1
        config = config_from_atoms(water, key_specification=keyspec)
        graphs.append(
            AtomicData.from_config(config, z_table=AtomicNumberTable([1, 8]), cutoff=3.0)
        )
        expected["feature"].append(torch.tensor(feature).reshape(-1, in_dim))
        expected["charge"].append(torch.tensor([graph_idx + 1.0]))
    batch = next(iter(torch_geometric.dataloader.DataLoader(graphs, batch_size=2)))

    torch.manual_seed(0)
    embedding = GenericJointEmbedding(base_dim=8, embedding_specs=specs)
    expected = {
        name: torch.cat(rows).to(torch.get_default_dtype())
        for name, rows in expected.items()
    }
    got = embedding(batch["batch"], {name: batch[name] for name in specs}, num_graphs=2)
    assert torch.equal(got, embedding(batch["batch"], expected, num_graphs=2))
    # per-graph values differ between the two graphs, so a misaligned row shows
    assert not torch.equal(got[0], got[-1])


@pytest.mark.parametrize("per, shape", [("atom", (5, 3)), ("graph", (3, 2)), ("graph", (2,))])
def test_generic_joint_embedding_rejects_wrong_feature_count(per, shape):
    """A feature with the wrong number of values per row fails instead of embedding misaligned rows."""
    embedding = GenericJointEmbedding(
        base_dim=8, embedding_specs={"feature": continuous_spec(per)}
    )
    batch = torch.tensor([0, 0, 0, 1, 1])
    with pytest.raises(ValueError, match=f"feature feature needs 2 value\\(s\\) per {per}"):
        embedding(batch, {"feature": torch.zeros(shape)}, num_graphs=2)
