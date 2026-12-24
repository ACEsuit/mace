"""The feature embedding and the embedding readout against the frozen
tree, in one process.

The feature declarations are the two the frozen tree's embedding trainings
pin (tests/workflows/test_embedding_train.py): a structure's electronic
temperature, total charge and total spin, and three features of an atom, a
label and two real values. The joint embedding is compared on its own with
its weights carried, and then inside whole models, `MACE` and
`ScaleShiftMACE`, reading an energy out of the embedding as well.

One difference is deliberate: the frozen tree adds that energy to the total
and not to the per-atom energies, so its per-atom energies do not sum to the
total. Here they do, and the comparison adds it to the frozen tree's.
"""

import ase
import pytest
import torch
from mace import data as legacy_data
from mace import modules
from mace.modules.embeddings import GenericJointEmbedding
from mace.tools import AtomicNumberTable as LegacyAtomicNumberTable
from mace_core.config import (
    CategoricalFeatureConfig,
    ContinuousFeatureConfig,
    ModelConfig,
    ReadoutConfig,
)
from mace_core.data import Configuration, InputStandardization, KeySpecification
from mace_core.data.xyz import configuration_from_atoms
from mace_core.graph import SampleError, graph_layout
from mace_core.graph.layout import input_field
from mace_core.neighbors import get_neighbor_backend
from mace_core.observables import DEFAULT_CATALOGUE, InputSpec, ObservableCatalogue
from mace_torch.graph import build_batch
from mace_torch.nn.feature_embedding import JointFeatureEmbedding
from pydantic import ValidationError

from tests.golden import anchors, harness
from tests.parity.legacy_models import (
    ANCHOR_CONFIG,
    ELEMENTS,
    PLAIN,
    RESIDUAL,
    V1Model,
    forces,
    layers,
    live_model,
    perturb,
)
from tests.parity.legacy_weights import carry_joint_embedding

CLOSED_FORM = harness.tolerance("closed_form_fp64")
FIXTURES = ("water_cluster", "triclinic_bulk", "dimer_short", "isolated_atom")

#: The frozen tree's spelling of the structure features it pins.
GRAPH_SPECS = {
    "elec_temp": {"type": "continuous", "per": "graph", "in_dim": 1, "emb_dim": 8},
    "total_charge": {
        "type": "categorical",
        "per": "graph",
        "emb_dim": 8,
        "num_classes": 200,
        "offset": 100,
    },
    "total_spin": {
        "type": "categorical",
        "per": "graph",
        "emb_dim": 8,
        "num_classes": 100,
    },
}

#: And of the atom features.
ATOM_SPECS = {
    "cat": {"type": "categorical", "per": "atom", "emb_dim": 8, "num_classes": 2},
    "quant": {
        "type": "continuous",
        "per": "atom",
        "in_dim": 1,
        "emb_dim": 8,
        "use_bias": False,
    },
}


def _v1_features(specs):
    """The same declarations as model configuration sections."""
    features = []
    for name, spec in specs.items():
        common = {"name": name, "embedding_dim": spec["emb_dim"]}
        if spec["type"] == "categorical":
            features.append(
                CategoricalFeatureConfig(
                    num_classes=spec["num_classes"],
                    offset=spec.get("offset", 0),
                    **common,
                )
            )
        else:
            features.append(
                ContinuousFeatureConfig(
                    bias=spec.get("use_bias", True), normalization="none", **common
                )
            )
    return tuple(features)


def _v1_inputs(specs):
    """The inputs the features embed: one scalar per structure or per atom,
    as the frozen spec stores it."""
    return tuple(
        InputSpec(
            name=name,
            irreps="0e",
            per_atom=spec["per"] == "atom",
            units="1",
        )
        for name, spec in specs.items()
    )


def test_a_feature_of_several_components_has_no_v1_form():
    """The frozen tree embeds an ``in_dim`` of 3, such as an external field,
    through one dense map, as three unrelated numbers. A v1 feature embeds one
    scalar, so such a feature is refused rather than carried."""
    with pytest.raises(ValidationError, match="embeds one scalar"):
        ModelConfig(
            observables=ObservableCatalogue(
                inputs=(
                    *DEFAULT_CATALOGUE.inputs,
                    InputSpec(
                        name="external_field", irreps="3x0e", per_atom=False, units="1"
                    ),
                ),
                observables=DEFAULT_CATALOGUE.observables,
            ),
            embedding_features=(
                ContinuousFeatureConfig(
                    name="external_field", embedding_dim=8, normalization="none"
                ),
            ),
        )


@pytest.fixture(name="fixtures", scope="module")
def fixture_fixtures():
    return harness.load_fixtures(names=FIXTURES, elements=ELEMENTS)


@pytest.mark.parametrize("specs", [GRAPH_SPECS, ATOM_SPECS], ids=["graph", "atom"])
def test_the_joint_embedding_is_reproduced(fp64, specs):
    torch.manual_seed(41)
    legacy = GenericJointEmbedding(base_dim=16, embedding_specs=specs).double()
    ours = JointFeatureEmbedding(
        [
            (feature, input_field(spec))
            for feature, spec in zip(
                _v1_features(specs), _v1_inputs(specs), strict=True
            )
        ],
        16,
        "float64",
    )
    carry_joint_embedding(legacy, ours)

    generator = torch.Generator().manual_seed(42)
    batch = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 2])
    values = {
        "elec_temp": torch.rand(3, generator=generator, dtype=torch.float64),
        "total_charge": torch.tensor([-1.0, 0.0, 2.0], dtype=torch.float64),
        "total_spin": torch.tensor([1.0, 3.0, 2.0], dtype=torch.float64),
        "cat": torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0]),
        "quant": torch.randn(9, generator=generator, dtype=torch.float64),
    }
    graph = {name: values[name] for name in specs}
    graph["batch"] = batch
    torch.testing.assert_close(
        ours(graph),
        legacy(batch, graph),
        atol=CLOSED_FORM.atol,
        rtol=CLOSED_FORM.rtol,
    )


def test_a_standardized_feature_reads_the_frozen_trees_scaled_value():
    """The frozen tree feeds a continuous feature to its first map as it is;
    a standardized v1 feature reads ``(value - mean) / std`` through the same
    weights, so it is the frozen tree fed the scaled value."""
    torch.manual_seed(43)
    specs = {"elec_temp": GRAPH_SPECS["elec_temp"]}
    legacy = GenericJointEmbedding(base_dim=16, embedding_specs=specs).double()
    feature = ContinuousFeatureConfig(name="elec_temp", embedding_dim=8)
    standardization = InputStandardization(mean=300.0, std=50.0)
    ours = JointFeatureEmbedding(
        [(feature, input_field(_v1_inputs(specs)[0]))],
        16,
        "float64",
        {"elec_temp": standardization},
    )
    carry_joint_embedding(legacy, ours)
    batch = torch.tensor([0, 0, 1, 1, 1])
    kelvin = torch.tensor([250.0, 410.0], dtype=torch.float64)
    scaled = (kelvin - standardization.mean) / standardization.std
    torch.testing.assert_close(
        ours({"elec_temp": kelvin, "batch": batch}),
        legacy(batch, {"elec_temp": scaled}),
        atol=CLOSED_FORM.atol,
        rtol=CLOSED_FORM.rtol,
    )


def test_a_fractional_class_the_frozen_tree_truncates_is_refused():
    """The frozen tree reads a total charge of -0.5 with offset 100 as row
    ``int(99.5)``, the row of -1. A layout built with the model's classes
    refuses the structure instead, naming the input."""
    torch.manual_seed(44)
    specs = {"total_charge": GRAPH_SPECS["total_charge"]}
    legacy = GenericJointEmbedding(base_dim=16, embedding_specs=specs).double()
    batch = torch.tensor([0])
    half = torch.tensor([-0.5], dtype=torch.float64)
    torch.testing.assert_close(
        legacy(batch, {"total_charge": half}),
        legacy(batch, {"total_charge": torch.tensor([-1.0], dtype=torch.float64)}),
        atol=0.0,
        rtol=0.0,
    )
    config = ModelConfig(
        observables=ObservableCatalogue(
            inputs=(*DEFAULT_CATALOGUE.inputs, *_v1_inputs(specs)),
            observables=DEFAULT_CATALOGUE.observables,
        ),
        embedding_features=_v1_features(specs),
    )
    layout = graph_layout(
        [1, 8],
        cutoff=3.0,
        inputs=_v1_inputs(specs),
        classes=config.input_classes(),
    )
    water = Configuration(
        atomic_numbers=[8, 1, 1],
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        properties={"total_charge": -0.5},
    )
    with pytest.raises(SampleError, match=r"'total_charge' = \[-0.5\]"):
        build_batch([water], layout, neighbor_backend=get_neighbor_backend("matscipy"))


def _v1(legacy) -> V1Model:
    config = ModelConfig(
        **ANCHOR_CONFIG | {"layers": layers(PLAIN, RESIDUAL, correlation=2)},
        observables=ObservableCatalogue(
            inputs=(*DEFAULT_CATALOGUE.inputs, *_v1_inputs(GRAPH_SPECS)),
            observables=DEFAULT_CATALOGUE.observables,
        ),
        embedding_features=_v1_features(GRAPH_SPECS),
        readout=ReadoutConfig(mlp_irreps="8x0e", from_embedding=True),
    )
    return V1Model(legacy, config)


@pytest.mark.parametrize(
    ("model_class", "extra", "heads"),
    [
        (modules.MACE, {}, (0, 0, 0, 0)),
        (
            modules.ScaleShiftMACE,
            {"atomic_inter_scale": 1.7, "atomic_inter_shift": 0.3},
            (0, 0, 0, 0),
        ),
        (
            modules.ScaleShiftMACE,
            {
                "heads": ["a", "b"],
                "atomic_inter_scale": [1.7, 0.6],
                "atomic_inter_shift": [0.3, -0.2],
                "atomic_energies": [[-1.5, -5.25, -8.75], [-1.0, -4.0, -7.5]],
            },
            (0, 1, 1, 0),
        ),
    ],
    ids=["MACE", "ScaleShiftMACE", "two heads"],
)
def test_a_model_with_embedding_features_is_reproduced(
    fp64, fixtures, model_class, extra, heads
):
    legacy = perturb(
        live_model(
            model_class,
            seed=43,
            hidden_irreps="16x0e + 16x1o",
            use_reduced_cg=False,
            embedding_specs=GRAPH_SPECS,
            use_embedding_readout=True,
            **extra,
        ),
        seed=44,
    )
    v1 = _v1(legacy)
    graph = dict(
        anchors.anchor_batch(
            legacy, [fixtures[name] for name in FIXTURES], torch.float64
        ).to_dict()
    )
    graph["total_charge"] = torch.tensor([1.0, -2.0, 0.0, 3.0], dtype=torch.float64)
    graph["total_spin"] = torch.tensor([2.0, 1.0, 4.0, 1.0], dtype=torch.float64)
    graph["elec_temp"] = torch.tensor([0.1, 0.5, 0.0, 0.3], dtype=torch.float64)
    graph["head"] = torch.tensor(heads)

    captured = []
    handle = legacy.embedding_readout.register_forward_hook(
        lambda _module, _inputs, output: captured.append(output)
    )
    try:
        expected = legacy(dict(graph), compute_force=True)
    finally:
        handle.remove()

    node_head = graph["head"][graph["batch"]]
    embedding_energy = captured[0][torch.arange(node_head.shape[0]), node_head]
    output, positions = v1(graph)
    for name, value, reference in (
        ("energy", output.total_energy, expected["energy"]),
        ("forces", forces(output.total_energy, positions), expected["forces"]),
        (
            "node energies",
            output.node_energies,
            expected["node_energy"] + embedding_energy,
        ),
    ):
        torch.testing.assert_close(
            value,
            reference,
            atol=CLOSED_FORM.atol,
            rtol=CLOSED_FORM.rtol,
            msg=lambda message, name=name: f"{name}: {message}",
        )
    assert embedding_energy.abs().max() > 1e-3


def test_a_structure_without_a_field_carries_what_the_frozen_tree_gives_it():
    """A Fermi level and an external field are declared inputs here, and the
    frozen tree's 0 and zero vector for a structure without them are their
    absent value."""
    labelled = ase.Atoms(
        "OH2", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]
    )
    labelled.info |= {"fermi_level": 0.3, "external_field": [0.1, -0.2, 0.4]}
    lacking = labelled.copy()
    lacking.info = {}
    structures = [labelled, lacking]

    keys = {"fermi_level": "fermi_level", "external_field": "external_field"}
    legacy_keys = legacy_data.KeySpecification(info_keys=keys, arrays_keys={})
    legacy = [
        legacy_data.AtomicData.from_config(
            legacy_data.config_from_atoms(atoms, key_specification=legacy_keys),
            z_table=LegacyAtomicNumberTable([1, 8]),
            cutoff=3.0,
        )
        for atoms in structures
    ]

    key_spec = KeySpecification().add_embedding_features(
        {"fermi_level": {"per": "graph"}, "external_field": {"per": "graph"}}
    )
    layout = graph_layout(
        [1, 8],
        cutoff=3.0,
        inputs=[
            InputSpec(
                name="fermi_level",
                irreps="0e",
                per_atom=False,
                units="1",
                absent_value=0.0,
            ),
            InputSpec(
                name="external_field",
                irreps="1o",
                per_atom=False,
                units="1",
                absent_value=0.0,
            ),
        ],
        float_dtype=str(torch.get_default_dtype()).removeprefix("torch."),
    )
    batch, _, _ = build_batch(
        [configuration_from_atoms(atoms, key_spec) for atoms in structures],
        layout,
        neighbor_backend=get_neighbor_backend("matscipy"),
    )
    assert torch.equal(
        batch["fermi_level"], torch.stack([graph.fermi_level for graph in legacy])
    )
    assert torch.equal(
        batch["external_field"],
        torch.cat([graph.external_field for graph in legacy]),
    )
    assert not batch["external_field"][1].any()
