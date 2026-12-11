"""The graph-feature embedding and the embedding readout against the frozen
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

import pytest
import torch
from mace import modules
from mace.modules.embeddings import GenericJointEmbedding
from mace_core.config import (
    CategoricalFeatureConfig,
    ContinuousFeatureConfig,
    ModelConfig,
    ReadoutConfig,
)
from mace_core.graph.layout import input_field
from mace_core.observables import DEFAULT_CATALOGUE, InputSpec, ObservableCatalogue
from mace_torch.nn.graph_features import GraphFeatureEmbedding

from tests.golden import anchors, harness
from tests.parity.legacy_models import (
    ANCHOR_CONFIG,
    ELEMENTS,
    V1Model,
    forces,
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
    "quant": {"type": "continuous", "per": "atom", "in_dim": 1, "emb_dim": 8},
    "quant_v": {"type": "continuous", "per": "atom", "in_dim": 2, "emb_dim": 8},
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
            features.append(ContinuousFeatureConfig(**common))
    return tuple(features)


def _v1_inputs(specs):
    """The inputs the features embed: one scalar, or ``in_dim`` of them, per
    structure or per atom as the frozen spec stores it."""
    return tuple(
        InputSpec(
            name=name,
            irreps="0e" if spec.get("in_dim", 1) == 1 else f"{spec['in_dim']}x0e",
            per_atom=spec["per"] == "atom",
            units="1",
        )
        for name, spec in specs.items()
    )


@pytest.fixture(name="fixtures", scope="module")
def fixture_fixtures():
    return harness.load_fixtures(names=FIXTURES, elements=ELEMENTS)


@pytest.mark.parametrize("specs", [GRAPH_SPECS, ATOM_SPECS], ids=["graph", "atom"])
def test_the_joint_embedding_is_reproduced(fp64, specs):
    torch.manual_seed(41)
    legacy = GenericJointEmbedding(base_dim=16, embedding_specs=specs).double()
    ours = GraphFeatureEmbedding(
        [
            (feature, input_field(spec))
            for feature, spec in zip(
                _v1_features(specs), _v1_inputs(specs), strict=True
            )
        ],
        16,
        torch.float64,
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
        "quant_v": torch.randn(9, 2, generator=generator, dtype=torch.float64),
    }
    graph = {name: values[name] for name in specs}
    graph["batch"] = batch
    torch.testing.assert_close(
        ours(graph),
        legacy(batch, graph),
        atol=CLOSED_FORM.atol,
        rtol=CLOSED_FORM.rtol,
    )


def _v1(legacy) -> V1Model:
    config = ModelConfig(
        **ANCHOR_CONFIG | {"correlation": 2},
        interaction_first="plain",
        interaction="residual",
        observables=ObservableCatalogue(
            inputs=(*DEFAULT_CATALOGUE.inputs, *_v1_inputs(GRAPH_SPECS)),
            observables=DEFAULT_CATALOGUE.observables,
        ),
        graph_features=_v1_features(GRAPH_SPECS),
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
def test_a_model_embedding_graph_features_is_reproduced(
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
