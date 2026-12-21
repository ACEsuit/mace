"""The feature embedding and the energy read out of the node embedding.
Their numbers against the frozen tree are in
tests/parity/test_feature_embedding_parity.py."""

import ase
import ase.io
import numpy as np
import pytest
import torch
from conftest import (
    ELEMENTS,
    assert_close,
    cluster,
    clusters,
    fp64_only,
    precision,
)
from mace_core.config import (
    CategoricalFeatureConfig,
    ContinuousFeatureConfig,
    ModelConfig,
    ReadoutConfig,
)
from mace_core.data import InputStandardization, KeySpecification
from mace_core.data.xyz import read_configurations
from mace_core.graph import GRAPH_CORE, graph_layout
from mace_core.graph.layout import input_field
from mace_core.observables import DEFAULT_CATALOGUE, InputSpec, ObservableCatalogue
from mace_torch.graph import build_batch, pad_batch
from mace_torch.kernels import (
    canonical_state,
    initialize_model_weights,
    load_canonical_state,
)
from mace_torch.models.build import build_backbone
from mace_torch.nn.feature_embedding import JointFeatureEmbedding
from mace_torch.physics import compute_outputs
from test_mace_torch_backbone import (
    assert_same_features,
    domain_of,
    run_steps,
    whole_run_exchange,
)
from test_mace_torch_output_layer import (
    BACKEND,
    DIPOLE,
    _model,
    _run,
    _two_structures,
)
from test_mace_torch_padding import BUDGET, MATSCIPY, R_MAX, _water
from test_mace_torch_padding import INPUTS as PADDING_INPUTS


def _input(name, irreps="0e", per_atom=False, absent_value=None):
    return InputSpec(
        name=name,
        irreps=irreps,
        per_atom=per_atom,
        units="1",
        absent_value=absent_value,
    )


CHARGE = CategoricalFeatureConfig(
    name="total_charge", num_classes=5, offset=2, embedding_dim=3
)
TEMPERATURE = ContinuousFeatureConfig(name="elec_temp", embedding_dim=3)
LABEL = CategoricalFeatureConfig(name="label", num_classes=2, embedding_dim=3)
QUANTITY = ContinuousFeatureConfig(name="field", embedding_dim=3)

#: What every standardized feature of these tests is scaled by.
STANDARDIZATION = {
    name: InputStandardization(mean=0.5, std=0.25)
    for name in (
        "elec_temp",
        "field",
        "type",
        "fermi_level",
        "electrode_potential",
        "site_occupancy",
    )
}

#: The inputs the features above embed.
INPUTS = {
    spec.name: spec
    for spec in (
        _input("total_charge"),
        _input("elec_temp"),
        _input("label", per_atom=True, absent_value=0.0),
        _input("field", per_atom=True),
    )
}


pytestmark = pytest.mark.usefixtures("no_gradients")


def _embedding(features, seed=0, inputs=None):
    inputs = INPUTS if inputs is None else inputs
    embedding = JointFeatureEmbedding(
        [(feature, input_field(inputs[feature.name])) for feature in features],
        4,
        precision(),
        STANDARDIZATION,
    )
    initialize_model_weights(embedding, seed)
    return embedding


def test_a_label_is_offset_into_its_table():
    """A charge of -2 with an offset of 2 is row 0."""
    embedding = _embedding([CHARGE])
    table = embedding.embeddings[0].table
    graph = {
        "total_charge": torch.tensor([-2.0, 1.0]),
        "batch": torch.tensor([0, 0, 1]),
    }
    expected = torch.nn.functional.silu(
        table[torch.tensor([0, 0, 3])] @ embedding.projection
    )
    assert_close(embedding(graph), expected, "offset")


def test_a_structure_input_is_each_of_its_atoms_input():
    """Such as an electronic temperature, ``[n_graphs]``: the level is the
    declared input's."""
    feature = ContinuousFeatureConfig(name="field", embedding_dim=3)
    structure = _embedding([feature], inputs={"field": _input("field")})
    atoms = _embedding(
        [feature], seed=1, inputs={"field": _input("field", per_atom=True)}
    )
    load_canonical_state(atoms, canonical_state(structure))
    value = torch.tensor([0.3, 1.2])
    batch = torch.tensor([0, 0, 1, 1, 1])
    weight_in = structure.embeddings[0].weight_in
    weight_out = structure.embeddings[0].weight_out
    standardized = (value[batch] - STANDARDIZATION["field"].mean) / STANDARDIZATION[
        "field"
    ].std
    hidden = torch.nn.functional.silu(
        standardized.unsqueeze(-1) @ weight_in + structure.embeddings[0].bias_in
    )
    own = hidden @ weight_out + structure.embeddings[0].bias_out
    expected = torch.nn.functional.silu(own @ structure.projection)
    assert_close(structure({"field": value, "batch": batch}), expected, "structure")
    assert_close(atoms({"field": value[batch], "batch": batch}), expected, "each atom")


def test_a_padded_batch_finds_a_row_for_every_label():
    """Padding, and a structure without a value, write 0 for the charge and
    the label and 1 for the spin, and the tables the configuration accepts
    hold a row for each."""
    spin = CategoricalFeatureConfig(
        name="total_spin", num_classes=2, offset=-1, embedding_dim=3
    )
    layout = graph_layout(
        (1, 8),
        cutoff=R_MAX,
        inputs=[*PADDING_INPUTS, INPUTS["label"]],
        float_dtype=precision(),
    )

    def batch(missing):
        structures = [
            _water(periodic=True, label=np.array([1.0, 0.0, 0.0]), total_charge=-2.0),
            _water(0.1, total_spin=2.0, **({"label": None} | missing)),
        ]
        return build_batch(structures, layout, neighbor_backend=MATSCIPY)

    graph, _, info = batch({})
    padded, _ = pad_batch(graph, info, BUDGET, layout)
    assert padded["total_spin"].tolist() == [1.0, 2.0, 1.0, 1.0]
    assert not padded["label"][3:].any()
    embedding = _embedding(
        [CHARGE, spin, LABEL], inputs=INPUTS | {"total_spin": PADDING_INPUTS[1]}
    )
    rows = embedding(padded)
    assert_close(rows[: info.num_nodes], embedding(graph), "padded")
    given, _, _ = batch({"label": np.zeros(3), "total_charge": 0.0})
    assert_close(embedding(given), embedding(graph), "absent")


def test_a_feature_may_be_named_like_an_attribute_of_a_module():
    """The embeddings are held in order, not by name."""
    feature = ContinuousFeatureConfig(name="type", embedding_dim=3)
    embedding = _embedding([feature], inputs={"type": _input("type")})
    graph = {"type": torch.tensor([0.5]), "batch": torch.tensor([0, 0])}
    assert embedding(graph).shape == (2, 4)


def test_it_saves_every_table_map_and_bias():
    embedding = _embedding([CHARGE, TEMPERATURE, LABEL, QUANTITY], seed=3)
    state = canonical_state(embedding)
    continuous = {"weight_in", "bias_in", "weight_out", "bias_out", "mean", "std"}
    assert {path: set(tensors) for path, tensors in state.items()} == {
        "": {"projection"},
        "embeddings.0": {"table"},
        "embeddings.1": continuous,
        "embeddings.2": {"table"},
        "embeddings.3": continuous,
    }
    assert state["embeddings.3"]["weight_in"].shape == (1, 3)
    assert state["embeddings.3"]["mean"].item() == STANDARDIZATION["field"].mean
    assert state["embeddings.3"]["std"].item() == STANDARDIZATION["field"].std
    assert state[""]["projection"].shape == (12, 4)


def _drawn(seed):
    """A table of 64 x 64 and maps whose fan-in differs from their fan-out,
    so a law read off the wrong axis shows."""
    label = CategoricalFeatureConfig(name="label", num_classes=64, embedding_dim=64)
    quantity = ContinuousFeatureConfig(name="field", embedding_dim=128)
    embedding = JointFeatureEmbedding(
        [(feature, input_field(INPUTS[feature.name])) for feature in (label, quantity)],
        16,
        precision(),
        STANDARDIZATION,
    )
    initialize_model_weights(embedding, seed)
    return canonical_state(embedding)


def test_it_draws_torchs_starting_points_from_its_seed():
    """A table is a standard normal, as ``torch.nn.Embedding`` draws it; a map
    and its bias are uniform within ``1 / sqrt(fan_in)``, as
    ``torch.nn.Linear`` draws them, the bias after the weight in one stream
    and each map from a stream of its own."""
    state = _drawn(3)
    table = state["embeddings.0"]["table"].double()
    assert abs(table.std().item() - 1.0) < 0.05
    maps = state["embeddings.1"]
    for weight, bias, fan_in in (
        (maps["weight_in"], maps["bias_in"], 1),
        (maps["weight_out"], maps["bias_out"], 128),
        (state[""]["projection"], None, 192),
    ):
        bound = fan_in**-0.5
        assert weight.shape[0] == fan_in
        assert weight.abs().max() <= bound
        assert abs(weight.double().std().item() * 3**0.5 / bound - 1.0) < 0.1
        if bias is not None:
            assert bound / 2 < bias.abs().max() <= bound
    first = maps["weight_in"].flatten()
    second = maps["weight_out"].flatten()[: first.numel()] * 128**0.5
    assert not torch.allclose(first, second)
    after = maps["bias_in"]
    assert not torch.allclose(after, maps["weight_in"].flatten()[: after.numel()])
    other = _drawn(4)
    for path, tensors in state.items():
        for name, tensor in tensors.items():
            assert torch.equal(_drawn(3)[path][name], tensor), (path, name)
            if name not in ("mean", "std"):
                assert not torch.equal(other[path][name], tensor), (path, name)


def test_a_map_without_bias_saves_none():
    unbiased = ContinuousFeatureConfig(name="elec_temp", embedding_dim=3, bias=False)
    state = canonical_state(_embedding([unbiased]))
    assert set(state["embeddings.0"]) == {"weight_in", "weight_out", "mean", "std"}


def test_a_standardized_value_is_the_raw_value_scaled_by_its_standardization():
    """``standard`` reads ``(value - mean) / std`` where ``none`` reads the
    value, with the same weights, and the mean and standard deviation load with them."""
    raw = ContinuousFeatureConfig(
        name="elec_temp", embedding_dim=3, normalization="none"
    )
    standard = _embedding([TEMPERATURE], seed=2)
    plain = _embedding([raw], seed=5)
    state = canonical_state(standard)
    load_canonical_state(
        plain,
        {
            path: {k: v for k, v in tensors.items() if k not in ("mean", "std")}
            for path, tensors in state.items()
        },
    )
    batch = torch.tensor([0, 0, 1])
    value = torch.tensor([300.0, 900.0])
    standardization = InputStandardization(mean=600.0, std=300.0)
    rebuilt = _embedding([TEMPERATURE], seed=7)
    load_canonical_state(
        rebuilt,
        state
        | {
            "embeddings.0": state["embeddings.0"]
            | {
                "mean": torch.tensor(standardization.mean),
                "std": torch.tensor(standardization.std),
            }
        },
    )
    expected = plain({"elec_temp": torch.tensor([-1.0, 1.0]), "batch": batch})
    assert_close(rebuilt({"elec_temp": value, "batch": batch}), expected, "standard")


@pytest.mark.parametrize(
    ("standardization", "message"),
    [
        ({}, "no mean and standard deviation of its input were given"),
        (
            {"elec_temp": InputStandardization(mean=300.0, std=0.0)},
            "takes the one value 300",
        ),
    ],
)
def test_a_standardized_feature_without_a_spread_is_refused(standardization, message):
    with pytest.raises(ValueError, match=message):
        JointFeatureEmbedding(
            [(TEMPERATURE, input_field(INPUTS["elec_temp"]))],
            4,
            precision(),
            standardization,
        )


#: The structure inputs the features read, declared as the data carries them.
STRUCTURE_INPUTS = tuple(
    InputSpec(name=name, irreps="0e", per_atom=False, units="1")
    for name in ("total_charge", "elec_temp")
)


FEATURED_CATALOGUE = ObservableCatalogue(
    inputs=(*DEFAULT_CATALOGUE.inputs, *STRUCTURE_INPUTS),
    observables=DEFAULT_CATALOGUE.observables,
)


def _featured_model(from_embedding=False, num_heads=1):
    return _model(
        FEATURED_CATALOGUE,
        num_heads=num_heads,
        embedding_features=(CHARGE, TEMPERATURE),
        readout=ReadoutConfig(mlp_irreps="8x0e", from_embedding=from_embedding),
        input_standardization=STANDARDIZATION,
    )


def _with_features(graph, charges=(1.0, -1.0), temperatures=(0.2, 0.7)):
    graph = dict(graph)
    graph["total_charge"] = torch.tensor(charges)
    graph["elec_temp"] = torch.tensor(temperatures)
    return graph


def test_the_features_are_added_to_what_the_first_layer_reads():
    backbone, _ = _featured_model()
    graph = _with_features(_two_structures())
    features = backbone(graph)
    element = backbone.element_embedding(graph["node_atomic_numbers"]).features
    assert backbone.feature_embedding is not None
    added = backbone.feature_embedding(graph)
    assert_close(features.embedding, element + added, "embedding")
    changed = backbone(_with_features(graph, charges=(0.0, 2.0)))
    assert not torch.allclose(changed.layers[-1], features.layers[-1])


@fp64_only
def test_the_energy_is_differentiated_against_an_embedded_input(dtype):
    """The derivative engine names no input: the electronic temperature is
    differentiated against as the positions are. Central differences, every
    structure's temperature moved at once."""
    backbone, outputs = _featured_model()
    graph = _with_features(_two_structures())
    forces = FEATURED_CATALOGUE.derivative("energy", "positions")
    slope = forces.model_copy(
        update={"wrt": "elec_temp", "name": "d_energy_d_elec_temp", "sign": 1}
    )

    def model(graph):
        return outputs(graph, backbone(graph))

    with torch.enable_grad():
        output = compute_outputs(
            model, graph, [forces, slope], differentiated_twice=False
        )
    step = 1e-5
    plus, minus = (
        model({**graph, "elec_temp": graph["elec_temp"] + sign * step}).total_energy
        for sign in (1, -1)
    )
    actual = output.get(slope.name)
    assert actual is not None and actual.abs().min() > 1e-6
    torch.testing.assert_close(
        actual, (plus - minus) / (2 * step), atol=1e-7, rtol=1e-6
    )


def test_a_model_without_features_reads_the_element_embedding():
    backbone, _ = _model()
    graph = _two_structures()
    element = backbone.element_embedding(graph["node_atomic_numbers"]).features
    assert_close(backbone(graph).embedding, element, "embedding")


def test_the_energy_read_out_of_the_embedding_is_in_the_atoms_and_the_total():
    """The frozen tree leaves it out of the per-atom energies; here they sum
    to the total."""
    model = _featured_model(from_embedding=True)
    output = _run(model, _with_features(_two_structures()))
    energies = output.node_energies
    total = output.total_energy
    assert energies is not None and total is not None
    assert_close(torch.stack([energies[:6].sum(), energies[6:].sum()]), total, "sum")
    plain = _run(_featured_model(), _with_features(_two_structures()))
    assert plain.total_energy is not None
    assert not torch.allclose(total, plain.total_energy)


def test_forward_is_the_steps_in_order_with_embedding_features():
    backbone, _ = _featured_model(from_embedding=True)
    graph = _with_features(_two_structures())
    assert_same_features(backbone(graph), run_steps(backbone, graph))


def test_a_domain_with_ghosts_reads_its_local_atoms_embedding_energy():
    """A caller that owns the first three atoms gets the embedding of those
    only, as it does every layer, and their energies are the whole run's."""
    backbone, outputs = _featured_model(from_embedding=True)
    graph = _with_features(cluster(5), charges=(1.0,), temperatures=(0.4,))
    whole = backbone(graph)
    exchange, _ = whole_run_exchange(whole.layers, num_local=3)
    local = domain_of(graph, 3)
    features = run_steps(backbone, local, num_local=3, exchange=exchange)
    assert torch.equal(features.embedding, whole.embedding[:3])
    ours = outputs(local, features).node_energies
    theirs = outputs(graph, whole).node_energies
    assert ours is not None and theirs is not None
    assert_close(ours, theirs[:3], "local atoms")


def test_an_energy_read_out_with_others_reads_the_embedding_too():
    """In a readout group the energy keeps its embedding readout."""
    model = _model(
        ObservableCatalogue(
            inputs=FEATURED_CATALOGUE.inputs,
            observables=(*DEFAULT_CATALOGUE.observables, DIPOLE),
        ),
        embedding_features=(CHARGE, TEMPERATURE),
        readout=ReadoutConfig(
            mlp_irreps="8x0e", from_embedding=True, groups=(("energy", "dipole"),)
        ),
        input_standardization=STANDARDIZATION,
    )
    graph = _with_features(_two_structures())
    output = _run(model, graph)
    energies, total = output.node_energies, output.total_energy
    assert energies is not None and total is not None
    assert_close(torch.stack([energies[:6].sum(), energies[6:].sum()]), total, "sum")
    energy = model[1].observables["energy+dipole"].members["energy"]
    assert energy.embedding_readout is not None
    weights = energy.embedding_readout.heads[0].maps[0]
    state = dict(weights.to_canonical())
    weights.load_canonical(state | {"weight": state["weight"] + 1.0})
    changed = _run(model, graph).total_energy
    assert changed is not None and not torch.allclose(changed, total)


def test_each_structure_reads_its_heads_embedding_energy():
    model = _featured_model(from_embedding=True, num_heads=2)
    graph = _with_features(_two_structures((0, 1)))
    _, outputs = model
    before = _run(model, graph).total_energy
    embedding_readout = outputs.observables["energy"].embedding_readout
    assert embedding_readout is not None
    second = embedding_readout.heads[1].maps[0]
    state = dict(second.to_canonical())
    second.load_canonical(state | {"weight": state["weight"] + 1.0})
    after = _run(model, graph).total_energy
    assert before is not None and after is not None
    assert after[0] == before[0]
    assert after[1] != before[1]


# ---------------------------------------------------------------------------
# From a file to the model, and back from a saved record
# ---------------------------------------------------------------------------

#: Inputs the data side reads through embedding_specs, each one per structure.
FIELD_INPUTS = (
    _input("fermi_level", absent_value=0.0),
    _input("electrode_potential", absent_value=0.0),
)
FIELD_CATALOGUE = ObservableCatalogue(
    inputs=DEFAULT_CATALOGUE.inputs + FIELD_INPUTS,
    observables=DEFAULT_CATALOGUE.observables,
)
FIELD_FEATURES = (
    ContinuousFeatureConfig(name="fermi_level", embedding_dim=3),
    ContinuousFeatureConfig(name="electrode_potential", embedding_dim=3),
)


def _water_atoms(**info):
    atoms = ase.Atoms(
        numbers=[8, 1, 1],
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        cell=[6.0] * 3,
        pbc=[True] * 3,
    )
    atoms.info.update(info)
    return atoms


def _read(tmp_path, structures, name):
    path = tmp_path / name
    ase.io.write(path, structures, format="extxyz")
    key_spec = KeySpecification.from_defaults().add_embedding_features(
        {"fermi_level": {"per": "graph"}, "electrode_potential": {"per": "graph"}}
    )
    return read_configurations(str(path), key_spec, no_data_ok=True).configurations


def test_an_embedded_input_reads_from_a_file_to_the_model(tmp_path):
    """A structure without a value carries the input's absent value, as
    one given 0 does."""
    backbone, _ = _model(
        FIELD_CATALOGUE,
        embedding_features=FIELD_FEATURES,
        input_standardization=STANDARDIZATION,
    )
    layout = graph_layout(
        backbone.element_embedding.atomic_numbers,
        cutoff=3.0,
        inputs=[spec for spec in FIELD_CATALOGUE.inputs if spec.name not in GRAPH_CORE],
        float_dtype=precision(),
    )
    labelled = _water_atoms(fermi_level=0.3, electrode_potential=0.2)
    lacking = _read(tmp_path, [labelled, _water_atoms()], "lacking.xyz")
    zero = _water_atoms(fermi_level=0.0, electrode_potential=0.0)
    given = _read(tmp_path, [labelled, zero], "given.xyz")
    graph, _, _ = build_batch(lacking, layout, neighbor_backend=MATSCIPY)
    assert graph["fermi_level"].tolist() == pytest.approx([0.3, 0.0])
    assert graph["electrode_potential"].tolist() == pytest.approx([0.2, 0.0])
    explicit, _, _ = build_batch(given, layout, neighbor_backend=MATSCIPY)
    assert_close(backbone(graph).embedding, backbone(explicit).embedding, "absent")


def _featured_backbone(config, seed=None):
    backbone = build_backbone(
        config,
        ELEMENTS,
        avg_num_neighbors=3.0,
        precision=precision(),
        input_standardization=STANDARDIZATION,
        backend=BACKEND,
    )
    if seed is not None:
        initialize_model_weights(backbone, seed)
    return backbone


def _with_inputs(graph):
    """``graph`` with a value for every input the saved-record model embeds."""
    graph = dict(graph)
    num_graphs = int(graph["ptr"].shape[0]) - 1
    num_nodes = int(graph["batch"].shape[0])
    generator = torch.Generator().manual_seed(5)
    graph["site_occupancy"] = torch.rand(num_nodes, generator=generator)
    graph["elec_temp"] = torch.rand(num_graphs, generator=generator)
    graph["total_charge"] = torch.randint(-2, 3, (num_graphs,), generator=generator)
    return graph.copy() | {
        key: value.to(torch.get_default_dtype())
        for key, value in graph.items()
        if key in ("site_occupancy", "elec_temp", "total_charge")
    }


SAVED_CATALOGUE = ObservableCatalogue(
    inputs=(
        *DEFAULT_CATALOGUE.inputs,
        _input("site_occupancy", per_atom=True),
        _input("elec_temp"),
        _input("total_charge"),
    ),
    observables=DEFAULT_CATALOGUE.observables,
)
SAVED_FEATURES = (
    ContinuousFeatureConfig(name="site_occupancy", embedding_dim=3),
    ContinuousFeatureConfig(name="elec_temp", embedding_dim=3, bias=False),
    CHARGE,
)


def test_a_featured_backbone_rebuilds_from_its_saved_record():
    """The configuration and the canonical state are all a featured model
    needs: each input's level is read back from the record."""
    config = ModelConfig(
        r_max=3.0,
        num_channels=4,
        max_L=1,
        max_ell=2,
        observables=SAVED_CATALOGUE,
        embedding_features=SAVED_FEATURES,
    )
    first = _featured_backbone(config, seed=0)
    reloaded = ModelConfig.model_validate_json(config.model_dump_json())
    second = _featured_backbone(reloaded)
    load_canonical_state(second, canonical_state(first))
    graph = _with_inputs(_two_structures())
    assert_close(second(graph).embedding, first(graph).embedding, "rebuilt")


@fp64_only
def test_a_featured_backbone_compiles_whole():
    """Each input's level is fixed when the module is built, so a batch of
    another size runs the same frame."""
    from torch._dynamo import reset
    from torch._dynamo.testing import CompileCounter

    config = ModelConfig(
        r_max=3.0,
        num_channels=4,
        max_L=1,
        max_ell=2,
        observables=SAVED_CATALOGUE,
        embedding_features=SAVED_FEATURES,
    )
    backbone = _featured_backbone(config, seed=0)
    reset()
    counter = CompileCounter()
    compiled = torch.compile(backbone, backend=counter, fullgraph=True, dynamic=True)
    for graph in (
        _with_inputs(clusters(0, 1, 2, 3)),
        _with_inputs(clusters(4, 5, 6, 7, 8)),
    ):
        assert_close(compiled(graph).embedding, backbone(graph).embedding, "compiled")
    assert counter.frame_count == 1
