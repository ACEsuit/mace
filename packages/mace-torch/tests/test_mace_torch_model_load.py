"""Building the outputs and the pair repulsion, and loading a saved model:
the construction path :func:`build` and :func:`load` share, with every value
the data decided either measured or brought by the saved state."""

import ast
import inspect
from pathlib import Path

import pytest
import torch
from conftest import (
    E0S,
    ELEMENTS,
    assert_close,
    cluster,
    fp64_only,
    precision,
    tiny_config,
    tiny_constants,
    tiny_dtypes,
    tiny_model,
)
from mace_core.config import (
    AgnosticInteractionConfig,
    ContinuousFeatureConfig,
    LayerConfig,
    NonlinearInteractionConfig,
    PolynomialCutoffConfig,
    ZBLPairRepulsionConfig,
)
from mace_core.data import InputStandardization
from mace_core.observables import (
    DEFAULT_CATALOGUE,
    InputSpec,
    ObservableCatalogue,
    ObservableSpec,
)
from mace_torch.backends.reference import ReferenceBackend
from mace_torch.kernels import (
    canonical_state,
    initialize_model_weights,
    load_canonical_state,
)
from mace_torch.kernels.dtypes import TORCH_DTYPES, model_dtypes
from mace_torch.models import MACEOutputs
from mace_torch.models import build as build_module
from mace_torch.models.build import (
    build,
    build_pair_repulsion,
    load,
    model_layout,
)
from mace_torch.models.energy import EnergyObservable
from mace_torch.nn.radial import ZBLBasis
from test_mace_torch_backbone import _DerivedBackend

BACKEND = ReferenceBackend()

pytestmark = pytest.mark.usefixtures("no_gradients")

#: An energy model with one standardized input.
TEMPERATURE_CATALOGUE = ObservableCatalogue(
    inputs=(
        *DEFAULT_CATALOGUE.inputs,
        InputSpec(name="elec_temp", irreps="0e", per_atom=False, units="1"),
    ),
    observables=DEFAULT_CATALOGUE.observables,
)
TEMPERATURE = ContinuousFeatureConfig(name="elec_temp", embedding_dim=3)
STANDARDIZATION = {"elec_temp": InputStandardization(mean=0.5, std=0.25)}

#: A dipole and nothing else.
DIPOLE_ALONE = ObservableCatalogue(
    observables=(
        ObservableSpec(name="dipole", irreps="1o", per_atom=False, units="e*A"),
    )
)


def _standardized_config():
    return tiny_config(
        observables=TEMPERATURE_CATALOGUE, embedding_features=(TEMPERATURE,)
    )


def _standardized_model(seed=0):
    model = build(
        _standardized_config(),
        tiny_constants(input_standardization=STANDARDIZATION),
        backend=BACKEND,
        dtypes=tiny_dtypes(),
    )
    initialize_model_weights(model, seed)
    return model


def _graph():
    graph = cluster()
    graph["elec_temp"] = torch.tensor([0.3])
    return graph


def _energy(model) -> EnergyObservable:
    energy = model.outputs.observables["energy"]
    assert isinstance(energy, EnergyObservable)
    return energy


# ---------------------------------------------------------------------------
# What builds, and what only holds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("function", "first"),
    [(build, "constants"), (load, "state")],
    ids=["build", "load"],
)
def test_build_and_load_take_a_model_section_and_the_build_choices(function, first):
    assert list(inspect.signature(function).parameters) == [
        "config",
        first,
        "backend",
        "dtypes",
    ]
    assert inspect.signature(function).parameters["config"].annotation == (
        "ModelConfig"
    )


def test_the_outputs_take_built_observables():
    assert list(inspect.signature(MACEOutputs.__init__).parameters) == [
        "self",
        "observables",
        "charge_dipole",
    ]


def _called_names(function_name: str) -> set[str]:
    tree = ast.parse(Path(build_module.__file__).read_text(encoding="utf-8"))
    function = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == function_name
    )
    return {
        ast.unparse(node.func)
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
    }


def test_construction_draws_no_weight_and_reads_no_file():
    module_source = Path(build_module.__file__).read_text(encoding="utf-8")
    assert "initialize_model_weights(" not in module_source
    for reader in ("torch.load", "read_checkpoint", "open("):
        assert reader not in module_source
    for function in ("build", "load"):
        assert "TrainingConfig" not in inspect.getsource(
            getattr(build_module, function)
        )


def test_load_is_build_for_the_states_elements_followed_by_the_state():
    """One construction path: ``load`` calls ``build`` once, then
    ``load_canonical_state`` once, and ``build`` loads nothing."""
    assert "load_canonical_state" not in _called_names("build")
    assert _called_names("load") == {
        "_neutral_constants",
        "_saved_elements",
        "build",
        "load_canonical_state",
    }


def test_a_built_model_has_every_learned_weight_at_zero():
    model = build(
        tiny_config(), tiny_constants(), backend=BACKEND, dtypes=tiny_dtypes()
    )
    learned = list(model.parameters())
    assert learned
    assert all(not parameter.any() for parameter in learned)


def test_one_seed_gives_one_canonical_state():
    first, second = canonical_state(tiny_model(3)), canonical_state(tiny_model(3))
    assert first.keys() == second.keys()
    for path, tensors in first.items():
        for name, tensor in tensors.items():
            assert torch.equal(tensor, second[path][name]), (path, name)


# ---------------------------------------------------------------------------
# Building from the data
# ---------------------------------------------------------------------------


def test_the_elements_are_held_as_an_ascending_table_whatever_their_order():
    constants = tiny_constants(e0s={8: -2041.3, 1: -13.6, 29: -1.0, 6: -1030.0})
    model = build(tiny_config(), constants, backend=BACKEND, dtypes=tiny_dtypes())
    assert model.backbone.element_embedding.atomic_numbers.tolist() == [1, 6, 8, 29]
    assert _energy(model).e0_table.tolist() == [[-13.6, -1030.0, -2041.3, -1.0]]


def test_build_puts_the_constants_in_the_configs_head_order_by_name():
    """Constants resolved in another head order give each head its own."""
    constants = tiny_constants(("pbe", "mp2"))
    scale_shift = constants.scale_shift.model_copy(update={"scale": (0.5, 2.0)})
    swapped = constants.model_copy(
        update={"scale_shift": scale_shift.in_order(("mp2", "pbe"))}
    )
    model = build(
        tiny_config(("pbe", "mp2")), swapped, backend=BACKEND, dtypes=tiny_dtypes()
    )
    assert _energy(model).scale.tolist() == [0.5, 2.0]


def test_build_refuses_a_standardized_input_without_a_standardization_by_name():
    with pytest.raises(ValueError, match=r"elec_temp.*InputStandardization"):
        build(
            _standardized_config(),
            tiny_constants(),
            backend=BACKEND,
            dtypes=tiny_dtypes(),
        )


def test_a_model_without_an_energy_builds_from_the_same_arguments():
    model = build(
        tiny_config(observables=DIPOLE_ALONE),
        tiny_constants(),
        backend=BACKEND,
        dtypes=tiny_dtypes(),
    )
    assert list(model.outputs.observables) == ["dipole"]
    assert not [
        name
        for tensors in canonical_state(model).values()
        for name in tensors
        if name in ("e0_table", "scale", "shift")
    ]
    initialize_model_weights(model, 0)
    assert model(cluster()).get("dipole").shape == (1, 3)


# ---------------------------------------------------------------------------
# The pair repulsion
# ---------------------------------------------------------------------------


def test_a_model_has_no_pair_repulsion_unless_its_section_names_one():
    assert build_pair_repulsion(tiny_config(), precision=precision()) is None
    assert _energy(tiny_model()).pair_repulsion is None


@pytest.mark.parametrize("scaled", [False, True])
def test_the_zbl_repulsion_is_built_for_the_energy_with_the_cutoffs_order(scaled):
    config = tiny_config(
        pair_repulsion=ZBLPairRepulsionConfig(scaled=scaled),
        cutoff=PolynomialCutoffConfig(polynomial_order=5),
    )
    repulsion = build_pair_repulsion(config, precision=precision())
    assert isinstance(repulsion, ZBLBasis)
    assert repulsion.polynomial_order == 5
    model = build(config, tiny_constants(), backend=BACKEND, dtypes=tiny_dtypes())
    energy = _energy(model)
    assert isinstance(energy.pair_repulsion, ZBLBasis)
    assert energy.zbl_in_scale_shift is scaled
    assert not [
        name for name, _ in model.backbone.named_modules() if "repulsion" in name
    ]


def test_the_pair_repulsion_adds_to_the_energy():
    """Two atoms well inside their covalent radii, where the term is live."""
    graph = cluster()
    graph["positions"] = graph["positions"] * 0.2
    energies = []
    for section in ({"kind": "none"}, {"kind": "zbl"}):
        model = build(
            tiny_config(pair_repulsion=section),
            tiny_constants(),
            backend=BACKEND,
            dtypes=tiny_dtypes(),
        )
        initialize_model_weights(model, 0)
        energies.append(model(graph).get("energy"))
    assert float(energies[1] - energies[0]) > 0.0


# ---------------------------------------------------------------------------
# Loading a saved model
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "config"),
    [
        (lambda: tiny_model(1), tiny_config),
        (lambda: _standardized_model(1), _standardized_config),
        (
            lambda: tiny_model(1, heads=("pbe", "mp2")),
            lambda: tiny_config(("pbe", "mp2")),
        ),
    ],
    ids=["energy", "standardized_input", "two_heads"],
)
def test_a_saved_state_gives_the_saved_model_without_any_data(model, config):
    saved = model()
    state = canonical_state(saved)
    loaded = load(config(), state, backend=BACKEND, dtypes=tiny_dtypes())
    restored = canonical_state(loaded)
    assert restored.keys() == state.keys()
    for path, tensors in state.items():
        for name, tensor in tensors.items():
            assert torch.equal(restored[path][name], tensor), (path, name)
    graph = _graph()
    assert torch.equal(loaded(graph).get("energy"), saved(graph).get("energy"))


CONSTANT_TENSORS = [
    ("outputs.observables.energy", "e0_table"),
    ("outputs.observables.energy", "scale"),
    ("outputs.observables.energy", "shift"),
    ("backbone.interactions.0.body.normalization", "neighbours"),
    ("backbone.interactions.1.body.normalization", "neighbours"),
    ("backbone.element_embedding", "weight"),
]


def _without(state, path, name):
    changed = {key: dict(tensors) for key, tensors in state.items()}
    del changed[path][name]
    return changed


@pytest.mark.parametrize(("path", "name"), CONSTANT_TENSORS)
def test_a_state_that_lacks_a_constant_is_refused_by_name(path, name):
    state = _without(canonical_state(tiny_model()), path, name)
    with pytest.raises(ValueError, match=f"{path}: missing '{name}'"):
        load(tiny_config(), state, backend=BACKEND, dtypes=tiny_dtypes())


@pytest.mark.parametrize("name", ["mean", "std"])
def test_a_state_that_lacks_an_inputs_standardization_is_refused_by_name(name):
    state = canonical_state(_standardized_model())
    (path,) = [path for path, tensors in state.items() if name in tensors]
    with pytest.raises(ValueError, match=f"{path}: missing '{name}'"):
        load(
            _standardized_config(),
            _without(state, path, name),
            backend=BACKEND,
            dtypes=tiny_dtypes(),
        )


def test_a_loaded_model_holds_the_saved_constants():
    """None of them is 0 or 1 here, the values the model is built with."""
    loaded = load(
        _standardized_config(),
        canonical_state(_standardized_model()),
        backend=BACKEND,
        dtypes=tiny_dtypes(),
    )
    energy = _energy(loaded)
    assert energy.e0_table.tolist() == [list(E0S.values())]
    assert float(energy.scale) == 0.5
    neighbours = {
        float(buffer)
        for name, buffer in loaded.named_buffers()
        if name.endswith(".neighbours")
    }
    assert neighbours == {4.0}
    feature_embedding = loaded.backbone.feature_embedding
    assert feature_embedding is not None
    standardization = {
        name.rsplit(".", 1)[-1]: float(buffer)
        for name, buffer in feature_embedding.named_buffers()
    }
    assert standardization == {"mean": 0.5, "std": 0.25}


@pytest.mark.parametrize(
    "layer",
    [
        AgnosticInteractionConfig(residual=False),
        AgnosticInteractionConfig(density=True),
        NonlinearInteractionConfig(),
    ],
    ids=["average", "density", "nonlinear"],
)
def test_loading_replaces_every_tensor_the_model_was_built_with(layer):
    """Every parameter and buffer, the ones that are not saved included, is
    the saved model's, so no neutral constant is left."""
    config = tiny_config(
        observables=TEMPERATURE_CATALOGUE,
        embedding_features=(TEMPERATURE,),
        layers=(LayerConfig(interaction=layer),) * 2,
        pair_repulsion=ZBLPairRepulsionConfig(scaled=True),
    )
    saved = build(
        config,
        tiny_constants(input_standardization=STANDARDIZATION),
        backend=BACKEND,
        dtypes=tiny_dtypes(),
    )
    initialize_model_weights(saved, 0)
    loaded = load(config, canonical_state(saved), backend=BACKEND, dtypes=tiny_dtypes())
    expected = dict([*saved.named_parameters(), *saved.named_buffers()])
    held = dict([*loaded.named_parameters(), *loaded.named_buffers()])
    assert held.keys() == expected.keys()
    differing = [name for name in held if not torch.equal(held[name], expected[name])]
    assert differing == []


def test_a_state_whose_element_table_is_out_of_order_is_refused():
    """No model saves one, and its energies and weights follow it."""
    state = canonical_state(tiny_model())
    embedding = state["backbone.element_embedding"]
    state["backbone.element_embedding"] = embedding | {
        "atomic_numbers": embedding["atomic_numbers"].flip(0)
    }
    with pytest.raises(ValueError, match="not strictly ascending"):
        load(tiny_config(), state, backend=BACKEND, dtypes=tiny_dtypes())


def test_a_state_without_an_element_table_is_refused():
    state = canonical_state(tiny_model())
    del state["backbone.element_embedding"]
    with pytest.raises(
        ValueError, match=r"no element table at 'backbone\.element_embedding"
    ):
        load(tiny_config(), state, backend=BACKEND, dtypes=tiny_dtypes())


def test_a_loaded_model_covers_its_own_elements_not_the_runs():
    """A checkpoint of four elements, loaded in a run whose data has three."""
    wide = build(
        tiny_config(),
        tiny_constants(e0s=E0S | {29: -1.5}),
        backend=BACKEND,
        dtypes=tiny_dtypes(),
    )
    initialize_model_weights(wide, 0)
    loaded = load(
        tiny_config(), canonical_state(wide), backend=BACKEND, dtypes=tiny_dtypes()
    )
    table = loaded.backbone.element_embedding.atomic_numbers
    assert table.tolist() == [1, 6, 8, 29]
    layout = model_layout(tiny_config(), table, tiny_dtypes().precision)
    assert layout.atomic_numbers == (1, 6, 8, 29)
    narrow = build(
        tiny_config(), tiny_constants(), backend=BACKEND, dtypes=tiny_dtypes()
    )
    with pytest.raises(ValueError, match="has shape"):
        load_canonical_state(narrow, canonical_state(wide))
    assert set(ELEMENTS) < set(table.tolist())


def test_build_and_load_give_the_same_shape_from_one_config():
    config = tiny_config(
        observables=ObservableCatalogue(
            inputs=DEFAULT_CATALOGUE.inputs,
            observables=(
                *DEFAULT_CATALOGUE.observables,
                ObservableSpec(name="dipole", irreps="1o", per_atom=False, units="e*A"),
            ),
        )
    )
    built = build(config, tiny_constants(), backend=BACKEND, dtypes=tiny_dtypes())
    loaded = load(config, canonical_state(built), backend=BACKEND, dtypes=tiny_dtypes())
    assert built.backbone.layer_irreps == loaded.backbone.layer_irreps
    assert built.backbone.layer_irreps[-1] == "4x0e+4x1o"


#: The saved paths of the tiny energy model: the checkpoint format.
TINY_MODEL_PATHS = {
    "backbone.element_embedding",
    *(
        f"backbone.interactions.{layer}.{part}"
        for layer in (0, 1)
        for part in (
            "body.linear_up",
            "body.radial_mlp",
            "body.linear",
            "body.normalization",
            "skip",
        )
    ),
    *(
        f"backbone.products.{layer}.{op}"
        for layer in (0, 1)
        for op in ("contraction", "linear")
    ),
    "outputs.observables.energy",
}


def test_the_saved_paths_are_the_checkpoint_format():
    paths = set(canonical_state(tiny_model()))
    readouts = {path for path in paths if ".readout." in path}
    assert paths - readouts == TINY_MODEL_PATHS
    assert readouts
    assert all(
        path.startswith("outputs.observables.energy.readout.heads.0.maps.")
        for path in readouts
    )


@fp64_only
@pytest.mark.parametrize(
    ("saved_under", "loaded_under"),
    [(ReferenceBackend, _DerivedBackend), (_DerivedBackend, ReferenceBackend)],
    ids=["reference_to_other", "other_to_reference"],
)
def test_a_state_saved_under_one_backend_loads_under_another(saved_under, loaded_under):
    saved = build(
        tiny_config(), tiny_constants(), backend=saved_under(), dtypes=tiny_dtypes()
    )
    initialize_model_weights(saved, 5)
    state = canonical_state(saved)
    loaded = load(tiny_config(), state, backend=loaded_under(), dtypes=tiny_dtypes())
    restored = canonical_state(loaded)
    assert restored.keys() == state.keys()
    for path, tensors in state.items():
        for name, tensor in tensors.items():
            assert torch.equal(restored[path][name], tensor), (path, name)
    graph = cluster()
    assert_close(
        loaded(graph).get("energy"), saved(graph).get("energy"), "another backend"
    )
    drawn = build(
        tiny_config(), tiny_constants(), backend=loaded_under(), dtypes=tiny_dtypes()
    )
    initialize_model_weights(drawn, 5)
    for path, tensors in canonical_state(drawn).items():
        for name, tensor in tensors.items():
            assert torch.equal(tensor, state[path][name]), (path, name)


def test_a_state_loads_into_a_model_of_another_precision():
    """The tensors are cast as they are copied in."""
    other = "float32" if precision() == "float64" else "float64"
    saved = tiny_model(1)
    loaded = load(
        tiny_config(),
        canonical_state(saved),
        backend=BACKEND,
        dtypes=model_dtypes(other, node_energy_dtype="float64", device="cpu"),
    )
    dtype = TORCH_DTYPES[other]
    assert {parameter.dtype for parameter in loaded.parameters()} == {dtype}
    graph = cluster()
    cast = {
        key: value.to(dtype) if value.is_floating_point() else value
        for key, value in graph.items()
    }
    torch.testing.assert_close(
        loaded(cast).get("energy").double(),
        saved(graph).get("energy").double(),
        rtol=1e-4,
        atol=1e-4,
    )
