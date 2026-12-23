"""Building the outputs and the pair repulsion, and loading a saved model:
the construction path :func:`build` and :func:`load` share, with every value
the data decided either measured or brought by the saved state."""

import re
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
    AgnesiTransformConfig,
    AgnosticInteractionConfig,
    BesselBasisConfig,
    ContinuousFeatureConfig,
    LayerConfig,
    NonlinearInteractionConfig,
    PolynomialCutoffConfig,
    ReadoutConfig,
    ZBLPairRepulsionConfig,
)
from mace_core.data import InputStandardization, ResolvedScaleShift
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


def _energy(model) -> EnergyObservable:
    energy = model.outputs.observables["energy"]
    assert isinstance(energy, EnergyObservable)
    return energy


# ---------------------------------------------------------------------------
# What builds, and what only holds
# ---------------------------------------------------------------------------


def test_a_built_model_has_every_learned_weight_at_zero():
    model = build(
        tiny_config(), tiny_constants(), backend=BACKEND, dtypes=tiny_dtypes()
    )
    learned = list(model.parameters())
    assert learned
    assert all(not parameter.any() for parameter in learned)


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
    the saved model's, so no neutral constant is left. No constant here is 0
    or 1, the values a loaded model is built with."""
    config = tiny_config(
        ("pbe", "mp2"),
        observables=TEMPERATURE_CATALOGUE,
        embedding_features=(TEMPERATURE,),
        layers=(LayerConfig(interaction=layer),) * 2,
        pair_repulsion=ZBLPairRepulsionConfig(scaled=True),
    )
    saved = build(
        config,
        tiny_constants(
            ("pbe", "mp2"),
            input_standardization=STANDARDIZATION,
            scale_shift=ResolvedScaleShift(
                heads=("pbe", "mp2"), scale=(0.5, 2.0), shift=(0.1, -0.2)
            ),
        ),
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


#: The table of saved paths in the target layout, the checkpoint format's
#: documentation.
TARGET_LAYOUT = Path(__file__).resolve().parents[3] / "docs/reforge/target_layout.md"


def _documented_paths() -> list[re.Pattern[str]]:
    """Each path of the table's first column, a placeholder such as ``{N}``
    standing for one path component."""
    rows = [
        line.split("|")[1]
        for line in TARGET_LAYOUT.read_text(encoding="utf-8").splitlines()
        if line.startswith("| `backbone.") or line.startswith("| `outputs.")
    ]
    return [
        re.compile(re.sub(r"\\\{\w+\\\}", r"[^.]+", re.escape(path)) + "$")
        for row in rows
        for path in re.findall(r"`([^`]+)`", row)
    ]


def test_every_saved_path_of_a_full_model_is_documented():
    """A model with every kind of part: a learned density, an average, a
    nonlinear layer, a trainable basis and transform, a standardized feature,
    a gated readout and a readout of the node embedding."""
    config = tiny_config(
        observables=TEMPERATURE_CATALOGUE,
        layers=(
            LayerConfig(
                interaction=AgnosticInteractionConfig(residual=False, density=True)
            ),
            LayerConfig(interaction=AgnosticInteractionConfig()),
            LayerConfig(interaction=NonlinearInteractionConfig()),
        ),
        radial_basis=BesselBasisConfig(trainable=True),
        distance_transform=AgnesiTransformConfig(trainable=True),
        embedding_features=(
            ContinuousFeatureConfig(name="elec_temp", embedding_dim=3),
        ),
        readout=ReadoutConfig(from_embedding=True),
    )
    model = build(
        config,
        tiny_constants(input_standardization=STANDARDIZATION),
        backend=BACKEND,
        dtypes=tiny_dtypes(),
    )
    documented = _documented_paths()
    paths = set(canonical_state(model))
    assert {
        "backbone.edge_embedding.radial_embedding.radial.basis",
        "backbone.edge_embedding.radial_embedding.distance_transform",
        "backbone.interactions.0.body.normalization.density_mlp",
        "backbone.interactions.1.body.normalization",
        "backbone.feature_embedding.embeddings.0",
        "outputs.observables.energy.embedding_readout.heads.0.maps.0",
    } <= paths
    undocumented = sorted(
        path for path in paths if not any(rule.match(path) for rule in documented)
    )
    assert undocumented == []
    contraction = canonical_state(model)["backbone.products.0.contraction"]
    assert set(contraction) == {"weight", "path_counts"}
    assert "`path_counts`" in TARGET_LAYOUT.read_text(encoding="utf-8")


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
