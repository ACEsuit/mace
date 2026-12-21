"""A model's constants: one record, checked where it is made, and read back
out of a saved state."""

import numpy as np
import pytest
from mace_core.config import ContinuousFeatureConfig, ModelConfig
from mace_core.data import (
    InputStandardization,
    ModelConstants,
    ResolvedE0s,
    ResolvedScaleShift,
)
from mace_core.observables import DEFAULT_CATALOGUE, InputSpec, ObservableCatalogue
from pydantic import ValidationError

E0S = {1: -13.6, 8: -2041.3}


def _e0s(**values):
    values = values or {"water": E0S}
    return ResolvedE0s(values=values, provenance=dict.fromkeys(values, "table"))


def _constants(**fields):
    return ModelConstants.model_validate(
        {
            "elements": frozenset(E0S),
            "avg_num_neighbors": 4.0,
            "e0s": _e0s(),
            "scale_shift": ResolvedScaleShift(
                heads=("water",), scale=(0.5,), shift=(0.1,)
            ),
            **fields,
        }
    )


def test_the_record_round_trips_through_json():
    constants = _constants(
        input_standardization={"elec_temp": InputStandardization(mean=300.0, std=50.0)}
    )
    assert ModelConstants.model_validate_json(constants.model_dump_json()) == constants


def test_the_scale_and_shift_and_the_e0s_name_the_same_heads():
    with pytest.raises(
        ValidationError,
        match=r"for the heads \['water'\] and the isolated-atom energies "
        r"are resolved for \['mp2', 'water'\]",
    ):
        _constants(e0s=_e0s(water=E0S, mp2=E0S))


def test_a_head_without_an_energy_for_an_element_of_the_model_is_refused():
    with pytest.raises(
        ValidationError,
        match=r"head 'water' has no isolated-atom energy for the elements \[6\]",
    ):
        _constants(elements=frozenset({1, 6, 8}))


@pytest.mark.parametrize("count", [0.0, -1.0, float("nan")])
def test_the_neighbour_count_is_positive(count):
    with pytest.raises(ValidationError, match="avg_num_neighbors"):
        _constants(avg_num_neighbors=count)


# ---------------------------------------------------------------------------
# Read back out of a saved state
# ---------------------------------------------------------------------------

TEMPERATURE_CATALOGUE = ObservableCatalogue(
    inputs=(
        *DEFAULT_CATALOGUE.inputs,
        InputSpec(name="elec_temp", irreps="0e", per_atom=False, units="1"),
    ),
    observables=DEFAULT_CATALOGUE.observables,
)


def _config(**settings):
    return ModelConfig(r_max=4.0, scale_shift={"pbe": {}, "mp2": {}}, **settings)


def _state(**changed):
    """What a two-head model of hydrogen and oxygen saves of its constants,
    with float32 and float64 tensors as a model of mixed dtypes holds them."""
    state = {
        "backbone.element_embedding": {"atomic_numbers": np.array([1, 8])},
        "backbone.interactions.0.body.normalization": {
            "neighbours": np.array(12.5, dtype=np.float32)
        },
        "backbone.interactions.1.body.normalization": {
            "neighbours": np.array(12.5, dtype=np.float32)
        },
        "outputs.observables.energy": {
            "e0_table": np.array([[-13.6, -2041.3], [-13.5, -2041.0]]),
            "scale": np.array([0.5, 2.0], dtype=np.float32),
            "shift": np.array([0.25, -0.75], dtype=np.float32),
        },
    }
    return state | changed


def test_the_constants_of_a_saved_state_are_the_ones_it_holds():
    constants = ModelConstants.from_canonical_state(_config(), _state())
    assert constants.elements == frozenset({1, 8})
    assert constants.avg_num_neighbors == 12.5
    assert constants.heads == ("pbe", "mp2")
    assert constants.e0s.values == {
        "pbe": {1: -13.6, 8: -2041.3},
        "mp2": {1: -13.5, 8: -2041.0},
    }
    assert set(constants.e0s.provenance.values()) == {"saved_model"}
    assert constants.scale_shift.scale == (0.5, 2.0)
    assert constants.scale_shift.shift == (0.25, -0.75)
    assert constants.input_standardization == {}


def test_a_standardized_input_is_read_at_its_features_position():
    config = _config(
        observables=TEMPERATURE_CATALOGUE,
        embedding_features=(
            ContinuousFeatureConfig(name="elec_temp", embedding_dim=3),
        ),
    )
    state = _state(
        **{
            "backbone.feature_embedding.embeddings.0": {
                "mean": np.array(300.0),
                "std": np.array(50.0),
            }
        }
    )
    constants = ModelConstants.from_canonical_state(config, state)
    assert constants.input_standardization == {
        "elec_temp": InputStandardization(mean=300.0, std=50.0)
    }


def test_the_energy_constants_are_found_inside_a_readout_group():
    state = _state()
    state["outputs.observables.energy+charges.members.energy"] = state.pop(
        "outputs.observables.energy"
    )
    constants = ModelConstants.from_canonical_state(_config(), state)
    assert constants.scale_shift.scale == (0.5, 2.0)


def test_a_constant_the_state_does_not_hold_is_neutral():
    """A model without an energy whose blocks all learn their density."""
    state = {"backbone.element_embedding": {"atomic_numbers": np.array([8, 1])}}
    constants = ModelConstants.from_canonical_state(_config(), state)
    assert constants.avg_num_neighbors == 1.0
    assert constants.e0s.values == {head: {1: 0.0, 8: 0.0} for head in ("pbe", "mp2")}
    assert constants.scale_shift.scale == (1.0, 1.0)
    assert constants.scale_shift.shift == (0.0, 0.0)


def test_a_state_without_an_element_table_is_refused():
    state = _state()
    del state["backbone.element_embedding"]
    with pytest.raises(
        ValueError, match=r"no element table at 'backbone\.element_embedding"
    ):
        ModelConstants.from_canonical_state(_config(), state)


def test_differing_neighbour_counts_are_refused():
    state = _state(
        **{"backbone.interactions.1.body.normalization": {"neighbours": np.array(3.0)}}
    )
    with pytest.raises(ValueError, match="different neighbour counts"):
        ModelConstants.from_canonical_state(_config(), state)


def test_energy_constants_of_other_heads_or_elements_are_refused():
    one_head = ModelConfig(r_max=4.0)
    with pytest.raises(ValueError, match=r"the config has the 1 head\(s\)"):
        ModelConstants.from_canonical_state(one_head, _state())
    three_elements = _state(
        **{"backbone.element_embedding": {"atomic_numbers": np.array([1, 6, 8])}}
    )
    with pytest.raises(ValueError, match=r"element table 3 element\(s\)"):
        ModelConstants.from_canonical_state(_config(), three_elements)


def test_two_modules_saving_isolated_atom_energies_are_refused():
    state = _state()
    state["outputs.observables.other"] = state["outputs.observables.energy"]
    with pytest.raises(ValueError, match="a model has one energy"):
        ModelConstants.from_canonical_state(_config(), state)


@pytest.mark.parametrize("name", ["scale", "shift"])
def test_a_scale_or_shift_of_another_length_is_refused(name):
    state = _state()
    state["outputs.observables.energy"] = state["outputs.observables.energy"] | {
        name: np.array([0.5])
    }
    with pytest.raises(ValueError, match=rf"1 {name}\(s\)"):
        ModelConstants.from_canonical_state(_config(), state)


def test_only_a_standardized_feature_has_a_standardization():
    """A feature whose position holds no mean and standard deviation is
    given 0 and 1; a feature that is not standardized has no entry."""
    config = _config(
        observables=TEMPERATURE_CATALOGUE,
        embedding_features=(
            ContinuousFeatureConfig(name="elec_temp", embedding_dim=3),
        ),
    )
    constants = ModelConstants.from_canonical_state(config, _state())
    assert constants.input_standardization == {
        "elec_temp": InputStandardization(mean=0.0, std=1.0)
    }
    raw = config.model_copy(
        update={
            "embedding_features": (
                ContinuousFeatureConfig(
                    name="elec_temp", embedding_dim=3, normalization="none"
                ),
            )
        }
    )
    assert (
        ModelConstants.from_canonical_state(raw, _state()).input_standardization == {}
    )
