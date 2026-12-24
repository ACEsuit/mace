"""A model's constants: one record, checked where it is made."""

import pytest
from mace_core.data import (
    InputStandardization,
    ModelConstants,
    ResolvedE0s,
    ResolvedScaleShift,
)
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
