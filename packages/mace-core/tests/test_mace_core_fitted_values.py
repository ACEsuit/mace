"""What a model takes from its data: one record, checked once where the data
stage makes it."""

import pytest
from mace_core.data import (
    DatasetStatistics,
    FittedValues,
    InputMoments,
    ResolvedE0s,
)
from pydantic import ValidationError

E0S = {1: -13.6, 8: -2041.3}


def _statistics(atomic_energies=None):
    return DatasetStatistics(
        cutoff=5.0,
        atomic_energies=E0S if atomic_energies is None else atomic_energies,
        e0_source="table",
        n_edges=40,
        n_receivers=10,
        energy_mean=0.1,
        energy_std=0.2,
        rms_forces=0.5,
    )


def _e0s(**values):
    values = values or {"water": E0S}
    return ResolvedE0s(values=values, provenance=dict.fromkeys(values, "table"))


def _fitted(**fields):
    return FittedValues.model_validate(
        {
            "elements": frozenset(E0S),
            "statistics": {"water": _statistics()},
            "e0s": _e0s(),
            **fields,
        }
    )


def test_the_record_round_trips_through_json():
    fitted = _fitted(
        input_moments={"elec_temp": InputMoments(count=4, mean=300.0, std=50.0)}
    )
    assert FittedValues.model_validate_json(fitted.model_dump_json()) == fitted


def test_the_statistics_and_the_e0s_name_the_same_heads():
    with pytest.raises(
        ValidationError,
        match=r"measured for the heads \['water'\] and the isolated-atom energies "
        r"are resolved for \['mp2', 'water'\]",
    ):
        _fitted(e0s=_e0s(water=E0S, mp2=E0S))


def test_a_head_without_an_energy_for_an_element_of_the_model_is_refused():
    with pytest.raises(
        ValidationError,
        match=r"head 'water' has no isolated-atom energy for the elements \[6\]",
    ):
        _fitted(elements=frozenset({1, 6, 8}))


def test_statistics_measured_against_other_energies_are_refused():
    """E0s of zero beside statistics measured against the real ones: the
    scale and shift would belong to other energies."""
    with pytest.raises(
        ValidationError,
        match=r"head 'water': its statistics were measured against other "
        r"isolated-atom energies than its E0s for the elements \[1, 8\]",
    ):
        _fitted(e0s=_e0s(water={1: 0.0, 8: 0.0}))


def test_statistics_may_record_fewer_elements_than_the_e0s():
    fitted = _fitted(statistics={"water": _statistics(atomic_energies={8: -2041.3})})
    assert fitted.statistics["water"].atomic_energies == {8: -2041.3}
