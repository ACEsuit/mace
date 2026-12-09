"""The field types several records share: what each takes and refuses."""

from __future__ import annotations

import numpy as np
import pytest
from mace_core.config import apply_overrides, parse_overrides
from mace_core.config.model import ModelConfig
from mace_core.quantities import AtomicNumberKey, Cutoff, ElementTable
from pydantic import TypeAdapter, ValidationError

CUTOFF = TypeAdapter(Cutoff)
E0_TABLE = TypeAdapter(dict[AtomicNumberKey, float])
ELEMENTS = TypeAdapter(ElementTable)


@pytest.mark.parametrize("value", [5, 5.0, "5.0"])
def test_a_cutoff_takes_a_number_or_its_decimal_string(value):
    assert CUTOFF.validate_python(value) == 5.0


@pytest.mark.parametrize("value", [True, False, 0, -1.0, float("inf"), "five"])
def test_a_cutoff_that_is_not_a_positive_finite_distance_is_refused(value):
    with pytest.raises(ValidationError):
        CUTOFF.validate_python(value)


def test_the_model_cutoff_takes_a_command_line_override():
    overrides = parse_overrides(["--r_max", "6.0"])
    config = ModelConfig.model_validate(apply_overrides({"r_max": 5.0}, overrides))
    assert config.r_max == 6.0


@pytest.mark.parametrize("key", [8, np.int64(8), np.int8(8), "8"])
def test_an_e0_table_key_takes_any_integer_and_a_json_key(key):
    assert E0_TABLE.validate_python({key: 1.0}) == {8: 1.0}


@pytest.mark.parametrize("key", [8.0, True, "8.0", 0, 119])
def test_an_e0_table_key_that_is_not_an_element_is_refused(key):
    with pytest.raises(ValidationError):
        E0_TABLE.validate_python({key: 1.0})


@pytest.mark.parametrize("table", [(1, 8), [1, 8]])
def test_an_element_table_is_an_ascending_tuple(table):
    assert ELEMENTS.validate_python(table) == (1, 8)


@pytest.mark.parametrize("table", [(), (8, 1), (1, 1), (np.int64(1),), ("1",)])
def test_an_element_table_that_is_not_ascending_integers_is_refused(table):
    with pytest.raises(ValidationError):
        ELEMENTS.validate_python(table)
