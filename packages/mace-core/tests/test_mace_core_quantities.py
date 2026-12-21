"""The field types several records share: what each takes and refuses."""

from __future__ import annotations

import numpy as np
import pytest
from mace_core.config import apply_overrides, parse_overrides
from mace_core.config.model import ModelConfig
from mace_core.quantities import (
    AtomicNumberKey,
    Cutoff,
    ElementTable,
    as_cutoff,
    atomic_numbers_of,
    element_table,
)
from pydantic import TypeAdapter, ValidationError

CUTOFF = TypeAdapter(Cutoff)
E0_TABLE = TypeAdapter(dict[AtomicNumberKey, float])
ELEMENTS = TypeAdapter(ElementTable)


@pytest.mark.parametrize(
    "value", [5, 5.0, np.float32(5.0), np.int64(5), np.array(5.0), "5.0", "5", "5e0"]
)
def test_a_cutoff_takes_a_number_or_its_decimal_string(value):
    assert CUTOFF.validate_python(value) == 5.0


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        np.True_,
        0,
        -1.0,
        float("inf"),
        float("nan"),
        "five",
        "nan",
        "1_0",
        " 5.0",
        b"5.0",
        np.array([5.0, 6.0]),
        None,
    ],
)
def test_a_cutoff_that_is_not_a_positive_finite_distance_is_refused(value):
    with pytest.raises(ValidationError):
        CUTOFF.validate_python(value)


@pytest.mark.parametrize("value", [np.True_, -1.0, float("nan"), "1_0"])
def test_a_cutoff_outside_a_record_is_refused_naming_it(value):
    with pytest.raises(ValueError, match="positive, finite distance"):
        as_cutoff(value)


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


@pytest.mark.parametrize(
    "atomic_numbers",
    [
        (8, 1, 6),
        [6, 8, 1, 1],
        frozenset({1, 6, 8}),
        iter((8, 6, 1)),
        np.array([8, 1, 6]),
    ],
    ids=["tuple", "repeated", "set", "iterator", "array"],
)
def test_an_element_table_is_made_ascending_with_each_element_once(atomic_numbers):
    table = element_table(atomic_numbers)
    assert table == (1, 6, 8)
    assert all(type(number) is int for number in table)
    assert ELEMENTS.validate_python(table) == table


def test_atomic_numbers_are_read_in_the_order_given():
    assert atomic_numbers_of(np.array([8, 1, 1])) == (8, 1, 1)


@pytest.mark.parametrize(
    ("atomic_numbers", "message"),
    [
        ((), "is empty"),
        ((0, 1), r"holds \[0\], outside the atomic numbers 1 to 118"),
        ((1, 119), r"holds \[119\]"),
        ((1.5, 8), r"holds \[1.5\], which are not atomic numbers"),
        ((True, 8), r"holds \[True\]"),
        (("8",), r"holds \['8'\]"),
        ("18", "not a str"),
        ({1: 0.0}, "not a dict"),
        (8, "not 8"),
    ],
)
@pytest.mark.parametrize("read", [atomic_numbers_of, element_table])
def test_what_is_not_a_table_of_elements_is_refused_by_name(
    read, atomic_numbers, message
):
    with pytest.raises(ValueError, match=f"^atomic_numbers: .*{message}"):
        read(atomic_numbers)
