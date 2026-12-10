"""Field types for the quantities several records hold.

A model's element table, a dataset's element table and the keys of an E0
table are the same quantity, and so are a model's cutoff, the cutoff a
dataset's statistics were counted at and the one its neighbour lists were
searched at. Each is typed once here, so the records that hold one cannot
disagree on what a valid value is.

An atomic number is an ``int``, never a ``bool``, a ``float`` or a string;
:data:`AtomicNumberKey`, the key of a mapping by atomic number, also takes any
integer, such as a numpy one, and the decimal string JSON writes every key as.
A cutoff is a number, or the decimal string a command-line override hands
over, and never a ``bool``.
"""

from __future__ import annotations

import operator
from collections.abc import Sequence
from typing import Annotated, SupportsIndex

from pydantic import AfterValidator, BeforeValidator, Field

__all__ = ["AtomicNumber", "AtomicNumberKey", "Cutoff", "ElementTable"]

#: An element by its atomic number, 1 to 118. Zero marks a padding atom and
#: is never an element.
AtomicNumber = Annotated[int, Field(strict=True, ge=1, le=118)]


def _as_a_key(value: object) -> object:
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        return int(value)
    if not isinstance(value, bool) and isinstance(value, SupportsIndex):
        return operator.index(value)
    return value


#: An atomic number as the key of a mapping, such as an E0 table: also any
#: integer type, and the decimal string a JSON file holds it as.
AtomicNumberKey = Annotated[AtomicNumber, BeforeValidator(_as_a_key)]


def _sorted_and_unique(atomic_numbers: Sequence[int]) -> tuple[int, ...]:
    if list(atomic_numbers) != sorted(set(atomic_numbers)):
        raise ValueError(
            f"the element table {list(atomic_numbers)} is not sorted and unique; "
            f"an element's index is its position in the ascending table."
        )
    return tuple(atomic_numbers)


#: The elements a model or a dataset knows, ascending and each once, at least
#: one.
ElementTable = Annotated[
    tuple[AtomicNumber, ...],
    Field(min_length=1),
    AfterValidator(_sorted_and_unique),
]


def _not_a_bool(value: object) -> object:
    if isinstance(value, bool):
        raise ValueError(f"a cutoff is a distance in Angstrom, not {value!r}")
    return value


#: A neighbour cutoff in Angstrom: positive and finite. A pair is a neighbour
#: when its distance is strictly below it.
Cutoff = Annotated[
    float, BeforeValidator(_not_a_bool), Field(gt=0, allow_inf_nan=False)
]
