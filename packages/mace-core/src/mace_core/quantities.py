"""Field types for the quantities several records hold.

A model's element table, a dataset's element table and the keys of an E0
table are the same quantity, and so are a model's cutoff, the cutoff a
dataset's statistics were counted at and the one its neighbour lists were
searched at. Each is typed once here, so the records that hold one cannot
disagree on what a valid value is.

A record holds its element table as :data:`ElementTable`, and code that
takes one from a caller reads it through :func:`atomic_numbers_of` or
:func:`element_table`, so every table is checked by the same rules.

An atomic number is an ``int``, never a ``bool``, a ``float`` or a string;
:data:`AtomicNumberKey`, the key of a mapping by atomic number, also takes any
integer, such as a numpy one, and the decimal string JSON writes every key as.
A cutoff is a real number, or a string that is exactly a decimal number, as
a command-line override hands one over; never a ``bool`` of any kind, bytes,
or a string with spaces or digit separators.
"""

from __future__ import annotations

import operator
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Annotated, Any, SupportsIndex

import numpy as np
from pydantic import (
    AfterValidator,
    BeforeValidator,
    Field,
    TypeAdapter,
    ValidationError,
)

__all__ = [
    "LAST_ELEMENT",
    "AtomicNumber",
    "AtomicNumberKey",
    "Cutoff",
    "ElementTable",
    "as_cutoff",
    "atomic_numbers_of",
    "element_table",
]

#: The highest atomic number of an element.
LAST_ELEMENT = 118

#: An element by its atomic number, 1 to 118. Zero marks a padding atom and
#: is never an element.
AtomicNumber = Annotated[int, Field(strict=True, ge=1, le=LAST_ELEMENT)]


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


def atomic_numbers_of(atomic_numbers: Iterable[SupportsIndex]) -> tuple[int, ...]:
    """The elements ``atomic_numbers`` names, as plain integers in the order
    given.

    An array or a tensor is read through its ``tolist``, and any integer
    type is taken, such as a numpy one.

    Raises:
        ValueError: Naming ``atomic_numbers``, if it is not an iterable of
            atomic numbers, names no element, or holds an entry that is not an
            integer from 1 to 118. Zero marks a padding atom and is never an
            element, and a boolean is not an integer here. A mapping, a string
            and bytes are refused rather than read as their keys, characters
            or bytes.
    """
    tolist = getattr(atomic_numbers, "tolist", None)
    if callable(tolist):
        atomic_numbers = tolist()
    if isinstance(atomic_numbers, (Mapping, str, bytes)):
        raise ValueError(
            f"atomic_numbers: the element table is a sequence of atomic "
            f"numbers, not a {type(atomic_numbers).__name__}."
        )
    try:
        entries = list(atomic_numbers)
    except TypeError:
        raise ValueError(
            f"atomic_numbers: the element table is a sequence of atomic "
            f"numbers, not {atomic_numbers!r}."
        ) from None
    invalid = [
        entry
        for entry in entries
        if isinstance(entry, bool) or not isinstance(entry, SupportsIndex)
    ]
    if invalid:
        raise ValueError(
            f"atomic_numbers: the element table {entries!r} holds "
            f"{invalid!r}, which are not atomic numbers."
        )
    numbers = [operator.index(entry) for entry in entries]
    if not numbers:
        raise ValueError(
            "atomic_numbers: the element table is empty; a model names at "
            "least one element."
        )
    outside = [number for number in numbers if not 1 <= number <= LAST_ELEMENT]
    if outside:
        raise ValueError(
            f"atomic_numbers: the element table {numbers} holds {outside}, "
            f"outside the atomic numbers 1 to {LAST_ELEMENT}. Padding atoms "
            f"carry 0, which is never an element."
        )
    return tuple(numbers)


def element_table(atomic_numbers: Iterable[SupportsIndex]) -> tuple[int, ...]:
    """The elements ``atomic_numbers`` names, ascending and each once: a
    valid :data:`ElementTable` of them.

    Raises:
        ValueError: For the reasons :func:`atomic_numbers_of` gives.
    """
    return tuple(sorted(set(atomic_numbers_of(atomic_numbers))))


_DECIMAL = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


def _a_number(value: Any) -> float:
    if isinstance(value, str) and _DECIMAL.fullmatch(value):
        return float(value)
    if not isinstance(value, bool | np.bool_ | str | bytes | bytearray):
        try:
            return float(value)
        except (TypeError, ValueError):
            pass
    raise ValueError(f"a cutoff is a distance in Angstrom, not {value!r}")


#: A neighbour cutoff in Angstrom: positive and finite. A pair is a neighbour
#: when its distance is strictly below it.
Cutoff = Annotated[
    float,
    BeforeValidator(_a_number),
    Field(strict=True, gt=0, allow_inf_nan=False),
]

_CUTOFF: TypeAdapter[float] = TypeAdapter(Cutoff)


def as_cutoff(value: object) -> float:
    """``value`` as a :data:`Cutoff`, for code that takes one outside a record.

    Raises:
        ValueError: unless ``value`` is a positive, finite distance.
    """
    try:
        return _CUTOFF.validate_python(value)
    except ValidationError:
        raise ValueError(
            f"cutoff is {value!r}. Expected a positive, finite distance in Angstrom."
        ) from None
