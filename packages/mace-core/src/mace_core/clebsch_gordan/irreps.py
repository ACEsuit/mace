"""Irreducible representations of O(3), and the algebra over them.

No e3nn. The parsing grammar is the project's ``<mul>x<l><parity>`` one; what
this module adds on top is the part that is algebra rather than syntax: a total
order, dimensions, and the selection rules for a tensor product.

**The total order is a decision, not an inheritance.** It is the order the
coupling paths are enumerated in, which is to say it is the order the weights
sit in on disk. It is defined here as ascending degree, and even parity before
odd at equal degree, because that is the textbook reading order and because a
convention the project can state in one line is worth more than one it has to
measure out of a library.
"""

from __future__ import annotations

import numbers
import re
from collections.abc import Iterator
from dataclasses import dataclass

__all__ = ["IRREPS_GRAMMAR", "Irrep", "Irreps", "IrrepsError"]

IRREPS_GRAMMAR = (
    "a '+'-separated sum of terms, each '<l><parity>' or "
    "'<multiplicity>x<l><parity>', where <l> is a non-negative integer and "
    "<parity> is 'e' (even) or 'o' (odd). For example '0e', '1o', '0e+2e', "
    "'128x0e+128x1o'."
)

_TERM = re.compile(r"(?:(\d+)x)?(\d+)([eo])", re.ASCII)
_SINGLE = re.compile(r"(\d+)([eo])", re.ASCII)


class IrrepsError(ValueError):
    """A value that is not a well-formed irrep or irreps declaration."""


def _is_integer(value: object) -> bool:
    """An integer, and not a bool: ``True`` would otherwise pass as degree 1."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


@dataclass(frozen=True, order=False)
class Irrep:
    """One irreducible representation, of degree ``degree`` and parity ``parity``.

    Attributes:
        degree: The rotation order ``l``, a non-negative integer. Spans
            ``2l + 1`` components.
        parity: The integer ``+1`` for even under inversion, ``-1`` for odd.

    Raises:
        IrrepsError: If ``degree`` is not a non-negative integer or ``parity``
            is not ``+1`` or ``-1``. Bools and floats are refused rather than
            coerced, so ``Irrep(1.5, 1)`` and ``Irrep(True, 1)`` both raise.
    """

    degree: int
    parity: int

    def __post_init__(self) -> None:
        if not _is_integer(self.degree) or self.degree < 0:
            raise IrrepsError(
                f"degree must be a non-negative integer, got {self.degree!r}. "
                f"Pass the rotation order l, for example Irrep(2, 1)."
            )
        if not _is_integer(self.parity) or self.parity not in (1, -1):
            raise IrrepsError(
                f"parity must be the integer 1 (even) or -1 (odd), got {self.parity!r}."
            )
        object.__setattr__(self, "degree", int(self.degree))
        object.__setattr__(self, "parity", int(self.parity))

    @classmethod
    def parse(cls, text: str) -> Irrep:
        """Parse one irrep written ``<l><parity>``, such as ``"1o"``.

        Stricter than :meth:`Irreps.parse` on purpose: a multiplicity, a
        ``+`` or surrounding whitespace means the caller passed a declaration
        where one irrep was expected, and dropping the rest would silently
        answer a different question.

        Raises:
            IrrepsError: If ``text`` is anything else. The message quotes it.
        """
        match = _SINGLE.fullmatch(text) if isinstance(text, str) else None
        if match is None:
            raise IrrepsError(
                f"{text!r} is not a single irrep. Expected '<l><parity>' with "
                f"no multiplicity, no '+' and no spaces, for example '0e' or '1o'."
            )
        degree, parity = match.groups()
        return cls(int(degree), 1 if parity == "e" else -1)

    @property
    def dimension(self) -> int:
        return 2 * self.degree + 1

    def __str__(self) -> str:
        return f"{self.degree}{'e' if self.parity == 1 else 'o'}"

    def __lt__(self, other: Irrep) -> bool:
        """Ascending degree, even before odd at equal degree.

        This order is the path order and therefore the weight order on disk.
        """
        return (self.degree, -self.parity) < (other.degree, -other.parity)

    def couple(self, other: Irrep) -> Iterator[Irrep]:
        """Every irrep the tensor product with ``other`` contains, in order.

        The triangle inequality on the degrees, and parities multiply. Each
        appears exactly once, which is what makes O(3) simply reducible.
        """
        for degree in range(
            abs(self.degree - other.degree), self.degree + other.degree + 1
        ):
            yield Irrep(degree, self.parity * other.parity)


@dataclass(frozen=True)
class Irreps:
    """A direct sum of irreps with multiplicities, in the order written.

    The order is preserved rather than sorted: it is the layout of the values
    themselves, and sorting it would silently move every weight.

    Attributes:
        terms: ``(multiplicity, irrep)`` pairs, at least one, each multiplicity
            an integer of at least 1.

    Raises:
        IrrepsError: If there are no terms, a term is not a
            ``(multiplicity, Irrep)`` pair, or a multiplicity is not a positive
            integer. A term with multiplicity 0 is refused rather than kept,
            because it would still answer ``ir in irreps`` with yes while
            contributing no components.
    """

    terms: tuple[tuple[int, Irrep], ...]

    def __post_init__(self) -> None:
        terms = tuple(tuple(term) for term in self.terms)
        if not terms:
            raise IrrepsError(f"the declaration is empty. Expected {IRREPS_GRAMMAR}")
        for term in terms:
            if len(term) != 2 or not isinstance(term[1], Irrep):
                raise IrrepsError(
                    f"{term!r} is not a (multiplicity, Irrep) pair, for example "
                    f"(16, Irrep(0, 1))."
                )
            multiplicity, irrep = term
            if not _is_integer(multiplicity) or multiplicity < 1:
                raise IrrepsError(
                    f"the multiplicity of {irrep} is {multiplicity!r}, and it must "
                    f"be an integer of at least 1. Leave the term out instead of "
                    f"declaring it with no copies."
                )
        object.__setattr__(
            self, "terms", tuple((int(mul), irrep) for mul, irrep in terms)
        )

    @classmethod
    def parse(cls, text: str) -> Irreps:
        """Parse a declaration such as ``"128x0e+128x1o"``.

        Raises:
            IrrepsError: If the declaration is empty, a term is malformed, or a
                term has multiplicity 0. The message quotes the offending term.
        """
        if not text or not text.strip():
            raise IrrepsError(f"the declaration is empty. Expected {IRREPS_GRAMMAR}")
        terms = []
        for piece in text.split("+"):
            match = _TERM.fullmatch(piece.strip())
            if match is None:
                raise IrrepsError(
                    f"{piece.strip()!r} is not a valid term in {text!r}. "
                    f"Expected {IRREPS_GRAMMAR}"
                )
            multiplicity, degree, parity = match.groups()
            if multiplicity is not None and int(multiplicity) == 0:
                raise IrrepsError(
                    f"{piece.strip()!r} in {text!r} declares no copies of its "
                    f"irrep. Leave the term out, or give it a multiplicity of at "
                    f"least 1."
                )
            terms.append(
                (
                    1 if multiplicity is None else int(multiplicity),
                    Irrep(int(degree), 1 if parity == "e" else -1),
                )
            )
        return cls(tuple(terms))

    @classmethod
    def spherical_harmonics(cls, lmax: int) -> Irreps:
        """One copy of each degree up to ``lmax``, with parity ``(-1)^l``.

        ``1x0e+1x1o+1x2e+...``: the irreps the spherical harmonics up to
        ``lmax`` carry.

        Raises:
            IrrepsError: If ``lmax`` is not a non-negative integer.
        """
        if not _is_integer(lmax) or lmax < 0:
            raise IrrepsError(
                f"lmax={lmax!r}; the highest degree is a non-negative integer."
            )
        return cls(
            tuple((1, Irrep(degree, (-1) ** degree)) for degree in range(lmax + 1))
        )

    @property
    def distinct(self) -> frozenset[Irrep]:
        """The irreps present, whatever their multiplicity and order."""
        return frozenset(irrep for _, irrep in self.terms)

    def with_channels(self, num_channels: int) -> Irreps:
        """``num_channels`` channels of this declaration, grouped by irrep.

        Each multiplicity times ``num_channels``, the terms in the same order:
        ``0e+1o`` with 8 channels is ``8x0e+8x1o``.

        Raises:
            IrrepsError: If ``num_channels`` is not a positive integer.
        """
        if not _is_integer(num_channels) or num_channels < 1:
            raise IrrepsError(
                f"num_channels={num_channels!r}; it is an integer of at least 1."
            )
        return Irreps(tuple((num_channels * mul, ir) for mul, ir in self.terms))

    def split_channels(self) -> tuple[Irreps, int]:
        """One channel of this declaration and the number of channels, the
        inverse of :meth:`with_channels`.

        ``8x0e+8x1o`` is ``0e+1o`` with 8 channels.

        Raises:
            IrrepsError: If the declaration is empty or its terms do not share
                one multiplicity, since it is then no whole number of channels
                of anything.
        """
        multiplicities = {mul for mul, _ in self.terms}
        if len(multiplicities) != 1:
            raise IrrepsError(
                f"{str(self)!r} is not a number of channels of one declaration; "
                f"its terms have the multiplicities {sorted(multiplicities)} and "
                f"have to share one."
            )
        (num_channels,) = multiplicities
        return Irreps(tuple((1, ir) for _, ir in self.terms)), num_channels

    @property
    def dimension(self) -> int:
        """The total number of components."""
        return sum(mul * ir.dimension for mul, ir in self.terms)

    def multiplicity(self, ir: Irrep) -> int:
        """How many copies of ``ir`` the declaration holds, over every term."""
        return sum(mul for mul, term_ir in self.terms if term_ir == ir)

    def slices(self) -> Iterator[tuple[slice, Irrep]]:
        """Each term's slice of the flat value vector, in ``mul_ir`` layout.

        ``mul_ir`` means the multiplicity index varies slowest: a ``2x1o`` term
        is two contiguous blocks of three, not three interleaved pairs. It is
        the canonical layout, and the only one this package stores.
        """
        start = 0
        for mul, ir in self.terms:
            for _ in range(mul):
                yield slice(start, start + ir.dimension), ir
                start += ir.dimension

    def __iter__(self) -> Iterator[tuple[int, Irrep]]:
        return iter(self.terms)

    def __contains__(self, ir: Irrep) -> bool:
        return any(term_ir == ir for _, term_ir in self.terms)

    def __str__(self) -> str:
        return "+".join(f"{mul}x{ir}" for mul, ir in self.terms)
