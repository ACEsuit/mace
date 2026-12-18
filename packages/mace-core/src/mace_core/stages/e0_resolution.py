"""Resolving every head's isolated-atom energies to numbers, once per run."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import assert_never

from mace_core.config.data import E0sAverage, E0sConfig, E0sTable
from mace_core.data.e0s import E0Source, ResolvedE0s
from mace_core.data.splitting import HeadSplit
from mace_core.data.statistics import fit_atomic_energies

__all__ = ["HeadE0Inputs", "model_atomic_numbers", "resolve_e0s"]


@dataclass(frozen=True, eq=False)
class HeadE0Inputs:
    """What one head's isolated-atom energies are resolved from.

    Attributes:
        e0s_config: The head's declaration.
        split: The head's structures. A fit reads its training structures
            only.
        train_atomic_numbers: The elements the head's training structures
            hold.
        valid_atomic_numbers: The elements the head's validation structures
            hold.
    """

    e0s_config: E0sConfig
    split: HeadSplit
    train_atomic_numbers: frozenset[int]
    valid_atomic_numbers: frozenset[int]

    def __post_init__(self) -> None:
        for name in ("train_atomic_numbers", "valid_atomic_numbers"):
            object.__setattr__(self, name, frozenset(getattr(self, name)))


def model_atomic_numbers(heads: Mapping[str, HeadE0Inputs]) -> frozenset[int]:
    """The model's elements: every element of any head's training or
    validation structures, as legacy builds its element table."""
    return frozenset().union(
        *(
            head_inputs.train_atomic_numbers | head_inputs.valid_atomic_numbers
            for head_inputs in heads.values()
        )
    )


def resolve_e0s(heads: Mapping[str, HeadE0Inputs]) -> ResolvedE0s:
    """Every head's isolated-atom energies, from its declaration.

    Called once per run, after the elements are known and before any
    statistic that subtracts the energies is measured. Every head gets an
    energy for every element of the run, :func:`model_atomic_numbers`, since
    the model has one table per head over all of them.

    Raises:
        ValueError: naming ``data.heads.<head>.e0s``, if a table leaves out an
            element of the run, or the fit over the head's training
            structures fails.
    """
    atomic_numbers = model_atomic_numbers(heads)
    values: dict[str, dict[int, float]] = {}
    provenance: dict[str, E0Source] = {}
    for head, head_inputs in heads.items():
        e0s_config = head_inputs.e0s_config
        match e0s_config:
            case E0sTable():
                missing_atomic_numbers = sorted(atomic_numbers - set(e0s_config.values))
                if missing_atomic_numbers:
                    raise ValueError(
                        f"data.heads.{head}.e0s gives no energy for elements "
                        f"{missing_atomic_numbers}. A head's table covers every "
                        f"element of the run, {sorted(atomic_numbers)}."
                    )
                values[head] = {z: e0s_config.values[z] for z in sorted(atomic_numbers)}
            case E0sAverage():
                try:
                    values[head] = fit_atomic_energies(
                        head_inputs.split.train_backend,
                        head_inputs.split.train_indices,
                        atomic_numbers=atomic_numbers,
                    )
                except ValueError as error:
                    raise ValueError(
                        f"data.heads.{head}.e0s fits the isolated-atom energies "
                        f"over the head's training structures: {error}"
                    ) from error
            case _:
                assert_never(e0s_config)
        provenance[head] = e0s_config.kind
    return ResolvedE0s(values=values, provenance=provenance)
