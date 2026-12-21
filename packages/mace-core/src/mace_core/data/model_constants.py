"""The constants of a model: what it holds that is neither learned nor
configured, as one record.

The data stage makes the record from a run's training data, and
:meth:`ModelConstants.from_canonical_state` reads it back out of a saved
model. The model builder takes every such value from here and nowhere else.
It is serialisable, so a run can record what its model was built from.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from mace_core.data.e0s import ResolvedE0s
from mace_core.data.scale_shift import ResolvedScaleShift
from mace_core.heads import HeadName
from mace_core.quantities import AtomicNumber, element_table

if TYPE_CHECKING:
    from mace_core.config.model import ModelConfig

__all__ = [
    "ELEMENT_TABLE_PATH",
    "FEATURE_EMBEDDING_PATH",
    "InputStandardization",
    "ModelConstants",
]

#: Where a model's canonical state holds its element table, as
#: ``atomic_numbers``.
ELEMENT_TABLE_PATH = "backbone.element_embedding"

#: Where it holds the embedding of the feature at ``position`` of the
#: config's ``embedding_features``, with the ``mean`` and ``std`` of a
#: standardized one.
FEATURE_EMBEDDING_PATH = "backbone.feature_embedding.embeddings.{position}"


class InputStandardization(BaseModel):
    """What a standardized embedding feature subtracts from its input and
    divides it by: the input's mean and standard deviation over the training
    data."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mean: FiniteFloat
    std: Annotated[float, Field(ge=0, allow_inf_nan=False)]


class ModelConstants(BaseModel):
    """Every value a model holds that its training data decided.

    Attributes:
        elements: The atomic numbers the model covers. A set: the element
            embedding orders its table, ascending, so one set gives one
            table.
        avg_num_neighbors: The average neighbour count over every head's
            training structures, which a block without a learned density
            divides its messages by.
        e0s: Each head's isolated-atom energies, one for every element.
        scale_shift: Each head's scale and shift, in the model's head order.
        input_standardization: The mean and standard deviation of each input
            the model standardizes, by input name.

    Raises:
        ValueError: naming the heads or the elements, if the scale and shift
            and the E0s name different heads, or a head's E0s leave out an
            element.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    elements: frozenset[AtomicNumber] = Field(min_length=1)
    avg_num_neighbors: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    e0s: ResolvedE0s
    scale_shift: ResolvedScaleShift
    input_standardization: dict[str, InputStandardization] = Field(default_factory=dict)

    @property
    def heads(self) -> tuple[HeadName, ...]:
        """The head names, in the order a graph's ``head`` index counts."""
        return self.scale_shift.heads

    @model_validator(mode="after")
    def _scale_shift_and_e0s_name_the_same_heads(self) -> ModelConstants:
        if set(self.scale_shift.heads) != set(self.e0s.values):
            raise ValueError(
                f"the scale and shift are for the heads "
                f"{sorted(self.scale_shift.heads)} and the isolated-atom "
                f"energies are resolved for {sorted(self.e0s.values)}; every "
                f"head has both."
            )
        return self

    @model_validator(mode="after")
    def _every_head_has_an_energy_per_element(self) -> ModelConstants:
        for head, energies in self.e0s.values.items():
            missing_elements = sorted(self.elements - set(energies))
            if missing_elements:
                raise ValueError(
                    f"head {head!r} has no isolated-atom energy for the elements "
                    f"{missing_elements}, which the model covers."
                )
        return self

    @classmethod
    def from_canonical_state(
        cls, config: ModelConfig, state: Mapping[str, Mapping[str, Any]]
    ) -> ModelConstants:
        """The constants of the saved model ``state`` belongs to.

        A constant the state does not hold is one its model does not read: a
        model without an energy saves no isolated-atom energies, scale or
        shift, and one whose blocks all learn their density saves no neighbour
        count. Such a constant is given as 0 for an energy, a shift or a mean
        and 1 for a scale, a count or a standard deviation. A state that
        lacks a constant its model does read is refused when it is loaded
        into that model.

        Args:
            config: The model section the state was saved with, for its head
                order and its standardized features.
            state: The model's canonical state, ``{module path: {tensor name:
                tensor}}``. Each tensor is read through its ``tolist``.

        Raises:
            ValueError: if the state holds no element table, its neighbour
                counts differ, or its isolated-atom energies, scale or shift
                are not one per head of ``config`` and element of the table.
        """
        saved_table = state.get(ELEMENT_TABLE_PATH, {}).get("atomic_numbers")
        if saved_table is None:
            raise ValueError(
                f"the state holds no element table at "
                f"'{ELEMENT_TABLE_PATH}.atomic_numbers'; its paths are "
                f"{sorted(state)}."
            )
        elements = element_table(saved_table)
        heads = tuple(config.scale_shift)
        return cls(
            elements=frozenset(elements),
            avg_num_neighbors=_saved_neighbour_count(state),
            **_saved_energy_constants(state, heads, elements),
            input_standardization=_saved_standardization(config, state),
        )


def _saved_neighbour_count(state: Mapping[str, Mapping[str, Any]]) -> float:
    counts = {
        path: float(_saved(tensors, "neighbours", 1.0))
        for path, tensors in state.items()
        if "neighbours" in tensors
    }
    if len(set(counts.values())) > 1:
        raise ValueError(
            f"the state holds different neighbour counts, {counts}; a model has one."
        )
    return next(iter(counts.values()), 1.0)


def _saved_energy_constants(
    state: Mapping[str, Mapping[str, Any]],
    heads: tuple[str, ...],
    elements: tuple[int, ...],
) -> dict[str, Any]:
    """The ``e0s`` and ``scale_shift`` of the one module of ``state`` that
    saves an ``e0_table``."""
    saved = [
        (path, tensors) for path, tensors in state.items() if "e0_table" in tensors
    ]
    if len(saved) > 1:
        raise ValueError(
            f"the state holds isolated-atom energies at "
            f"{[path for path, _ in saved]}; a model has one energy."
        )
    path, tensors = saved[0] if saved else ("", {})
    table = _saved(tensors, "e0_table", [[0.0] * len(elements) for _ in heads])
    scale = _saved(tensors, "scale", [1.0] * len(heads))
    shift = _saved(tensors, "shift", [0.0] * len(heads))
    rows = {len(table), len(scale), len(shift)}
    columns = {len(row) for row in table}
    if rows != {len(heads)} or columns != {len(elements)}:
        raise ValueError(
            f"'{path}' holds isolated-atom energies of shape "
            f"[{len(table)}, {sorted(columns)}], {len(scale)} scale(s) and "
            f"{len(shift)} shift(s); the config has the {len(heads)} head(s) "
            f"{list(heads)} and the state's element table {len(elements)} "
            f"element(s)."
        )
    return {
        "e0s": ResolvedE0s(
            values={
                head: dict(zip(elements, row, strict=True))
                for head, row in zip(heads, table, strict=True)
            },
            provenance=dict.fromkeys(heads, "saved_model"),
        ),
        "scale_shift": ResolvedScaleShift(
            heads=heads, scale=tuple(scale), shift=tuple(shift)
        ),
    }


def _saved_standardization(
    config: ModelConfig, state: Mapping[str, Mapping[str, Any]]
) -> dict[str, InputStandardization]:
    standardized = set(config.standardized_inputs())
    standardization = {}
    for position, feature in enumerate(config.embedding_features):
        if feature.name in standardized:
            tensors = state.get(FEATURE_EMBEDDING_PATH.format(position=position), {})
            standardization[feature.name] = InputStandardization(
                mean=_saved(tensors, "mean", 0.0), std=_saved(tensors, "std", 1.0)
            )
    return standardization


def _saved(tensors: Mapping[str, Any], name: str, absent: Any) -> Any:
    """The tensor ``name`` as plain numbers, or ``absent`` without one."""
    return tensors[name].tolist() if name in tensors else absent
