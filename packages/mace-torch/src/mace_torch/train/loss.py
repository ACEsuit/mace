"""The weighted loss over the quantities a run fits."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from mace_core.config import TrainingConfig
from mace_core.graph.layout import STRUCTURE_WEIGHT, weight_key
from mace_core.observables import DerivativeSpec, ObservableSpec
from mace_core.outputs import MACEOutput
from torch import Tensor

__all__ = ["WeightedLoss", "weighted_loss"]


@dataclass(frozen=True)
class WeightedLoss:
    """The loss ``loss.weights`` declares, as a callable over a batch.

    Attributes:
        terms: Each fitted quantity's declaration and loss weight, in the
            order of ``loss.weights``.
    """

    terms: tuple[tuple[ObservableSpec | DerivativeSpec, float], ...]

    @classmethod
    def from_config(cls, config: TrainingConfig) -> WeightedLoss:
        """The loss of a run, one term per weighted quantity."""
        catalogue = config.model.observables
        observable_by_name = {
            declaration.name: declaration for declaration in catalogue.observables
        }
        derivative_by_name = {
            declaration.name: declaration
            for declaration in catalogue.requested_derivatives()
        }
        return cls(
            tuple(
                (
                    observable_by_name[name]
                    if name in observable_by_name
                    else derivative_by_name[name],
                    weight,
                )
                for name, weight in config.loss.weights.items()
            )
        )

    def derivatives(self) -> list[DerivativeSpec]:
        """The derivatives the loss reads, which the engine must compute."""
        return [
            declaration
            for declaration, _ in self.terms
            if isinstance(declaration, DerivativeSpec)
        ]

    def __call__(
        self,
        output: MACEOutput[Tensor],
        graph: Mapping[str, Tensor],
        targets: Mapping[str, Tensor],
    ) -> Tensor:
        """:func:`weighted_loss` over this loss's terms."""
        return weighted_loss(output, graph, targets, self.terms)


def weighted_loss(
    output: MACEOutput[Tensor],
    graph: Mapping[str, Tensor],
    targets: Mapping[str, Tensor],
    terms: Sequence[tuple[ObservableSpec | DerivativeSpec, float]],
) -> Tensor:
    """The sum over ``terms`` of each weighted mean squared error.

    A term's error is weighted by its loss weight, by the structure's weight
    and by the label's own weight, which is zero where the label is absent.
    The mean is over every entry of the batch, as the frozen tree takes it. A
    quantity of a whole structure is divided by the structure's atom count
    before it is squared, so an extensive quantity weighs the same per atom
    in a small and a large structure; a per-atom one is compared as it is,
    and so is the stress, which does not grow with the structure.

    Args:
        output: What the model and the derivative engine computed.
        graph: The batch. Reads ``ptr`` and ``batch``, and ``pbc`` for a
            stress.
        targets: The batch's labels, presence flags and weights.
        terms: Each fitted quantity's declaration and loss weight.
    """
    num_atoms = torch.diff(graph["ptr"])
    structure_weights = targets[STRUCTURE_WEIGHT]
    total = structure_weights.new_zeros(())
    for declaration, loss_weight in terms:
        predicted = output.get(declaration.name)
        assert predicted is not None, f"the model did not output {declaration.name!r}"
        error = predicted - targets[declaration.name]
        # Both weights are held per structure; a per-atom label takes its
        # structure's.
        label_weights = targets[weight_key(declaration.name)]
        per_volume = isinstance(declaration, DerivativeSpec) and declaration.per_volume
        if per_volume:
            # No stress is reported for a structure with no periodic axis.
            label_weights = label_weights * graph["pbc"].any(dim=-1)
        entry_structure_weights, entry_label_weights = (
            structure_weights,
            label_weights,
        )
        if declaration.per_atom:
            entry_structure_weights = structure_weights[graph["batch"]]
            entry_label_weights = label_weights[graph["batch"]]
        elif not per_volume:
            error = error / _broadcast(num_atoms.to(error.dtype), error)
        squared = (
            _broadcast(entry_structure_weights, error)
            * _broadcast(entry_label_weights, error)
            * error.square()
        )
        total = total + loss_weight * squared.mean()
    return total


def _broadcast(values: Tensor, like: Tensor) -> Tensor:
    """``values``, one per entry or one per component of an entry, shaped to
    multiply ``like``."""
    return values.reshape(values.shape + (1,) * (like.dim() - values.dim()))
