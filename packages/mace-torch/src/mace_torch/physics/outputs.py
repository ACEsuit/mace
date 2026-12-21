"""The derivative engine: the model's outputs and their derivatives.

The model never calls autograd. :func:`compute_outputs` makes the leaves,
and :func:`engine_function` puts them in the graph, calls the model and
differentiates what it returns. Sign conventions: :mod:`mace_core.units`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import torch
from mace_core.graph.schema import GRAPH_CORE
from mace_core.observables import (
    DEFAULT_CATALOGUE,
    PER_VOLUME,
    DerivativeSpec,
    uncomputable_reason,
)
from mace_core.outputs import MACEOutput
from torch import Tensor

__all__ = ["apply_strain", "compute_outputs", "engine_function"]

#: A stress component at or above this, in eV/Å^3, is a degenerate cell's
#: and is reported as zero, as the frozen tree does.
_MAX_STRESS = 1e10

#: The graph fields a derivative can be taken against. The model reads the
#: fields built from a field as well as the field, and the engine carries a
#: change to those only for the positions and the strain.
_FIELD_INPUTS = frozenset(spec.name for spec in DEFAULT_CATALOGUE.inputs)


def compute_outputs(
    model: Callable[[Mapping[str, Tensor]], MACEOutput[Tensor]],
    graph: Mapping[str, Tensor],
    derivatives: Sequence[DerivativeSpec],
    *,
    differentiated_twice: bool,
) -> MACEOutput[Tensor]:
    """Call the model and add the derivatives asked for.

    Each input differentiated against gets a new leaf, so ``graph`` is read
    and never written.

    Args:
        model: The model, called once.
        graph: The flat dict a batch is.
        derivatives: The derivatives to compute, as the catalogue resolves
            them.
        differentiated_twice: Keep the graph of the derivatives, so a loss on
            them can be differentiated against the weights. Without it, and
            with derivatives, every output is returned detached.

    Raises:
        NotImplementedError: naming the derivative, if the engine cannot
            compute it (:func:`~mace_core.observables.uncomputable_reason`),
            or it is against a graph field other than the positions and the
            strain, such as the cell.
        ValueError: naming the quantity and the input, if the quantity does
            not depend on the input, such as an input the model does not read.
        RuntimeError: if a derivative is asked for under
            ``torch.inference_mode()``. Under ``torch.no_grad()`` it is
            computed.
    """
    _refuse_uncomputable(derivatives)
    if derivatives and torch.is_inference_mode_enabled():
        raise RuntimeError(
            "a derivative needs autograd, which torch.inference_mode() turns "
            "off for every tensor made under it. Use torch.no_grad() instead."
        )
    inputs = list(dict.fromkeys(derivative.wrt for derivative in derivatives))
    if "strain" in inputs:
        # The one field a batch may leave out, which then is zero.
        graph = {"strain": torch.zeros_like(graph["cell"]), **graph}
    leaves = {name: graph[name].detach().requires_grad_(True) for name in inputs}
    return engine_function(
        model, graph, leaves, derivatives, differentiated_twice=differentiated_twice
    )


def engine_function(
    model: Callable[[Mapping[str, Tensor]], MACEOutput[Tensor]],
    graph: Mapping[str, Tensor],
    leaves: Mapping[str, Tensor],
    derivatives: Sequence[DerivativeSpec],
    *,
    differentiated_twice: bool,
) -> MACEOutput[Tensor]:
    """:func:`compute_outputs` without the leaf creation.

    The function a backend compiles: it creates no leaf and keeps no state,
    and ``derivatives`` and ``differentiated_twice`` are constants of it.

    Args:
        leaves: The tensors to differentiate against, by input, which is
            also the graph field each replaces.
    """
    _refuse_uncomputable(derivatives)
    # The model reads the leaves in place of the fields they were made from.
    graph = {**graph, **leaves}
    # A derivative needs the graph, also where the caller turned it off.
    with torch.set_grad_enabled(bool(derivatives) or torch.is_grad_enabled()):
        if "strain" in graph:
            graph = apply_strain(graph, graph["strain"])
        output = model(graph)
        if not derivatives:
            return output

        # One backward pass per differentiated quantity, against all its inputs.
        inputs_of: dict[str, list[str]] = {}
        for derivative in derivatives:
            inputs = inputs_of.setdefault(derivative.of, [])
            if derivative.wrt not in inputs:
                inputs.append(derivative.wrt)
        gradients = {}
        for index, (quantity, inputs) in enumerate(inputs_of.items()):
            value = output.get(quantity)
            assert value is not None, f"the model did not output {quantity!r}"
            grads = torch.autograd.grad(
                value.sum(),
                [leaves[name] for name in inputs],
                create_graph=differentiated_twice,
                retain_graph=differentiated_twice or index < len(inputs_of) - 1,
                allow_unused=True,
            )
            for name, grad in zip(inputs, grads, strict=True):
                if grad is None:
                    raise ValueError(
                        f"the model's {quantity!r} does not depend on the input "
                        f"{name!r}, so its derivative against {name!r} is zero for "
                        f"every structure. Drop the derivative, or have the model "
                        f"read {name!r}."
                    )
                gradients[quantity, name] = grad

        for derivative in derivatives:
            value = derivative.sign * gradients[derivative.of, derivative.wrt]
            if derivative.name in PER_VOLUME:
                value = _per_volume(value, graph["cell"], graph["pbc"])
            output.set(derivative.name, value)

    if not differentiated_twice:
        # All together: one attached tensor keeps the whole graph alive.
        for name in output.names():
            value = output.get(name)
            assert value is not None
            output.set(name, value.detach())
    return output


def _refuse_uncomputable(derivatives: Sequence[DerivativeSpec]) -> None:
    for derivative in derivatives:
        reason = uncomputable_reason(derivative)
        if reason is not None:
            raise NotImplementedError(reason)
        if derivative.wrt in GRAPH_CORE and derivative.wrt not in _FIELD_INPUTS:
            raise NotImplementedError(
                f"{derivative.name!r} is taken against the graph field "
                f"{derivative.wrt!r}. The fields built from it would not "
                f"follow it, so the derivative would be wrong; the engine "
                f"differentiates against {sorted(_FIELD_INPUTS)} and against "
                f"inputs that are not graph fields."
            )


def apply_strain(graph: Mapping[str, Tensor], strain: Tensor) -> dict[str, Tensor]:
    """A new graph with the symmetric part of ``strain`` applied.

    With row vectors and ``strain`` its own symmetric part:
    ``positions + positions @ strain``, ``cell + cell @ strain``, and
    ``shifts = unit_shifts @ cell`` from the strained cell, so the strain
    reaches every edge vector, periodic images included.

    Args:
        graph: Reads ``positions``, ``cell``, ``unit_shifts``, ``batch`` and
            ``edge_index``.
        strain: ``[n_graphs, 3, 3]``, dimensionless.
    """
    strain = (strain + strain.transpose(-1, -2)) / 2
    positions, unit_shifts = graph["positions"], graph["unit_shifts"]
    cell = graph["cell"] + graph["cell"] @ strain
    if cell.shape[0] == 1:
        # One structure: a plain product. Indexing per atom and per edge
        # would make the backward pass add every row into the same entry,
        # which a GPU does slowly.
        moved, shifts = positions @ strain[0], unit_shifts @ cell[0]
    else:
        # The cell goes to the atoms and from there to the edges, so the
        # backward pass adds edges into atoms before atoms into structures.
        batch, sender = graph["batch"], graph["edge_index"][0]
        moved = torch.einsum("ni,nij->nj", positions, strain[batch])
        shifts = torch.einsum("ei,eij->ej", unit_shifts, cell[batch][sender])
    return {**graph, "positions": positions + moved, "cell": cell, "shifts": shifts}


def _per_volume(strain_derivative: Tensor, cell: Tensor, pbc: Tensor) -> Tensor:
    """``[n_graphs, 3, 3]`` in eV/Å^3: the energy's strain derivative over
    ``|det(cell)|``, and zero for a structure with no volume or no periodic
    direction."""
    volume = torch.linalg.det(cell).abs().view(-1, 1, 1)
    has_volume = (volume > 0) & pbc.any(dim=-1).view(-1, 1, 1)
    kept = has_volume & (strain_derivative.abs() < _MAX_STRESS * volume)
    # Dividing by one where the stress is zero keeps the gradients finite.
    return torch.where(kept, strain_derivative / torch.where(kept, volume, 1.0), 0.0)
