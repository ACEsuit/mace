"""The derivative engine: the model's outputs and their derivatives.

The model never calls autograd. :func:`compute_outputs` makes the leaves,
and :func:`engine_function` puts them in the graph, calls the model and
differentiates what it returns. Sign conventions: :mod:`mace_core.units`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import torch
from mace_core.observables import DerivativeSpec, uncomputable_reason
from mace_core.outputs import MACEOutput
from torch import Tensor

__all__ = ["apply_strain", "compute_outputs", "engine_function"]

#: A stress component at or above this, in eV/Å^3, is a degenerate cell's
#: and is reported as zero, as the frozen tree does.
_MAX_STRESS = 1e10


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
            compute it (:func:`~mace_core.observables.uncomputable_reason`).
    """
    for derivative in derivatives:
        reason = uncomputable_reason(derivative)
        if reason is not None:
            raise NotImplementedError(reason)
    keys = list(dict.fromkeys(_graph_key(d.wrt) for d in derivatives))
    if "displacement" in keys:
        # The one field a batch may leave out: no displacement is zero strain.
        graph = {"displacement": torch.zeros_like(graph["cell"]), **graph}
    leaves = {key: graph[key].detach().requires_grad_(True) for key in keys}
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
    """:func:`compute_outputs` without the checks and the leaf creation.

    The function a backend compiles: it creates no leaf and keeps no state,
    and ``derivatives`` and ``differentiated_twice`` are constants of it.

    Args:
        leaves: The tensors to differentiate against, by graph field.
    """
    # The model reads the leaves in place of the fields they were made from.
    graph = {**graph, **leaves}
    if "displacement" in leaves:
        graph = apply_strain(graph, leaves["displacement"])

    output = model(graph)
    if not derivatives:
        return output

    # One backward pass per differentiated quantity, against all its inputs.
    keys_of: dict[str, list[str]] = {}
    for derivative in derivatives:
        keys = keys_of.setdefault(derivative.of, [])
        if _graph_key(derivative.wrt) not in keys:
            keys.append(_graph_key(derivative.wrt))
    gradients = {}
    for index, (quantity, keys) in enumerate(keys_of.items()):
        value = output.get(quantity)
        assert value is not None, f"the model did not output {quantity!r}"
        grads = torch.autograd.grad(
            value.sum(),
            [leaves[key] for key in keys],
            create_graph=differentiated_twice,
            retain_graph=differentiated_twice or index < len(keys_of) - 1,
            allow_unused=True,
        )
        for key, grad in zip(keys, grads, strict=True):
            # An input the quantity does not depend on has a zero gradient.
            gradients[quantity, key] = (
                torch.zeros_like(leaves[key]) if grad is None else grad
            )

    for derivative in derivatives:
        value = derivative.sign * gradients[derivative.of, _graph_key(derivative.wrt)]
        if derivative.name == "stress":
            value = _per_volume(value, graph["cell"], graph["pbc"])
        output.set(derivative.name, value)

    if not differentiated_twice:
        # All together: one attached tensor keeps the whole graph alive.
        for name in output.names():
            value = output.get(name)
            assert value is not None
            output.set(name, value.detach())
    return output


def _graph_key(wrt: str) -> str:
    """The graph field of an input: its own name, but for the two the graph
    names differently. We should get rid of this in the future by making
    these names consistent."""
    return {"pos": "positions", "strain": "displacement"}.get(wrt, wrt)


def apply_strain(
    graph: Mapping[str, Tensor], displacement: Tensor
) -> dict[str, Tensor]:
    """A new graph with the symmetric part of ``displacement`` applied.

    With row vectors and ``strain = (displacement + displacement^T) / 2``:
    ``positions + positions @ strain``, ``cell + cell @ strain``, and
    ``shifts = unit_shifts @ cell`` from the strained cell, so the strain
    reaches every edge vector, periodic images included.

    Args:
        graph: Reads ``positions``, ``cell``, ``unit_shifts``, ``batch`` and
            ``edge_index``.
        displacement: ``[n_graphs, 3, 3]``, dimensionless.
    """
    strain = (displacement + displacement.transpose(-1, -2)) / 2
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
    # Dividing by one where there is no volume keeps the gradients finite.
    stress = strain_derivative / torch.where(has_volume, volume, 1.0)
    return torch.where(has_volume & (stress.abs() < _MAX_STRESS), stress, 0.0)
