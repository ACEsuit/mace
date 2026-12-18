"""The model's outputs and their derivatives against its inputs.

:func:`compute_outputs` has the signature the derivative engine keeps. Its
body is the minimal one training needs: it differentiates against the
positions only, has no strain leaf, does not tell the model's forward whether
the derivatives are differentiated again, and leaves the inference output
attached to the graph. The full engine replaces each of these behind the same
call.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import torch
from mace_core.observables import DerivativeSpec, uncomputable_reason
from mace_core.outputs import MACEOutput
from torch import Tensor

__all__ = ["compute_outputs"]

#: The graph key of each input the engine differentiates against, by the
#: input's name. It holds the inputs
#: :func:`~mace_core.observables.uncomputable_reason` accepts.
_LEAVES = {"pos": "positions"}


def compute_outputs(
    model: Callable[[Mapping[str, Tensor]], MACEOutput[Tensor]],
    graph: Mapping[str, Tensor],
    derivatives: Sequence[DerivativeSpec],
    *,
    differentiated_twice: bool,
) -> MACEOutput[Tensor]:
    """Call the model and add the derivatives asked for.

    Each derivative is ``sign * d(of)/d(wrt)``, its sign the catalogue's, and
    is stored in the output under its name. Each input differentiated against
    gets a new leaf, so ``graph`` is read and never written.

    Args:
        model: The model, called once.
        graph: The flat dict a batch is.
        derivatives: The derivatives to compute, as the catalogue resolves
            them.
        differentiated_twice: Keep the graph of the derivatives, so a loss on
            them can be differentiated against the weights.

    Raises:
        NotImplementedError: naming the derivative, if the derivative engine
            cannot compute it yet
            (:func:`~mace_core.observables.uncomputable_reason`).
    """
    for derivative in derivatives:
        reason = uncomputable_reason(derivative)
        if reason is not None:
            raise NotImplementedError(reason)
    if not derivatives:
        return model(graph)
    leaves = {
        wrt: graph[_LEAVES[wrt]].detach().requires_grad_(True)
        for wrt in dict.fromkeys(derivative.wrt for derivative in derivatives)
    }
    output = model({**graph, **{_LEAVES[wrt]: leaf for wrt, leaf in leaves.items()}})
    pairs = list(
        dict.fromkeys((derivative.of, derivative.wrt) for derivative in derivatives)
    )
    gradients = {}
    for index, (quantity, wrt) in enumerate(pairs):
        quantity_output = output.get(quantity)
        assert quantity_output is not None, f"the model did not output {quantity!r}"
        (gradients[quantity, wrt],) = torch.autograd.grad(
            quantity_output.sum(),
            leaves[wrt],
            create_graph=differentiated_twice,
            retain_graph=differentiated_twice or index < len(pairs) - 1,
        )
    for derivative in derivatives:
        output.set(
            derivative.name,
            derivative.sign * gradients[derivative.of, derivative.wrt],
        )
    return output
