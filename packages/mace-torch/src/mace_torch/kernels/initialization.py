"""Giving a freshly built model a set of weights to start from.

An op that holds its own weights allocates them at zero and waits to be loaded,
which is right for every model that comes from a checkpoint and builds a model
that cannot be trained: zero-valued tensors multiply to zero, so does the
gradient, and the run finishes reporting a model that never moved. A model
built to be trained is initialised here, once, right after it is built.

**The seed is per op, derived from the run's seed and the op's path in the
module tree.** One seed for the whole model would give two ops of the same
shape the same weights, and drawing from the global generator would make a
model depend on how many random numbers anything else had drawn first. The
derivation is a hash of the path, so it is stable across processes and across
python versions, which `hash` is not.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import torch
from mace_core.kernels.canonical import radial_mlp_initial_bound
from mace_core.kernels.protocol import InternalWeights
from torch import Tensor, nn

__all__ = [
    "initialize_model_weights",
    "linear_uniform_",
    "op_seed",
    "standard_normal_like",
    "uniform_like",
]

#: Keeps the derived seeds inside the range a torch generator accepts.
_SEED_MODULUS = 2**31


def op_seed(seed: int, path: str) -> int:
    """The seed one op draws from, given the run's seed and where it sits.

    Stable across processes: the path is hashed with blake2b rather than with
    `hash`, whose salt changes every run.
    """
    digest = hashlib.blake2b(path.encode("utf-8"), digest_size=8).digest()
    return (seed + int.from_bytes(digest, "big")) % _SEED_MODULUS


def initialize_model_weights(model: nn.Module, seed: int = 0) -> tuple[str, ...]:
    """Draw a fresh set of weights for every op that holds its own.

    Args:
        model: Anything holding ops. The tree is walked; an op that does not
            hold weights contributes nothing.
        seed: The run's seed. Two runs with the same seed and the same model
            get the same weights, and that is the whole reason it is recorded.

    Returns:
        The paths that were initialised, in tree order. They are drawn in the
        reverse of it, every module after the ones inside it. A caller that gets an
        empty tuple back has a model with no weights of its own, which is worth
        knowing rather than discovering as a loss that will not move.
    """
    # Deepest first, so that a block which sets its own start for one of its
    # ops overrides what that op drew rather than being overwritten by it.
    modules = [
        (path, module)
        for path, module in model.named_modules()
        if isinstance(module, InternalWeights)
    ]
    for path, module in reversed(modules):
        module.initialize_weights(op_seed(seed, path))
    return tuple(path for path, _ in modules)


def standard_normal_like(like: Tensor, seed: int) -> Tensor:
    """A standard normal shaped, typed and placed like ``like``.

    Its own generator rather than the global one: a model's weights must not
    depend on how many random numbers anything else drew first, which is what
    makes a run reproducible from its recorded seed.

    Drawn on the host and moved, never drawn on the device. A device generator
    seeded the same way produces different numbers, so drawing where the model
    happens to live would make a recorded seed rebuild a different model on a
    different machine. It is moved rather than left behind because a model that
    has been sent to a device has its buffers there, and multiplying a host
    tensor by one of them is a device mismatch.
    """
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(like.shape, generator=generator, dtype=torch.float64).to(
        device=like.device, dtype=like.dtype
    )


def uniform_like(like: Tensor, bound: float, generator: torch.Generator) -> Tensor:
    """Uniform on ``[-bound, bound]``, shaped, typed and placed like ``like``.

    Drawn on the host in float64 from ``generator`` and moved, for the reasons
    :func:`standard_normal_like` gives. The generator is the caller's, so the
    tensors of one op can be drawn in turn from one seed.
    """
    unit = torch.rand(like.shape, generator=generator, dtype=torch.float64)
    return ((2.0 * unit - 1.0) * bound).to(device=like.device, dtype=like.dtype)


def linear_uniform_(tensors: Sequence[Tensor], fan_in: int, seed: int) -> None:
    """Draw one dense map in place as ``torch.nn.Linear`` does: its weight and
    its bias, in turn from one generator seeded with ``seed``, each uniform
    within :func:`~mace_core.kernels.canonical.radial_mlp_initial_bound` of
    ``fan_in``."""
    bound = radial_mlp_initial_bound(fan_in)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for tensor in tensors:
            tensor.copy_(uniform_like(tensor, bound, generator))
