"""The contract a kernel backend implements.

Generic over the tensor type, so the same contract serves torch and jax and
this module imports neither. The pattern is the one
:class:`~mace_core.outputs.MACEOutput` uses, and it has to work with no
framework installed at all.

**Factories, not calls.** Every method takes a kernel specification and returns an op.
The resolution happens once, at model build time, and the op is frozen into the
module tree. Nothing in this file is reachable from ``forward``: no dtype
check, no device check, no ``isinstance``, no lookup. That is the difference
between this and the frozen tree's dispatch, which branches inside the
interaction blocks on whether an attribute happens to be set.

**The op set is closed.** It is exactly the operations that differ between
backends, and it does not grow to accommodate one. Three of them are
reference-only: a backend *may* override them and is not required to, and
declining is a normal answer rather than a failure. Spherical harmonics and the
radial basis are cheap closed forms. The radial MLP is a few dense matrix
products that the framework already runs well on its own; what a backend gains
from it is fusing it into the convolution, which is a span and is negotiated
through the span factory, handed both kernel specifications.

**Four of the ops hold their own weights**, and those four have a contract of
their own: they read and write the canonical layout, and they can draw a fresh
set. The radial basis reads and writes its tensors too when its specification
makes it trainable, and draws nothing: it starts where the specification puts
it. The draw is not an optimization. An op that allocates zeros
and waits to be loaded is correct for every use that loads a checkpoint, and it
builds a model that cannot be trained from scratch: the product of zero-valued
tensors is zero, so is its gradient, and the run finishes and reports a model
that never moved.
"""

from __future__ import annotations

from typing import Any, Protocol, TypeVar, runtime_checkable

from mace_core.kernels.capabilities import BackendCapabilities
from mace_core.kernels.specs import (
    ChannelwiseTPConvSpec,
    FullyConnectedTPSpec,
    LinearSpec,
    RadialBasisSpec,
    RadialMLPSpec,
    SegmentReduceSpec,
    SphericalHarmonicsSpec,
    SymmetricContractionSpec,
)

__all__ = [
    "DISPATCHED_OPS",
    "INTERNAL_WEIGHT_OPS",
    "REFERENCE_ONLY_OPS",
    "CanonicalState",
    "InternalWeights",
    "KernelBackend",
    "TensorT",
]

#: The array type a framework binds. Unbound for the same reason `MACEOutput`
#: leaves it unbound: a structural bound would be a claim about torch and jax
#: that this package cannot check.
TensorT = TypeVar("TensorT")

#: The primary dispatched op classes. A backend declares the subset it builds;
#: the framework's composite supplies reference fallback for the rest.
DISPATCHED_OPS: frozenset[str] = frozenset(
    {
        "linear",
        "channelwise_tp_conv",
        "symmetric_contraction",
        "fully_connected_tp",
        "segment_reduce",
    }
)

#: The ops a backend may decline, leaving them to the reference.
REFERENCE_ONLY_OPS: frozenset[str] = frozenset(
    {"spherical_harmonics", "radial_basis", "radial_mlp"}
)

#: The ops that hold weights, and therefore implement :class:`InternalWeights`.
#: The convolution takes its weights from the radial MLP, and the reduction
#: has none.
INTERNAL_WEIGHT_OPS: frozenset[str] = frozenset(
    {"linear", "symmetric_contraction", "fully_connected_tp", "radial_mlp"}
)


@runtime_checkable
class CanonicalState(Protocol):
    """What a module that holds tensors a model saves provides.

    Every tensor a model saves is returned by the ``to_canonical`` of exactly
    one module, the module that uses it: a learned value, or a fitted one,
    computed from the data or inherited from a foundation model, such as the
    average neighbour count. What the config fixes is rebuilt from it when the
    module is built, and is not saved. A module of the model itself implements
    this as an op does; a module whose tensors are all rebuilt does not.

    The pair is called only at the checkpoint boundary, never in ``forward``.
    """

    def to_canonical(self) -> Any:
        """This module's saved tensors in the canonical layout, by name.

        Empty when the module saves nothing in this configuration, such as a
        radial basis that is not trainable.
        """
        ...

    def load_canonical(self, state: Any) -> None:
        """Put saved tensors back. The inverse of :meth:`to_canonical`."""
        ...


@runtime_checkable
class InternalWeights(CanonicalState, Protocol):
    """What an op that owns its weights provides beyond its saved state.

    The draw is called once, when a model is built to be trained rather than
    loaded.
    """

    def initialize_weights(self, seed: int) -> None:
        """Draw a fresh set, in the canonical layout and at the canonical scale.

        The scales are :mod:`mace_core.kernels.canonical`'s: a standard normal
        for the linear and skip-connection weights, whose ``1 / sqrt(fan_in)``
        is applied in the forward and never folded into the draw, a zero bias,
        a standard normal over the block's path count for the symmetric
        contraction, and for the radial MLP whichever draw its kind states.
        Two backends initialised from the same seed then differ in
        their draw and not in the size of what they drew, and a weight trains
        at the effective learning rate the frozen tree's does.

        Args:
            seed: Chosen by the caller per op, so that two ops of the same shape
                in one model do not receive the same weights.
        """
        ...


@runtime_checkable
class KernelBackend(Protocol):
    """What every kernel backend provides.

    Attributes:
        name: The registry name, which is also what a resolved config records
            so a run can be reproduced on the backend it actually used.
    """

    name: str

    def capabilities(self) -> BackendCapabilities:
        """What this backend declares it can do. Called before anything is built."""
        ...

    def make_linear(self, kernel_spec: LinearSpec) -> Any:
        """An equivariant linear map, with a bias if the specification has one."""
        ...

    def make_channelwise_tp_conv(self, kernel_spec: ChannelwiseTPConvSpec) -> Any:
        """The message-passing tensor product. Returns node-level values.

        Always ``[n_nodes, ...]``. Whether the reduction over edges is fused
        into the kernel is this backend's business; the model never learns of
        it and never branches on it.
        """
        ...

    def make_symmetric_contraction(self, kernel_spec: SymmetricContractionSpec) -> Any:
        """The many-body contraction, over the basis the specification records."""
        ...

    def make_fully_connected_tp(self, kernel_spec: FullyConnectedTPSpec) -> Any:
        """The skip connection's tensor product."""
        ...

    def make_segment_reduce(self, kernel_spec: SegmentReduceSpec) -> Any:
        """A reduction into segments, with no irreps semantics."""
        ...

    def make_spherical_harmonics(
        self, kernel_spec: SphericalHarmonicsSpec
    ) -> Any | None:
        """Real spherical harmonics, or ``None`` to leave them to the reference.

        A backend that supplies its own must produce the convention
        :class:`~mace_core.kernels.specs.SphericalHarmonicsSpec`
        states, which is e3nn's with ``normalization="component"``, the one
        legacy models were trained in. Producing a different one is not an
        optimization, it is a different model.
        """
        ...

    def make_radial_basis(self, kernel_spec: RadialBasisSpec) -> Any | None:
        """The radial embedding, or ``None`` to leave it to the reference.

        The op evaluates lengths with an optional precomputed ``envelope``;
        this keeps a distance transform from changing the cutoff's argument.
        Torch ops expose ``kernel_spec``, ``cutoff``, ``canonical_components``
        and ``span_weights`` for composition and canonical checkpoint roles.
        """
        ...

    def make_radial_mlp(self, kernel_spec: RadialMLPSpec) -> Any | None:
        """The radial MLP, or ``None`` to leave it to the reference.

        Its weights are canonical whoever builds it, so declining changes where
        it runs and not what a checkpoint holds.
        """
        ...

    def make_interaction_layer(self, kernel_specs: tuple[Any, ...]) -> Any | None:
        """A whole interaction layer in one kernel, or ``None``.

        The optional span factory. A backend that can fuse further than one op
        at a time says so here; ``None`` means the layer is built op by op, and
        that is the normal answer.

        ``EdgeConvolutionSpan`` describes the standard radial/harmonic/convolution
        tuple. Unsupported tuples, including the empty tuple, return ``None``
        so the caller retains the member operations. The framework's span
        contract defines the call signature and live member weights.
        """
        ...
