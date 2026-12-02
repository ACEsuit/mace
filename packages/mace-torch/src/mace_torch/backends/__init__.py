"""Kernel backends for torch. The reference one is mandatory and always here.

``reference`` holds the plain-torch implementations every other backend is
measured against, and :func:`resolve_backend` puts it behind any other one for
the ops that one does not build.
"""

from mace_core.kernels import KernelSpec, UnsupportedKernelSpecError

from mace_torch.backends.composite import (
    BuildDecision,
    CompositeBackend,
    require_double_backward,
    resolve_backend,
)
from mace_torch.backends.reference import ReferenceBackend

__all__ = [
    "BuildDecision",
    "CompositeBackend",
    "ReferenceBackend",
    "require_built",
    "require_double_backward",
    "resolve_backend",
]


def require_built(backend, kernel_spec: KernelSpec):
    """The op ``backend`` builds for ``kernel_spec``, refusing a declined one.

    The protocol lets a backend decline some ops and leave them to the
    reference. The model does not fall back case by case, so a declined op is
    refused here, at build, rather than failing on the first call.
    """
    op = getattr(backend, f"make_{kernel_spec.op}")(kernel_spec)
    if op is None:
        raise UnsupportedKernelSpecError(
            f"backend {backend.name!r} declined {kernel_spec.op!r} for "
            f"{kernel_spec!r}, and a model runs every op on the backend it is "
            f"handed. Build the model on a backend that builds this op, such "
            f"as the reference."
        )
    return op
