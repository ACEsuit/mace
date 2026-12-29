"""matscipy-neighbours GPU neighbour-list provider for torch.

Wraps :func:`matscipy_neighbours.neighbour_list` over DLPack, keeping edges on
the GPU without requiring CuPy. Supports both NVIDIA (CUDA) and AMD (HIP/ROCm)
builds of ``matscipy-neighbours``; CPU-only wheels and builds targeting the
other GPU vendor are refused at resolution time.

:meth:`MatscipyGpuBackend.search` reads the pair count on the host to size its
output, so a search synchronises once or more. The join after it still reads
nothing.

``matscipy-neighbours`` keeps freed GPU buffers in a private memory pool that
PyTorch cannot allocate from; call :func:`matscipy_neighbours.empty_gpu_cache`
to return cached GPU memory to the driver.
"""

from __future__ import annotations

import importlib
from typing import Any, ClassVar

import torch
from mace_core.neighbors import (
    NeighborBackendNotAvailableError,
    NeighborListCapabilities,
)
from mace_core.neighbors.geometry import SearchGeometry

from mace_torch.neighbors.search_cell import move_into_search_cell

__all__ = ["MatscipyGpuBackend"]

_DLPACK_CUDA = 2
_DLPACK_ROCM = 10


def _build_cmd(vendor: str) -> str:
    return (
        "pip install --force-reinstall --no-deps --no-cache-dir "
        "--no-binary matscipy-neighbours matscipy-neighbours "
        f"-C cmake.define.ENABLE_{vendor}=ON "
        f"-C cmake.define.CMAKE_{vendor}_ARCHITECTURES=<arch>"
    )


def _recommended_build_cmd() -> str:
    if torch.version.hip is not None:
        return _build_cmd("HIP")
    if torch.version.cuda is not None:
        return _build_cmd("CUDA")
    return f"{_build_cmd('CUDA')} (NVIDIA) or {_build_cmd('HIP')} (AMD)"


def _import_matscipy_gpu() -> Any:
    """Import ``matscipy_neighbours`` and verify GPU + vendor match."""
    try:
        msn = importlib.import_module("matscipy_neighbours")
        ext = importlib.import_module("matscipy_neighbours._matscipy_neighbours")
    except ImportError as failure:
        raise NeighborBackendNotAvailableError(
            "the neighbour-list provider 'matscipy_gpu' requires "
            "'matscipy-neighbours' built with GPU support, which is not "
            f"installed. Build it from source with: {_recommended_build_cmd()}"
        ) from failure

    if not ext._has_gpu:
        raise NeighborBackendNotAvailableError(
            "the neighbour-list provider 'matscipy_gpu' requires "
            "'matscipy-neighbours' built with GPU support, but the installed "
            "package is CPU-only (PyPI wheels ship without a GPU backend). "
            f"Rebuild from source with: {_recommended_build_cmd()}"
        )

    if torch.version.hip is not None and ext._device_type != _DLPACK_ROCM:
        raise NeighborBackendNotAvailableError(
            "the neighbour-list provider 'matscipy_gpu' was built for NVIDIA "
            "CUDA, but PyTorch is a ROCm/HIP build. Rebuild "
            f"matscipy-neighbours for HIP with: {_build_cmd('HIP')}"
        )
    if torch.version.cuda is not None and ext._device_type != _DLPACK_CUDA:
        raise NeighborBackendNotAvailableError(
            "the neighbour-list provider 'matscipy_gpu' was built for AMD "
            "ROCm/HIP, but PyTorch is an NVIDIA CUDA build. Rebuild "
            f"matscipy-neighbours for CUDA with: {_build_cmd('CUDA')}"
        )
    return msn


# Validate availability when the entry point is loaded so discovery
# (`available_neighbor_backends`) records unavailability rather than crashing
# when building an unavailable provider.
_MSN = _import_matscipy_gpu()


class MatscipyGpuBackend:
    """GPU neighbour search through ``matscipy-neighbours`` over DLPack.

    Supports single-structure :meth:`search` on NVIDIA CUDA and AMD ROCm/HIP
    devices (callers loop over :meth:`search` for batches). Synchronises with
    the host to read the pair count when sizing its output.

    ``matscipy-neighbours`` caches freed GPU buffers in its own memory pool;
    call :func:`matscipy_neighbours.empty_gpu_cache` to release that memory back
    to the driver for PyTorch.
    """

    capabilities: ClassVar[NeighborListCapabilities] = NeighborListCapabilities(
        devices=frozenset({"cuda"}),
    )

    @torch.no_grad()
    def search(
        self, positions: torch.Tensor, cutoff: float, geometry: SearchGeometry
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Find all directed pairs with float64 squared distance ``< cutoff**2``.

        Synchronises with the host when sizing the output arrays. Returned
        tensors are caller-owned ``int64`` tensors on ``positions.device``.
        """
        device = positions.device
        if positions.shape[0] == 0:
            return (
                torch.empty((2, 0), dtype=torch.int64, device=device),
                torch.empty((0, 3), dtype=torch.int64, device=device),
            )
        # torch 2.5-2.8 export 1-row tensors with a DLPack stride layout that
        # matscipy-neighbours rejects; the host copy of a 1-atom structure avoids it.
        positions_arg: Any = (
            geometry.search_positions
            if positions.shape[0] == 1
            else move_into_search_cell(positions, geometry)
        )
        current = torch.cuda.current_stream(device)
        default = torch.cuda.default_stream(device)
        non_default = current != default
        if non_default:
            default.wait_stream(current)
        try:
            # torch exports a tensor over DLPack only from the current device.
            with torch.cuda.device(device):
                senders, receivers, shifts = _MSN.neighbour_list(
                    "ijS",
                    cutoff=float(cutoff),
                    positions=positions_arg,
                    cell=geometry.search_cell,
                    pbc=geometry.pbc,
                    device=("cuda", device.index),
                    array_namespace=torch,
                )
        finally:
            if non_default:
                current.wait_stream(default)
        # Stack/copy into fresh PyTorch-owned tensors so returned memory never
        # aliases matscipy-neighbours' internal GPU pool.
        edge_index = torch.stack((senders, receivers)).to(dtype=torch.int64)
        unit_shifts = shifts.to(dtype=torch.int64, copy=True)
        return edge_index, unit_shifts
