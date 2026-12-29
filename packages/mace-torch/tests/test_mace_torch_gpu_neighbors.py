"""Tests for the GPU neighbour-list providers: ``nvalchemi`` and ``matscipy_gpu``.

CPU tests cover:
- ``nvalchemi`` conformance on CPU via Warp;
- overflow retry in ``search`` and ``search_batch`` (never truncating);
- ``search_batch`` exact order parity against ``search`` across mixed cells,
  periodicities, sizes, and an edge-less structure;
- every resolution-time refusal (missing library, CPU-only matscipy-neighbours,
  vendor mismatch, and nvalchemi on ROCm torch);
- default backend remaining ``vesin`` when optional providers are installed;
- lazy imports (``import mace_torch`` imports neither library nor Warp).

GPU tests (``-m gpu``) cover:
- ``check_torch_neighbor_backend`` for ``nvalchemi`` (NVIDIA) and
  ``matscipy_gpu`` (NVIDIA and AMD);
- searching positions written on a non-default torch stream;
- searching on a device that is not the current one (two GPUs).
"""

from __future__ import annotations

import importlib
import subprocess
import sys
import types
from typing import Any

import pytest
import torch
from mace_core.neighbors import (
    NeighborBackendNotAvailableError,
    SearchedNeighborListConfig,
    get_neighbor_backend,
)
from mace_core.neighbors.conformance import CONFORMANCE_CASES, canonical_edges
from mace_core.neighbors.geometry import search_geometry
from mace_torch.neighbors import DEFAULT_NEIGHBOR_BACKEND, resolve_neighbor_provider
from mace_torch.neighbors.conformance import check_torch_neighbor_backend


def _unload(monkeypatch: pytest.MonkeyPatch, *prefixes: str) -> None:
    """Remove modules matching ``prefixes`` from ``sys.modules`` for the test."""
    for name in list(sys.modules):
        if any(name == p or name.startswith(p + ".") for p in prefixes):
            monkeypatch.delitem(sys.modules, name, raising=False)


def _fake_matscipy(
    monkeypatch: pytest.MonkeyPatch, *, has_gpu: int, device_type: int
) -> None:
    """Install a stand-in ``matscipy_neighbours`` reporting this GPU build."""
    _unload(
        monkeypatch, "mace_torch.neighbors.matscipy_gpu_backend", "matscipy_neighbours"
    )
    extension = "matscipy_neighbours._matscipy_neighbours"
    fake_ext: Any = types.ModuleType(extension)
    fake_ext._has_gpu = has_gpu
    fake_ext._device_type = device_type
    monkeypatch.setitem(
        sys.modules, "matscipy_neighbours", types.ModuleType("matscipy_neighbours")
    )
    monkeypatch.setitem(sys.modules, extension, fake_ext)


# --- lazy imports & default selection -------------------------------------------------


def test_importing_mace_torch_imports_no_gpu_neighbor_libraries():
    """Importing mace_torch must not pull in nvalchemiops, warp, or
    matscipy_neighbours."""
    code = (
        "import sys, mace_torch\n"
        "forbidden = ('nvalchemiops', 'warp', 'matscipy_neighbours')\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'unexpectedly imported: {loaded}'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_default_backend_stays_vesin():
    """Naming no backend still resolves to vesin even when GPU libraries are
    installed."""
    provider = resolve_neighbor_provider(SearchedNeighborListConfig())
    assert provider.name == DEFAULT_NEIGHBOR_BACKEND == "vesin"
    assert not provider.on_device


# --- resolution-time refusals ---------------------------------------------------------


def test_nvalchemi_refused_when_missing(monkeypatch):
    _unload(
        monkeypatch,
        "mace_torch.neighbors.nvalchemi_backend",
        "nvalchemiops",
    )
    monkeypatch.setitem(sys.modules, "nvalchemiops", None)
    with pytest.raises(
        NeighborBackendNotAvailableError,
        match=r"nvalchemi-toolkit-ops.*pip install",
    ):
        resolve_neighbor_provider(SearchedNeighborListConfig(backend="nvalchemi"))


def test_nvalchemi_refused_on_rocm_torch(monkeypatch):
    _unload(monkeypatch, "mace_torch.neighbors.nvalchemi_backend")
    monkeypatch.setattr(torch.version, "hip", "7.1.0")
    with pytest.raises(
        NeighborBackendNotAvailableError,
        match=r"ROCm.*matscipy_gpu.*ENABLE_HIP=ON",
    ):
        resolve_neighbor_provider(
            SearchedNeighborListConfig(backend="nvalchemi"),
            device="cuda",
        )


def test_matscipy_gpu_refused_when_missing(monkeypatch):
    _unload(
        monkeypatch,
        "mace_torch.neighbors.matscipy_gpu_backend",
        "matscipy_neighbours",
    )
    monkeypatch.setitem(sys.modules, "matscipy_neighbours", None)
    with pytest.raises(
        NeighborBackendNotAvailableError,
        match=r"matscipy-neighbours.*--no-binary matscipy-neighbours",
    ):
        resolve_neighbor_provider(
            SearchedNeighborListConfig(backend="matscipy_gpu"),
            device="cuda",
        )


def test_matscipy_gpu_refused_when_cpu_only(monkeypatch):
    _fake_matscipy(monkeypatch, has_gpu=0, device_type=1)
    with pytest.raises(
        NeighborBackendNotAvailableError,
        match=(
            r"CPU-only.*--force-reinstall --no-deps --no-cache-dir"
            r".*--no-binary matscipy-neighbours"
        ),
    ):
        resolve_neighbor_provider(
            SearchedNeighborListConfig(backend="matscipy_gpu"),
            device="cuda",
        )


@pytest.mark.parametrize(
    ("torch_cuda", "torch_hip", "built_device", "expected"),
    [
        (None, "7.1.0", 2, r"CUDA.*ROCm/HIP.*ENABLE_HIP=ON"),
        ("13.0", None, 10, r"ROCm/HIP.*CUDA.*ENABLE_CUDA=ON"),
    ],
    ids=["cuda-build-on-rocm-torch", "hip-build-on-cuda-torch"],
)
def test_matscipy_gpu_refused_on_vendor_mismatch(
    monkeypatch, torch_cuda, torch_hip, built_device, expected
):
    _fake_matscipy(monkeypatch, has_gpu=1, device_type=built_device)
    monkeypatch.setattr(torch.version, "cuda", torch_cuda)
    monkeypatch.setattr(torch.version, "hip", torch_hip)
    with pytest.raises(NeighborBackendNotAvailableError, match=expected):
        resolve_neighbor_provider(
            SearchedNeighborListConfig(backend="matscipy_gpu"),
            device="cuda",
        )


# --- nvalchemi CPU tests --------------------------------------------------------------


@pytest.mark.nvalchemi
def test_nvalchemi_conformance_on_cpu():
    check_torch_neighbor_backend("nvalchemi", device="cpu")


@pytest.mark.nvalchemi
def test_nvalchemi_overflow_retries_and_never_truncates():
    """Starting from one neighbour per atom, both ``search`` and ``search_batch``
    overflow, retry, and still find every edge of the conformance cases."""
    check_torch_neighbor_backend("nvalchemi", {"max_neighbors": 1}, device="cpu")


@pytest.mark.nvalchemi
def test_nvalchemi_non_progressing_overflow_raises_rather_than_truncates(monkeypatch):
    """If an overflow error ever reports a non-increasing capacity, raise
    instead of silently returning a short list or looping forever."""
    backend: Any = get_neighbor_backend(
        "nvalchemi", {"max_neighbors": 4}, framework="torch"
    )
    nv = importlib.import_module("nvalchemiops.torch.neighbors")
    overflow_cls = nv.NeighborOverflowError

    def always_overflow(*args, **kwargs):
        raise overflow_cls(max_neighbors=4, num_neighbors=4)

    monkeypatch.setattr(nv, "neighbor_list", always_overflow)
    positions, cutoff, pbc, cell = CONFORMANCE_CASES["unit_cube_at_sqrt_two"]
    geometry = search_geometry(positions, cutoff, pbc, cell)
    with pytest.raises(overflow_cls):
        backend.search(torch.tensor(positions, dtype=torch.float64), cutoff, geometry)


@pytest.mark.nvalchemi
def test_nvalchemi_search_batch_matches_search_order_across_mixed_structures():
    """Mixed cells, periodicities, sizes, and an edge-less structure all match
    search() edge-for-edge in the same order."""
    cutoff = 2.5
    case_names = [
        "triclinic",
        "zero_edges",
        "displaced_molecule",
        "mixed_pbc_with_vacuum",
        "tilted_chain_far_away",
    ]
    tensors = []
    geometries = []
    for name in case_names:
        pos, _, pbc, cell = CONFORMANCE_CASES[name]
        tensors.append(torch.tensor(pos, dtype=torch.float64))
        geometries.append(search_geometry(pos, cutoff, pbc, cell))

    backend: Any = get_neighbor_backend("nvalchemi", framework="torch")
    batched = backend.search_batch(tensors, cutoff, geometries)
    assert len(batched) == len(case_names)
    assert batched[1][0].shape == (2, 0)  # zero_edges

    for name, pos_t, geom, (b_ei, b_us) in zip(
        case_names, tensors, geometries, batched, strict=True
    ):
        s_ei, s_us = backend.search(pos_t, cutoff, geom)
        assert torch.equal(b_ei, s_ei), f"edge_index order mismatch on {name}"
        assert torch.equal(b_us, s_us), f"unit_shifts order mismatch on {name}"


@pytest.mark.nvalchemi
def test_nvalchemi_search_is_detached():
    positions, cutoff, pbc, cell = CONFORMANCE_CASES["aperiodic_cluster"]
    geometry = search_geometry(positions, cutoff, pbc, cell)
    pos_t = torch.tensor(positions, dtype=torch.float64, requires_grad=True)
    backend: Any = get_neighbor_backend("nvalchemi", framework="torch")
    ei, us = backend.search(pos_t, cutoff, geometry)
    assert not ei.requires_grad and not us.requires_grad
    assert ei.grad_fn is None and us.grad_fn is None


# --- GPU tests (NVIDIA CUDA & AMD ROCm/HIP) ------------------------------------------


def _non_default_stream_check(name: str) -> None:
    positions, cutoff, pbc, cell = CONFORMANCE_CASES["triclinic"]
    geometry = search_geometry(positions, cutoff, pbc, cell)
    backend: Any = get_neighbor_backend(name, framework="torch")

    ref_pos = torch.tensor(positions, dtype=torch.float64, device="cuda")
    torch.cuda.synchronize()
    ref_ei, ref_us = backend.search(ref_pos, cutoff, geometry)
    expected = canonical_edges(ref_ei.cpu().numpy(), ref_us.cpu().numpy())

    # Write positions on a non-default stream and search immediately on that
    # same stream without host synchronization in between.
    stream = torch.cuda.Stream()
    src = torch.tensor(positions, dtype=torch.float64, device="cuda")
    buf = torch.zeros_like(src)
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(20_000_000)
        buf.copy_(src)
        ei, us = backend.search(buf, cutoff, geometry)
    stream.synchronize()
    assert canonical_edges(ei.cpu().numpy(), us.cpu().numpy()) == expected


def _second_device_check(name: str) -> None:
    with torch.cuda.device(0):
        check_torch_neighbor_backend(name, device="cuda:1")


@pytest.mark.gpu
@pytest.mark.nvalchemi
def test_nvalchemi_conformance_on_cuda():
    resolve_neighbor_provider(
        SearchedNeighborListConfig(backend="nvalchemi"), device="cuda"
    )
    check_torch_neighbor_backend("nvalchemi", device="cuda")


@pytest.mark.gpu
@pytest.mark.nvalchemi
def test_nvalchemi_non_default_stream_on_cuda():
    _non_default_stream_check("nvalchemi")


@pytest.mark.gpu
@pytest.mark.matscipy_gpu
def test_matscipy_gpu_conformance_on_cuda():
    resolve_neighbor_provider(
        SearchedNeighborListConfig(backend="matscipy_gpu"), device="cuda"
    )
    check_torch_neighbor_backend("matscipy_gpu", device="cuda")


@pytest.mark.gpu
@pytest.mark.matscipy_gpu
def test_matscipy_gpu_non_default_stream_on_cuda():
    _non_default_stream_check("matscipy_gpu")


@pytest.mark.gpu
@pytest.mark.nvalchemi
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_nvalchemi_searches_on_a_device_that_is_not_the_current_one():
    _second_device_check("nvalchemi")


@pytest.mark.gpu
@pytest.mark.matscipy_gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_matscipy_gpu_searches_on_a_device_that_is_not_the_current_one():
    _second_device_check("matscipy_gpu")
