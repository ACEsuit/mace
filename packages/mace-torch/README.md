# mace-torch-v1

The PyTorch stack for MACE v1: models, training, kernel backends and
deployment. It depends on `mace_core` and torch, and is the primary training
and research backend.

Distribution `mace-torch-v1`, import name `mace_torch`. The distribution name
carries a suffix only because the frozen legacy package holds `mace-torch`; it
is never published and loses the suffix at RET-6. Scaffold only for now.

## Neighbour-list providers

`mace-torch` defaults to `vesin` (host CPU). Two optional GPU providers keep
edges on the device and are selected by name only (`neighbor_list.backend`):

| Provider | Hardware | Batched search | Notes |
| --- | --- | --- | --- |
| `vesin` *(default)* | CPU | no | Fast host search; installed with `mace-torch-v1`. |
| `nvalchemi` | NVIDIA CUDA (and CPU via Warp) | yes (`search_batch`) | Faster than `matscipy_gpu` for batches of small structures, where `vesin` can still be the fastest. Optional `max_neighbors` setting avoids overflow retries in long runs. |
| `matscipy_gpu` | NVIDIA CUDA and AMD HIP/ROCm | no | Only GPU provider on AMD; zero-copy DLPack (no CuPy needed). |

Neither GPU provider is auto-selected when installed, and neither falls back to
the host if unavailable. Both synchronise with the host to read pair counts
when sizing their outputs; the edge join afterwards performs no host reads.

### Installation

**`nvalchemi`** (NVIDIA CUDA / CPU):

```bash
pip install "mace-torch-v1[nvalchemi]"
```

Requires `torch>=2.10` for `nvalchemi-toolkit-ops>=0.6.0`. Refused at
resolution time on ROCm builds of PyTorch.

**`matscipy_gpu`** (NVIDIA CUDA or AMD HIP/ROCm):

PyPI wheels of `matscipy-neighbours` are CPU-only, so `matscipy_gpu` has no
pip extra and must be built from the source distribution:

```bash
# NVIDIA CUDA (set CMAKE_CUDA_ARCHITECTURES to your GPU architecture, e.g. 80 for A100, 90 for H100)
pip install --force-reinstall --no-deps --no-cache-dir \
    --no-binary matscipy-neighbours matscipy-neighbours \
    -C cmake.define.ENABLE_CUDA=ON -C cmake.define.CMAKE_CUDA_ARCHITECTURES=80

# AMD ROCm/HIP (set CMAKE_HIP_ARCHITECTURES to your GPU architecture, e.g. gfx90a or gfx942)
pip install --force-reinstall --no-deps --no-cache-dir \
    --no-binary matscipy-neighbours matscipy-neighbours \
    -C cmake.define.ENABLE_HIP=ON -C cmake.define.CMAKE_HIP_ARCHITECTURES=gfx90a
```

### GPU memory note for `matscipy_gpu`

`matscipy-neighbours` retains freed GPU buffers in a private memory pool that
PyTorch's allocator cannot use. If GPU memory is tight between searches and
model execution, return cached memory to the driver with:

```python
import matscipy_neighbours

matscipy_neighbours.empty_gpu_cache()
```
