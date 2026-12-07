import os
from functools import wraps
from typing import Callable

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from e3nn import o3
from torch.testing import assert_close

from mace import data, modules, tools
from mace.modules.wrapper_ops import CuEquivarianceConfig
from mace.tools import compile as mace_compile
from mace.tools import torch_geometric

table = tools.AtomicNumberTable([6])
atomic_energies = np.array([1.0], dtype=float)
cutoff = 5.0


def setup_cueq(enable: bool, device: str):
    if not enable:
        return None

    return CuEquivarianceConfig(
        enabled=True,
        layout="ir_mul",
        group="O3_e3nn",
        optimize_all=True,
        conv_fusion=(device == "cuda"),
    )


def create_mace(
    device: str,
    seed: int = 1702,
    enable_cueq: bool = False,
    hidden_irreps: str = "128x0e + 128x1o",
):
    torch_geometric.seed_everything(seed)

    model_config = {
        "r_max": cutoff,
        "num_bessel": 8,
        "num_polynomial_cutoff": 6,
        "max_ell": 3,
        "interaction_cls": modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        "interaction_cls_first": modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        "num_interactions": 2,
        "num_elements": 1,
        "hidden_irreps": o3.Irreps(hidden_irreps),
        "MLP_irreps": o3.Irreps("16x0e"),
        "gate": F.silu,
        "atomic_energies": atomic_energies,
        "avg_num_neighbors": 8,
        "atomic_numbers": table.zs,
        "correlation": 3,
        "radial_type": "bessel",
        "atomic_inter_scale": 1.0,
        "atomic_inter_shift": 0.0,
        "cueq_config": setup_cueq(enable_cueq, device),
    }
    model = modules.ScaleShiftMACE(**model_config)
    return model.to(device)


def create_batch(device: str):
    from ase import build

    size = 2
    atoms = build.bulk("C", "diamond", a=3.567, cubic=True).repeat((size,) * 3)
    # rattled: perfect diamond has zero forces by symmetry, hiding force errors
    atoms.rattle(0.1, seed=0)
    atoms_list = [atoms]
    print("Number of atoms", len(atoms_list[0]))

    configs = [data.config_from_atoms(atoms) for atoms in atoms_list]
    data_loader = torch_geometric.dataloader.DataLoader(
        dataset=[
            data.AtomicData.from_config(config, z_table=table, cutoff=cutoff)
            for config in configs
        ],
        batch_size=1,
        shuffle=False,
        drop_last=False,
    )
    batch = next(iter(data_loader))
    batch = batch.to(device)
    batch = batch.to_dict()
    return batch


def time_func(func: Callable):
    @wraps(func)
    def wrapper(*args, **kwargs):
        torch._inductor.cudagraph_mark_step_begin()  # pylint: disable=W0212
        outputs = func(*args, **kwargs)
        torch.cuda.synchronize()
        return outputs

    return wrapper


@pytest.fixture(
    # Each dtype is its own cold Inductor build (minutes on a CI runner), so
    # pull requests compile fp64 only; pushes, nightly and the GPU job (whose
    # marker expression ignores `slow`) run both.
    params=[pytest.param(torch.float32, marks=pytest.mark.slow), torch.float64],
    ids=["fp32", "fp64"],
)
def default_dtype(request):
    with tools.torch_tools.default_dtype(request.param):
        yield torch.get_default_dtype()



def run_compiled(model, *args, **kwargs):
    """Execute a torch.compile'd model, converting a broken-toolchain Inductor
    failure into a skip. Some GitHub runner images intermittently ship a g++
    that cannot exec cc1plus; that is an infrastructure flake, not a MACE
    regression, and it also breaks the OLD CI the same way."""
    try:
        return model(*args, **kwargs)
    except Exception as exc:  # pylint: disable=broad-except
        if "cc1plus" in str(exc):
            pytest.skip("runner C++ toolchain broken (g++ cannot exec cc1plus)")
        raise


# skip if on windows
@pytest.mark.skipif(os.name == "nt", reason="Not supported on Windows")
@pytest.mark.parametrize(
    "device",
    [
        # Pull requests compile on CPU once, in
        # test_mace_compile_stress[fp64-cpu]; pushes and nightly run this too.
        pytest.param("cpu", marks=pytest.mark.slow),
        pytest.param("cuda", marks=pytest.mark.gpu),
    ],
)
@pytest.mark.usefixtures("cpu_inductor")
def test_mace(device, default_dtype):  # pylint: disable=W0621
    print(f"using default dtype = {default_dtype}")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip(reason="cuda is not available")

    model_defaults = create_mace(device)
    tmp_model = mace_compile.prepare(create_mace)(device)
    model_compiled = torch.compile(
        tmp_model, **mace_compile.compile_kwargs(device, "default"), fullgraph=True
    )

    batch1 = create_batch(device)
    output1 = model_defaults(batch1, training=True)

    batch2 = create_batch(device)
    batch2["positions"].requires_grad_(True)
    output2 = run_compiled(model_compiled, batch2, training=True)
    assert_close(output1["energy"], output2["energy"])
    assert_close(output1["forces"], output2["forces"])


@pytest.mark.skipif(os.name == "nt", reason="Not supported on Windows")
@pytest.mark.slow  # a second cold CPU Inductor build; PRs compile once
@pytest.mark.usefixtures("cpu_inductor")
def test_compiled_scalar_only_forces_match_eager():
    """Compiled forces of a scalar-only model match eager to fp64 precision."""
    with tools.torch_tools.default_dtype(torch.float64):
        output_eager = create_mace("cpu", hidden_irreps="32x0e")(
            create_batch("cpu"), training=True
        )
        model_compiled = torch.compile(
            mace_compile.prepare(create_mace)("cpu", hidden_irreps="32x0e"),
            **mace_compile.compile_kwargs("cpu", "default"),
            fullgraph=True,
        )
        batch = create_batch("cpu")
        batch["positions"].requires_grad_(True)
        output_compiled = run_compiled(model_compiled, batch, training=True)
    assert output_eager["forces"].abs().max() > 1e-2
    # measured 6e-16; pytorch/pytorch#191861 gave 4e-2 on torch 2.13 with 10 threads
    for key in ("energy", "forces"):
        assert_close(output_compiled[key], output_eager[key], rtol=1e-10, atol=1e-12)


@pytest.mark.skipif(os.name == "nt", reason="Not supported on Windows")
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]
)
@pytest.mark.usefixtures("cpu_inductor")
def test_mace_compile_stress(device, default_dtype):  # pylint: disable=W0621
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip(reason="cuda is not available")

    model_eager = create_mace(device)
    batch_eager = create_batch(device)
    output_eager = model_eager(batch_eager, compute_stress=True)

    tmp_model = mace_compile.prepare(create_mace)(device)
    model_compiled = torch.compile(
        tmp_model, **mace_compile.compile_kwargs(device, "default"), fullgraph=True
    )
    batch_compiled = create_batch(device)
    batch_compiled["positions"].requires_grad_(True)
    output_compiled = run_compiled(
        model_compiled, batch_compiled, training=True, compute_stress=True
    )

    assert_close(output_eager["energy"], output_compiled["energy"])
    assert_close(output_eager["forces"], output_compiled["forces"])
    assert output_eager["stress"] is not None
    assert output_compiled["stress"] is not None
    assert_close(output_eager["stress"], output_compiled["stress"])


@pytest.mark.gpu
@pytest.mark.skipif(os.name == "nt", reason="Not supported on Windows")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda is not available")
@pytest.mark.parametrize(
    "enable_cueq", [pytest.param(True, marks=pytest.mark.cueq), False]
)
def test_eager_benchmark(
    benchmark, default_dtype, enable_cueq
):  # pylint: disable=W0621
    print(f"using default dtype = {default_dtype}")
    batch = create_batch("cuda")
    model = create_mace("cuda", enable_cueq=enable_cueq)
    model = time_func(model)
    benchmark(model, batch, training=True)


@pytest.mark.gpu
@pytest.mark.skipif(os.name == "nt", reason="Not supported on Windows")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda is not available")
@pytest.mark.parametrize("compile_mode", ["default", "reduce-overhead", "max-autotune"])
@pytest.mark.parametrize("enable_amp", [False, True], ids=["fp32", "mixed"])
@pytest.mark.parametrize(
    "enable_cueq", [False, pytest.param(True, marks=pytest.mark.cueq)]
)
def test_compile_benchmark(benchmark, compile_mode, enable_amp, enable_cueq):
    _torch_version = tuple(
        int(x) for x in torch.__version__.split("+")[0].split(".")[:2]
    )
    if (
        enable_cueq
        and compile_mode in ("reduce-overhead", "max-autotune")
        and _torch_version < (2, 10)
    ):
        pytest.skip("cueq + CUDA graphs requires PyTorch >= 2.10")
    with tools.torch_tools.default_dtype(torch.float32):
        torch.compiler.reset()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        batch = create_batch("cuda")
        batch["positions"].requires_grad_(True)
        model = mace_compile.prepare(create_mace)("cuda", enable_cueq=enable_cueq)
        model = torch.compile(model, mode=compile_mode)
        model = time_func(model)

        with torch.autocast("cuda", enabled=enable_amp):
            benchmark(model, batch, training=True)


@pytest.mark.skipif(os.name == "nt", reason="Not supported on Windows")
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]
)
def test_graph_breaks(device):
    import torch._dynamo as dynamo

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip(reason="cuda is not available")

    batch = create_batch(device)
    batch["positions"].requires_grad_(True)
    model = mace_compile.prepare(create_mace)(device)
    explanation = dynamo.explain(model)(batch, training=False)

    # these clutter the output but might be useful for investigating graph breaks
    explanation.ops_per_graph = None
    explanation.out_guards = None
    print(explanation)
    assert explanation.graph_break_count == 0


@pytest.mark.parametrize(
    ("version", "device", "pinned"),
    [
        ("2.5.1+cpu", torch.device("cpu"), None),
        ("2.6.0", "cpu", None),
        ("2.7.0", "cpu", True),
        ("2.13.0", "cpu", True),
        ("2.13.0", "cuda:0", False),
        ("2.14.0.dev20260801", "cpu", True),
        ("2.14.0", "cpu", False),
        ("2.15.0.dev20261001", "cpu", False),
    ],
)
def test_compile_kwargs(monkeypatch, version, device, pinned):
    """CPU compile is refused below torch 2.7 and pinned to one Inductor thread below 2.14."""
    monkeypatch.setattr(torch, "__version__", version)
    if pinned is None:
        with pytest.raises(RuntimeError, match="torch.compile on CPU"):
            mace_compile.compile_kwargs(device, "default")
    elif pinned:
        kwargs = mace_compile.compile_kwargs(device, "max-autotune")
        assert "mode" not in kwargs
        assert kwargs["options"]["cpp.threads"] == 1
        assert kwargs["options"]["max_autotune"]
    else:
        assert mace_compile.compile_kwargs(device, "default") == {"mode": "default"}


def test_calculator_pins_buggy_cpu_compile(monkeypatch):
    """MACECalculator compiles with the Inductor thread pin on affected torch versions."""
    from mace.calculators import MACECalculator

    calls = []
    monkeypatch.setattr(torch, "__version__", "2.13.0")
    monkeypatch.setattr(torch, "compile", lambda model, **kw: calls.append(kw) or model)
    MACECalculator(models=create_mace("cpu"), device="cpu", compile_mode="default")
    assert calls[0]["options"]["cpp.threads"] == 1
