import os
import subprocess
import sys

import pytest
import torch

ENV_VAR = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))


# before 2.6, torch.load defaults to weights_only=False, so there is nothing to keep
@pytest.mark.skipif(
    tuple(int(part) for part in torch.__version__.split(".")[:2]) < (2, 6),
    reason="weights_only default needs torch>=2.6",
)
def test_importing_mace_keeps_torch_load_safe(tmp_path):
    """Importing mace must not switch off torch.load's weights_only default."""
    env = {key: value for key, value in os.environ.items() if key != ENV_VAR}
    env["PYTHONPATH"] = REPO_ROOT
    code = (
        "import importlib, os, pickle, pkgutil, torch\n"
        "import mace.calculators, mace.cli\n"
        "for mod in pkgutil.iter_modules(mace.cli.__path__, 'mace.cli.'):\n"
        "    importlib.import_module(mod.name)\n"
        f"assert {ENV_VAR!r} not in os.environ\n"
        "torch.save(object(), 'obj.pt')\n"
        "try:\n"
        "    torch.load('obj.pt')\n"
        "except pickle.UnpicklingError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('torch.load unpickled an arbitrary object')\n"
    )
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, check=True)


@pytest.mark.gpu
def test_large_outer_product_bmm_is_right_after_importing_mace():
    """torch 2.13 and 2.14 fail here unless mace switches their kernel off.

    The last of the 512 matrices starts past element 2**31 of the output, which
    overflows the kernel's int32 offsets (pytorch/pytorch#202202). The backward
    pass of the symmetric contraction makes such a bmm for large batches.
    """
    batch, rows, cols = 512, 8209, 512
    assert (batch - 1) * rows * cols > 2**31 - 1
    if torch.cuda.mem_get_info()[0] < 6 * 2**30:
        pytest.skip("needs 6 GiB of free GPU memory")
    a = torch.randn(batch, rows, 1, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(batch, 1, cols, device="cuda", dtype=torch.bfloat16)
    out = torch.bmm(a, b)
    for i in (0, batch - 2, batch - 1):
        assert torch.equal(out[i], a[i] * b[i])
