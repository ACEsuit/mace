import os
import subprocess
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))


@pytest.mark.parametrize(
    "error",
    [
        "AssertionError('Only CUDA and HIP backends are supported')",
        "RuntimeError('Only the CUDA, HIP and XPU (SYCL) backends are supported.')",
        "ImportError('libcudart.so.12: cannot open shared object file')",
    ],
)
def test_mace_imports_when_openequivariance_refuses_to(tmp_path, error):
    """MACE imports and reports OEQ unavailable if openequivariance fails to import."""
    os.makedirs(tmp_path / "openequivariance")
    with open(tmp_path / "openequivariance" / "__init__.py", "w") as file:
        file.write(f"raise {error}\n")
    env = {**os.environ, "PYTHONPATH": f"{tmp_path}{os.pathsep}{REPO_ROOT}"}
    code = (
        "import mace.calculators\n"
        "from mace.cli import convert_e3nn_hybrid\n"
        "from mace.modules import wrapper_ops\n"
        "assert not wrapper_ops.OEQ_AVAILABLE\n"
        "assert not convert_e3nn_hybrid.OEQ_AVAILABLE\n"
        "assert not mace.calculators.mace.OEQ_AVAILABLE\n"
    )
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, check=True)
