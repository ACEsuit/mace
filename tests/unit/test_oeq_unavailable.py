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
    ],
)
def test_mace_imports_when_openequivariance_refuses_to(tmp_path, error):
    """MACE imports, reports OEQ unavailable and says why when OEQ is requested."""
    os.makedirs(tmp_path / "openequivariance")
    with open(tmp_path / "openequivariance" / "__init__.py", "w") as file:
        file.write(f"raise {error}\n")
    env = {**os.environ, "PYTHONPATH": f"{tmp_path}{os.pathsep}{REPO_ROOT}"}
    code = (
        "import mace.calculators\n"
        "from mace.cli import convert_e3nn_hybrid, convert_e3nn_oeq\n"
        "from mace.modules import wrapper_ops\n"
        "assert not wrapper_ops.OEQ_AVAILABLE\n"
        "assert not mace.calculators.mace.OEQ_AVAILABLE\n"
        "try:\n"
        "    convert_e3nn_oeq.run(None)\n"
        "except ImportError as exc:\n"
        f"    assert {error.split('(')[0]!r} + ': Only' in str(exc), exc\n"
        "else:\n"
        "    raise AssertionError('OEQ conversion ran without openequivariance')\n"
    )
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, check=True)
