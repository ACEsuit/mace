import os
import subprocess
import sys

ENV_VAR = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))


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
