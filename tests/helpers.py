"""Shared helpers for the MACE test suite.

Consolidates the fixtures/utilities that used to be copy-pasted across test
files:

* ``run_mace_train`` — run the oracle's ``mace/cli/run_train.py`` (or another
  CLI script) in a subprocess with this repo on ``PYTHONPATH``.
* ``base_mace_params()`` — a fresh copy of the standard training params dict
  from ``test_run_train.py``.

Note: the shared ``fitting_configs`` fixture lives in ``tests/conftest.py``.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


from tests.oracle import LEGACY_ROOT

REPO_ROOT = Path(__file__).parent.parent
run_train = LEGACY_ROOT / "mace" / "cli" / "run_train.py"

# ---------------------------------------------------------------------------
# Standard training params (verbatim copy of tests/test_run_train.py's
# historical module-level ``_mace_params``).
# ---------------------------------------------------------------------------

_BASE_MACE_PARAMS = {
    "name": "MACE",
    "valid_fraction": 0.05,
    "energy_weight": 1.0,
    "forces_weight": 10.0,
    "stress_weight": 1.0,
    "model": "MACE",
    "hidden_irreps": "128x0e",
    "r_max": 3.5,
    "batch_size": 5,
    "max_num_epochs": 10,
    "swa": None,
    "start_swa": 5,
    "ema": None,
    "ema_decay": 0.99,
    "amsgrad": None,
    "restart_latest": None,
    "device": "cpu",
    "seed": 5,
    "loss": "stress",
    "energy_key": "REF_energy",
    "forces_key": "REF_forces",
    "stress_key": "REF_stress",
    "eval_interval": 2,
    "use_reduced_cg": False,
}


def base_mace_params() -> dict:
    """Return a fresh copy of the standard ``mace_run_train`` params dict."""
    return _BASE_MACE_PARAMS.copy()


def make_fitting_configs():
    """Canonical water fitting data (same construction, seed and RNG order as
    the ``fitting_configs`` fixture in tests/conftest.py, which delegates
    here). Plain function so session-scoped fixtures can use it too."""
    import numpy as np  # pylint: disable=import-outside-toplevel
    from ase.atoms import Atoms  # pylint: disable=import-outside-toplevel

    water = Atoms(
        numbers=[8, 1, 1],
        positions=[[0, -2.0, 0], [1, 0, 0], [0, 1, 0]],
        cell=[4] * 3,
        pbc=[True] * 3,
    )
    fit_configs = [
        Atoms(numbers=[8], positions=[[0, 0, 0]], cell=[6] * 3),
        Atoms(numbers=[1], positions=[[0, 0, 0]], cell=[6] * 3),
    ]
    fit_configs[0].info["REF_energy"] = 0.0
    fit_configs[0].info["config_type"] = "IsolatedAtom"
    fit_configs[1].info["REF_energy"] = 0.0
    fit_configs[1].info["config_type"] = "IsolatedAtom"

    np.random.seed(5)
    for _ in range(20):
        c = water.copy()
        c.positions += np.random.normal(0.1, size=c.positions.shape)
        c.info["REF_energy"] = np.random.normal(0.1)
        c.new_array("REF_forces", np.random.normal(0.1, size=c.positions.shape))
        c.info["REF_stress"] = np.random.normal(0.1, size=6)
        fit_configs.append(c)

    return fit_configs


# ---------------------------------------------------------------------------
# Subprocess runner
# ---------------------------------------------------------------------------


def run_mace_train(
    mace_params: dict,
    extra_argv: list | None = None,
    *,
    script: Path = run_train,
    check: bool = True,
    capture_output: bool = False,
    text: bool = False,
    cwd=None,
    env_extra: dict | None = None,
) -> subprocess.CompletedProcess:
    """Run a MACE CLI script in a subprocess, as the tests historically did.

    Copies ``os.environ`` with this repo prepended to ``PYTHONPATH``, builds
    ``--k=v`` args (``--k`` alone for ``None`` values), and runs with
    ``check=True``.

    The command is built as an argv list (equivalent to the historical
    ``cmd.split()`` for whitespace-free values, and identical to the list
    variants used for values that contain spaces).

    Args:
        mace_params: mapping of CLI flag name -> value (``None`` => bare flag).
        extra_argv: extra raw arguments appended after the flags.
        script: CLI script path (default: the oracle's ``mace/cli/run_train.py``).
        check / capture_output / text / cwd: passed to ``subprocess.run``.
        env_extra: extra environment variables set on top of the copied env.

    Returns:
        The ``subprocess.CompletedProcess``.
    """
    run_env = os.environ.copy()
    run_env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), *sys.path])
    if env_extra:
        run_env.update(env_extra)

    cmd = [sys.executable, str(script)]
    for k, v in mace_params.items():
        if v is None:
            cmd.append(f"--{k}")
        else:
            cmd.append(f"--{k}={v}")
    if extra_argv:
        cmd += [str(a) for a in extra_argv]

    print("Running command:", cmd)
    return subprocess.run(
        cmd,
        env=run_env,
        check=check,
        capture_output=capture_output,
        text=text,
        cwd=cwd,
    )
