"""The launcher's legacy engine must change nothing at all.

`mace_run_train` is now a `mace-launcher` console script rather than a direct
pointer at `mace.cli.run_train:main`, so the whole value of the default engine
is that nobody can tell. These tests compare a run driven through the script
against the same run driven by calling the module directly, on both the flag
path and the config-file path.

The config-file case is separate on purpose: `--config` is a configargparse
config file, and it is the one argument where an extra pass over argv would
change which value wins rather than merely reorder something.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tests.oracle import LEGACY_ROOT

#: The same training, called directly and through the launcher's console script.
DIRECT = (sys.executable, str(LEGACY_ROOT / "mace" / "cli" / "run_train.py"))
LAUNCHER = ("mace_run_train",)

# The leading `%(asctime)s.%(msecs)03d` of every log line, plus anything that
# reports a duration. Two subprocesses can never match on these, whatever the
# dispatch does, so a comparison that keeps them tests the clock.
TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3} ")
DURATION = re.compile(r"\b\d+\.\d+s\b|\bin \d+\.\d+\b|\b\d+\.\d+ seconds\b")


def normalise(output: str) -> str:
    lines = []
    for line in output.splitlines():
        line = TIMESTAMP.sub("", line)
        line = DURATION.sub("<duration>", line)
        # Run directories differ between the two invocations by construction.
        line = re.sub(r"/[^\s'\"]*/pytest-[^\s'\"]*", "<tmp>", line)
        lines.append(line)
    return "\n".join(lines)


#: Both runs use one name, in separate directories. A `.model` is a zip whose
#: member names embed the run name, so two differently-named runs differ in the
#: zip header before any weight does, and the comparison could never pass.
RUN_NAME = "parity"


@pytest.fixture(name="fitting_configs")
def fixture_fitting_configs() -> list:
    """Two isolated atoms plus 20 jittered waters, seeded fixed."""
    import numpy as np
    from ase.atoms import Atoms

    isolated = [Atoms(numbers=[z], positions=[[0, 0, 0]], cell=[6] * 3) for z in (8, 1)]
    for atoms in isolated:
        atoms.info.update(REF_energy=0.0, config_type="IsolatedAtom")
    water = Atoms(
        numbers=[8, 1, 1],
        positions=[[0, -2.0, 0], [1, 0, 0], [0, 1, 0]],
        cell=[4] * 3,
        pbc=[True] * 3,
    )
    np.random.seed(5)
    configs = []
    for _ in range(20):
        atoms = water.copy()
        atoms.positions += np.random.normal(0.1, size=atoms.positions.shape)
        atoms.info["REF_energy"] = np.random.normal(0.1)
        atoms.new_array("REF_forces", np.random.normal(0.1, size=atoms.positions.shape))
        atoms.info["REF_stress"] = np.random.normal(0.1, size=6)
        configs.append(atoms)
    return isolated + configs


def tiny_params(work_dir: Path, fitting_configs) -> dict:
    """The smallest run that still exercises the whole CLI, seeded fixed."""
    from ase.io import write

    work_dir.mkdir(parents=True, exist_ok=True)
    name = RUN_NAME
    xyz = work_dir / f"{name}.xyz"
    write(str(xyz), fitting_configs)
    return {
        "name": name,
        "train_file": str(xyz),
        "valid_fraction": 0.5,
        "max_num_epochs": 1,
        "batch_size": 2,
        "valid_batch_size": 2,
        "seed": 42,
        "device": "cpu",
        "default_dtype": "float64",
        "hidden_irreps": "8x0e",
        "r_max": 3.0,
        "num_radial_basis": 4,
        "max_L": 0,
        "checkpoints_dir": str(work_dir / "ckpt"),
        "model_dir": str(work_dir / "model"),
        "log_dir": str(work_dir / "log"),
        "results_dir": str(work_dir / "results"),
        "model": "MACE",
        "loss": "stress",
        "energy_weight": 1.0,
        "forces_weight": 10.0,
        "stress_weight": 1.0,
        "energy_key": "REF_energy",
        "forces_key": "REF_forces",
        "stress_key": "REF_stress",
        "swa": None,
        "start_swa": 5,
        "ema": None,
        "ema_decay": 0.99,
        "amsgrad": None,
        "restart_latest": None,
        "eval_interval": 2,
        "use_reduced_cg": False,
    }


def run_train(command: tuple, params: dict, cwd: Path) -> subprocess.CompletedProcess:
    """Run `command --key=value ...` (`--key` alone for None), on the legacy engine."""
    flags = [
        f"--{key}" if value is None else f"--{key}={value}"
        for key, value in params.items()
    ]
    return subprocess.run(
        [*command, *flags],
        env={**os.environ, "MACE_ENGINE": "legacy"},
        check=True,
        capture_output=True,
        text=True,
        cwd=cwd,
    )


def model_bytes(params: dict) -> bytes:
    path = Path(params["model_dir"]) / f"{params['name']}.model"
    assert path.exists(), f"no model written at {path}"
    return path.read_bytes()


@pytest.mark.slow
def test_the_launcher_reproduces_a_direct_call_flag_for_flag(tmp_path, fitting_configs):
    direct_params = tiny_params(tmp_path / "direct", fitting_configs)
    launcher_params = tiny_params(tmp_path / "launcher", fitting_configs)

    direct = run_train(DIRECT, direct_params, tmp_path)
    launched = run_train(LAUNCHER, launcher_params, tmp_path)

    assert normalise(direct.stdout) == normalise(launched.stdout)

    assert model_bytes(direct_params) == model_bytes(launcher_params)


@pytest.mark.slow
def test_the_launcher_is_transparent_to_the_config_file_path(tmp_path, fitting_configs):
    """`--config` is configargparse's, and precedence is what an extra pass breaks."""
    direct_params = tiny_params(tmp_path / "cfg_direct", fitting_configs)
    launcher_params = tiny_params(tmp_path / "cfg_launcher", fitting_configs)

    direct_yaml = tmp_path / "direct.yaml"
    launcher_yaml = tmp_path / "launcher.yaml"
    direct_yaml.write_text(yaml.safe_dump(direct_params))
    launcher_yaml.write_text(yaml.safe_dump(launcher_params))

    direct = run_train(DIRECT, {"config": str(direct_yaml)}, tmp_path)
    launched = run_train(LAUNCHER, {"config": str(launcher_yaml)}, tmp_path)

    assert normalise(direct.stdout) == normalise(launched.stdout)

    assert model_bytes(direct_params) == model_bytes(launcher_params)


def test_every_console_script_on_path_runs_the_launcher():
    """The launcher declares exactly the oracle's console scripts and owns them on PATH.

    pip lets the last install of a script name win, so this holds only while
    the launcher is installed after the oracle, which
    `.github/scripts/install_oracle.sh` does on every run. Checked on the script
    files themselves: that is what a user runs.
    """
    import configparser
    from importlib.metadata import distribution

    declared = sorted(
        entry.name
        for entry in distribution("mace-launcher").entry_points
        if entry.group == "console_scripts"
    )
    legacy = configparser.ConfigParser()
    legacy.read(LEGACY_ROOT / "setup.cfg", encoding="utf-8")
    oracle_scripts = sorted(
        line.split("=")[0].strip()
        for line in legacy["options.entry_points"]["console_scripts"].splitlines()
        if line.strip()
    )
    assert declared == oracle_scripts, (
        "the launcher must declare exactly the oracle's console scripts, or one "
        "of them reaches PATH pointing straight at mace.cli"
    )
    wrong = {}
    for name in declared:
        script = shutil.which(name)
        if script is None:
            wrong[name] = "not on PATH"
        elif "mace_launcher" not in Path(script).read_text(errors="replace"):
            wrong[name] = script
    assert not wrong, f"scripts that do not run the launcher: {json.dumps(wrong)}"
