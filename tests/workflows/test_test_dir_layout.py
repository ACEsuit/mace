"""`--test_dir`, read the way `mace_prepare_data` writes it.

`mace_prepare_data --num_process N` writes one folder per test set (per
config_type), each holding the N shards. `run_train --test_dir` reads every
folder there as one sharded set and every `<name>_test.h5` file as one set, so
the layout no longer has to be declared with a flag that could be got wrong: the
old flag-off default found no `_test.h5` files in a prepared directory and
dropped its test sets without a word.

The shards come from a real `mace_prepare_data` run, so the layout is the one
the tool actually produces rather than a test's idea of it.
"""

import shutil

import ase.io
import numpy as np
import pytest
from ase import Atoms

from tests.helpers import base_mace_params, preprocess_data, run_mace_train


@pytest.fixture(name="prepared", scope="module")
def fixture_prepared(tmp_path_factory):
    """One preprocessing run, giving two shards each of two named test sets."""
    tmp = tmp_path_factory.mktemp("prepared")
    rng = np.random.default_rng(0)
    configs = []
    for numbers in ([8], [1]):
        isolated = Atoms(numbers=numbers, positions=[[0, 0, 0]], cell=[6] * 3, pbc=True)
        isolated.info.update({"REF_energy": -1.0, "config_type": "IsolatedAtom"})
        configs.append(isolated)
    for _ in range(12):
        atoms = Atoms(
            "H2O",
            positions=[[0, 0, 0], [0.95, 0, 0], [-0.24, 0.93, 0]],
            cell=[6] * 3,
            pbc=True,
        )
        atoms.positions += rng.normal(0, 0.05, size=atoms.positions.shape)
        atoms.info["REF_energy"] = float(rng.normal())
        atoms.new_array("REF_forces", rng.normal(size=(3, 3)))
        configs.append(atoms)
    ase.io.write(tmp / "train.xyz", configs)

    held_out = [atoms.copy() for atoms in configs[2:6]]
    for atoms in held_out:
        atoms.info["config_type"] = "held_out"
    ase.io.write(tmp / "test.xyz", configs[:2] + held_out)

    done = run_mace_train(
        {
            "train_file": str(tmp / "train.xyz"),
            "test_file": str(tmp / "test.xyz"),
            "r_max": 4.0,
            "num_process": 2,
            "valid_fraction": 0.2,
            "h5_prefix": str(tmp / "pre_"),
            "seed": 1,
            "energy_key": "REF_energy",
            "forces_key": "REF_forces",
        },
        script=preprocess_data,
    )
    assert done.returncode == 0
    return tmp


def train(prepared, tmp_path, test_dir):
    source = prepared
    params = base_mace_params()
    params.update(
        {
            "name": "mpt",
            "hidden_irreps": "8x0e",
            "r_max": 4.0,
            "checkpoints_dir": str(tmp_path / "ckpt"),
            "model_dir": str(tmp_path / "model"),
            "results_dir": str(tmp_path / "results"),
            "log_dir": str(tmp_path / "logs"),
            "train_file": str(source / "train.xyz"),
            "test_dir": str(test_dir),
            "max_num_epochs": 1,
            "seed": 5,
            "loss": "weighted",
            "E0s": "isolated",
        }
    )
    params.pop("swa", None)
    params.pop("start_swa", None)
    params.pop("stress_key", None)
    return run_mace_train(params, capture_output=True, text=True)


def table_rows(stdout):
    """The `config_type` cells of every error table the run printed."""
    return [
        line.split("|")[1].strip()
        for line in stdout.splitlines()
        if line.startswith("|") and "config_type" not in line and "---" not in line
    ]


def test_prepare_data_writes_a_folder_of_shards_per_test_set(prepared):
    """One folder per config_type, each with one shard per process."""
    test_dir = prepared / "pre_test"
    assert sorted(path.name for path in test_dir.iterdir()) == ["IsolatedAtom", "held_out"]
    for folder in test_dir.iterdir():
        assert sorted(path.name for path in folder.iterdir()) == ["test_0.h5", "test_1.h5"]


def test_a_prepared_test_dir_is_evaluated(prepared, tmp_path):
    """Every set `mace_prepare_data` wrote is evaluated, named after its folder."""
    done = train(prepared, tmp_path, prepared / "pre_test")

    rows = table_rows(done.stdout)
    assert "Default_held_out" in rows, done.stdout[-2000:]
    assert "Default_IsolatedAtom" in rows, done.stdout[-2000:]


def test_single_test_files_are_read_beside_folders_of_shards(prepared, tmp_path):
    """A `<name>_test.h5` file is one set, and it can sit next to sharded folders."""
    test_dir = tmp_path / "mixed"
    shutil.copytree(prepared / "pre_test" / "held_out", test_dir / "held_out")
    shutil.copy(prepared / "pre_test" / "held_out" / "test_0.h5", test_dir / "extra_test.h5")

    rows = table_rows(train(prepared, tmp_path, test_dir).stdout)

    assert "Default_held_out" in rows
    assert "Default_extra_test" in rows
