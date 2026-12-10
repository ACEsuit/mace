from pathlib import Path

import ase.io
import numpy as np
import pytest

from tests.helpers import REPO_ROOT
import yaml
from ase.atoms import Atoms

from mace.cli.preprocess_data import expand_glob
from tests.helpers import preprocess_data, run_mace_train

pytest_mace_dir = REPO_ROOT

# NOTE: this file keeps its own sample_configs fixture (only 10 rattled
# configs, no print), so it is not the canonical fitting_configs fixture from
# tests/conftest.py


@pytest.fixture(name="sample_configs")
def fixture_sample_configs():
    water = Atoms(
        numbers=[8, 1, 1],
        positions=[[0, -2.0, 0], [1, 0, 0], [0, 1, 0]],
        cell=[4] * 3,
        pbc=[True] * 3,
    )
    configs = [
        Atoms(numbers=[8], positions=[[0, 0, 0]], cell=[6] * 3),
        Atoms(numbers=[1], positions=[[0, 0, 0]], cell=[6] * 3),
    ]
    configs[0].info["REF_energy"] = 0.0
    configs[0].info["config_type"] = "IsolatedAtom"
    configs[1].info["REF_energy"] = 0.0
    configs[1].info["config_type"] = "IsolatedAtom"

    np.random.seed(5)
    for _ in range(10):
        c = water.copy()
        c.positions += np.random.normal(0.1, size=c.positions.shape)
        c.info["REF_energy"] = np.random.normal(0.1)
        c.new_array("REF_forces", np.random.normal(0.1, size=c.positions.shape))
        c.info["REF_stress"] = np.random.normal(0.1, size=6)
        configs.append(c)

    return configs


@pytest.mark.parametrize("as_glob", [False, True])
def test_preprocess_data(tmp_path, sample_configs, as_glob):
    """Every training config lands in the shards, also when read from a quoted glob over several files."""
    if as_glob:
        ase.io.write(tmp_path / "part_a.xyz", sample_configs[:6])
        ase.io.write(tmp_path / "part_b.xyz", sample_configs[6:])
        train_file = str(tmp_path / "part_*.xyz")
    else:
        ase.io.write(tmp_path / "sample.xyz", sample_configs)
        train_file = tmp_path / "sample.xyz"

    preprocess_params = {
        "train_file": train_file,
        "r_max": 5.0,
        "config_type_weights": "{'Default':1.0}",
        "num_process": 2,
        "valid_fraction": 0.1,
        "h5_prefix": tmp_path / "preprocessed_",
        "compute_statistics": None,
        "seed": 42,
        "energy_key": "REF_energy",
        "forces_key": "REF_forces",
        "stress_key": "REF_stress",
    }

    p = run_mace_train(preprocess_params, script=preprocess_data)
    assert p.returncode == 0

    # Check if the output files are created
    assert (tmp_path / "preprocessed_train").is_dir()
    assert (tmp_path / "preprocessed_val").is_dir()
    assert (tmp_path / "preprocessed_statistics.json").is_file()

    # Check if the correct number of files are created
    train_files = list((tmp_path / "preprocessed_train").glob("*.h5"))
    val_files = list((tmp_path / "preprocessed_val").glob("*.h5"))
    assert len(train_files) == preprocess_params["num_process"]
    assert len(val_files) == preprocess_params["num_process"]

    # Example of checking statistics file content:
    import json

    with open(tmp_path / "preprocessed_statistics.json", "r", encoding="utf-8") as f:
        statistics = json.load(f)
    assert "atomic_energies" in statistics
    assert "avg_num_neighbors" in statistics
    assert "mean" in statistics
    assert "std" in statistics
    assert "atomic_numbers" in statistics
    assert "r_max" in statistics

    # Example of checking H5 file content:
    import h5py

    with h5py.File(train_files[0], "r") as f:
        assert "config_batch_0" in f
        config = f["config_batch_0"]["config_0"]
        assert "atomic_numbers" in config
        assert "positions" in config
        assert "energy" in config["properties"]
        assert "forces" in config["properties"]

    original_energies = [
        config.info["REF_energy"]
        for config in sample_configs[2:]
        if "REF_energy" in config.info
    ]
    original_forces = [
        config.arrays["REF_forces"]
        for config in sample_configs[2:]
        if "REF_forces" in config.arrays
    ]

    h5_energies = []
    h5_forces = []

    for train_file in train_files:
        with h5py.File(train_file, "r") as f:
            for _, batch in f.items():
                for config_key in batch.keys():
                    config = batch[config_key]
                    assert "atomic_numbers" in config
                    assert "positions" in config
                    assert "energy" in config["properties"]
                    assert "forces" in config["properties"]

                    h5_energies.append(config["properties"]["energy"][()])
                    h5_forces.append(config["properties"]["forces"][()])

    for val_file in val_files:
        with h5py.File(val_file, "r") as f:
            for _, batch in f.items():
                for config_key in batch.keys():
                    config = batch[config_key]
                    h5_energies.append(config["properties"]["energy"][()])
                    h5_forces.append(config["properties"]["forces"][()])

    print("Original energies", original_energies)
    print("H5 energies", h5_energies)
    print("Original forces", original_forces)
    print("H5 forces", h5_forces)
    original_energies.sort()
    h5_energies.sort()
    original_forces = np.concatenate(original_forces).flatten()
    h5_forces = np.concatenate(h5_forces).flatten()
    original_forces.sort()
    h5_forces.sort()

    # Compare energies and forces
    np.testing.assert_allclose(original_energies, h5_energies, rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(original_forces, h5_forces, rtol=1e-5, atol=1e-8)

    print("All checks passed successfully!")


def test_expand_glob_sorts_matches_and_refuses_an_empty_one(tmp_path):
    """A glob gives its matches sorted, a literal name is kept even with glob characters, no match raises."""
    for name in ("b.xyz", "a.xyz", "c[1].xyz"):
        (tmp_path / name).touch()

    assert expand_glob(str(tmp_path / "?.xyz")) == [
        str(tmp_path / "a.xyz"),
        str(tmp_path / "b.xyz"),
    ]
    assert expand_glob(str(tmp_path / "c[1].xyz")) == [str(tmp_path / "c[1].xyz")]
    assert expand_glob(None) is None
    with pytest.raises(FileNotFoundError, match="No files match"):
        expand_glob(str(tmp_path / "*.extxyz"))


def test_preprocess_config(tmp_path, sample_configs):
    ase.io.write(tmp_path / "sample.xyz", sample_configs)

    preprocess_params = {
        "train_file": str(tmp_path / "sample.xyz"),
        "r_max": 5.0,
        "config_type_weights": "{'Default':1.0}",
        "num_process": 2,
        "valid_fraction": 0.1,
        "h5_prefix": str(tmp_path / "preprocessed_"),
        "compute_statistics": None,
        "seed": 42,
        "energy_key": "REF_energy",
        "forces_key": "REF_forces",
        "stress_key": "REF_stress",
    }
    filename = tmp_path / "config.yaml"
    with open(filename, "w", encoding="utf-8") as file:
        yaml.dump(preprocess_params, file)

    p = run_mace_train({}, extra_argv=["--config", str(filename)], script=preprocess_data)
    assert p.returncode == 0
