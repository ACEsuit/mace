"""The data stage: each head's split, its isolated-atom energies resolved once,
and its statistics over its training structures."""

import ase
import ase.io
import numpy as np
import pytest
from mace_core.config import E0sAverage, TrainingConfig
from mace_core.data import (
    HeadSplit,
    InMemoryBackend,
    compute_statistics,
    joint_avg_num_neighbors,
    random_train_valid_split,
    resolve_scale_shift,
)
from mace_core.data.backend import DataBackendError, ReadOptions
from mace_core.data.keys import KeySpecification
from mace_core.data.registry import open_dataset
from mace_core.data.xyz import configuration_from_atoms
from mace_core.data_spec.shard_writer import ShardWriterConfig, write_shards
from mace_core.neighbors import resolve_neighbor_backend
from mace_core.stages import (
    HeadE0Inputs,
    load_data_bundle,
    measure_constants,
    resolve_e0s,
)
from mace_core.stages import data as data_stage

#: The isolated-atom energies the structures are labelled with.
E0S = {1: -13.6, 6: -1030.0, 8: -2041.3}

#: The table that covers every element of :data:`E0S`.
E0S_TABLE = {"kind": "table", "values": {str(z): e for z, e in E0S.items()}}

#: A model that standardizes the electronic temperature.
ELEC_TEMP_MODEL = {
    "r_max": 3.0,
    "observables": {
        "inputs": [
            {"name": "positions", "irreps": "1o", "per_atom": True, "units": "Å"},
            {"name": "elec_temp", "irreps": "0e", "per_atom": False, "units": "K"},
        ],
        "observables": [
            {
                "name": "energy",
                "irreps": "0e",
                "per_atom": False,
                "units": "eV",
                "derivatives": [{"wrt": "positions", "name": "forces", "sign": -1}],
            }
        ],
    },
    "embedding_features": [
        {"kind": "continuous", "name": "elec_temp", "embedding_dim": 4}
    ],
}


def _structures(count, seed, elements=(1, 6, 8)):
    """Molecules labelled with the isolated-atom energies plus a pair term, so
    a least-squares fit is close to ``E0S`` and not equal to it."""
    rng = np.random.default_rng(seed)
    force_rng = np.random.default_rng(seed + 1000)
    structures = []
    for _ in range(count):
        numbers = rng.choice(elements, size=int(rng.integers(3, 6)))
        atoms = ase.Atoms(
            numbers=numbers, positions=rng.uniform(0, 2.5, (len(numbers), 3))
        )
        distances = atoms.get_all_distances()[np.triu_indices(len(numbers), 1)]
        atoms.info["REF_energy"] = (
            sum(E0S[z] for z in numbers) + np.exp(-distances).sum()
        )
        atoms.arrays["REF_forces"] = force_rng.normal(size=(len(numbers), 3))
        structures.append(atoms)
    return structures


def _load(config, neighbor_backend):
    return load_data_bundle(
        config,
        neighbor_backend=neighbor_backend,
    )


def _measure(config, neighbor_backend):
    """The bundle and the constants of a new model, as a run with random
    weights makes them."""
    bundle = _load(config, neighbor_backend)
    return bundle, measure_constants(config, bundle)


def _write(path, structures):
    ase.io.write(path, structures, format="extxyz")
    return str(path)


def _head(path, e0s=None, **fields):
    return {"train_file": str(path), "e0s": e0s or {"kind": "average"}, **fields}


def _config(work_dir, heads, model=None, seed=123, weights=None):
    return TrainingConfig.from_dict(
        {
            "model": model or {"r_max": 3.0},
            "data": {"heads": heads},
            "loss": {"weights": weights or {"energy": 1.0}},
            "runtime": {"work_dir": str(work_dir), "seed": seed},
        }
    )


@pytest.fixture
def neighbor_backend():
    return resolve_neighbor_backend(None, "all_pairs")


def test_the_bundle_holds_each_head_in_the_declared_order(tmp_path, neighbor_backend):
    heads = {
        name: _head(_write(tmp_path / f"{name}.xyz", _structures(12, seed)))
        for seed, name in enumerate(("pbe", "mp2"))
    }
    bundle, constants = _measure(_config(tmp_path / "run", heads), neighbor_backend)
    assert [head.name for head in bundle.heads] == ["pbe", "mp2"]
    assert constants.heads == ("pbe", "mp2")
    assert constants.elements == frozenset(E0S)
    assert bundle.neighbor_backend is neighbor_backend
    for head in bundle.heads:
        assert len(head.split.train_indices) + len(head.split.valid_indices) == 12
        assert set(constants.e0s.values[head.name]) == set(E0S)


def test_a_validation_file_leaves_the_whole_training_file_to_train(
    tmp_path, neighbor_backend
):
    head = _head(
        _write(tmp_path / "train.xyz", _structures(8, 0)),
        validation={
            "kind": "file",
            "path": _write(tmp_path / "valid.xyz", _structures(3, 1)),
        },
    )
    bundle = _load(_config(tmp_path / "run", {"water": head}), neighbor_backend)
    split = bundle.heads[0].split
    assert split.train_indices == range(8)
    assert split.valid_indices == range(3)
    assert split.valid_backend is not split.train_backend


def test_the_energies_are_resolved_once_for_every_head(
    tmp_path, neighbor_backend, monkeypatch
):
    calls = []

    def spy(heads):
        calls.append(heads)
        return resolve_e0s(heads)

    monkeypatch.setattr(data_stage, "resolve_e0s", spy)
    heads = {
        name: _head(_write(tmp_path / f"{name}.xyz", _structures(6, seed)))
        for seed, name in enumerate(("pbe", "mp2"))
    }
    _measure(_config(tmp_path / "run", heads), neighbor_backend)
    assert len(calls) == 1
    assert list(calls[0]) == ["pbe", "mp2"]


def test_a_table_missing_an_element_of_the_head_own_training_structures_says_so(
    tmp_path, neighbor_backend
):
    incomplete = {"kind": "table", "values": {"1": -13.6, "6": -1030.0}}
    head = _head(_write(tmp_path / "train.xyz", _structures(8, 0)), incomplete)
    with pytest.raises(
        ValueError,
        match=r"data\.heads\.water\.e0s gives no energy for elements \[8\]\.",
    ):
        _measure(_config(tmp_path / "run", {"water": head}), neighbor_backend)


def test_a_validation_element_is_in_the_model_and_needs_an_energy(
    tmp_path, neighbor_backend
):
    """The validation file holds oxygen, the training file does not: the
    element table is built over both roles, so a table covering it trains and
    a fit over the training structures is refused, naming where it is."""
    train = _write(tmp_path / "train.xyz", _structures(8, 0, elements=(1, 6)))
    valid = _write(tmp_path / "valid.xyz", _structures(3, 1))
    validation = {"kind": "file", "path": valid}
    _, constants = _measure(
        _config(
            tmp_path / "table",
            {"water": _head(train, e0s=E0S_TABLE, validation=validation)},
        ),
        neighbor_backend,
    )
    assert constants.elements == frozenset(E0S)
    with pytest.raises(
        ValueError,
        match=r"data\.heads\.water\.e0s fits .*holds elements \[8\]",
    ):
        _measure(
            _config(tmp_path / "fit", {"water": _head(train, validation=validation)}),
            neighbor_backend,
        )


def test_a_fit_reads_the_training_split_only():
    """The validation structures carry energies a fit would be pulled by."""
    train = _configurations(_structures(20, 0))
    valid = _configurations(_structures(5, 1), shift=1000.0)
    backend = InMemoryBackend(train + valid, source="memory")
    split = HeadSplit(
        backend, range(len(train)), backend, range(len(train), len(train) + len(valid))
    )
    elements = frozenset(E0S)
    resolved = resolve_e0s({"water": HeadE0Inputs(E0sAverage(), split, elements)})
    for z, energy in E0S.items():
        assert resolved.values["water"][z] == pytest.approx(energy, abs=1.0)
    assert resolved.provenance == {"water": "average"}


def _configurations(structures, shift=0.0):
    configurations = []
    for atoms in structures:
        if shift:
            atoms.info["REF_energy"] += shift
        configurations.append(
            configuration_from_atoms(
                atoms, KeySpecification.from_defaults(), head_name="water"
            )
        )
    return configurations


def test_the_statistics_are_measured_over_the_training_split_only(
    tmp_path, neighbor_backend
):
    """The structures the split holds out carry shifted energies, so
    statistics that read them would differ."""
    count = 30
    structures = _structures(count, 0)
    _, valid_indices = random_train_valid_split(range(count), 0.1, 123, tmp_path)
    for index in valid_indices:
        structures[index].info["REF_energy"] += 50.0
    head = _head(_write(tmp_path / "train.xyz", structures), e0s=E0S_TABLE)
    config = _config(tmp_path / "run", {"water": head})
    bundle, constants = _measure(config, neighbor_backend)
    split = bundle.heads[0].split
    assert sorted(split.valid_indices) == sorted(valid_indices)
    expected = compute_statistics(
        split.train_backend,
        split.train_indices,
        cutoff=3.0,
        atomic_energies=E0S,
        e0_source="table",
        neighbor_backend=neighbor_backend,
    )
    assert constants.avg_num_neighbors == joint_avg_num_neighbors([expected])
    assert constants.scale_shift == resolve_scale_shift(
        config.model.scale_shift, {"water": expected}
    )


def test_the_neighbour_count_is_taken_over_every_heads_training_split(
    tmp_path, neighbor_backend
):
    """Summed counts over both heads, not the mean of the heads' means: the
    two heads differ in size and density, so the two would differ."""
    heads = {
        "pbe": _head(_write(tmp_path / "pbe.xyz", _structures(30, 0)), E0S_TABLE),
        "mp2": _head(
            _write(tmp_path / "mp2.xyz", _structures(10, 1, (1, 8))), E0S_TABLE
        ),
    }
    bundle, constants = _measure(_config(tmp_path / "run", heads), neighbor_backend)
    measured = [
        compute_statistics(
            head.split.train_backend,
            head.split.train_indices,
            cutoff=3.0,
            atomic_energies=constants.e0s.values[head.name],
            e0_source=constants.e0s.provenance[head.name],
            neighbor_backend=neighbor_backend,
        )
        for head in bundle.heads
    ]
    joint = joint_avg_num_neighbors(measured)
    mean_of_means = sum(
        statistics.n_edges / statistics.n_receivers for statistics in measured
    ) / len(measured)
    assert constants.avg_num_neighbors == pytest.approx(joint)
    assert joint != pytest.approx(mean_of_means)


def test_a_standardized_input_is_joined_over_every_head_training_split(
    tmp_path, neighbor_backend
):
    heads = {}
    temperatures = []
    for seed, name in enumerate(("pbe", "mp2")):
        structures = _structures(10, seed)
        for index, atoms in enumerate(structures):
            atoms.info["elec_temp"] = 100.0 * seed + index
        heads[name] = _head(_write(tmp_path / f"{name}.xyz", structures), e0s=E0S_TABLE)
        temperatures.append(structures)
    bundle, constants = _measure(
        _config(tmp_path / "run", heads, ELEC_TEMP_MODEL), neighbor_backend
    )
    trained = np.array(
        [
            temperatures[position][index].info["elec_temp"]
            for position, head in enumerate(bundle.heads)
            for index in head.split.train_indices
        ]
    )
    standardization = constants.input_standardization["elec_temp"]
    assert standardization.mean == pytest.approx(trained.mean())
    assert standardization.std == pytest.approx(trained.std())


def test_a_standardized_input_no_training_structure_carries_is_refused(
    tmp_path, neighbor_backend
):
    head = _head(_write(tmp_path / "train.xyz", _structures(10, 0)), e0s=E0S_TABLE)
    with pytest.raises(
        ValueError,
        match=r"standardizes \['elec_temp'\], and no training structure of any "
        r"head carries it\.",
    ):
        _measure(
            _config(tmp_path / "run", {"water": head}, ELEC_TEMP_MODEL),
            neighbor_backend,
        )


def test_the_bundle_is_read_without_measuring_anything(
    tmp_path, neighbor_backend, monkeypatch
):
    """The energies and the statistics are a new model's, so a run from a
    checkpoint opens its data without them."""
    for name in ("resolve_e0s", "compute_statistics", "measure_input_moments"):
        monkeypatch.setattr(data_stage, name, _refuse_to_measure)
    head = _head(_write(tmp_path / "train.xyz", _structures(10, 0)))
    bundle = _load(_config(tmp_path / "run", {"water": head}), neighbor_backend)
    assert bundle.elements == frozenset(E0S)


def _refuse_to_measure(*args, **parts):
    raise AssertionError("a constant was measured")


# ---------------------------------------------------------------------------
# How each head's files are read


def _renamed(structures, file_key):
    """``structures`` with their energy stored under ``file_key``."""
    for atoms in structures:
        atoms.info[file_key] = atoms.info.pop("REF_energy")
    return structures


@pytest.mark.parametrize("validation", ["fraction", "file"])
def test_each_head_reads_its_files_with_its_own_keys(
    tmp_path, neighbor_backend, validation
):
    pbe = _renamed(_structures(6, 0), "pbe_energy")
    pbe_head = _head(
        _write(tmp_path / "pbe.xyz", pbe), file_keys={"energy": "pbe_energy"}
    )
    pbe_valid = _renamed(_structures(3, 2), "pbe_energy")
    if validation == "file":
        pbe_head["validation"] = {
            "kind": "file",
            "path": _write(tmp_path / "pbe_valid.xyz", pbe_valid),
        }
    mp2 = _structures(6, 1)
    heads = {"pbe": pbe_head, "mp2": _head(_write(tmp_path / "mp2.xyz", mp2))}
    bundle = _load(_config(tmp_path / "run", heads), neighbor_backend)
    pbe_split, mp2_split = (head.split for head in bundle.heads)
    expected = {
        id(pbe_split.train_backend): [a.info["pbe_energy"] for a in pbe],
        id(mp2_split.train_backend): [a.info["REF_energy"] for a in mp2],
    }
    if validation == "file":
        expected[id(pbe_split.valid_backend)] = [
            a.info["pbe_energy"] for a in pbe_valid
        ]
    for backend in (
        pbe_split.train_backend,
        pbe_split.valid_backend,
        mp2_split.train_backend,
    ):
        read = [backend[index].properties["energy"] for index in range(len(backend))]
        assert read == pytest.approx(expected[id(backend)])


def _typed_structures(seed):
    """Structures of two config types, and one isolated hydrogen."""
    structures = _structures(6, seed)
    for index, atoms in enumerate(structures):
        atoms.info["config_type"] = "bulk" if index % 2 else "surface"
    isolated = ase.Atoms("H", positions=[[0.0, 0.0, 0.0]])
    isolated.info.update(config_type="IsolatedAtom", REF_energy=E0S[1])
    return [*structures, isolated]


@pytest.mark.parametrize("bulk_weight", [3.0, 0.0], ids=["weighted", "left out"])
def test_the_read_options_apply_to_the_training_and_validation_files(
    tmp_path, neighbor_backend, bulk_weight
):
    """A weight of zero keeps the type's structures, weighing nothing."""
    head = _head(
        _write(tmp_path / "train.xyz", _typed_structures(0)),
        e0s=E0S_TABLE,
        validation={
            "kind": "file",
            "path": _write(tmp_path / "valid.xyz", _typed_structures(1)),
        },
        read_options={
            "config_type_weights": {"bulk": bulk_weight},
            "keep_isolated_atoms": True,
        },
    )
    bundle = _load(_config(tmp_path / "run", {"water": head}), neighbor_backend)
    split = bundle.heads[0].split
    for backend in (split.train_backend, split.valid_backend):
        weights = {
            backend[index].config_type: backend[index].weight
            for index in range(len(backend))
        }
        assert len(backend) == 7
        assert weights == {"bulk": bulk_weight, "surface": 1.0, "IsolatedAtom": 1.0}


def _prepared(tmp_path, structures, file_keys=None, read_options=None):
    """``structures`` written as a prepared dataset, parsed with ``file_keys``
    over the defaults and with ``read_options``."""
    key_spec = KeySpecification.from_defaults().set_file_keys(file_keys or {})
    read_options = read_options or ReadOptions()
    source = open_dataset(
        _write(tmp_path / "source.xyz", structures),
        key_spec=key_spec,
        read_options=read_options,
    )
    directory = tmp_path / "prepared"
    write_shards(
        source,
        directory,
        ShardWriterConfig(shard_size=4),
        key_spec=key_spec,
        read_options=read_options,
    )
    return directory


def test_a_prepared_dataset_trains_with_the_default_parsing_settings(
    tmp_path, neighbor_backend
):
    """The default file keys and read options pass, whatever the dataset was
    prepared with."""
    prepared = _prepared(
        tmp_path,
        _renamed(_structures(8, 0), "dft_energy"),
        file_keys={"energy": "dft_energy"},
        read_options=ReadOptions(config_type_weights={"surface": 2.0}),
    )
    head = _head(prepared, e0s=E0S_TABLE)
    bundle = _load(_config(tmp_path / "run", {"water": head}), neighbor_backend)
    split = bundle.heads[0].split
    assert len(split.train_indices) + len(split.valid_indices) == 8


@pytest.mark.parametrize(
    ("prepared_file_keys", "run_file_keys", "message"),
    [
        (
            {"energy": "dft_energy"},
            {"energy": "other_energy"},
            r"file_keys\.energy \(prepared from 'dft_energy', asked from "
            r"'other_energy'\)",
        ),
        (
            {"energy": "dft_energy"},
            {"dipole": "my_dipole"},
            r"file_keys\.dipole \(prepared from 'dipole', asked from "
            r"'my_dipole'\)",
        ),
    ],
    ids=["a property with values", "a property with none"],
)
def test_a_prepared_dataset_refuses_a_file_key_it_was_not_prepared_from(
    tmp_path, neighbor_backend, prepared_file_keys, run_file_keys, message
):
    """The dataset holds no dipole, so asking for one under another key
    would read none, silently."""
    structures = _renamed(_structures(8, 0), "dft_energy")
    prepared = _prepared(tmp_path, structures, file_keys=prepared_file_keys)
    head = _head(prepared, e0s=E0S_TABLE, file_keys=prepared_file_keys)
    bundle = _load(_config(tmp_path / "run", {"water": head}), neighbor_backend)
    backend = bundle.heads[0].split.train_backend
    assert backend[0].properties["energy"] == pytest.approx(
        structures[0].info["dft_energy"]
    )
    head = _head(prepared, e0s=E0S_TABLE, file_keys=run_file_keys)
    with pytest.raises(DataBackendError, match=message):
        _load(_config(tmp_path / "run", {"water": head}), neighbor_backend)


def test_a_prepared_dataset_takes_only_the_read_options_it_was_prepared_with(
    tmp_path, neighbor_backend
):
    structures = _typed_structures(0)[:-1]
    prepared_options = ReadOptions(config_type_weights={"bulk": 3.0})
    prepared = _prepared(tmp_path, structures, read_options=prepared_options)
    head = _head(prepared, e0s=E0S_TABLE, read_options=prepared_options.model_dump())
    bundle = _load(_config(tmp_path / "run", {"water": head}), neighbor_backend)
    backend = bundle.heads[0].split.train_backend
    assert {backend[index].weight for index in range(len(backend))} == {1.0, 3.0}
    head = _head(
        prepared, e0s=E0S_TABLE, read_options={"config_type_weights": {"bulk": 2.0}}
    )
    with pytest.raises(DataBackendError, match=r"read_options \(prepared with"):
        _load(_config(tmp_path / "run", {"water": head}), neighbor_backend)
