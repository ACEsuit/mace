"""Tiny training runs, through `mace_run_train --engine v1` and through the
stages it wires, from a config file to a checkpoint that rebuilds the model it
was trained as."""

import dataclasses
import json
import logging
import os
import re
import stat
import sys

import ase
import ase.io
import mace_launcher
import numpy as np
import pytest
import torch
import yaml
from conftest import E0S, fp32_only, precision
from mace_core.config import TrainingConfig
from mace_core.edges import EdgeOrder
from mace_core.metadata import ModelMetadata
from mace_core.stages import data as data_stage
from mace_core.stages import load_data_bundle, measure_constants
from mace_torch.backends.reference import ReferenceBackend
from mace_torch.cli import run_train
from mace_torch.graph.collate import build_batch
from mace_torch.kernels import (
    canonical_state,
    initialize_model_weights,
    load_canonical_state,
)
from mace_torch.kernels.dtypes import model_dtypes
from mace_torch.models.build import build, model_layout
from mace_torch.models.checkpoint import read_checkpoint
from mace_torch.neighbors import resolve_neighbor_provider
from mace_torch.stages import model_stage
from mace_torch.train import (
    CHECKPOINT_NAME,
    WeightedLoss,
    adam_optimizer,
    train,
    training_loaders,
)

#: Two embedded inputs, one read as a class and one standardized.
FEATURES = {
    "observables": {
        "inputs": [
            {"name": "positions", "irreps": "1o", "per_atom": True, "units": "Å"},
            {"name": "total_charge", "irreps": "0e", "per_atom": False, "units": "e"},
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
        {
            "kind": "categorical",
            "name": "total_charge",
            "num_classes": 3,
            "offset": 1,
            "embedding_dim": 4,
        },
        {"kind": "continuous", "name": "elec_temp", "embedding_dim": 4},
    ],
}


#: An energy model that also reads out a dipole per structure.
DIPOLE = {
    "observables": {
        "inputs": [
            {"name": "positions", "irreps": "1o", "per_atom": True, "units": "Å"}
        ],
        "observables": [
            FEATURES["observables"]["observables"][0],
            {"name": "dipole", "irreps": "1o", "per_atom": False, "units": "e*Å"},
        ],
    },
}


def _molecules(count, seed, periodic=False):
    """Molecules labelled by a pair repulsion on top of fixed isolated-atom
    energies, with its forces; ``periodic`` puts each in a 3.5 Angstrom cubic
    cell, close enough for the cutoff to reach the images."""
    rng = np.random.default_rng(seed)
    molecules = []
    for _ in range(count):
        numbers = rng.choice(list(E0S), size=int(rng.integers(3, 6)))
        positions = rng.uniform(0.0, 2.5, (len(numbers), 3))
        energy = sum(E0S[z] for z in numbers)
        forces, strain_derivative = np.zeros_like(positions), np.zeros((3, 3))
        for i in range(len(numbers)):
            for j in range(i + 1, len(numbers)):
                separation = positions[i] - positions[j]
                distance = np.linalg.norm(separation)
                energy += np.exp(-distance)
                pull = np.exp(-distance) * separation / distance
                forces[i] += pull
                forces[j] -= pull
                strain_derivative -= np.outer(pull, separation)
        atoms = ase.Atoms(numbers=numbers, positions=positions)
        if periodic:
            atoms.cell = np.eye(3) * 3.5
            atoms.pbc = True
            atoms.info["REF_stress"] = strain_derivative / atoms.get_volume()
        atoms.info["REF_energy"] = energy
        atoms.info["total_charge"] = int(rng.integers(-1, 2))
        atoms.info["elec_temp"] = float(rng.uniform(100.0, 1000.0))
        atoms.arrays["REF_forces"] = forces
        atoms.info["dipole"] = 0.1 * positions.sum(axis=0)
        molecules.append(atoms)
    return molecules


def _document(
    tmp_path, work_dir, *, count=24, model=None, heads=None, periodic=False, **sections
):
    """A run's config: one head of ``count`` molecules unless ``heads`` names
    several, each ``{name: seed}``."""
    head_files = {}
    for name, seed in (heads or {"water": 0}).items():
        path = tmp_path / f"{name}.xyz"
        ase.io.write(path, _molecules(count, seed, periodic), format="extxyz")
        head_files[name] = {"train_file": str(path), "e0s": {"kind": "average"}}
    document = {
        "model": {
            "r_max": 3.0,
            "layers": [{"correlation": 2}, {"correlation": 2}],
            "num_channels": 8,
            "max_L": 1,
            "max_ell": 2,
            "radial_mlp": [8],
            **(model or {}),
        },
        "data": {"heads": head_files},
        "loss": {"weights": {"energy": 1.0, "forces": 10.0}},
        "loop": {"max_num_epochs": 4, "batch_size": 8},
        "optimizer": {"learning_rate": 0.01},
        "runtime": {"work_dir": str(work_dir), "precision": precision()},
    }
    for section, values in sections.items():
        document[section] = {**document.get(section, {}), **values}
    return document


def _config_file(tmp_path, document):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path


def _stages(config):
    """The data stage and a model built and seeded as the entry point does."""
    bundle = load_data_bundle(
        config,
        neighbor_backend=resolve_neighbor_provider(config.data.neighbor_list).backend,
    )
    return bundle, _model(config, measure_constants(config, bundle))


def _dtypes(config):
    return model_dtypes(
        config.runtime.precision, node_energy_dtype="float64", device="cpu"
    )


def _model(config, constants):
    model = build(
        config.model, constants, backend=ReferenceBackend(), dtypes=_dtypes(config)
    )
    initialize_model_weights(model, config.runtime.seed)
    return model


def _layout(config, model, targets=()):
    return model_layout(
        config.model,
        model.backbone.element_embedding.atomic_numbers,
        config.runtime.precision,
        targets=targets,
    )


def _train(config, bundle, model, **parts):
    """:func:`train` with the loaders, loss and optimizer the entry point
    assembles, any of them replaced by ``parts``."""
    loss = parts.get("loss", WeightedLoss.from_config(config))
    layout = _layout(config, model, targets=[d for d, _ in loss.terms])
    train_loader, valid_loader = training_loaders(config, bundle, layout)
    return train(
        config,
        bundle,
        model,
        train_loader=parts.get("train_loader", train_loader),
        valid_loader=parts.get("valid_loader", valid_loader),
        loss=loss,
        optimizer=parts.get("optimizer", adam_optimizer(model, config.optimizer)),
    )


def _train_through_the_launcher(monkeypatch, path, *overrides):
    monkeypatch.setattr(
        sys,
        "argv",
        ["mace_run_train", "--engine", "v1", "--config", str(path), *overrides],
    )
    mace_launcher.run_train()


def _losses(text, role):
    return [float(x) for x in re.findall(rf"{role} loss ([0-9.e+-]+)", text)]


@pytest.fixture(autouse=True)
def root_log_level():
    """The entry point sets the root logger's level from the config; put the
    level back so it does not reach the next test."""
    previous = logging.getLogger().level
    yield
    logging.getLogger().setLevel(previous)


@pytest.fixture
def umask():
    previous = os.umask(0o022)
    yield
    os.umask(previous)


@pytest.mark.parametrize(
    ("model", "periodic", "weights"),
    [
        ({}, False, None),
        (FEATURES, False, None),
        ({}, True, None),
        ({}, True, {"energy": 1.0, "forces": 10.0, "stress": 1.0}),
        (DIPOLE, False, {"energy": 1.0, "forces": 10.0, "dipole": 1.0}),
    ],
    ids=["energy", "embedded-inputs", "periodic", "stress", "dipole"],
)
def test_a_run_trains_and_writes_a_checkpoint_that_holds_its_config(
    tmp_path, monkeypatch, caplog, umask, model, periodic, weights
):
    work_dir = tmp_path / "new" / "run"
    sections = {"loss": {"weights": weights}} if weights else {}
    path = _config_file(
        tmp_path,
        _document(tmp_path, work_dir, model=model, periodic=periodic, **sections),
    )
    calls = []
    resolve = data_stage.resolve_e0s
    monkeypatch.setattr(
        data_stage, "resolve_e0s", lambda heads: calls.append(heads) or resolve(heads)
    )
    with caplog.at_level(logging.INFO, logger="mace_torch.train.loop"):
        _train_through_the_launcher(monkeypatch, path, "--loop.max_num_epochs", "3")
    assert len(calls) == 1

    losses = _losses(caplog.text, "train")
    assert len(losses) == 3
    assert losses[-1] < losses[0]

    checkpoint = work_dir / CHECKPOINT_NAME
    assert stat.S_IMODE(checkpoint.stat().st_mode) == 0o644
    saved = torch.load(checkpoint, weights_only=True)
    metadata = ModelMetadata.from_json(saved["metadata"])
    resolved = TrainingConfig.from_dict(metadata.config.resolved)
    assert resolved.loop.max_num_epochs == 3
    assert resolved.model_copy(update={"loop": TrainingConfig.load(path).loop}) == (
        TrainingConfig.load(path)
    )
    assert list(metadata.heads) == ["water"]
    assert metadata.heads["water"].sources == [str(tmp_path / "water.xyz")]
    assert [source.name for source in metadata.data.sources] == [
        str(tmp_path / "water.xyz")
    ]


def test_the_entry_point_trains_the_model_built_and_seeded_from_the_config(
    tmp_path, monkeypatch
):
    document = _document(
        tmp_path,
        tmp_path / "run",
        runtime={"seed": 7},
        optimizer={"learning_rate": 0.005, "betas": [0.8, 0.99], "amsgrad": True},
    )
    path = _config_file(tmp_path, document)
    received = []
    monkeypatch.setattr(
        run_train,
        "train",
        lambda config, bundle, model, **parts: (
            received.append((model, parts)) or tmp_path
        ),
    )
    run_train.main(["--config", str(path)])
    config = TrainingConfig.load(path)
    _, expected = _stages(config)
    ((model, parts),) = received
    assert model.state_dict().keys() == expected.state_dict().keys()
    for name, value in expected.state_dict().items():
        assert torch.equal(model.state_dict()[name], value), name
    optimizer = parts["optimizer"]
    assert isinstance(optimizer, torch.optim.Adam)
    assert optimizer.defaults["lr"] == 0.005
    assert optimizer.defaults["betas"] == (0.8, 0.99)
    assert optimizer.defaults["amsgrad"] is True
    assert [p for group in optimizer.param_groups for p in group["params"]] == list(
        model.parameters()
    )


@fp32_only
def test_a_run_given_only_its_required_settings_trains(tmp_path):
    """Its data, loss weights and work directory. Every other setting is at
    its default, the model's included, except the epochs, which the default
    would make a long test. Run once, at the float32 process default `main`
    meets in production."""
    path = tmp_path / "water.xyz"
    ase.io.write(path, _molecules(24, 0, False), format="extxyz")
    document = {
        "data": {
            "heads": {"water": {"train_file": str(path), "e0s": {"kind": "average"}}}
        },
        "loss": {"weights": {"energy": 1.0, "forces": 100.0}},
        "runtime": {"work_dir": str(tmp_path / "run")},
        "loop": {"max_num_epochs": 1},
    }
    checkpoint = run_train.main(["--config", str(_config_file(tmp_path, document))])
    assert checkpoint == tmp_path / "run" / CHECKPOINT_NAME
    assert checkpoint.is_file()


@pytest.mark.parametrize("level", ["DEBUG", "INFO"])
def test_the_run_logs_at_the_level_its_config_sets(
    tmp_path, monkeypatch, capsys, level
):
    """What reaches standard error, as a user runs it: with no handler of
    pytest's on the root logger, the entry point installs its own."""
    monkeypatch.setattr(logging.root, "handlers", [])
    path = _config_file(tmp_path, _document(tmp_path, tmp_path / "run"))
    monkeypatch.setattr(run_train, "train", lambda *args, **parts: tmp_path)
    run_train.main(["--config", str(path), "--runtime.log_level", level])
    logged = capsys.readouterr().err
    assert ("Resolved config:" in logged) == (level == "DEBUG")
    assert "INFO:mace" in logged


class _ReadsReceiverRuns(ReferenceBackend):
    """The reference backend, declaring that its ops read receiver runs."""

    def capabilities(self):
        return dataclasses.replace(
            super().capabilities(), edge_features=frozenset({"receiver_runs"})
        )


def test_a_backend_reading_receiver_runs_trains_on_batches_carrying_them(
    tmp_path, monkeypatch
):
    """The entry point puts the edge order in the layout, so every batch is
    built with it."""
    document = _document(tmp_path, tmp_path / "run", loop={"max_num_epochs": 1})
    path = _config_file(tmp_path, document)
    monkeypatch.setattr(run_train, "get_backend", lambda name: _ReadsReceiverRuns())
    batches = []

    def recording(config, bundle, model, *, train_loader, valid_loader, **parts):
        batches.extend([*train_loader, *valid_loader])
        return train(
            config,
            bundle,
            model,
            train_loader=train_loader,
            valid_loader=valid_loader,
            **parts,
        )

    monkeypatch.setattr(run_train, "train", recording)
    assert run_train.main(["--config", str(path)]).exists()
    order = EdgeOrder(sides=("receiver",))
    assert batches
    for graph, _, info in batches:
        host = {key: value.numpy() for key, value in graph.items()}
        order.check_fields(host, info)
        receivers = graph["edge_index"][1][graph[order.order_field("receiver")]]
        assert torch.all(receivers[1:] >= receivers[:-1])


def test_a_provider_keeping_its_edges_on_the_device_is_refused_before_any_read(
    tmp_path, monkeypatch, install_distribution
):
    install_distribution(
        "device_provider",
        {
            "mace.neighbor_backends.torch": [
                "test_torch_pairs = test_mace_torch_neighbor_providers:TorchPairs"
            ]
        },
    )
    document = _document(
        tmp_path,
        tmp_path / "run",
        data={"neighbor_list": {"kind": "searched", "backend": "test_torch_pairs"}},
    )
    monkeypatch.setattr(
        run_train,
        "load_data_bundle",
        lambda *args, **kwargs: pytest.fail("the data stage ran"),
    )
    with pytest.raises(ValueError, match="'test_torch_pairs' keeps its edges"):
        run_train.main(["--config", str(_config_file(tmp_path, document))])


def test_a_loss_that_is_not_finite_stops_the_run_without_a_checkpoint(tmp_path):
    config = TrainingConfig.from_dict(
        _document(tmp_path, tmp_path / "run", loop={"max_num_epochs": 2})
    )
    bundle, model = _stages(config)
    loss = _NotFinite(WeightedLoss.from_config(config).terms)
    with pytest.raises(FloatingPointError, match="epoch 0: the training loss is nan"):
        _train(config, bundle, model, loss=loss)
    assert not (config.runtime.work_dir / CHECKPOINT_NAME).exists()


@pytest.mark.parametrize("side", ["train_loader", "valid_loader"])
def test_a_loader_without_batches_stops_the_run_without_a_checkpoint(tmp_path, side):
    config = TrainingConfig.from_dict(_document(tmp_path, tmp_path / "run"))
    bundle, model = _stages(config)
    with pytest.raises(ValueError, match=f"epoch 0: {side} yielded no batch"):
        _train(config, bundle, model, **{side: []})
    assert not (config.runtime.work_dir / CHECKPOINT_NAME).exists()


class _NotFinite(WeightedLoss):
    def __call__(self, output, graph, targets):
        return super().__call__(output, graph, targets) * float("nan")


@pytest.fixture
def trained(tmp_path):
    """A model trained for one epoch, its config, data and saved state."""
    config = TrainingConfig.from_dict(
        _document(tmp_path, tmp_path / "run", loop={"max_num_epochs": 1})
    )
    bundle, model = _stages(config)
    saved = torch.load(_train(config, bundle, model), weights_only=True)
    return config, bundle, saved["state"]


@pytest.mark.parametrize("constant", ["scale_shift", "avg_num_neighbors", "e0s"])
def test_a_constant_travels_in_the_state(trained, constant):
    """Two models drawn from one seed, one built from another constant: they
    compute different energies until the trained state is loaded."""
    config, bundle, state = trained
    constants = measure_constants(config, bundle)
    if constant == "scale_shift":
        changed: object = constants.scale_shift.model_copy(
            update={"scale": tuple(9.0 for _ in constants.heads)}
        )
    elif constant == "avg_num_neighbors":
        changed = constants.avg_num_neighbors * 2
    else:
        changed = constants.e0s.model_copy(
            update={
                "values": {
                    head: dict.fromkeys(energies, 0.0)
                    for head, energies in constants.e0s.values.items()
                }
            }
        )
    other = constants.model_copy(update={constant: changed})
    models = [_model(config, constants), _model(config, other)]
    before = [_energies(model, config, bundle) for model in models]
    assert not torch.equal(before[0], before[1])
    for model in models:
        load_canonical_state(model, state)
    after = [_energies(model, config, bundle) for model in models]
    torch.testing.assert_close(after[0], after[1], rtol=0, atol=0)


def _energies(model, config, bundle):
    split = bundle.heads[0].split
    graph, _, _ = build_batch(
        [split.valid_backend[int(index)] for index in split.valid_indices],
        _layout(config, model),
        neighbor_backend=bundle.neighbor_backend,
    )
    with torch.no_grad():
        return model(graph).total_energy


def _from_checkpoint(document, work_dir, checkpoint, **model):
    """``document`` run again in ``work_dir`` from ``checkpoint``'s weights,
    its model section updated with ``model``."""
    return {
        **document,
        "model": {**document["model"], **model},
        "runtime": {**document["runtime"], "work_dir": str(work_dir)},
        "weights": {"kind": "checkpoint", "path": str(checkpoint)},
    }


def test_a_run_starts_from_the_checkpoint_its_weights_name(tmp_path, monkeypatch):
    """One epoch, then a second run from its checkpoint: before its first step
    the second run's model is the one the first run saved."""
    first = _document(tmp_path, tmp_path / "first", loop={"max_num_epochs": 1})
    checkpoint = run_train.main(["--config", str(_config_file(tmp_path, first))])
    received = []
    monkeypatch.setattr(
        run_train,
        "train",
        lambda config, bundle, model, **parts: received.append(model) or tmp_path,
    )
    second = _from_checkpoint(first, tmp_path / "second", checkpoint)
    run_train.main(["--config", str(_config_file(tmp_path, second))])
    (model,) = received
    saved = read_checkpoint(checkpoint).state
    state = canonical_state(model)
    assert state.keys() == saved.keys()
    for path, tensors in saved.items():
        assert tensors.keys() == state[path].keys(), path
        for name, tensor in tensors.items():
            assert torch.equal(state[path][name].cpu(), tensor), (path, name)


def test_a_run_from_a_checkpoint_covers_the_checkpoints_elements(tmp_path):
    """A checkpoint that covers gold besides the data's elements: the second
    run's model has the checkpoint's table, which a model built from that
    run's data could not hold."""
    first = _document(tmp_path, tmp_path / "first", loop={"max_num_epochs": 1})
    config = TrainingConfig.from_dict(first)
    bundle, _ = _stages(config)
    constants = measure_constants(config, bundle)
    wide = constants.model_copy(
        update={
            "elements": constants.elements | {79},
            "e0s": constants.e0s.model_copy(
                update={
                    "values": {
                        head: energies | {79: -2.5}
                        for head, energies in constants.e0s.values.items()
                    }
                }
            ),
        }
    )
    checkpoint = _train(config, bundle, _model(config, wide))
    second = TrainingConfig.from_dict(
        _from_checkpoint(first, tmp_path / "second", checkpoint)
    )
    model = model_stage(
        second, bundle, backend=ReferenceBackend(), dtypes=_dtypes(second)
    )
    table = model.backbone.element_embedding.atomic_numbers.tolist()
    assert table == sorted(constants.elements | {79})
    assert _layout(second, model).atomic_numbers == tuple(table)
    saved = read_checkpoint(checkpoint).state
    for path, tensors in canonical_state(model).items():
        for name, tensor in tensors.items():
            assert torch.equal(tensor.cpu(), saved[path][name]), (path, name)


def test_a_run_from_a_checkpoint_measures_nothing(tmp_path, monkeypatch):
    first = _document(tmp_path, tmp_path / "first", loop={"max_num_epochs": 1})
    checkpoint = run_train.main(["--config", str(_config_file(tmp_path, first))])

    def refuse_to_measure(*args, **parts):
        raise AssertionError("a constant was measured")

    for name in ("resolve_e0s", "compute_statistics", "measure_input_moments"):
        monkeypatch.setattr(data_stage, name, refuse_to_measure)
    second = _from_checkpoint(first, tmp_path / "second", checkpoint)
    assert run_train.main(["--config", str(_config_file(tmp_path, second))]).exists()


def test_a_checkpoint_of_another_model_is_refused_naming_the_keys(tmp_path):
    """The cutoff changes no tensor's shape, so only the comparison of the
    model sections stops the load."""
    first = _document(tmp_path, tmp_path / "first", loop={"max_num_epochs": 1})
    config = TrainingConfig.from_dict(first)
    bundle, model = _stages(config)
    checkpoint = _train(config, bundle, model)
    other = TrainingConfig.from_dict(
        _from_checkpoint(first, tmp_path / "second", checkpoint, r_max=2.5)
    )
    with pytest.raises(
        ValueError, match=r"differs from this run's model section in \['r_max'\]"
    ):
        model_stage(other, bundle, backend=ReferenceBackend(), dtypes=_dtypes(other))


def test_a_checkpoint_of_another_head_order_is_refused(tmp_path):
    """The saved constants are stored by head position, so a run that names
    the heads in another order would give each head the other's."""
    heads = {"pbe": 0, "mp2": 1}
    first = _document(
        tmp_path,
        tmp_path / "first",
        heads=heads,
        model={"scale_shift": {"pbe": {}, "mp2": {}}},
        loop={"max_num_epochs": 1},
    )
    config = TrainingConfig.from_dict(first)
    bundle, model = _stages(config)
    checkpoint = _train(config, bundle, model)
    swapped = _from_checkpoint(
        first, tmp_path / "second", checkpoint, scale_shift={"mp2": {}, "pbe": {}}
    )
    swapped["data"] = {"heads": dict(reversed(first["data"]["heads"].items()))}
    other = TrainingConfig.from_dict(swapped)
    with pytest.raises(ValueError, match=r"heads \['pbe', 'mp2'\]"):
        model_stage(other, bundle, backend=ReferenceBackend(), dtypes=_dtypes(other))


def test_a_checkpoint_that_lacks_an_element_of_the_data_is_refused(tmp_path):
    first = _document(tmp_path, tmp_path / "first", loop={"max_num_epochs": 1})
    config = TrainingConfig.from_dict(first)
    bundle, model = _stages(config)
    checkpoint = _train(config, bundle, model)
    second = TrainingConfig.from_dict(
        _from_checkpoint(first, tmp_path / "second", checkpoint)
    )
    (head_data,) = bundle.heads
    wider_data = dataclasses.replace(
        bundle,
        heads=(dataclasses.replace(head_data, elements=head_data.elements | {79}),),
    )
    with pytest.raises(
        ValueError, match=r"holds the elements \[79\], which the model in"
    ):
        model_stage(
            second, wider_data, backend=ReferenceBackend(), dtypes=_dtypes(second)
        )


def _with_e0s(document, tables):
    """``document`` with each head's isolated-atom energies as a table."""
    heads = {
        head: section | {"e0s": {"kind": "table", "values": tables[head]}}
        for head, section in document["data"]["heads"].items()
    }
    return {**document, "data": {**document["data"], "heads": heads}}


@pytest.mark.parametrize("saved_dtype", [torch.float64, torch.float32])
def test_a_table_of_other_e0s_than_the_checkpoints_is_refused(tmp_path, saved_dtype):
    """The second head's hydrogen differs, and nothing else does. The table the
    checkpoint was trained with loads, with an entry for an element the model
    does not cover, and so does one a float32 checkpoint rounded."""
    tables = {"pbe": dict(E0S), "mp2": {z: energy - 0.1 for z, energy in E0S.items()}}
    first = _with_e0s(
        _document(
            tmp_path,
            tmp_path / "first",
            heads={"pbe": 0, "mp2": 1},
            model={"scale_shift": {"pbe": {}, "mp2": {}}},
            loop={"max_num_epochs": 1},
        ),
        tables,
    )
    config = TrainingConfig.from_dict(first)
    bundle, model = _stages(config)
    checkpoint = _train(config, bundle, model)
    saved = torch.load(checkpoint, weights_only=True)
    energy = saved["state"]["outputs.observables.energy"]
    energy["e0_table"] = energy["e0_table"].to(saved_dtype)
    torch.save(saved, checkpoint)

    def second(tables):
        document = _from_checkpoint(first, tmp_path / "second", checkpoint)
        run = TrainingConfig.from_dict(_with_e0s(document, tables))
        return model_stage(run, bundle, backend=ReferenceBackend(), dtypes=_dtypes(run))

    second({**tables, "pbe": tables["pbe"] | {79: -2.5}})
    with pytest.raises(ValueError, match="other isolated-atom energies") as refusal:
        second({**tables, "mp2": tables["mp2"] | {1: -500.0}})
    message = str(refusal.value)
    assert str(checkpoint) in message
    assert "data.heads.mp2.e0s gives element 1 -500.0 eV" in message
    assert message.count("data.heads.") == 1


def test_a_checkpoint_with_an_unreadable_model_section_is_refused_by_path(tmp_path):
    first = _document(tmp_path, tmp_path / "first", loop={"max_num_epochs": 1})
    config = TrainingConfig.from_dict(first)
    bundle, model = _stages(config)
    checkpoint = _train(config, bundle, model)
    saved = torch.load(checkpoint, weights_only=True)
    metadata = json.loads(saved["metadata"])
    metadata["config"]["resolved"]["model"]["num_interactions"] = 2
    saved["metadata"] = json.dumps(metadata)
    torch.save(saved, checkpoint)
    second = TrainingConfig.from_dict(
        _from_checkpoint(first, tmp_path / "second", checkpoint)
    )
    with pytest.raises(
        ValueError, match=r"checkpoint\.pt records a model section this version cannot"
    ):
        model_stage(second, bundle, backend=ReferenceBackend(), dtypes=_dtypes(second))


def test_a_file_that_is_not_a_checkpoint_is_refused(tmp_path):
    path = tmp_path / "weights.pt"
    torch.save({"state": {}}, path)
    with pytest.raises(ValueError, match=r"weights\.pt is not a checkpoint"):
        read_checkpoint(path)
