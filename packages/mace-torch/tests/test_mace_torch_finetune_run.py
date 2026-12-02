"""A fine-tune, end to end: foundation, replay head, new head, training.

The fine-tuning contract the frozen tree pins, in this stack's syntax: start
from a foundation model, keep a replay head beside a new one, train, and end
with a model holding both whose error on the new data went down. The foundation
is trained here on waters and methanes; the new data is waters labelled at a
different level of theory, shifted and scaled, which is what a new head exists
to absorb. The replay head reads the foundation's own training file, since the
published datasets need the network.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.io import write
from conftest import fp64_only
from mace_core.config.resolved import ResolvedConfig
from mace_core.observables import DEFAULT_CATALOGUE
from mace_torch.finetune.foundation import read_foundation
from mace_torch.models.build import ModelBuildError
from mace_torch.train import (
    evaluate,
    metric_specs,
    run_data_stage,
    run_model_stage,
    run_train_stage,
    write_model,
)
from mace_torch.train.loss import build_loss
from test_mace_torch_foundation_transfer import dataset

CATALOGUE = DEFAULT_CATALOGUE
WATER = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])

ARCHITECTURE = {
    "observables": ["energy", "forces"],
    "r_max": 3.0,
    "num_channels": 4,
    "max_ell": 1,
    "num_interactions": 2,
    "correlation": 2,
}


@pytest.fixture(scope="module")
def foundation_path(tmp_path_factory):
    torch.set_default_dtype(torch.float64)
    directory = tmp_path_factory.mktemp("foundation")
    config = ResolvedConfig.model_validate(
        {
            "runtime": {"work_dir": str(directory), "seed": 3},
            "data": {
                "heads": {
                    "pbe": {
                        "train_file": str(dataset(directory / "train.xyz")),
                        "e0s": {"kind": "isolated_atoms"},
                    }
                },
                "valid_fraction": 0.2,
                "pin_memory": False,
            },
            "model": ARCHITECTURE,
            "training": {
                "max_num_epochs": 3,
                "batch_size": 4,
                "valid_batch_size": 4,
                "lr": 0.02,
                "scheduler": {"kind": "constant"},
            },
        }
    )
    data = run_data_stage(config, CATALOGUE)
    built = run_model_stage(config, data, CATALOGUE)
    trained = run_train_stage(config, built)
    return write_model(directory / "model", trained.engine, built.metadata), directory


def new_level_of_theory(path, count=16):
    """Waters at another level of theory: the same geometries, energies moved
    by a per-atom offset and forces scaled, with their own isolated atoms."""
    generator = np.random.default_rng(11)
    frames = []
    for number, energy in ((1, -13.1), (8, -2039.2)):
        atom = Atoms(numbers=[number], positions=[[0.0, 0.0, 0.0]])
        atom.info["REF_energy"] = energy
        atom.info["config_type"] = "IsolatedAtom"
        atom.arrays["REF_forces"] = np.zeros((1, 3))
        frames.append(atom)
    for index in range(count):
        molecule = Atoms(
            "OH2", positions=WATER + generator.normal(scale=0.03, size=(3, 3))
        )
        molecule.info["REF_energy"] = 2 * -13.1 - 2039.2 + 0.3 + 0.08 * index
        molecule.arrays["REF_forces"] = 1.5 * generator.normal(scale=0.1, size=(3, 3))
        frames.append(molecule)
    write(path, frames)
    return path


def fine_tune_config(directory, foundation, **model):
    return ResolvedConfig.model_validate(
        {
            "runtime": {"work_dir": str(directory), "seed": 5},
            "finetune": {"foundation_model": str(foundation)},
            "data": {
                "heads": {
                    "replay": {
                        "train_file": str(directory / "train.xyz"),
                        "e0s": {"kind": "foundation"},
                        "weight": 0.5,
                    },
                    # Its own references for the elements it has, and one for
                    # carbon, which only the replay data holds: every head
                    # needs an energy for every element of the run, and the
                    # frozen tree fails on that with a bare KeyError.
                    "target": {
                        "train_file": str(
                            new_level_of_theory(directory / "target.xyz")
                        ),
                        "e0s": {
                            "kind": "table",
                            "values": {1: -13.1, 6: -1030.0, 8: -2039.2},
                        },
                    },
                },
                "valid_fraction": 0.25,
                "pin_memory": False,
                "skip_evaluate_heads": ["replay"],
            },
            "model": {"observables": ["energy", "forces"], **model},
            "training": {
                "max_num_epochs": 6,
                "batch_size": 4,
                "valid_batch_size": 4,
                "lr": 0.01,
                "scheduler": {"kind": "constant"},
            },
        }
    )


def target_error(built, config):
    """The loss on the new head's validation set, the number that must drop."""
    loss = build_loss(built.outputs, config.loss)
    metrics = evaluate(
        built.engine,
        built.data.valid_loaders["target"],
        loss,
        metric_specs(built.outputs),
    )
    return metrics["rmse_energy_per_atom"]


@fp64_only
def test_a_fine_tune_trains_both_heads_and_improves_the_new_one(foundation_path):
    path, directory = foundation_path
    foundation = read_foundation(path, CATALOGUE)
    config = fine_tune_config(directory, path)
    data = run_data_stage(config, CATALOGUE, foundation=foundation.context())
    built = run_model_stage(config, data, CATALOGUE, foundation=foundation)
    before = target_error(built, config)
    trained = run_train_stage(config, built)
    after = target_error(built, config)

    assert data.heads == ("replay", "target")
    readout = built.engine.get_submodule("model.outputs.readouts.energy")
    assert readout.num_heads == 2
    assert after < before, f"the new head's error went from {before:.4g} to {after:.4g}"
    assert trained.best_epoch is not None


@fp64_only
def test_the_fine_tune_records_its_parent(foundation_path):
    path, directory = foundation_path
    foundation = read_foundation(path, CATALOGUE)
    config = fine_tune_config(directory, path)
    data = run_data_stage(config, CATALOGUE, foundation=foundation.context())
    built = run_model_stage(config, data, CATALOGUE, foundation=foundation)
    (parent,) = built.metadata.parents
    assert parent.role == "initial_weights"
    assert parent.name == str(path)
    assert parent.metadata is not None
    assert parent.metadata.heads["pbe"].e0 is not None
    assert parent.metadata.heads["pbe"].e0.values["C"] == pytest.approx(-1030.0)


@fp64_only
def test_the_architecture_is_the_foundations(foundation_path):
    """The run wrote none of it down, and gets the foundation's."""
    path, directory = foundation_path
    foundation = read_foundation(path, CATALOGUE)
    config = fine_tune_config(directory, path)
    data = run_data_stage(config, CATALOGUE, foundation=foundation.context())
    built = run_model_stage(config, data, CATALOGUE, foundation=foundation)
    recorded = built.metadata.config.resolved["model"]
    assert recorded["num_channels"] == 4
    assert recorded["r_max"] == 3.0


@fp64_only
@pytest.mark.parametrize("requested", [("energy", "stress"), ("energy", "forces")])
def test_finetuning_can_request_derivatives_of_a_trained_head(
    foundation_path, requested
):
    from mace_torch.train.model_stage import with_foundation_architecture

    path, directory = foundation_path
    foundation = read_foundation(path, CATALOGUE)
    config = fine_tune_config(directory, path, observables=requested)
    before = config.to_resolved_dict()
    resolved = with_foundation_architecture(config, foundation)
    assert resolved.model.observables == requested
    assert config.to_resolved_dict() == before


@fp64_only
@pytest.mark.parametrize("recorded", [False, True])
def test_custom_derivatives_use_the_callers_catalogue(foundation_path, recorded):
    from mace_torch.train.model_stage import with_foundation_architecture

    path, directory = foundation_path
    foundation = read_foundation(path, CATALOGUE)
    energy = CATALOGUE.observables[0]
    energy = energy.model_copy(
        update={
            "derivatives": tuple(
                request.model_copy(update={"name": "strain_response"})
                if request.wrt == "strain"
                else request
                for request in energy.derivatives
            )
        }
    )
    catalogue = CATALOGUE.model_copy(
        update={"observables": (energy, *CATALOGUE.observables[1:])}
    )
    config = fine_tune_config(directory, path)
    config = config.model_copy(
        update={
            "catalogue": catalogue if recorded else None,
            "model": config.model.model_copy(
                update={"observables": ("energy", "strain_response")}
            ),
        }
    )
    resolved = with_foundation_architecture(
        config, foundation, CATALOGUE if recorded else catalogue
    )
    assert resolved.model.observables == ("energy", "strain_response")


@fp64_only
def test_a_derivative_of_an_untrained_head_is_still_refused(foundation_path):
    from mace_torch.train.model_stage import with_foundation_architecture

    path, directory = foundation_path
    foundation = read_foundation(path, CATALOGUE)
    config = fine_tune_config(directory, path, observables=("energy", "dmu_dr"))
    with pytest.raises(ModelBuildError, match="dipole"):
        with_foundation_architecture(config, foundation)


@fp64_only
def test_a_setting_that_contradicts_the_foundation_is_refused(foundation_path):
    """A run that asked for a cutoff of five and trained at three would never
    be told, so it is told now."""
    path, directory = foundation_path
    foundation = read_foundation(path, CATALOGUE)
    config = fine_tune_config(directory, path, r_max=5.0)
    data = run_data_stage(config, CATALOGUE, foundation=foundation.context())
    with pytest.raises(ModelBuildError, match="r_max"):
        run_model_stage(config, data, CATALOGUE, foundation=foundation)


@fp64_only
def test_a_setting_that_agrees_with_the_foundation_is_accepted(foundation_path):
    path, directory = foundation_path
    foundation = read_foundation(path, CATALOGUE)
    config = fine_tune_config(directory, path, r_max=3.0)
    data = run_data_stage(config, CATALOGUE, foundation=foundation.context())
    run_model_stage(config, data, CATALOGUE, foundation=foundation)


def with_finetune(config, **settings):
    return config.model_copy(
        update={"finetune": config.finetune.model_copy(update=settings)}
    )


def snapshot(model):
    return {
        name: parameter.detach().clone() for name, parameter in model.named_parameters()
    }


@fp64_only
def test_a_lora_fine_tune_ends_with_the_shapes_of_one_never_adapted(foundation_path):
    """The checkpoint it writes loads into a model built plainly, and computes
    what the run ended with."""
    from mace_core.config.resolved import LoRAConfig
    from mace_torch.serialization import canonical_state, load_checkpoint

    path, directory = foundation_path
    foundation = read_foundation(path, CATALOGUE)
    config = with_finetune(
        fine_tune_config(directory, path), lora=LoRAConfig(enabled=True, rank=2)
    )
    data = run_data_stage(config, CATALOGUE, foundation=foundation.context())
    built = run_model_stage(config, data, CATALOGUE, foundation=foundation)
    trained = run_train_stage(config, built, checkpoint_path=directory / "lora")
    assert trained.checkpoint_path is not None
    assert not any(
        "parametrizations" in name for name, _ in trained.engine.named_parameters()
    )

    plain = run_model_stage(
        config, data, CATALOGUE, foundation=foundation, initialize=False
    ).engine
    shapes = {
        path: {name: value.shape for name, value in tensors.items()}
        for path, tensors in canonical_state(plain).items()
    }
    reloaded = load_checkpoint(trained.checkpoint_path, plain)
    assert {
        path: {name: value.shape for name, value in tensors.items()}
        for path, tensors in canonical_state(reloaded).items()
    } == shapes
    graph = next(iter(data.valid_loaders["target"])).graph
    assert torch.allclose(
        reloaded(dict(graph), compute=()).total_energy,
        trained.engine(dict(graph), compute=()).total_energy,
        rtol=0,
        atol=1e-12,
    )


@fp64_only
def test_a_lora_fine_tune_moves_the_model_only_through_its_adapters(foundation_path):
    """With adapters on, the contraction weights and the skip connections,
    which take no adapter, end where the foundation left them."""
    from mace_core.config.resolved import LoRAConfig

    path, directory = foundation_path
    foundation = read_foundation(path, CATALOGUE)
    config = with_finetune(
        fine_tune_config(directory, path), lora=LoRAConfig(enabled=True, rank=2)
    )
    data = run_data_stage(config, CATALOGUE, foundation=foundation.context())
    built = run_model_stage(config, data, CATALOGUE, foundation=foundation)
    before = snapshot(built.engine)
    trained = run_train_stage(config, built)
    after = snapshot(trained.engine)
    untouched = [name for name in before if ".contraction." in name or ".skip." in name]
    assert untouched
    for name in untouched:
        assert torch.equal(before[name], after[name]), name
    moved = [name for name in before if not torch.equal(before[name], after[name])]
    assert moved, "nothing moved, so the adapters did not train"


@fp64_only
def test_a_frozen_fine_tune_leaves_the_frozen_groups_where_they_were(foundation_path):
    """Level five freezes the embedding and the interactions; the products and
    the readouts train."""
    path, directory = foundation_path
    foundation = read_foundation(path, CATALOGUE)
    config = with_finetune(fine_tune_config(directory, path), freeze=5)
    data = run_data_stage(config, CATALOGUE, foundation=foundation.context())
    built = run_model_stage(config, data, CATALOGUE, foundation=foundation)
    before = snapshot(built.engine)
    trained = run_train_stage(config, built)
    after = snapshot(trained.engine)
    for name in before:
        frozen = "element_embedding" in name or ".interactions." in name
        changed = not torch.equal(before[name], after[name])
        if frozen:
            assert not changed, name
    assert any(
        not torch.equal(before[name], after[name])
        for name in before
        if ".products." in name or ".readouts." in name
    )
