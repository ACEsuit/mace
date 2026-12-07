import logging
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional
from torch import nn, optim

from mace.tools import (
    AtomicNumberTable,
    CheckpointHandler,
    CheckpointState,
    atomic_numbers_to_indices,
)
from mace.tools.train import MACELoss


def test_atomic_number_table():
    table = AtomicNumberTable(zs=[1, 8])
    array = np.array([8, 8, 1])
    indices = atomic_numbers_to_indices(array, z_table=table)
    expected = np.array([1, 1, 0], dtype=int)
    assert np.allclose(expected, indices)


class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 4)

    def forward(self, x):
        return torch.nn.functional.relu(self.linear(x))


def test_save_load():
    """A checkpoint restores optimizer state, and a model whose keys changed refuses it."""
    model = MyModel()
    initial_lr = 0.001
    optimizer = optim.SGD(model.parameters(), lr=initial_lr, momentum=0.9)
    scheduler = optim.lr_scheduler.ExponentialLR(optimizer=optimizer, gamma=0.99)

    with tempfile.TemporaryDirectory() as directory:
        handler = CheckpointHandler(directory=directory, tag="test", keep=True)
        handler.save(state=CheckpointState(model, optimizer, scheduler), epochs=50)

        optimizer.step()
        scheduler.step()
        assert not np.isclose(optimizer.param_groups[0]["lr"], initial_lr)

        handler.load_latest(state=CheckpointState(model, optimizer, scheduler))
        assert np.isclose(optimizer.param_groups[0]["lr"], initial_lr)

        # a layer the checkpoint lacks would otherwise resume from its fresh init
        model.extra = nn.Linear(4, 2)
        with pytest.raises(RuntimeError, match=r"missing keys \['extra\.weight'"):
            handler.load_latest(state=CheckpointState(model, optimizer, scheduler))


@pytest.mark.parametrize("saved_epochs", [[], [1], [3], [1, 3]])
def test_load_latest_returns_none_without_a_checkpoint_of_the_stage(saved_epochs):
    """load_latest returns the latest epoch of the requested stage, or None when that stage has none; has_checkpoint sees either stage."""
    model = MyModel()
    optimizer = optim.SGD(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ExponentialLR(optimizer=optimizer, gamma=0.99)
    state = CheckpointState(model, optimizer, scheduler)
    with tempfile.TemporaryDirectory() as directory:
        # epochs from 2 on are stage two
        handler = CheckpointHandler(directory=directory, tag="test", keep=True, swa_start=2)
        for epochs in saved_epochs:
            handler.save(state=state, epochs=epochs)
        for swa in (False, True):
            stage_epochs = [epochs for epochs in saved_epochs if (epochs >= 2) == swa]
            expected = max(stage_epochs) if stage_epochs else None
            assert handler.load_latest(state=state, swa=swa) == expected
        assert handler.has_checkpoint() == bool(saved_epochs)


def test_load_warns_and_resumes_on_optimizer_group_mismatch(caplog):
    """A checkpoint whose optimizer has a different number of parameter groups
    (e.g. get_params_options changed between runs) doesnt abort the restart:
    the model weights load, a warning is logged, and the epoch is preserved so
    training resumes with a freshly initialized optimizer."""
    model = MyModel()
    saved_optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    saved_scheduler = optim.lr_scheduler.ExponentialLR(
        optimizer=saved_optimizer, gamma=0.99
    )

    with tempfile.TemporaryDirectory() as directory:
        handler = CheckpointHandler(directory=directory, tag="test", keep=True)
        handler.save(
            state=CheckpointState(model, saved_optimizer, saved_scheduler), epochs=50
        )

        # Rebuild the optimizer with two parameter groups instead of one.
        parameters = list(model.parameters())
        new_optimizer = optim.SGD(
            [{"params": parameters[:1]}, {"params": parameters[1:]}],
            lr=0.001,
            momentum=0.9,
        )
        new_scheduler = optim.lr_scheduler.ExponentialLR(
            optimizer=new_optimizer, gamma=0.99
        )

        with caplog.at_level(logging.WARNING):
            epoch = handler.load_latest(
                state=CheckpointState(model, new_optimizer, new_scheduler)
            )

    assert epoch == 50
    assert "could not restore optimizer" in caplog.text.lower()


per_atom_mae, per_atom_rmse = 5 / 12, (13 / 72) ** 0.5  # errors 1/2 and 1/3 per atom


@pytest.mark.parametrize(
    "prop,value_shape,expected",
    [
        ("energy", (), {"mae_e": 1, "mae_e_per_atom": per_atom_mae}),
        (
            "virials",
            (3, 3),
            {"rmse_virials": 1, "rmse_virials_per_atom": per_atom_rmse},
        ),
        (
            "dipole",
            (3,),
            {"mae_mu_per_atom": per_atom_mae, "rel_mae_mu": 50, "rel_rmse_mu": 50},
        ),
        ("polarizability", (3, 3), {"mae_polarizability_per_atom": per_atom_mae}),
        ("forces", (3,), {"mae_f": 1, "rel_mae_f": 50, "rel_rmse_f": 50}),
        ("magforces", (3,), {"mae_magf": 1, "rel_mae_magf": 50, "rel_rmse_magf": 50}),
    ],
)
def test_mace_loss_drops_zero_weight_configs(prop, value_shape, expected):
    """MACELoss metrics ignore configs whose property weight is 0 (missing data)."""
    # 3 configs with 2, 3 and 1 atoms, the last one unlabelled (reference 0)
    ptr = torch.tensor([0, 2, 5, 6])
    config_weight = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64)
    labelled = config_weight
    if prop in ("forces", "magforces"):
        labelled = labelled.repeat_interleave(ptr[1:] - ptr[:-1])

    def expand(tensor):  # broadcast per-config/per-atom values to value_shape
        return tensor.view(-1, *[1] * len(value_shape)).expand(-1, *value_shape)

    reference = 2 * expand(labelled)
    # error 1 on labelled configs, 100 on the unlabelled one
    prediction = reference - (100 - 99 * expand(labelled))
    # dipole and polarizability weights are per component
    prop_weight = (
        expand(config_weight) if prop in ("dipole", "polarizability") else config_weight
    )
    batch = SimpleNamespace(
        ptr=ptr,
        num_graphs=3,
        weight=torch.ones(3, dtype=torch.float64),
        **{prop: reference, f"{prop}_weight": prop_weight},
    )
    metric = MACELoss(loss_fn=lambda pred, ref: torch.tensor(0.0))
    metric.update(batch, {prop: prediction})
    _, aux = metric.compute()
    # rtol covers the 1e-9 that compute_rel_mae/rmse add to the denominator
    np.testing.assert_allclose(
        [aux[key] for key in expected], list(expected.values()), rtol=1e-9, atol=0
    )
