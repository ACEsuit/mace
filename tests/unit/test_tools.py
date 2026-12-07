import logging
import os
import tempfile
import time
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp
import torch.nn.functional
from torch import nn, optim

from mace.tools import (
    AtomicNumberTable,
    CheckpointHandler,
    CheckpointState,
    atomic_numbers_to_indices,
)
from mace.tools.distributed_tools import init_distributed
from mace.tools.train import MACELoss
from mace.tools.utils import run_on_root_rank, run_on_root_rank_first
from tests.helpers import destroy_process_group, init_gloo_ranks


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


def _download_unless_cached(path):
    """Write path unless it exists, slowly, and say which of the two happened."""
    if os.path.isfile(path):
        return "cached"
    time.sleep(1)  # a rank that does not wait for rank 0 finds nothing cached
    with open(path, "w", encoding="utf-8") as file:
        file.write("model")
    return "downloaded"


def _download_on_rank(rank, init_method, path):
    init_gloo_ranks(rank, init_method)
    try:
        outcome = run_on_root_rank_first(_download_unless_cached, path)
    finally:
        destroy_process_group()
    assert outcome == ("downloaded" if rank == 0 else "cached"), (rank, outcome)


def test_rank_zero_downloads_first_and_the_other_ranks_reuse_its_cache(tmp_path):
    """Only rank 0 downloads; the other ranks wait for it and load from the cache."""
    mp.spawn(
        _download_on_rank,
        args=((tmp_path / "rendezvous").as_uri(), str(tmp_path / "model")),
        nprocs=2,
    )


def _slow_root_rank(interrupt):
    time.sleep(4)  # twice the default group's timeout
    if interrupt:
        raise KeyboardInterrupt


def _wait_for_slow_root_rank(rank, init_method, interrupt):
    # rank 0's work outlasts the default group's timeout but not run_on_root_rank's
    init_gloo_ranks(
        rank,
        init_method,
        timeout=timedelta(seconds=2),
        root_rank_timeout=timedelta(seconds=20),
    )
    try:
        if not interrupt:
            run_on_root_rank(_slow_root_rank, interrupt)
            return
        expected = KeyboardInterrupt if rank == 0 else RuntimeError
        with pytest.raises(expected) as exc_info:
            run_on_root_rank(_slow_root_rank, interrupt)
        if rank != 0:
            assert str(exc_info.value) == "rank 0 failed: KeyboardInterrupt: "
    finally:
        destroy_process_group()


@pytest.mark.parametrize("interrupt", [False, True])
def test_the_other_ranks_outwait_the_default_timeout_for_rank_zero(
    tmp_path, interrupt
):
    """Slow work on rank 0 outlasts the default group's timeout, and even a KeyboardInterrupt reaches every rank."""
    mp.spawn(
        _wait_for_slow_root_rank,
        args=((tmp_path / "rendezvous").as_uri(), interrupt),
        nprocs=2,
    )


@pytest.mark.parametrize("distributed", [True, False])
def test_the_none_launcher_cannot_start_a_distributed_run(distributed):
    """--distributed --launcher none fails before any work instead of at the first collective."""
    args = SimpleNamespace(distributed=distributed, launcher="none", device="cpu")
    if distributed:
        with pytest.raises(ValueError, match="--launcher none starts no process group"):
            init_distributed(args)
    else:
        assert init_distributed(args) == (0, 0, 1)
