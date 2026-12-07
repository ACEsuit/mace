"""Patience moves every rank into Stage Two and later stops them early (#1843)."""

import importlib
from datetime import timedelta
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.multiprocessing as mp
from torch.optim.swa_utils import SWALR, AveragedModel

from mace.tools.checkpoint import CheckpointHandler
from mace.tools.utils import MetricsLogger
from tests.helpers import destroy_process_group

# mace.tools re-exports the train function under the module's name
train_module = importlib.import_module("mace.tools.train")

# Validation losses are 1.0 before training, 0.5 at epoch 0, then 1.0. With
# patience=1, epoch 1 jumps to Stage Two (epoch 5 after swa.start=4), which resets
# the best loss, so epoch 6 stops early instead of running on to epoch 9
EXPECTED_EPOCHS = [0, 1, 5, 6]


def _train(directory, rank=0, distributed=False):
    """Run train() with scripted validation losses and return the epochs trained."""
    losses = iter([1.0, 0.5])

    def evaluate(**_):
        loss = next(losses, 1.0)
        return loss, {"rmse_e_per_atom": loss, "rmse_f": loss}

    epochs = []
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters())
    with mock.patch.object(train_module, "evaluate", evaluate), mock.patch.object(
        train_module, "train_one_epoch", lambda epoch, **_: epochs.append(epoch)
    ):
        train_module.train(
            model=model,
            loss_fn=torch.nn.MSELoss(),
            train_loader=[],
            valid_loaders={"Default": []},
            optimizer=optimizer,
            lr_scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer),
            start_epoch=0,
            max_num_epochs=10,
            patience=1,
            checkpoint_handler=CheckpointHandler(
                directory=directory, tag="run", swa_start=4
            ),
            logger=MetricsLogger(directory=directory, tag="run"),
            eval_interval=1,
            output_args={},
            device=torch.device("cpu"),
            log_errors="PerAtomRMSE",
            swa=train_module.SWAContainer(
                model=AveragedModel(model),
                scheduler=SWALR(optimizer, swa_lr=1e-3),
                start=4,
                loss_fn=torch.nn.L1Loss(),
            ),
            distributed=distributed,
            train_sampler=SimpleNamespace(set_epoch=lambda epoch: None),
            rank=rank,
            save_all_checkpoints=True,
        )
    return epochs


def _train_on_rank(rank, init_method, directory, fail_save=False):
    torch.distributed.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    try:
        if fail_save:
            # rank 1 raises rank 0's error instead of timing out in the epoch broadcast
            save = mock.Mock(side_effect=OSError("disk full"))
            with mock.patch.object(CheckpointHandler, "save", save), pytest.raises(
                (OSError, RuntimeError), match="disk full"
            ):
                _train(directory, rank, distributed=True)
            assert save.call_count == (rank == 0)
            return
        epochs = _train(directory, rank, distributed=True)
        assert epochs == EXPECTED_EPOCHS, f"rank {rank} trained epochs {epochs}"
    finally:
        destroy_process_group()


@pytest.mark.parametrize("distributed", [False, True], ids=["serial", "ddp"])
def test_patience_moves_every_rank_into_stage_two_and_out_early(tmp_path, distributed):
    if distributed:
        # mp.spawn re-raises either rank's error: a wrong epoch list, or a collective
        # timeout once the ranks disagree on the epoch
        mp.spawn(
            _train_on_rank,
            args=((tmp_path / "rendezvous").as_uri(), str(tmp_path)),
            nprocs=2,
        )
    else:
        assert _train(str(tmp_path)) == EXPECTED_EPOCHS
        # Each checkpoint is labelled with the epoch it was saved after
        checkpoints = sorted(path.name for path in tmp_path.glob("*.pt"))
        assert checkpoints == [f"run_epoch-{n}.pt" for n in (0, 1)] + [
            f"run_epoch-{n}_swa.pt" for n in (5, 6)
        ]
    # Only rank 0 writes the metrics file, so the pre-training evaluation is logged once
    metrics = (tmp_path / "run.txt").read_text(encoding="utf-8").splitlines()
    assert sum('"epoch": null' in line for line in metrics) == 1, metrics


def test_a_failed_checkpoint_save_on_rank_zero_stops_every_rank(tmp_path):
    """A checkpoint save that raises on rank 0 raises on every rank."""
    mp.spawn(
        _train_on_rank,
        args=((tmp_path / "rendezvous").as_uri(), str(tmp_path), True),
        nprocs=2,
    )
