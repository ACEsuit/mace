"""Resuming a run takes the stage-two learning rate from the command line.

`SWALR` stores `swa_lr` inside the optimizer's param groups, and restoring the
optimizer from a checkpoint replaces those groups wholesale. So a resumed run used
whatever `swa_lr` the checkpoint carried -- and a checkpoint written by a run
without stage two carries none, which crashed the first stage-two scheduler step.

Both tests read the checkpoints the CLI leaves behind, the same black-box surface
as `test_cli_contracts.py`.
"""

from pathlib import Path

import pytest
import torch

from tests.helpers import run_mace_train
from tests.workflows.test_cli_contracts import base_training_params


def latest_checkpoint(directory: Path, swa: bool) -> Path:
    """The checkpoint with the highest epoch, of stage two or of stage one."""
    candidates = [
        path
        for path in directory.glob("contract_run-7_epoch-*.pt")
        if path.stem.endswith("_swa") == swa
    ]
    assert candidates, f"no {'stage-two' if swa else 'stage-one'} checkpoint found"
    return max(
        candidates, key=lambda path: int(path.stem.split("epoch-")[1].split("_")[0])
    )


def swa_lrs(checkpoint: Path) -> list:
    """The `swa_lr` of each optimizer param group stored in a checkpoint."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    return [group.get("swa_lr") for group in state["optimizer"]["param_groups"]]


@pytest.mark.timeout(900)
def test_stage_two_can_be_added_when_resuming_a_stage_one_run(tmp_path, regression_set):
    """A run trained without stage two can be resumed into stage two."""
    run_mace_train(base_training_params(tmp_path, regression_set, max_num_epochs=2))
    assert all(lr is None for lr in swa_lrs(latest_checkpoint(tmp_path, swa=False)))

    resumed = base_training_params(
        tmp_path,
        regression_set,
        max_num_epochs=5,
        restart_latest=None,
        swa=None,
        start_swa=3,
        swa_lr=0.0005,
    )
    run_mace_train(resumed)

    assert set(swa_lrs(latest_checkpoint(tmp_path, swa=True))) == {0.0005}


@pytest.mark.timeout(900)
def test_resume_uses_the_stage_two_lr_of_the_current_command_line(
    tmp_path, regression_set
):
    """`--swa_lr` on the resumed command line wins over the checkpoint's."""
    first = base_training_params(
        tmp_path,
        regression_set,
        max_num_epochs=4,
        swa=None,
        start_swa=2,
        swa_lr=0.001,
    )
    run_mace_train(first)
    assert set(swa_lrs(latest_checkpoint(tmp_path, swa=True))) == {0.001}

    resumed = base_training_params(
        tmp_path,
        regression_set,
        max_num_epochs=6,
        restart_latest=None,
        swa=None,
        start_swa=2,
        swa_lr=0.0002,
    )
    run_mace_train(resumed)

    assert set(swa_lrs(latest_checkpoint(tmp_path, swa=True))) == {0.0002}


def final_lrs(checkpoint: Path) -> list:
    """The learning rate of each optimizer param group in a checkpoint."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    return [group["lr"] for group in state["optimizer"]["param_groups"]]


@pytest.mark.timeout(900)
@pytest.mark.parametrize("start_swa", [2, 3])
def test_the_first_resumed_stage_two_epoch_trains_at_the_stage_two_lr(
    tmp_path, regression_set, start_swa
):
    """The epoch a resumed run opens stage two with already uses `--swa_lr`."""
    run_mace_train(
        base_training_params(
            tmp_path, regression_set, max_num_epochs=3, save_all_checkpoints=None
        )
    )

    resumed = base_training_params(
        tmp_path,
        regression_set,
        max_num_epochs=4,
        restart_latest=None,
        swa=None,
        start_swa=start_swa,
        swa_lr=0.0005,
        save_all_checkpoints=None,
    )
    run_mace_train(resumed)

    first_stage_two = min(
        tmp_path.glob("contract_run-7_epoch-*_swa.pt"),
        key=lambda path: int(path.stem.split("epoch-")[1].split("_")[0]),
    )
    # The completed checkpoint is epoch 2. Resume at epoch 3 both when
    # stage two has already started and when it starts at that boundary.
    assert first_stage_two.stem.endswith("epoch-3_swa")
    assert set(final_lrs(first_stage_two)) == {0.0005}


def _assert_exported_model_matches_ema(checkpoint_path: Path, model_path: Path) -> int:
    """Assert checkpoint stores raw weights + EMA state and exported model uses EMA weights."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    exported = torch.load(model_path, map_location="cpu", weights_only=False)
    assert "ema" in ckpt and ckpt["ema"] is not None
    assert ckpt["ema"]["num_updates"] > 0

    exported_params = [p.detach() for p in exported.parameters() if p.requires_grad]
    shadow_params = ckpt["ema"]["shadow_params"]
    assert len(exported_params) == len(shadow_params)
    for exp_p, shadow_p in zip(exported_params, shadow_params):
        assert torch.allclose(exp_p, shadow_p, atol=1e-10, rtol=1e-10)

    raw_params = [
        ckpt["model"][name]
        for name, param in exported.named_parameters()
        if param.requires_grad
    ]
    assert any(
        not torch.allclose(raw_p, shadow_p, atol=1e-12, rtol=1e-12)
        for raw_p, shadow_p in zip(raw_params, shadow_params)
    ), "checkpoint should retain raw weights different from EMA shadow weights"
    return int(ckpt["ema"]["num_updates"])


@pytest.mark.timeout(900)
def test_ema_restart_latest_preserves_history_and_exports_ema_model(
    tmp_path, regression_set
):
    """--restart_latest resumes EMA updates and exports EMA-averaged weights."""
    run_mace_train(
        base_training_params(
            tmp_path,
            regression_set,
            max_num_epochs=3,
            ema=None,
            ema_decay=0.5,
            save_all_checkpoints=None,
        )
    )
    ckpt_stage1 = latest_checkpoint(tmp_path, swa=False)
    updates_before = _assert_exported_model_matches_ema(
        ckpt_stage1, tmp_path / "contract.model"
    )

    run_mace_train(
        base_training_params(
            tmp_path,
            regression_set,
            max_num_epochs=5,
            restart_latest=None,
            ema=None,
            ema_decay=0.5,
            save_all_checkpoints=None,
        )
    )
    ckpt_resumed = latest_checkpoint(tmp_path, swa=False)
    updates_after = _assert_exported_model_matches_ema(
        ckpt_resumed, tmp_path / "contract.model"
    )
    assert updates_after > updates_before


@pytest.mark.timeout(900)
def test_ema_stage_one_and_stage_two_export_independent_ema_models(
    tmp_path, regression_set
):
    """Stage One and Stage Two exports each apply their own checkpoint's EMA state."""
    run_mace_train(
        base_training_params(
            tmp_path,
            regression_set,
            max_num_epochs=4,
            ema=None,
            ema_decay=0.5,
            swa=None,
            start_swa=2,
            swa_lr=0.0005,
            save_all_checkpoints=None,
        )
    )
    run_mace_train(
        base_training_params(
            tmp_path,
            regression_set,
            max_num_epochs=6,
            restart_latest=None,
            ema=None,
            ema_decay=0.5,
            swa=None,
            start_swa=2,
            swa_lr=0.0005,
            save_all_checkpoints=None,
        )
    )

    updates_s1 = _assert_exported_model_matches_ema(
        latest_checkpoint(tmp_path, swa=False),
        tmp_path / "contract.model",
    )
    updates_s2 = _assert_exported_model_matches_ema(
        latest_checkpoint(tmp_path, swa=True),
        tmp_path / "contract_stagetwo.model",
    )
    assert updates_s2 > updates_s1
