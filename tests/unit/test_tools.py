import importlib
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
from torch_ema import ExponentialMovingAverage

from mace import data, modules
from mace.tools import (
    AtomicNumberTable,
    CheckpointHandler,
    CheckpointState,
    MetricsLogger,
    atomic_numbers_to_indices,
    torch_geometric,
)
from mace.tools.distributed_tools import init_distributed
from mace.tools.train import MACELoss
from mace.tools.utils import run_on_root_rank
from tests.helpers import destroy_process_group, init_gloo_ranks

train_module = importlib.import_module("mace.tools.train")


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


@pytest.mark.parametrize("saved_epochs", [[], [1], [3], [1, 3]])
def test_load_latest_returns_none_without_a_checkpoint_of_the_stage(
    saved_epochs, tmp_path
):
    """load_latest returns the latest epoch of the requested stage, or None when that stage has none; has_checkpoint sees either stage."""
    model = MyModel()
    optimizer = optim.SGD(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ExponentialLR(optimizer=optimizer, gamma=0.99)
    state = CheckpointState(model, optimizer, scheduler)
    # epochs from 2 on are stage two
    handler = CheckpointHandler(
        directory=str(tmp_path), tag="test", keep=True, swa_start=2
    )
    for epochs in saved_epochs:
        handler.save(state=state, epochs=epochs)
    for swa in (False, True):
        stage_epochs = [epochs for epochs in saved_epochs if (epochs >= 2) == swa]
        expected = max(stage_epochs) if stage_epochs else None
        assert handler.load_latest(state=state, swa=swa) == expected
    assert handler.io.has_checkpoint() == bool(saved_epochs)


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


def _slow_write(path):
    time.sleep(2)  # twice the store's default timeout
    with open(path, "w", encoding="utf-8") as file:
        file.write("model")
    return "written"


def _interrupt():
    raise KeyboardInterrupt


def _run_on_root_rank(rank, init_method, path):
    init_gloo_ranks(rank, init_method)
    store = torch.distributed.distributed_c10d._get_default_store()
    store.set_timeout(timedelta(seconds=1))  # rank 0's work outlasts the default wait
    try:
        assert run_on_root_rank(_slow_write, path) == ("written" if rank == 0 else None)
        assert os.path.isfile(path)  # rank 1 returns only once rank 0 is done
        with pytest.raises(
            KeyboardInterrupt if rank == 0 else RuntimeError
        ) as exc_info:
            run_on_root_rank(_interrupt)
        if rank != 0:
            assert str(exc_info.value) == "rank 0 failed: KeyboardInterrupt: "
    finally:
        destroy_process_group()


def test_run_on_root_rank(tmp_path):
    """The other ranks outwait the default timeout for rank 0 and raise its errors, Ctrl-C included."""
    mp.spawn(
        _run_on_root_rank,
        args=((tmp_path / "rendezvous").as_uri(), str(tmp_path / "model")),
        nprocs=2,
    )


def test_the_none_launcher_cannot_start_a_distributed_run():
    """--distributed --launcher none fails at once instead of at the first collective."""
    args = SimpleNamespace(distributed=True, launcher="none", device="cpu")
    with pytest.raises(ValueError, match="--distributed needs --launcher"):
        init_distributed(args)


def _make_ema_test_components(seed: int, decay: float = 0.9):
    torch.manual_seed(seed)
    model = MyModel()
    optimizer = optim.Adam(model.parameters(), lr=0.05)
    scheduler = optim.lr_scheduler.ExponentialLR(optimizer=optimizer, gamma=0.95)
    ema = ExponentialMovingAverage(model.parameters(), decay=decay)
    return model, optimizer, scheduler, ema


def test_ema_checkpoint_roundtrip_stores_raw_weights_and_ema_state(tmp_path):
    """Checkpoints store raw model weights aligned with optimizer state and serialize EMA separately."""
    model, optimizer, scheduler, ema = _make_ema_test_components(seed=0, decay=0.9)
    inputs = [
        torch.tensor([[1.0, -0.5, 0.25], [0.2, 0.7, -1.1]]),
        torch.tensor([[-0.4, 0.9, 0.3], [1.2, -0.3, 0.8]]),
        torch.tensor([[0.6, -1.0, 0.5], [-0.7, 0.4, -0.2]]),
    ]
    for x in inputs:
        optimizer.zero_grad()
        loss = model(x).pow(2).sum()
        loss.backward()
        optimizer.step()
        scheduler.step()
        ema.update()

    raw_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
    shadow_copy = [p.detach().clone() for p in ema.shadow_params]
    assert any(
        not torch.allclose(p, s) for p, s in zip(model.parameters(), shadow_copy)
    )

    handler = CheckpointHandler(directory=str(tmp_path), tag="ema_test", keep=True)
    handler.save(
        state=CheckpointState(model, optimizer, scheduler, ema=ema),
        epochs=2,
    )

    ckpt_path = tmp_path / "ema_test_epoch-2.pt"
    saved_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert "ema" in saved_ckpt
    assert saved_ckpt["ema"]["decay"] == pytest.approx(0.9)
    assert saved_ckpt["ema"]["num_updates"] == 3
    for name, raw_tensor in raw_weights.items():
        assert torch.equal(saved_ckpt["model"][name], raw_tensor)
    for saved_shadow, expected_shadow in zip(
        saved_ckpt["ema"]["shadow_params"], shadow_copy
    ):
        assert torch.equal(saved_shadow, expected_shadow)

    model2, optimizer2, scheduler2, ema2 = _make_ema_test_components(seed=99, decay=0.9)
    loaded_epoch = handler.load_latest(
        state=CheckpointState(model2, optimizer2, scheduler2, ema=ema2)
    )
    assert loaded_epoch == 2
    for name, raw_tensor in raw_weights.items():
        assert torch.equal(model2.state_dict()[name], raw_tensor)
    restored_ema = ema2.state_dict()
    orig_ema = ema.state_dict()
    assert restored_ema["decay"] == orig_ema["decay"]
    assert restored_ema["num_updates"] == orig_ema["num_updates"]
    for restored_shadow, expected_shadow in zip(
        restored_ema["shadow_params"], orig_ema["shadow_params"]
    ):
        assert torch.equal(restored_shadow, expected_shadow)
    for param_id, state in optimizer.state_dict()["state"].items():
        for key, val in state.items():
            assert torch.equal(optimizer2.state_dict()["state"][param_id][key], val)


def test_legacy_checkpoint_without_ema_warns_and_resets_stale_ema(tmp_path, caplog):
    """Resuming a checkpoint lacking EMA state warns, preserves optimizer state, and resets stale shadow state."""
    model_saved, opt_saved, sched_saved, _ = _make_ema_test_components(seed=1)
    model_saved(torch.ones(2, 3)).sum().backward()
    opt_saved.step()
    sched_saved.step()
    handler = CheckpointHandler(directory=str(tmp_path), tag="legacy", keep=True)
    handler.save(
        state=CheckpointState(model_saved, opt_saved, sched_saved),
        epochs=1,
    )

    model2, opt2, sched2, ema2 = _make_ema_test_components(seed=42, decay=0.9)
    with torch.no_grad():
        for param in model2.parameters():
            param.add_(5.0)
    ema2.update()
    assert ema2.num_updates == 1

    with caplog.at_level(logging.WARNING):
        handler.load_latest(state=CheckpointState(model2, opt2, sched2, ema=ema2))

    assert "does not contain EMA state" in caplog.text
    assert "compatibility fallback" in caplog.text
    assert ema2.num_updates == 0
    for param, shadow in zip(model2.parameters(), ema2.shadow_params):
        assert torch.allclose(shadow, param.detach())
    for param_id, saved_state in opt_saved.state_dict()["state"].items():
        for key, val in saved_state.items():
            assert torch.equal(opt2.state_dict()["state"][param_id][key], val)


def test_checkpoint_without_ema_ignores_saved_ema(tmp_path):
    """A checkpoint written with EMA loads cleanly when EMA is disabled on resume."""
    model, opt, sched, ema = _make_ema_test_components(seed=0, decay=0.9)
    loss = model(torch.ones(2, 3)).sum()
    loss.backward()
    opt.step()
    sched.step()
    ema.update()

    handler = CheckpointHandler(directory=str(tmp_path), tag="no_ema", keep=True)
    handler.save(
        state=CheckpointState(model, opt, sched, ema=ema),
        epochs=0,
    )

    model2, opt2, sched2, _ = _make_ema_test_components(seed=77)
    loaded = handler.load_latest(state=CheckpointState(model2, opt2, sched2))
    assert loaded == 0
    for k, v in model.state_dict().items():
        assert torch.equal(model2.state_dict()[k], v)


def _make_mace_ema_setup(seed: int = 0):
    from e3nn import o3  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        z_table = AtomicNumberTable([1, 8])
        torch.manual_seed(seed)
        model = modules.ScaleShiftMACE(
            r_max=4.0,
            num_bessel=4,
            num_polynomial_cutoff=5,
            max_ell=2,
            interaction_cls=modules.interaction_classes[
                "RealAgnosticResidualInteractionBlock"
            ],
            interaction_cls_first=modules.interaction_classes[
                "RealAgnosticResidualInteractionBlock"
            ],
            num_interactions=2,
            num_elements=2,
            hidden_irreps=o3.Irreps("4x0e + 4x1o"),
            MLP_irreps=o3.Irreps("4x0e"),
            gate=torch.nn.functional.silu,
            atomic_energies=np.array([-1.0, -3.0]),
            avg_num_neighbors=2.0,
            atomic_numbers=z_table.zs,
            correlation=2,
            radial_type="bessel",
            atomic_inter_scale=1.0,
            atomic_inter_shift=0.0,
        )
        optimizer = optim.Adam(model.parameters(), lr=0.05)
        scheduler = optim.lr_scheduler.ExponentialLR(optimizer=optimizer, gamma=0.95)
        ema = ExponentialMovingAverage(model.parameters(), decay=0.9)

        configs = [
            data.Configuration(
                atomic_numbers=np.array([8, 1, 1]),
                positions=np.array(
                    [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]
                ),
                properties={"energy": -10.5, "forces": np.zeros((3, 3))},
                property_weights={"energy": 1.0, "forces": 1.0},
            ),
            data.Configuration(
                atomic_numbers=np.array([8, 1, 1]),
                positions=np.array(
                    [[0.0, 0.0, 0.0], [1.05, 0.1, 0.0], [-0.2, 0.88, 0.1]]
                ),
                properties={"energy": -10.2, "forces": np.zeros((3, 3))},
                property_weights={"energy": 1.0, "forces": 1.0},
            ),
        ]
        loader = torch_geometric.dataloader.DataLoader(
            dataset=[
                data.AtomicData.from_config(cfg, z_table=z_table, cutoff=4.0)
                for cfg in configs
            ],
            batch_size=1,
            shuffle=False,
        )
        return model, optimizer, scheduler, ema, list(loader)
    finally:
        torch.set_default_dtype(prev_dtype)


def test_ema_uninterrupted_vs_resumed_training(tmp_path):
    """Uninterrupted training and checkpoint-resumed training produce identical EMA, raw, and optimizer state."""
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        loss_fn = modules.WeightedEnergyForcesLoss(energy_weight=1.0, forces_weight=1.0)
        output_args = {
            "energy": True,
            "forces": True,
            "virials": False,
            "stress": False,
            "dipoles": False,
        }
        device = torch.device("cpu")

        model_u, opt_u, sched_u, ema_u, batches = _make_mace_ema_setup(seed=0)
        for step_idx in range(4):
            batch = batches[step_idx % len(batches)]
            train_module.take_step(
                model=model_u,
                loss_fn=loss_fn,
                batch=batch,
                optimizer=opt_u,
                ema=ema_u,
                output_args=output_args,
                max_grad_norm=None,
                device=device,
            )
            sched_u.step()
            if step_idx == 1:
                handler = CheckpointHandler(
                    directory=str(tmp_path), tag="mace", keep=True
                )
                handler.save(
                    state=CheckpointState(model_u, opt_u, sched_u, ema=ema_u),
                    epochs=1,
                )

        # Resume in the same initialization order as run_train.py
        model_r, opt_r, sched_r, ema_r, _ = _make_mace_ema_setup(seed=123)
        handler_r = CheckpointHandler(directory=str(tmp_path), tag="mace", keep=True)
        loaded_epoch = handler_r.load_latest(
            state=CheckpointState(model_r, opt_r, sched_r, ema=ema_r)
        )
        assert loaded_epoch == 1
        assert ema_r.num_updates == 2

        for step_idx in (2, 3):
            batch = batches[step_idx % len(batches)]
            train_module.take_step(
                model=model_r,
                loss_fn=loss_fn,
                batch=batch,
                optimizer=opt_r,
                ema=ema_r,
                output_args=output_args,
                max_grad_norm=None,
                device=device,
            )
            sched_r.step()

        assert ema_r.num_updates == ema_u.num_updates == 4
        for name, param_u in model_u.state_dict().items():
            assert torch.allclose(
                model_r.state_dict()[name], param_u, atol=1e-12, rtol=1e-12
            )
        for shadow_u, shadow_r in zip(ema_u.shadow_params, ema_r.shadow_params):
            assert torch.allclose(shadow_r, shadow_u, atol=1e-12, rtol=1e-12)
        for pid, st_u in opt_u.state_dict()["state"].items():
            for key, val in st_u.items():
                assert torch.allclose(
                    opt_r.state_dict()["state"][pid][key], val, atol=1e-12, rtol=1e-12
                )

        probe = batches[0].clone().to_dict()
        with ema_u.average_parameters():
            out_u = model_u(probe, training=False)["energy"]
        with ema_r.average_parameters():
            out_r = model_r(probe, training=False)["energy"]
        assert torch.allclose(out_r, out_u, atol=1e-12, rtol=1e-12)
    finally:
        torch.set_default_dtype(prev_dtype)


def test_train_loop_evaluates_restored_ema_and_saves_raw_weights(tmp_path):
    """train() evaluates pre-loop validation under EMA and stores raw weights in checkpoints."""
    model, optimizer, scheduler, ema, _ = _make_mace_ema_setup(seed=0)
    # Diverge raw parameters from EMA shadow parameters
    with torch.no_grad():
        for param in model.parameters():
            param.add_(1.0)
    expected_shadow = [s.detach().clone() for s in ema.shadow_params]
    expected_raw = {k: v.detach().clone() for k, v in model.state_dict().items()}
    assert any(
        not torch.allclose(p, s) for p, s in zip(model.parameters(), expected_shadow)
    )

    seen_initial_param = []

    def fake_evaluate(model, **_):
        seen_initial_param.append(next(model.parameters()).detach().clone())
        return 1.0, {"rmse_e_per_atom": 1.0, "rmse_f": 1.0}

    handler = CheckpointHandler(directory=str(tmp_path), tag="train_ema", keep=True)
    with pytest.MonkeyPatch.context() as mp_patch:
        mp_patch.setattr(train_module, "evaluate", fake_evaluate)
        mp_patch.setattr(
            train_module,
            "train_one_epoch",
            lambda **_: ema.update(),
        )
        train_module.train(
            model=model,
            loss_fn=torch.nn.MSELoss(),
            train_loader=[],
            valid_loaders={"Default": []},
            optimizer=optimizer,
            lr_scheduler=scheduler,
            start_epoch=0,
            max_num_epochs=1,
            patience=5,
            checkpoint_handler=handler,
            logger=MetricsLogger(directory=str(tmp_path), tag="train_ema"),
            eval_interval=1,
            output_args={},
            device=torch.device("cpu"),
            log_errors="PerAtomRMSE",
            ema=ema,
            save_all_checkpoints=True,
        )

    assert torch.allclose(seen_initial_param[0], expected_shadow[0])
    ckpt = torch.load(
        tmp_path / "train_ema_epoch-0.pt", map_location="cpu", weights_only=False
    )
    assert "ema" in ckpt
    assert ckpt["ema"]["num_updates"] == 1
    for name, raw_val in expected_raw.items():
        if name in dict(model.named_parameters()):
            assert torch.allclose(ckpt["model"][name], raw_val)
