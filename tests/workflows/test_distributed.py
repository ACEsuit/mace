"""DDP smoke test: 2-process CPU training (gloo backend).

First CI coverage of mace/tools/distributed_tools.py: an actual multi-process
run of run_train --distributed --launcher torchrun. The two ranks are spawned
directly with a static rendezvous on 127.0.0.1 (instead of the torchrun
launcher) so the test does not depend on the host's DNS/hostname resolution.
GPU DDP (nccl) stays out of scope — it needs a multi-GPU runner.
"""

import os
import re
import socket
import subprocess
import sys

import ase.io
import pytest

from tests.helpers import REPO_ROOT, base_mace_params, run_train


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


# Records which rank calls wandb.init and wandb.log; wandb itself need not be installed
FAKE_WANDB = """
import os

run = type("Run", (), {"summary": {}})


def _record(call):
    with open(os.environ["FAKE_WANDB_CALLS"], "a") as file:
        file.write(f"{os.environ['RANK']} {call}\\n")


def init(**_):
    _record("init")


def log(_):
    _record("log")
"""


@pytest.mark.parametrize("restart", [None, "resume", "corrupt", "stage_two_added"])
def test_run_train_distributed_cpu(tmp_path, fitting_configs, restart):
    """Two ranks train, resume and evaluate together when only rank 0 sees its checkpoints, only rank 0 logs to wandb, and both stop on a missing or unloadable checkpoint."""
    ase.io.write(tmp_path / "fit.xyz", fitting_configs)
    (tmp_path / "wandb.py").write_text(FAKE_WANDB)

    params = base_mace_params()
    params.update(
        {
            "name": "ddp",
            "hidden_irreps": "16x0e",
            "checkpoints_dir": str(tmp_path),
            "model_dir": str(tmp_path),
            "results_dir": str(tmp_path / "results"),
            "log_dir": str(tmp_path / "logs"),
            "plot_frequency": 1,
            "valid_fraction": 0.2,
            "valid_batch_size": 1,
            "train_file": str(tmp_path / "fit.xyz"),
            "max_num_epochs": 4,
            "start_swa": 2,
            "distributed": None,
            "launcher": "torchrun",  # reads RANK/WORLD_SIZE from the env
            "device": "cpu",
            "wandb": None,
        }
    )

    def rank_argv(rank):
        # rank 1 finds none of the checkpoints rank 0 writes, so it takes
        # rank 0's weights and decision for the final evaluation
        checkpoints_dir = tmp_path if rank == 0 else tmp_path / "rank1"
        rank_params = {**params, "checkpoints_dir": str(checkpoints_dir)}
        return [(f"--{k}={v}" if v is not None else f"--{k}") for k, v in rank_params.items()]

    base_env = os.environ.copy()
    base_env["PYTHONPATH"] = f"{tmp_path}:{REPO_ROOT}:" + base_env.get("PYTHONPATH", "")
    base_env.update(
        {
            "MASTER_ADDR": "127.0.0.1",
            "WORLD_SIZE": "2",
            # gloo must not try to resolve the host's external interface.
            "GLOO_SOCKET_IFNAME": "lo0" if sys.platform == "darwin" else "lo",
            "FAKE_WANDB_CALLS": str(tmp_path / "wandb_calls.txt"),
        }
    )

    def run_ranks(**overrides):
        params.update(overrides)
        port = str(_free_port())
        procs = [
            subprocess.Popen(
                [sys.executable, str(run_train)] + rank_argv(rank),
                env=dict(base_env, MASTER_PORT=port, RANK=str(rank), LOCAL_RANK=str(rank)),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            for rank in range(2)
        ]
        try:
            return procs, [proc.communicate(timeout=800)[0] for proc in procs]
        finally:  # a hung rank must not outlive the test
            for proc in procs:
                proc.kill()

    if restart == "stage_two_added":
        # a finished run (stage two from epoch 2 never starts) resumed with stage
        # two from epoch 1 trains no epoch, so stage two has no checkpoint, which
        # no check of the arguments can foresee; both ranks must stop, not only 0
        run_ranks(max_num_epochs=2, eval_interval=1, save_all_checkpoints=None)
        procs, outputs = run_ranks(start_swa=1, restart_latest=None)
        for proc, out in zip(procs, outputs):
            assert proc.returncode != 0, out[-4000:]
            assert "No stage-two checkpoint in" in out, out[-4000:]
        return
    if restart:
        # rank 0 resumes from its checkpoint of epoch 0, and rank 1, which
        # cannot see it, must too, or the ranks run different epochs and hang
        run_ranks(max_num_epochs=1)
        if restart == "corrupt":  # rank 0 fails to load it, and rank 1 must not wait
            for checkpoint in tmp_path.glob("*.pt"):
                checkpoint.write_bytes(b"truncated")
        procs, outputs = run_ranks(max_num_epochs=4, restart_latest=None)
        if restart == "corrupt":
            for proc, out in zip(procs, outputs):
                assert proc.returncode != 0, out[-4000:]
            assert "rank 0 could not load the checkpoint" in outputs[1], outputs[1][-4000:]
            return
        assert "Loading checkpoint" in outputs[0], outputs[0][-4000:]
    else:
        procs, outputs = run_ranks()

    for rank, (proc, out) in enumerate(zip(procs, outputs)):
        assert proc.returncode == 0, (
            f"rank {rank} failed (rc={proc.returncode})\n{out[-4000:]}"
        )
        assert "Plotting failed" not in out, out[-4000:]
        assert "Creating Plotter failed" not in out, out[-4000:]
    log_line = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+ [A-Z]+: ", re.M)
    assert log_line.search(outputs[0])
    assert not log_line.search(outputs[1]), outputs[1][-4000:]
    calls = (tmp_path / "wandb_calls.txt").read_text().splitlines()
    assert calls[0] == "0 init" and "0 log" in calls, calls
    assert {line.split()[0] for line in calls} == {"0"}, calls
    assert (tmp_path / "ddp.model").exists()
    plots = list((tmp_path / "results").glob("*.png"))
    assert len(plots) == 2
    assert any(p.name.endswith("_stage_one.png") for p in plots)
    assert any(p.name.endswith("_stage_two.png") for p in plots)
