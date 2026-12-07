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


# Records which rank called wandb.init and wandb.log; wandb itself need not be installed
FAKE_WANDB = """
import os

run = None


def _record(call):
    with open(os.path.join(os.environ["FAKE_WANDB_DIR"], "calls.txt"), "a") as file:
        file.write(f"{os.environ['RANK']} {call}\\n")


class _Run:
    summary = {}


def init(project=None, **_):
    global run
    if project == "unreachable":
        raise ConnectionError("wandb is unreachable")
    run = _Run()
    _record("init")


def log(_):
    _record("log")
"""


def _train_on_two_ranks(tmp_path, fitting_configs, **overrides):
    """Run run_train on two gloo ranks and return each rank's process and output."""
    ase.io.write(tmp_path / "fit.xyz", fitting_configs)
    fake_wandb_dir = tmp_path / "fake_wandb"
    fake_wandb_dir.mkdir()
    (fake_wandb_dir / "wandb.py").write_text(FAKE_WANDB)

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
            **overrides,
        }
    )
    argv = [
        (f"--{k}={v}" if v is not None else f"--{k}") for k, v in params.items()
    ]

    base_env = os.environ.copy()
    base_env["PYTHONPATH"] = (
        f"{fake_wandb_dir}:{REPO_ROOT}:" + base_env.get("PYTHONPATH", "")
    )
    base_env.update(
        {
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(_free_port()),
            "WORLD_SIZE": "2",
            # gloo must not try to resolve the host's external interface.
            "GLOO_SOCKET_IFNAME": "lo0" if sys.platform == "darwin" else "lo",
            "FAKE_WANDB_DIR": str(fake_wandb_dir),
        }
    )

    procs = []
    for rank in range(2):
        env = dict(base_env, RANK=str(rank), LOCAL_RANK=str(rank))
        procs.append(
            subprocess.Popen(
                [sys.executable, str(run_train)] + argv,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        )
    try:
        # a rank stuck in a collective would wait out the 30 min process group timeout
        return [(proc, proc.communicate(timeout=600)[0]) for proc in procs]
    finally:
        for proc in procs:
            proc.kill()


def test_run_train_distributed_cpu(tmp_path, fitting_configs):
    """Two ranks train together, and only rank 0 logs and reports to wandb."""
    outputs = _train_on_two_ranks(tmp_path, fitting_configs)

    for rank, (proc, out) in enumerate(outputs):
        assert proc.returncode == 0, (
            f"rank {rank} failed (rc={proc.returncode})\n{out[-4000:]}"
        )
        assert "Plotting failed" not in out, out[-4000:]
        assert "Creating Plotter failed" not in out, out[-4000:]
    # Only rank 0 logs, from any logger, and only it starts and feeds a wandb run
    log_line = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+ [A-Z]+: ", re.M)
    assert log_line.search(outputs[0][1])
    assert not log_line.search(outputs[1][1]), outputs[1][1][-4000:]
    calls = (tmp_path / "fake_wandb" / "calls.txt").read_text().splitlines()
    assert {line.split()[0] for line in calls} == {"0"}, calls
    assert calls[0] == "0 init" and "0 log" in calls, calls
    assert (tmp_path / "ddp.model").exists()
    plots = list((tmp_path / "results").glob("*.png"))
    assert len(plots) == 2
    assert any(p.name.endswith("_stage_one.png") for p in plots)
    assert any(p.name.endswith("_stage_two.png") for p in plots)


@pytest.mark.parametrize("failure", ["model_save", "wandb_init"])
def test_a_failure_on_rank_zero_stops_every_rank(tmp_path, fitting_configs, failure):
    """Rank 1 raises rank 0's error instead of waiting in the next collective."""
    if failure == "model_save":
        # a file where the model directory should be, so rank 0 cannot create it
        model_dir = tmp_path / "model_dir"
        model_dir.write_text("")
        overrides, error = {"model_dir": str(model_dir)}, "FileExistsError"
    else:
        overrides, error = {"wandb_project": "unreachable"}, "ConnectionError"
    outputs = _train_on_two_ranks(tmp_path, fitting_configs, **overrides)

    for rank, (proc, out) in enumerate(outputs):
        assert proc.returncode != 0, f"rank {rank} succeeded\n{out[-4000:]}"
    assert error in outputs[0][1], outputs[0][1][-4000:]
    assert f"rank 0 failed: {error}" in outputs[1][1], outputs[1][1][-4000:]
