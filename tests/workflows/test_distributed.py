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


def test_run_train_distributed_cpu(tmp_path, fitting_configs):
    """Two ranks train together, and only rank 0 logs and reports to wandb."""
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
    argv = [
        (f"--{k}={v}" if v is not None else f"--{k}") for k, v in params.items()
    ]

    base_env = os.environ.copy()
    base_env["PYTHONPATH"] = f"{tmp_path}:{REPO_ROOT}:" + base_env.get("PYTHONPATH", "")
    base_env.update(
        {
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(_free_port()),
            "WORLD_SIZE": "2",
            # gloo must not try to resolve the host's external interface.
            "GLOO_SOCKET_IFNAME": "lo0" if sys.platform == "darwin" else "lo",
            "FAKE_WANDB_CALLS": str(tmp_path / "wandb_calls.txt"),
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

    outputs = []
    for proc in procs:
        out, _ = proc.communicate(timeout=800)
        outputs.append(out)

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
