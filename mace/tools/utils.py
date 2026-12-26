###########################################################################################
# Statistics utilities
# Authors: Ilyes Batatia, Gregor Simm, David Kovacs
# This program is distributed under the MIT License (see MIT.md)
###########################################################################################

import itertools
import json
import logging
import os
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Optional, Sequence, Union

import numpy as np
import torch

from .torch_tools import to_numpy


def compute_mae(delta: np.ndarray) -> float:
    return np.mean(np.abs(delta)).item()


def compute_rel_mae(delta: np.ndarray, target_val: np.ndarray) -> float:
    target_norm = np.mean(np.abs(target_val))
    return np.mean(np.abs(delta)).item() / (target_norm + 1e-9) * 100


def compute_rmse(delta: np.ndarray) -> float:
    return np.sqrt(np.mean(np.square(delta))).item()


def compute_rel_rmse(delta: np.ndarray, target_val: np.ndarray) -> float:
    target_norm = np.sqrt(np.mean(np.square(target_val))).item()
    return np.sqrt(np.mean(np.square(delta))).item() / (target_norm + 1e-9) * 100


def compute_q95(delta: np.ndarray) -> float:
    return np.percentile(np.abs(delta), q=95)


def compute_c(delta: np.ndarray, eta: float) -> float:
    return np.mean(np.abs(delta) < eta).item()


def get_tag(name: str, seed: int) -> str:
    return f"{name}_run-{seed}"


def setup_logger(
    level: Union[int, str] = logging.INFO,
    tag: Optional[str] = None,
    directory: Optional[str] = None,
    rank: Optional[int] = 0,
):
    # Create a logger
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)  # Set to DEBUG to capture all levels

    if rank != 0:
        # Only rank 0 logs. A filter on the root logger would miss records of named
        # loggers, and the NullHandler stops logging falling back to stderr.
        logger.addHandler(logging.NullHandler())
        return

    # Create formatters
    formatter = logging.Formatter(
        "%(asctime)s.%(msecs)03d %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Create console handler
    ch = logging.StreamHandler(stream=sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    if directory is not None and tag is not None:
        os.makedirs(name=directory, exist_ok=True)

        # Create file handler for non-debug logs
        main_log_path = os.path.join(directory, f"{tag}.log")
        fh_main = logging.FileHandler(main_log_path)
        fh_main.setLevel(level)
        fh_main.setFormatter(formatter)
        logger.addHandler(fh_main)

        # Create file handler for debug logs
        debug_log_path = os.path.join(directory, f"{tag}_debug.log")
        fh_debug = logging.FileHandler(debug_log_path)
        fh_debug.setLevel(logging.DEBUG)
        fh_debug.setFormatter(formatter)
        fh_debug.addFilter(lambda record: record.levelno >= logging.DEBUG)
        logger.addHandler(fh_debug)


def _element_symbol(atomic_number: int) -> Optional[str]:
    from ase.data import chemical_symbols

    z = int(atomic_number)
    if 0 <= z < len(chemical_symbols):
        return chemical_symbols[z]
    return None


def _format_atomic_number(atomic_number: int) -> str:
    z = int(atomic_number)
    sym = _element_symbol(z)
    return f"{sym} (Z={z})" if sym is not None else f"Z={z}"


def _format_supported_elements(zs: Iterable[int]) -> str:
    parts = [
        sym if (sym := _element_symbol(z)) is not None else f"Z={int(z)}" for z in zs
    ]
    return ", ".join(parts) if parts else "(none)"


class AtomicNumberTable:
    def __init__(self, zs: Sequence[int]):
        self.zs = zs

    def __len__(self) -> int:
        return len(self.zs)

    def __str__(self):
        return f"AtomicNumberTable: {tuple(s for s in self.zs)}"

    def index_to_z(self, index: int) -> int:
        return self.zs[index]

    def z_to_index(self, atomic_number: int) -> int:
        try:
            return self.zs.index(atomic_number)
        except ValueError:
            raise ValueError(
                f"{_format_atomic_number(atomic_number)} is not in "
                f"AtomicNumberTable, which covers: "
                f"{_format_supported_elements(self.zs)}"
            ) from None


def validate_atomic_numbers(
    atomic_numbers: Iterable[int],
    z_table: AtomicNumberTable,
    context: str = "this model",
) -> None:
    """Raise a clear ValueError if any atomic number is absent from ``z_table``."""
    supported = set(z_table.zs)
    missing = sorted({int(z) for z in atomic_numbers} - supported)
    if missing:
        missing_str = ", ".join(_format_atomic_number(z) for z in missing)
        verb = "is" if len(missing) == 1 else "are"
        raise ValueError(
            f"{missing_str} {verb} not supported by {context}, which covers: "
            f"{_format_supported_elements(z_table.zs)}"
        )


def get_atomic_number_table_from_zs(zs: Iterable[int]) -> AtomicNumberTable:
    z_set = set()
    for z in zs:
        z_set.add(z)
    return AtomicNumberTable(sorted(list(z_set)))


def atomic_numbers_to_indices(
    atomic_numbers: np.ndarray, z_table: AtomicNumberTable
) -> np.ndarray:
    to_index_fn = np.vectorize(z_table.z_to_index)
    return to_index_fn(atomic_numbers)


class UniversalEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, torch.Tensor):
            return to_numpy(o)
        return json.JSONEncoder.default(self, o)


class MetricsLogger:
    def __init__(self, directory: str, tag: str) -> None:
        self.directory = directory
        self.filename = tag + ".txt"
        self.path = os.path.join(self.directory, self.filename)

    def log(self, d: Dict[str, Any]) -> None:
        os.makedirs(name=self.directory, exist_ok=True)
        with open(self.path, mode="a", encoding="utf-8") as f:
            f.write(json.dumps(d, cls=UniversalEncoder))
            f.write("\n")


# pylint: disable=abstract-method, arguments-differ
class LAMMPS_MP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        feats, data = args  # unpack
        ctx.vec_len = feats.shape[-1]
        ctx.data = data
        out = torch.empty_like(feats)
        data.forward_exchange(feats, out, ctx.vec_len)
        return out

    @staticmethod
    def backward(ctx, *grad_outputs):
        (grad,) = grad_outputs  # unpack
        gout = torch.empty_like(grad)
        ctx.data.reverse_exchange(grad, gout, ctx.vec_len)
        return gout, None


def is_root_rank() -> bool:
    return not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0


# Rank 0's work in run_on_root_rank, e.g. a replay download and selection, can outlast
# the process group's timeout (10 min for NCCL), so the other ranks wait for it on the
# group's store instead of in a collective
_ROOT_RANK_TIMEOUT = timedelta(hours=24)
_root_rank_calls = itertools.count()


def run_on_root_rank(func: Callable[..., Any], *args: Any) -> Any:
    """Run func on rank 0 alone and return its result there, None on the other ranks.

    The other ranks wait until func is done, and raise if it raised.
    """
    if not torch.distributed.is_initialized():
        return func(*args)
    # pylint: disable=protected-access
    store = torch.distributed.distributed_c10d._get_default_store()
    key = f"mace_run_on_root_rank_{next(_root_rank_calls)}"
    if torch.distributed.get_rank() == 0:
        try:
            result = func(*args)
        except BaseException as exc:
            store.set(key, f"{type(exc).__name__}: {exc}")
            raise
        store.set(key, "")
        return result
    store.wait([key], _ROOT_RANK_TIMEOUT)
    if error := store.get(key).decode():
        raise RuntimeError(f"rank 0 failed: {error}")
    return None


def get_cache_dir() -> Path:
    # get cache dir from XDG_CACHE_HOME if set, otherwise appropriate default
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "mace"


def filter_nonzero_weight(
    batch,
    quantity_lists,
    weight,
    quantity_weight,
    spread_atoms=False,
    spread_quantity_vector=True,
) -> float:
    # drop zero-weight entries from the last tensor of each list (all of one shape);
    # return 1.0 if any entry is left
    shape = quantity_lists[0][-1].shape
    # repeat with interleaving for per-atom quantities
    if spread_atoms:
        weight = torch.repeat_interleave(
            weight, batch.ptr[1:] - batch.ptr[:-1]
        ).unsqueeze(-1)
        quantity_weight = torch.repeat_interleave(
            quantity_weight, batch.ptr[1:] - batch.ptr[:-1]
        ).unsqueeze(-1)

    # repeat for additional dimensions
    if len(shape) > 1:
        repeats = [1] + list(shape[1:])
        view = [-1] + [1] * (len(shape) - 1)
        weight = weight.view(*view).repeat(*repeats)
        if spread_quantity_vector:
            quantity_weight = quantity_weight.view(*view).repeat(*repeats)
    mask = weight * quantity_weight > 0
    if not mask.any():
        for quantity_l in quantity_lists:
            quantity_l.pop()
        return 0.0

    for quantity_l in quantity_lists:
        quantity_l[-1] = quantity_l[-1][mask]
    return 1.0
