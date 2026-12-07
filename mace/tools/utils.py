###########################################################################################
# Statistics utilities
# Authors: Ilyes Batatia, Gregor Simm, David Kovacs
# This program is distributed under the MIT License (see MIT.md)
###########################################################################################

import json
import logging
import os
import sys
from datetime import timedelta
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    TypeVar,
    Union,
)

import numpy as np
import torch

from .torch_tools import to_numpy

T = TypeVar("T")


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
        # Only rank 0 logs. A filter on the root logger would miss records from
        # named loggers. The NullHandler stops logging from falling back to stderr.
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


class AtomicNumberTable:
    def __init__(self, zs: Sequence[int]):
        self.zs = zs

    def __len__(self) -> int:
        return len(self.zs)

    def __str__(self):
        return f"AtomicNumberTable: {tuple(s for s in self.zs)}"

    def index_to_z(self, index: int) -> int:
        return self.zs[index]

    def z_to_index(self, atomic_number: str) -> int:
        return self.zs.index(atomic_number)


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
    """True on rank 0 of the default process group, and when there is none."""
    return not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0


# Rank 0's work in run_on_root_rank can be a multi-GB download or a replay
# selection, longer than the default group allows (NCCL's watchdog kills a rank
# after 10 min). Errors reach the other ranks at once, so this only bounds the
# wait for a rank 0 that dies without raising.
_ROOT_RANK_TIMEOUT = timedelta(hours=24)
_root_rank_groups: Dict[Any, Any] = {}  # default group -> its root rank group


def _root_rank_group() -> Any:
    """A gloo group with a long timeout, created when every rank first asks for it."""
    world = torch.distributed.group.WORLD
    if world not in _root_rank_groups:
        _root_rank_groups.clear()  # belongs to a destroyed default group
        _root_rank_groups[world] = torch.distributed.new_group(
            backend="gloo", timeout=_ROOT_RANK_TIMEOUT
        )
    return _root_rank_groups[world]


def run_on_root_rank(func: Callable[..., None], *args: Any) -> None:
    """Run func on rank 0 alone and make every rank wait for it.

    The other ranks can then read what func wrote. If func raises on rank 0,
    they raise too instead of waiting until the process group times out.
    """
    if not torch.distributed.is_initialized():
        func(*args)
        return
    # Before func, so that creating the group does not wait for rank 0's work
    group = _root_rank_group()
    error = None
    if torch.distributed.get_rank() == 0:
        try:
            func(*args)
        except BaseException as exc:  # pylint: disable=broad-except
            error = exc
    outcome = [None if error is None else f"{type(error).__name__}: {error}"]
    torch.distributed.broadcast_object_list(outcome, src=0, group=group)
    if error is not None:
        raise error
    if outcome[0] is not None:
        raise RuntimeError(f"rank 0 failed: {outcome[0]}")


def run_on_root_rank_first(func: Callable[..., T], *args: Any) -> T:
    """Run func on rank 0, then on the other ranks, and return its result on each.

    For func that caches what it fetches, such as a download: the other ranks
    find it cached instead of fetching it again.
    """
    root_result: List[T] = []  # filled on rank 0 only
    run_on_root_rank(lambda: root_result.append(func(*args)))
    return root_result[0] if root_result else func(*args)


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
