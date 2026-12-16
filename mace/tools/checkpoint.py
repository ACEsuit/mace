###########################################################################################
# Checkpointing
# Authors: Gregor Simm
# This program is distributed under the MIT License (see MIT.md)
###########################################################################################

import dataclasses
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch_ema import ExponentialMovingAverage

Checkpoint = Dict[str, Any]

# Keys that checkpoints of older MACE / e3nn versions lack or still carry, which
# a rebuilt model does without: symmetric-contraction flags it derives from its
# config, and buffers that ZBL pair repulsion and e3nn's elementwise tensor
# product no longer store.
_LEGACY_MISSING_KEYS = re.compile(
    r"products\.\d+\.symmetric_contractions\.contractions\.\d+\.weights_(\d+|max)_zeroed"
)
_LEGACY_UNEXPECTED_KEYS = re.compile(
    r"pair_repulsion_fn\.(r_max|cutoff\.p|cutoff\.r_max)"
    # e3nn Gate leftovers, also in the readouts of MACE-Polar foundation models
    r"|.+\.equivariant_nonlin\.mul\.(output_mask|weight)"
)


def load_model_state(
    model: torch.nn.Module, state_dict: Dict[str, torch.Tensor]
) -> None:
    """Load a model's state into ``model``, built from that model's config.

    Raises on every missing or unexpected key besides the legacy ones above, so
    weights a rebuild lost (e.g. an embedding layer) cannot vanish silently. Keys
    are counted by torch, so modules that accept older layouts (e.g. interactions
    without an avg_num_neighbors buffer) still load.
    """
    result = model.load_state_dict(state_dict, strict=False)
    missing = [
        key for key in result.missing_keys if not _LEGACY_MISSING_KEYS.fullmatch(key)
    ]
    unexpected = [
        key
        for key in result.unexpected_keys
        if not _LEGACY_UNEXPECTED_KEYS.fullmatch(key)
    ]
    if missing or unexpected:
        raise RuntimeError(
            f"{type(model).__name__} does not match the state it loads: "
            f"missing keys {missing}, unexpected keys {unexpected}"
        )


@dataclasses.dataclass
class CheckpointState:
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    lr_scheduler: torch.optim.lr_scheduler.ExponentialLR
    ema: Optional[ExponentialMovingAverage] = None


class CheckpointBuilder:
    @staticmethod
    def create_checkpoint(state: CheckpointState) -> Checkpoint:
        checkpoint: Checkpoint = {
            "model": state.model.state_dict(),
            "optimizer": state.optimizer.state_dict(),
            "lr_scheduler": state.lr_scheduler.state_dict(),
        }
        if state.ema is not None:
            checkpoint["ema"] = state.ema.state_dict()
        return checkpoint

    @staticmethod
    def load_checkpoint(state: CheckpointState, checkpoint: Checkpoint) -> None:
        load_model_state(state.model, checkpoint["model"])  # type: ignore
        try:
            state.optimizer.load_state_dict(checkpoint["optimizer"])
            state.lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
        except ValueError as exc:
            logging.warning(
                "Restored model weights but could not restore optimizer/scheduler "
                f"state from checkpoint ({exc}). Resuming at the checkpoint's epoch "
                "with a freshly initialized optimizer. This is expected if the "
                "optimizer parameter groups changed since the checkpoint was written."
            )
        if state.ema is not None:
            if "ema" in checkpoint and checkpoint["ema"] is not None:
                state.ema.load_state_dict(checkpoint["ema"])
            else:
                logging.warning(
                    "Legacy checkpoint does not contain EMA state. If EMA was "
                    "enabled when this checkpoint was written, its model weights "
                    "may already be EMA-averaged, and the original EMA history and "
                    "optimizer/model alignment cannot be recovered. Initializing a "
                    "fresh EMA is a compatibility fallback, not an exact restoration."
                )
                fresh_ema = ExponentialMovingAverage(
                    state.model.parameters(), decay=state.ema.decay
                )
                state.ema.load_state_dict(fresh_ema.state_dict())


@dataclasses.dataclass
class CheckpointPathInfo:
    path: str
    tag: str
    epochs: int
    swa: bool


class CheckpointIO:
    def __init__(
        self, directory: str, tag: str, keep: bool = False, swa_start: int = None
    ) -> None:
        self.directory = directory
        self.tag = tag
        self.keep = keep
        self.old_path: Optional[str] = None
        self.swa_start = swa_start

        self._epochs_string = "_epoch-"
        self._filename_extension = "pt"

    def _get_checkpoint_filename(self, epochs: int, swa_start=None) -> str:
        if swa_start is not None and epochs >= swa_start:
            return (
                self.tag
                + self._epochs_string
                + str(epochs)
                + "_swa"
                + "."
                + self._filename_extension
            )
        return (
            self.tag
            + self._epochs_string
            + str(epochs)
            + "."
            + self._filename_extension
        )

    def _list_file_paths(self) -> List[str]:
        if not os.path.isdir(self.directory):
            return []
        all_paths = [
            os.path.join(self.directory, f) for f in os.listdir(self.directory)
        ]
        return [path for path in all_paths if os.path.isfile(path)]

    def _parse_checkpoint_path(self, path: str) -> Optional[CheckpointPathInfo]:
        filename = os.path.basename(path)
        regex = re.compile(
            rf"^(?P<tag>.+){self._epochs_string}(?P<epochs>\d+)\.{self._filename_extension}$"
        )
        regex2 = re.compile(
            rf"^(?P<tag>.+){self._epochs_string}(?P<epochs>\d+)_swa\.{self._filename_extension}$"
        )
        match = regex.match(filename)
        match2 = regex2.match(filename)
        swa = False
        if not match:
            if not match2:
                return None
            match = match2
            swa = True

        return CheckpointPathInfo(
            path=path,
            tag=match.group("tag"),
            epochs=int(match.group("epochs")),
            swa=swa,
        )

    def _checkpoint_infos(self) -> List[CheckpointPathInfo]:
        """Every checkpoint with this tag, of either stage."""
        return [
            info
            for info in map(self._parse_checkpoint_path, self._list_file_paths())
            if info and info.tag == self.tag
        ]

    def has_checkpoint(self) -> bool:
        return bool(self._checkpoint_infos())

    def _get_latest_checkpoint_path(self, swa) -> Optional[str]:
        """The latest stage-two (``swa``) or stage-one checkpoint, or None if
        there is none of that kind."""
        checkpoint_infos = [
            info for info in self._checkpoint_infos() if info.swa == bool(swa)
        ]
        if not checkpoint_infos:
            stage = "stage-two" if swa else "stage-one"
            logging.info(
                f"Cannot find {stage} checkpoint with tag '{self.tag}' in "
                f"'{self.directory}'"
            )
            return None
        return max(checkpoint_infos, key=lambda info: info.epochs).path

    def save(
        self, checkpoint: Checkpoint, epochs: int, keep_last: bool = False
    ) -> None:
        filename = self._get_checkpoint_filename(epochs, self.swa_start)
        path = os.path.join(self.directory, filename)
        logging.debug(f"Saving checkpoint: {path}")
        os.makedirs(self.directory, exist_ok=True)
        # the old checkpoint goes only once the new one is complete, so a save
        # that fails halfway leaves it rather than a truncated file
        try:
            torch.save(obj=checkpoint, f=f"{path}.tmp")
            os.replace(f"{path}.tmp", path)
        except BaseException:
            if os.path.isfile(f"{path}.tmp"):
                os.remove(f"{path}.tmp")
            raise
        if not self.keep and self.old_path not in (None, path) and not keep_last:
            logging.debug(f"Deleting old checkpoint file: {self.old_path}")
            os.remove(self.old_path)
        self.old_path = path

    def load_latest(
        self, swa: Optional[bool] = False, device: Optional[torch.device] = None
    ) -> Optional[Tuple[Checkpoint, int]]:
        path = self._get_latest_checkpoint_path(swa=swa)
        if path is None:
            return None

        return self.load(path, device=device)

    def load(
        self, path: str, device: Optional[torch.device] = None
    ) -> Tuple[Checkpoint, int]:
        checkpoint_info = self._parse_checkpoint_path(path)

        if checkpoint_info is None:
            raise RuntimeError(f"Cannot find path '{path}'")

        logging.info(f"Loading checkpoint: {checkpoint_info.path}")
        return (
            torch.load(f=checkpoint_info.path, map_location=device, weights_only=False),
            checkpoint_info.epochs,
        )


class CheckpointHandler:
    def __init__(self, *args, **kwargs) -> None:
        self.io = CheckpointIO(*args, **kwargs)
        self.builder = CheckpointBuilder()

    def save(
        self, state: CheckpointState, epochs: int, keep_last: bool = False
    ) -> None:
        checkpoint = self.builder.create_checkpoint(state)
        self.io.save(checkpoint, epochs, keep_last)

    def load_latest(
        self,
        state: CheckpointState,
        swa: Optional[bool] = False,
        device: Optional[torch.device] = None,
    ) -> Optional[int]:
        result = self.io.load_latest(swa=swa, device=device)
        if result is None:
            return None

        checkpoint, epochs = result
        self.builder.load_checkpoint(state=state, checkpoint=checkpoint)
        return epochs

    def load(
        self,
        state: CheckpointState,
        path: str,
        device: Optional[torch.device] = None,
    ) -> int:
        checkpoint, epochs = self.io.load(path, device=device)
        self.builder.load_checkpoint(state=state, checkpoint=checkpoint)
        return epochs
