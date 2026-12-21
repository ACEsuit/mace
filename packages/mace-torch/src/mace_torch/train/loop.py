"""The training loop: an optimizer step per training batch, a validation pass
per epoch and one checkpoint at the end."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from pathlib import Path

import mace_core
import torch
from mace_core.config import TrainingConfig
from mace_core.metadata import (
    ConfigRecord,
    DataSourceSummary,
    DataSummary,
    HeadSummary,
    ModelMetadata,
    Provenance,
)
from mace_core.stages import DataBundle
from torch.utils.data import DataLoader

import mace_torch
from mace_torch.models.checkpoint import save_checkpoint
from mace_torch.models.model import MACEModel
from mace_torch.physics import compute_outputs
from mace_torch.train.loss import WeightedLoss

__all__ = ["CHECKPOINT_NAME", "train"]

logger = logging.getLogger(__name__)

#: The file a finished run writes its model to, in ``runtime.work_dir``.
CHECKPOINT_NAME = "checkpoint.pt"

_Batch = tuple[Mapping[str, torch.Tensor], Mapping[str, torch.Tensor], object]


def train(
    config: TrainingConfig,
    bundle: DataBundle,
    model: MACEModel,
    *,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    loss: WeightedLoss,
    optimizer: torch.optim.Optimizer,
) -> Path:
    """Fit ``model`` and write it to the work directory.

    Batches are moved to the model's device at the top of each step.

    Args:
        config: The run's config.
        bundle: What the data stage read and measured, recorded in the
            checkpoint's metadata.
        model: The model built from ``config`` and ``bundle``, its weights
            already drawn.
        train_loader: Host batches of every head's training structures.
        valid_loader: Host batches of every head's validation structures.
        loss: The loss each batch is scored by; the engine computes the
            derivatives it reads.
        optimizer: Steps ``model``'s parameters once per training batch.

    Returns:
        The path of the checkpoint file, which holds the model's canonical
        state, on the CPU, and its metadata.

    Raises:
        ValueError: if ``train_loader`` or ``valid_loader`` yields no batch in
            an epoch; no checkpoint is written.
        FloatingPointError: if an epoch's training or validation loss is not
            finite; no checkpoint is written.
        OSError: if the work directory cannot be created, before any epoch.
    """
    config.runtime.work_dir.mkdir(parents=True, exist_ok=True)
    derivatives = loss.derivatives()
    device = next(model.parameters()).device
    for epoch in range(config.loop.max_num_epochs):
        model.train()
        train_loss = []
        for batch in train_loader:
            graph, targets = _to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            output = compute_outputs(
                model, graph, derivatives, differentiated_twice=True
            )
            batch_loss = loss(output, graph, targets)
            batch_loss.backward()
            optimizer.step()
            train_loss.append(batch_loss.detach())
        model.eval()
        valid_loss = []
        for batch in valid_loader:
            graph, targets = _to_device(batch, device)
            output = compute_outputs(
                model, graph, derivatives, differentiated_twice=False
            )
            valid_loss.append(loss(output, graph, targets).detach())
        for side, losses in (
            ("train_loader", train_loss),
            ("valid_loader", valid_loss),
        ):
            if not losses:
                raise ValueError(
                    f"epoch {epoch}: {side} yielded no batch, so there is no "
                    f"loss to average; no checkpoint was written. Check that "
                    f"every head's split holds structures."
                )
        mean_train_loss = torch.stack(train_loss).mean().item()
        mean_valid_loss = torch.stack(valid_loss).mean().item()
        if not math.isfinite(mean_train_loss):
            raise FloatingPointError(
                f"epoch {epoch}: the training loss is {mean_train_loss}; no "
                f"checkpoint was written. Lower optimizer.learning_rate or "
                f"check the labels the loss weights read."
            )
        if not math.isfinite(mean_valid_loss):
            raise FloatingPointError(
                f"epoch {epoch}: the validation loss is {mean_valid_loss} while "
                f"the training loss is finite, so the epoch's last update "
                f"diverged; no checkpoint was written. Lower "
                f"optimizer.learning_rate."
            )
        logger.info(
            "Epoch %d: train loss %.6g, validation loss %.6g",
            epoch,
            mean_train_loss,
            mean_valid_loss,
        )
    return _save(config, bundle, model)


def _to_device(
    batch: _Batch, device: torch.device
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """The graph and the targets of a host batch, on ``device``."""
    graph, targets, _ = batch
    return (
        {key: value.to(device) for key, value in graph.items()},
        {key: value.to(device) for key, value in targets.items()},
    )


def _save(config: TrainingConfig, bundle: DataBundle, model: MACEModel) -> Path:
    """Write the model's canonical state and its metadata to the work
    directory."""
    sources: dict[str, DataSourceSummary] = {}
    heads: dict[str, HeadSummary] = {}
    for head_data in bundle.heads:
        backends = (head_data.split.train_backend, head_data.split.valid_backend)
        for backend in backends:
            sources[backend.source] = DataSourceSummary(
                name=backend.source, num_configurations=len(backend)
            )
        heads[head_data.name] = HeadSummary(
            sources=list(dict.fromkeys(backend.source for backend in backends))
        )
    metadata = ModelMetadata(
        config=ConfigRecord.from_config(config),
        provenance=Provenance(
            versions={
                "mace-core": mace_core.__version__,
                "mace-torch-v1": mace_torch.__version__,
            }
        ),
        data=DataSummary(sources=list(sources.values())),
        heads=heads,
    )
    checkpoint = config.runtime.work_dir / CHECKPOINT_NAME
    save_checkpoint(checkpoint, model, metadata)
    return checkpoint
