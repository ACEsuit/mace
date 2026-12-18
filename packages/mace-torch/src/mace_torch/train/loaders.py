"""The loaders a run trains and validates on."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial

import torch
from mace_core.config import TrainingConfig
from mace_core.data import Configuration, DataBackend
from mace_core.graph.layout import GraphLayout
from mace_core.stages import DataBundle
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from mace_torch.graph.collate import build_batch

__all__ = ["training_loaders"]


def training_loaders(
    config: TrainingConfig, bundle: DataBundle, layout: GraphLayout
) -> tuple[DataLoader, DataLoader]:
    """Batches over every head's training structures, shuffled by
    ``runtime.seed``, and over every head's validation structures, in order.

    Batches are assembled on the training process.

    Args:
        config: The run's config.
        bundle: What the data stage read and measured.
        layout: The batches' layout, from the built model.

    Returns:
        ``(train_loader, valid_loader)``.
    """
    collate = partial(
        build_batch, layout=layout, neighbor_backend=bundle.neighbor_backend
    )
    generator = torch.Generator().manual_seed(config.runtime.seed)
    train_loader = DataLoader(
        ConcatDataset(
            [
                _Structures(
                    head_data.split.train_backend, head_data.split.train_indices
                )
                for head_data in bundle.heads
            ]
        ),
        batch_size=config.loop.batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=collate,
    )
    valid_loader = DataLoader(
        ConcatDataset(
            [
                _Structures(
                    head_data.split.valid_backend, head_data.split.valid_indices
                )
                for head_data in bundle.heads
            ]
        ),
        batch_size=config.loop.valid_batch_size,
        collate_fn=collate,
    )
    return train_loader, valid_loader


class _Structures(Dataset):
    """One head's training or validation structures."""

    def __init__(self, backend: DataBackend, indices: Sequence[int]) -> None:
        self.backend = backend
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> Configuration:
        return self.backend[int(self.indices[index])]
