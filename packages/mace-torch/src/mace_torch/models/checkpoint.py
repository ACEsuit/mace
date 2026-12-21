"""The checkpoint file: a model's canonical state and the metadata of the run
that wrote it.

The training loop writes it and the model stage reads it back, so the format
is defined here, once.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from mace_core.metadata import ModelMetadata
from torch import Tensor, nn

from mace_torch.kernels import canonical_state

__all__ = ["Checkpoint", "read_checkpoint", "save_checkpoint"]


@dataclass(frozen=True, eq=False)
class Checkpoint:
    """A checkpoint as read back.

    Attributes:
        state: The model's canonical state, ``{module path: {tensor name:
            tensor}}``, on the host.
        metadata: The run's metadata, its resolved config included.
    """

    state: dict[str, dict[str, Tensor]]
    metadata: ModelMetadata


def save_checkpoint(path: Path, model: nn.Module, metadata: ModelMetadata) -> None:
    """Write ``model``'s canonical state, moved to the host, and ``metadata``
    to ``path``."""
    state = {
        module_path: {name: tensor.detach().cpu() for name, tensor in tensors.items()}
        for module_path, tensors in canonical_state(model).items()
    }
    torch.save({"state": state, "metadata": metadata.to_json()}, path)


def read_checkpoint(path: Path) -> Checkpoint:
    """The checkpoint at ``path``, its tensors on the host.

    Raises:
        OSError: if the file cannot be read.
        ValueError: naming ``path``, if it holds no state and metadata.
    """
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or set(saved) != {"state", "metadata"}:
        raise ValueError(
            f"{path} is not a checkpoint: it holds no model state and metadata."
        )
    return Checkpoint(
        state=saved["state"], metadata=ModelMetadata.from_json(saved["metadata"])
    )
