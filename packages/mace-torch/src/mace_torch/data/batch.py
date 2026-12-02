"""Training batches bind graph samples with the agreed torch collater.

The graph follows its :class:`~mace_core.graph.GraphLayout` and holds arrays
only; the sizes travel beside it in a :class:`~mace_core.graph.GraphInfo`.
The references, their per-property weights and each structure's own weight
are the targets, kept apart from the graph.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import numpy as np
import torch
from mace_core.data.configuration import DEFAULT_HEAD, Configuration
from mace_core.elements import AtomicNumberTable
from mace_core.graph import GraphInfo, GraphLayout
from mace_core.graph.layout import STRUCTURE_WEIGHT, FloatDtype
from mace_core.observables import InputSpec
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from mace_torch.data.graphs import (
    FeatureDeclaration,
    TargetSpec,
    graph_from_configuration,
    layout_for,
    targets_from_configuration,
)
from mace_torch.graph import collate
from mace_torch.neighbors import resolve_neighbor_backend

__all__ = [
    "GraphDataset",
    "Item",
    "TrainingBatch",
    "collate_training",
    "float_dtype_name",
    "make_collate",
    "make_loader",
]


_FLOAT_DTYPE_NAMES: dict[torch.dtype, FloatDtype] = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
    torch.float64: "float64",
}


def float_dtype_name(dtype: torch.dtype) -> FloatDtype:
    """The layout's name for a torch floating point dtype.

    Raises:
        ValueError: for a dtype a graph layout cannot hold.
    """
    try:
        return _FLOAT_DTYPE_NAMES[dtype]
    except KeyError:
        raise ValueError(
            f"{dtype} is not a floating point dtype a graph is built at; "
            f"expected one of {sorted(_FLOAT_DTYPE_NAMES.values())}"
        ) from None


@dataclass(frozen=True)
class TrainingBatch:
    """What one optimizer step reads.

    Attributes:
        graph: The model's input, exactly the fields its layout declares.
        targets: Reference values by name, joined along the first axis.
        property_weights: How much each structure's value of each property
            counts, ``[n_graphs]`` per name. Zero where a structure carries no
            such value, which is what makes a partially labelled dataset train
            without a mask anyone has to remember. ``weight`` is the
            structure's own weight, which every property's term carries.
        info: The batch's sizes, on the host.
    """

    graph: dict[str, Any]
    targets: dict[str, Tensor]
    property_weights: dict[str, Tensor] = field(default_factory=dict)
    info: GraphInfo | None = None

    def to(self, device: str | torch.device) -> TrainingBatch:
        """The same batch on another device."""
        return TrainingBatch(
            graph={
                name: value.to(device) if isinstance(value, Tensor) else value
                for name, value in self.graph.items()
            },
            targets={name: value.to(device) for name, value in self.targets.items()},
            property_weights={
                name: value.to(device) for name, value in self.property_weights.items()
            },
            info=self.info,
        )

    def pin_memory(self) -> TrainingBatch:
        """Pin every tensor on the host, as Torch's custom-batch hook requires."""
        return TrainingBatch(
            graph={
                name: value.pin_memory() if isinstance(value, Tensor) else value
                for name, value in self.graph.items()
            },
            targets={name: value.pin_memory() for name, value in self.targets.items()},
            property_weights={
                name: value.pin_memory()
                for name, value in self.property_weights.items()
            },
            info=self.info,
        )


#: One structure as a dataset hands it over: its graph, its reference values,
#: and how much each of those counts. Named because three modules pass it
#: around and the tuple written out three times is the thing that drifts.
Item = tuple[Mapping[str, np.ndarray], Mapping[str, np.ndarray], Mapping[str, float]]


def collate_training(
    items: Iterable[Item],
    layout: GraphLayout,
    *,
    float_dtype: FloatDtype | None = None,
) -> TrainingBatch:
    """Join structures into one batch.

    Args:
        items: Triples of graph, targets and per-property weights, as
            :class:`GraphDataset` builds them. The weights carry the
            structure's own weight under ``weight``, one when they do not.
        layout: The layout the graphs were built with.
        float_dtype: What the floating fields are bound at; the layout's when
            ``None``.
    """
    items = list(items)
    if float_dtype is not None and float_dtype != layout.float_dtype:
        layout = layout.model_copy(update={"float_dtype": float_dtype})
    dtype = getattr(torch, layout.float_dtype)
    graph, info = collate([item[0] for item in items], layout)

    names = list(items[0][1]) if items else []
    targets = {
        name: torch.as_tensor(
            np.concatenate([np.asarray(item[1][name]) for item in items], axis=0),
            dtype=dtype,
        )
        for name in names
    }
    weights = {
        name: torch.as_tensor([float(item[2][name]) for item in items], dtype=dtype)
        for name in names
    }
    weights[STRUCTURE_WEIGHT] = torch.as_tensor(
        [float(item[2].get(STRUCTURE_WEIGHT, 1.0)) for item in items], dtype=dtype
    )
    return TrainingBatch(
        graph=graph, targets=targets, property_weights=weights, info=info
    )


class GraphDataset(Dataset):
    """Structures, built into graphs on the way out.

    Building lazily rather than up front is what lets a dataset larger than
    memory use the same loader, and the cost is one neighbour search per epoch
    per structure. The frozen tree builds them all first, which is why its
    memory scales with the dataset rather than with the batch.
    """

    def __init__(
        self,
        configurations: Sequence[Configuration],
        *,
        cutoff: float,
        z_table: AtomicNumberTable,
        targets: Sequence[TargetSpec],
        heads: Sequence[str] | None = None,
        features: Mapping[str, FeatureDeclaration] | None = None,
        inputs: Sequence[InputSpec] = (),
        augmentations: Sequence[Callable[[Configuration], Configuration]] = (),
    ) -> None:
        self.configurations = list(configurations)
        # Drawn again on every read. A dataset that is evaluated is built
        # without them.
        self.augmentations = tuple(augmentations)
        self.features = dict(features or {})
        self.neighbor_backend = resolve_neighbor_backend()
        self.cutoff = cutoff
        self.z_table = z_table
        self.targets = tuple(targets)
        if heads is None:
            # The structures' own heads, in the order they first appear.
            heads = tuple(dict.fromkeys(c.head for c in self.configurations)) or (
                DEFAULT_HEAD,
            )
        self.layout = layout_for(
            z_table, cutoff=cutoff, heads=heads, inputs=inputs, features=features
        )

    def __len__(self) -> int:
        return len(self.configurations)

    def __getitem__(self, index: int) -> Item:
        configuration = self.configurations[index]
        for augment in self.augmentations:
            configuration = augment(configuration)
        graph = graph_from_configuration(
            configuration,
            cutoff=self.cutoff,
            z_table=self.z_table,
            head=self.layout.heads.index(configuration.head),
            neighbor_backend=self.neighbor_backend,
            layout=self.layout,
        )
        targets, weights = targets_from_configuration(
            configuration, self.targets, len(configuration.atomic_numbers)
        )
        return (
            graph,
            targets,
            {**weights, STRUCTURE_WEIGHT: float(configuration.weight)},
        )


def make_collate(
    layout: GraphLayout, float_dtype: FloatDtype | None = None
) -> Callable[[Iterable[Item]], TrainingBatch]:
    """Bind the layout and the floating dtype for single- or multi-head loaders."""

    # A module-level callable survives spawn/forkserver worker serialization.
    return partial(collate_training, layout=layout, float_dtype=float_dtype)


def make_loader(
    dataset: GraphDataset,
    *,
    batch_size: int,
    shuffle: bool,
    float_dtype: FloatDtype = "float64",
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = False,
    seed: int | None = None,
) -> DataLoader:
    """A loader whose batches are :class:`TrainingBatch`."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        # Its own generator, seeded by the run, so the order is the run's to
        # reproduce and not whatever the global one has drawn before. The
        # frozen tree seeds its training loader the same way
        # (`mace/cli/run_train.py:778`).
        generator=torch.Generator().manual_seed(seed) if seed is not None else None,
        collate_fn=make_collate(dataset.layout, float_dtype),
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )
