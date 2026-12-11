"""Inputs embedded beside the elements: a structure's charge, spin, temperature.

Each feature embeds one declared input, read from the batch under the
input's name in the field :func:`~mace_core.graph.layout.input_field` gives
it, which also says whether there is one value per structure or per atom and
how many components it has. Each is embedded on its own, a label by a table of one row
per class and a real value by a linear map, a SiLU and a linear map. The
embeddings of every feature are joined, projected to the node width by a
linear map without bias and passed through a SiLU, and the result is added to
the element embedding before the first layer. A feature of a structure is
first given to each of its atoms.

The weights are plain matrices rather than kernel ops: a gather of rows and a
few scalar maps, which no backend accelerates. Each feature's embedding saves
and draws its own; the joint embedding holds the projection. Their layout and
their draw are :mod:`mace_core.kernels.canonical`'s dense maps and tables.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import assert_never

import torch
from mace_core.config import (
    CategoricalFeatureConfig,
    ContinuousFeatureConfig,
    EmbeddingFeatureConfig,
)
from mace_core.graph.schema import NODE_LEVEL, FieldSpec
from torch import Tensor, nn

from mace_torch.kernels.initialization import linear_uniform_, standard_normal_like

__all__ = ["FeatureEmbedding"]


def _dense(values: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
    """``values @ weight``, plus ``bias`` when there is one."""
    mapped = values @ weight
    return mapped if bias is None else mapped + bias


class _CategoricalEmbedding(nn.Module):
    """A label, offset into a table of one row per class."""

    def __init__(self, feature: CategoricalFeatureConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.offset = feature.offset
        self.table = nn.Parameter(
            torch.zeros(feature.num_classes, feature.embedding_dim, dtype=dtype)
        )

    def forward(self, values: Tensor) -> Tensor:
        """``[n_nodes, 1]`` labels -> ``[n_nodes, embedding_dim]``."""
        return nn.functional.embedding(
            (values.squeeze(-1) + self.offset).long(), self.table
        )

    def initialize_weights(self, seed: int) -> None:
        with torch.no_grad():
            self.table.copy_(standard_normal_like(self.table, seed))

    def to_canonical(self) -> dict[str, Tensor]:
        """``table``, ``[num_classes, embedding_dim]``."""
        return {"table": self.table.detach()}

    def load_canonical(self, state: Mapping[str, Tensor]) -> None:
        with torch.no_grad():
            self.table.copy_(state["table"])


class _ContinuousEmbedding(nn.Module):
    """A real value through a linear map, a SiLU and a linear map."""

    def __init__(
        self, feature: ContinuousFeatureConfig, components: int, dtype: torch.dtype
    ) -> None:
        super().__init__()
        width = feature.embedding_dim
        self.weight_in = nn.Parameter(torch.zeros(components, width, dtype=dtype))
        self.weight_out = nn.Parameter(torch.zeros(width, width, dtype=dtype))
        self.bias_in = (
            nn.Parameter(torch.zeros(width, dtype=dtype)) if feature.bias else None
        )
        self.bias_out = (
            nn.Parameter(torch.zeros(width, dtype=dtype)) if feature.bias else None
        )

    def forward(self, values: Tensor) -> Tensor:
        """``[n_nodes, components]`` -> ``[n_nodes, embedding_dim]``."""
        values = values.to(self.weight_in.dtype)
        hidden = nn.functional.silu(_dense(values, self.weight_in, self.bias_in))
        return _dense(hidden, self.weight_out, self.bias_out)

    def initialize_weights(self, seed: int) -> None:
        for offset, (weight, bias) in enumerate(
            ((self.weight_in, self.bias_in), (self.weight_out, self.bias_out))
        ):
            tensors = [weight] if bias is None else [weight, bias]
            linear_uniform_(tensors, weight.shape[0], seed + offset)

    def to_canonical(self) -> dict[str, Tensor]:
        """``weight_in``, ``weight_out`` and, with biases, ``bias_in`` and
        ``bias_out``, each map ``[fan_in, fan_out]``."""
        return {
            name: tensor.detach()
            for name, tensor in self.named_parameters(recurse=False)
        }

    def load_canonical(self, state: Mapping[str, Tensor]) -> None:
        with torch.no_grad():
            for name, tensor in self.named_parameters(recurse=False):
                tensor.copy_(state[name])


def _embedder(
    feature: EmbeddingFeatureConfig, components: int, dtype: torch.dtype
) -> nn.Module:
    """The embedding of one feature of ``components`` values, by its kind."""
    match feature:
        case CategoricalFeatureConfig():
            return _CategoricalEmbedding(feature, dtype)
        case ContinuousFeatureConfig():
            return _ContinuousEmbedding(feature, components, dtype)
        case _:
            assert_never(feature)


class FeatureEmbedding(nn.Module):
    """The joint embedding of a model's embedding features.

    Args:
        declarations: Each feature with the batched field of the input it
            embeds, in the order their embeddings are joined.
        num_channels: The width of the element embedding it is added to.
        dtype: The dtype of the weights and of what it returns.
    """

    def __init__(
        self,
        declarations: Sequence[tuple[EmbeddingFeatureConfig, FieldSpec]],
        num_channels: int,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        if not declarations:
            raise ValueError(
                "a feature embedding needs at least one feature; a model "
                "without embedding features builds none."
            )
        #: The input each feature reads, whether it is one value per atom, and
        #: how many components it has, in the order of ``embeddings``.
        self.reads = tuple(
            (
                feature.name,
                field.shape[0] == NODE_LEVEL,
                math.prod(int(size) for size in field.shape[1:]),
            )
            for feature, field in declarations
        )
        #: Each feature's embedding, in the order of ``declarations``.
        self.embeddings = nn.ModuleList()
        for (feature, _), (_, _, components) in zip(
            declarations, self.reads, strict=True
        ):
            self.embeddings.append(_embedder(feature, components, dtype))
        total = sum(feature.embedding_dim for feature, _ in declarations)
        self.projection = nn.Parameter(torch.zeros(total, num_channels, dtype=dtype))

    def forward(self, graph: Mapping[str, Tensor]) -> Tensor:
        """``[n_nodes, num_channels]``, what is added to the element embedding.

        Args:
            graph: The flat dict; each feature's input is read under its name
                in the shape of its batched field, ``batch``, ``[n_nodes]``,
                gives each node's structure.
        """
        batch = graph["batch"]
        num_nodes = batch.shape[0]
        pieces = []
        for (name, per_atom, components), embedding in zip(
            self.reads, self.embeddings, strict=True
        ):
            value = graph[name] if per_atom else graph[name][batch]
            pieces.append(embedding(value.reshape(num_nodes, components)))
        joined = torch.cat(pieces, dim=-1)
        return nn.functional.silu(joined @ self.projection)

    def initialize_weights(self, seed: int) -> None:
        """The projection; each feature's embedding draws its own."""
        linear_uniform_([self.projection], self.projection.shape[0], seed)

    def to_canonical(self) -> dict[str, Tensor]:
        """``projection``, ``[total embedding_dim, num_channels]``."""
        return {"projection": self.projection.detach()}

    def load_canonical(self, state: Mapping[str, Tensor]) -> None:
        with torch.no_grad():
            self.projection.copy_(state["projection"])
