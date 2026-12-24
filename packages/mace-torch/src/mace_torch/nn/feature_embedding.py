"""Inputs embedded beside the elements: a structure's charge, spin, temperature.

Each feature embeds one declared '0e' input, one number per structure or per
atom, read from the batch under the input's name in the field
:func:`~mace_core.graph.layout.input_field` gives it. Each is embedded on its
own, a label by a table
of one row per class and a real value by a linear map, a SiLU and a linear
map. The embeddings of every feature are joined, projected to the node width
by a linear map without bias and passed through a SiLU, and the result is
added to the element embedding before the first layer. A feature of a
structure is embedded once per structure and then given to each of its atoms.

The weights are plain matrices rather than kernel ops: a gather of rows and a
few scalar maps, which no backend accelerates. Each feature's embedding saves
and draws its own; the joint embedding holds the projection. Their layout and
their draw are :mod:`mace_core.kernels.canonical`'s dense maps and tables.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import assert_never

import torch
from mace_core.config import (
    CategoricalFeatureConfig,
    ContinuousFeatureConfig,
    EmbeddingFeatureConfig,
)
from mace_core.data import InputStandardization
from mace_core.graph.schema import NODE_LEVEL, FieldSpec
from mace_core.kernels.precision import Precision
from torch import Tensor, nn

from mace_torch.kernels.dtypes import TORCH_DTYPES
from mace_torch.kernels.initialization import linear_uniform_, standard_normal_like

__all__ = ["JointFeatureEmbedding"]


def _dense(values: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
    """``values @ weight``, plus ``bias`` when there is one."""
    mapped = values @ weight
    return mapped if bias is None else mapped + bias


class _CategoricalEmbedding(nn.Module):
    """A class, offset into a table of one row per class.

    A class arrives as a float and is offset to its row. A layout built with
    the model's :meth:`~mace_core.config.model.ModelConfig.input_classes`
    refuses a structure whose value is not a whole number in the table, naming
    the input, and the configuration checks that the absent value and the
    padding value are in it. A batch built without them is read as the frozen
    joint embedding reads it: truncated toward zero, and a row outside the
    table is torch's own error.
    """

    def __init__(self, feature: CategoricalFeatureConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.offset = feature.offset
        self.table = nn.Parameter(
            torch.zeros(feature.num_classes, feature.embedding_dim, dtype=dtype)
        )

    def forward(self, values: Tensor) -> Tensor:
        """``[rows, 1]`` labels -> ``[rows, embedding_dim]``."""
        return nn.functional.embedding(
            (values.squeeze(-1) + self.offset).long(), self.table
        )

    def initialize_weights(self, seed: int) -> None:
        """InternalWeights: a standard normal, ``torch.nn.Embedding``'s draw
        and the frozen joint embedding's."""
        with torch.no_grad():
            self.table.copy_(standard_normal_like(self.table, seed))

    def to_canonical(self) -> dict[str, Tensor]:
        """CanonicalState: ``table``, ``[num_classes, embedding_dim]``."""
        return {"table": self.table.detach()}

    def load_canonical(self, state: Mapping[str, Tensor]) -> None:
        """The inverse, cast to this module's dtype."""
        with torch.no_grad():
            self.table.copy_(state["table"])


class _ContinuousEmbedding(nn.Module):
    """A real value through a linear map, a SiLU and a linear map. It is cast
    to the weights' dtype first and, when the feature is standardized, has the
    input's mean subtracted and is divided by its standard deviation.

    Raises:
        ValueError: for a standardized feature without a standardization, or whose
            input takes one value over the training data.
    """

    mean: Tensor
    std: Tensor

    def __init__(
        self,
        feature: ContinuousFeatureConfig,
        standardization: InputStandardization | None,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.standardized = feature.standardized
        if self.standardized:
            if standardization is None:
                raise ValueError(
                    f"embedding feature {feature.name!r} is standardized and no "
                    f"mean and standard deviation of its input were given; give "
                    f"its InputStandardization in "
                    f"ModelConstants.input_standardization, or set its "
                    f"normalization to 'none'."
                )
            if standardization.std == 0:
                raise ValueError(
                    f"embedding feature {feature.name!r} is standardized and its "
                    f"input takes the one value {standardization.mean:g} over the "
                    f"training data, which leaves nothing to scale by; set its "
                    f"normalization to 'none'."
                )
            self.register_buffer(
                "mean", torch.tensor(standardization.mean, dtype=dtype)
            )
            self.register_buffer("std", torch.tensor(standardization.std, dtype=dtype))
        width = feature.embedding_dim
        self.weight_in = nn.Parameter(torch.zeros(1, width, dtype=dtype))
        self.weight_out = nn.Parameter(torch.zeros(width, width, dtype=dtype))
        self.bias_in = (
            nn.Parameter(torch.zeros(width, dtype=dtype)) if feature.bias else None
        )
        self.bias_out = (
            nn.Parameter(torch.zeros(width, dtype=dtype)) if feature.bias else None
        )

    def forward(self, values: Tensor) -> Tensor:
        """``[rows, 1]`` values -> ``[rows, embedding_dim]``."""
        values = values.to(self.weight_in.dtype)
        if self.standardized:
            values = (values - self.mean) / self.std
        hidden_activations = nn.functional.silu(
            _dense(values, self.weight_in, self.bias_in)
        )
        return _dense(hidden_activations, self.weight_out, self.bias_out)

    def initialize_weights(self, seed: int) -> None:
        """InternalWeights: each map as ``torch.nn.Linear`` draws one, bias
        included, as the frozen joint embedding's maps start, so a model
        trained from scratch starts where legacy's would."""
        for offset, (weight, bias) in enumerate(
            ((self.weight_in, self.bias_in), (self.weight_out, self.bias_out))
        ):
            tensors = [weight] if bias is None else [weight, bias]
            linear_uniform_(tensors, weight.shape[0], seed + offset)

    def to_canonical(self) -> dict[str, Tensor]:
        """CanonicalState: ``weight_in``, ``weight_out`` and, with biases,
        ``bias_in`` and ``bias_out``, each map a dense map
        ``[fan_in, fan_out]``; standardized, also the scalars ``mean`` and
        ``std``."""
        return {
            name: tensor.detach()
            for name, tensor in (
                *self.named_parameters(recurse=False),
                *self.named_buffers(recurse=False),
            )
        }

    def load_canonical(self, state: Mapping[str, Tensor]) -> None:
        """The inverse, cast to this module's dtype."""
        with torch.no_grad():
            for name, tensor in (
                *self.named_parameters(recurse=False),
                *self.named_buffers(recurse=False),
            ):
                tensor.copy_(state[name])


def _embedder(
    feature: EmbeddingFeatureConfig,
    standardization: Mapping[str, InputStandardization],
    dtype: torch.dtype,
) -> nn.Module:
    """The embedding of one feature, by its kind."""
    match feature:
        case CategoricalFeatureConfig():
            return _CategoricalEmbedding(feature, dtype)
        case ContinuousFeatureConfig():
            return _ContinuousEmbedding(
                feature, standardization.get(feature.name), dtype
            )
        case _:
            assert_never(feature)


class JointFeatureEmbedding(nn.Module):
    """The joint embedding of all embedding features of a model.

    A feature of a structure is embedded once per structure. When every
    feature is, the join and the projection are too, and the result is given
    to each atom last.

    Args:
        declarations: Each feature with the batched field of the input it
            embeds, in the order their embeddings are joined. At least one:
            a model without embedding features builds none.
        num_channels: The width of the element embedding it is added to.
        precision: The dtype name of the weights and of what it returns.
        standardization: The mean and standard deviation of each standardized
            feature's input over the training data, by input name.
    """

    def __init__(
        self,
        declarations: Sequence[tuple[EmbeddingFeatureConfig, FieldSpec]],
        num_channels: int,
        precision: Precision,
        standardization: Mapping[str, InputStandardization] | None = None,
    ) -> None:
        super().__init__()
        dtype = TORCH_DTYPES[precision]
        assert declarations, "built only for a model with embedding features"
        #: The input each feature reads and whether it is one value per atom,
        #: in the order of ``embeddings``.
        self.reads = tuple(
            (feature.name, field.shape[0] == NODE_LEVEL)
            for feature, field in declarations
        )
        #: Whether every feature is one value per structure.
        self.per_structure = not any(per_atom for _, per_atom in self.reads)
        #: Each feature's embedding, in the order of ``declarations``.
        self.embeddings = nn.ModuleList(
            _embedder(feature, standardization or {}, dtype)
            for feature, _ in declarations
        )
        total_embedding_dim = sum(feature.embedding_dim for feature, _ in declarations)
        self.projection = nn.Parameter(
            torch.zeros(total_embedding_dim, num_channels, dtype=dtype)
        )

    def forward(self, graph: Mapping[str, Tensor]) -> Tensor:
        """``[n_nodes, num_channels]``, what is added to the element embedding.

        Args:
            graph: The flat dict; each feature's input is read under its name,
                ``[n_graphs]`` or ``[n_nodes]``, and ``batch``,
                ``[n_nodes]``, gives each node's structure.
        """
        batch = graph["batch"]
        pieces = []
        for (name, per_atom), embedding in zip(
            self.reads, self.embeddings, strict=True
        ):
            piece = embedding(graph[name].unsqueeze(-1))
            pieces.append(piece if per_atom or self.per_structure else piece[batch])
        joined = nn.functional.silu(torch.cat(pieces, dim=-1) @ self.projection)
        return joined[batch] if self.per_structure else joined

    def initialize_weights(self, seed: int) -> None:
        """InternalWeights: the projection, drawn as ``torch.nn.Linear`` draws
        a map without bias; each feature's embedding draws its own."""
        linear_uniform_([self.projection], self.projection.shape[0], seed)

    def to_canonical(self) -> dict[str, Tensor]:
        """CanonicalState: ``projection``, a dense map
        ``[total embedding_dim, num_channels]``."""
        return {"projection": self.projection.detach()}

    def load_canonical(self, state: Mapping[str, Tensor]) -> None:
        """The inverse, cast to this module's dtype."""
        with torch.no_grad():
            self.projection.copy_(state["projection"])
