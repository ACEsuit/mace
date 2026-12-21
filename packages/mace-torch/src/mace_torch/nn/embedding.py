"""Node and edge embeddings: the element embedding and the edge embedding.

Both are the first thing a MACE model does with a graph. The element embedding
maps each atom's element to a vector of scalar channels. The edge embedding
holds what every layer reads off an edge: the spherical harmonics of its
direction, and the radial embedding, which maps its length to a vector of
radial features and the smooth cutoff envelope that goes with them.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import SupportsIndex

import torch
from mace_core.clebsch_gordan.irreps import Irreps
from mace_core.kernels.precision import Precision
from mace_core.kernels.protocol import KernelBackend
from mace_core.kernels.specs import (
    DistanceTransformSpec,
    KernelSpec,
    RadialBasisSpec,
    SphericalHarmonicsSpec,
)
from mace_core.quantities import element_table
from torch import Tensor

from mace_torch.backends import require_built
from mace_torch.kernels.dtypes import TORCH_DTYPES
from mace_torch.kernels.initialization import standard_normal_like
from mace_torch.nn.edges import EdgeInputs, edge_vectors
from mace_torch.nn.radial import AgnesiTransform, IdentityTransform, SoftTransform

__all__ = [
    "DistanceTransform",
    "EdgeEmbedding",
    "ElementEmbedding",
    "ElementEncoding",
    "RadialEmbeddingBlock",
]

DistanceTransform = IdentityTransform | AgnesiTransform | SoftTransform


@dataclass(frozen=True)
class ElementEncoding:
    """Each node's element, in the three forms a model reads it in.

    Attributes:
        index: ``[n_nodes]``, int64, each node's column of the element table.
        one_hot: ``[n_nodes, n_elements]``, the index as a one-hot, in the
            model's precision.
        features: ``[n_nodes, num_channels]``, the learned embedding of each
            node's element, the scalars the first layer reads.
    """

    index: Tensor
    one_hot: Tensor
    features: Tensor


class ElementEmbedding(torch.nn.Module):
    """The model's element table and the learned embedding of each element.

    It saves both. The table holds the elements it is built with in ascending
    atomic number, each once, and its order is the order of the weight's
    rows. A node's column is found by searching the table on every forward,
    so a loaded table takes effect at once. Atomic number 0, a padding atom,
    sorts below every element and takes the first column.

    The embedding is ``one_hot @ weight / sqrt(n_elements)``.

    Args:
        atomic_numbers: The elements, in any order and with any repeats.
        num_channels: The width of each element's embedding.
        precision: The dtype name the embedding and the one-hot are in.
    """

    #: ``[n_elements]``, int64, the element table.
    atomic_numbers: Tensor

    def __init__(
        self,
        atomic_numbers: Iterable[SupportsIndex],
        num_channels: int,
        precision: Precision,
    ) -> None:
        super().__init__()
        table = element_table(atomic_numbers)
        self.precision: Precision = precision
        self.num_elements = len(table)
        self.num_channels = num_channels
        #: What the first layer reads: ``num_channels`` scalars.
        self.irreps_out = Irreps.parse(f"{num_channels}x0e")
        self.normalization = 1.0 / math.sqrt(self.num_elements)
        self.register_buffer("atomic_numbers", torch.tensor(table, dtype=torch.int64))
        self.weight = torch.nn.Parameter(
            torch.zeros(self.num_elements, num_channels, dtype=TORCH_DTYPES[precision])
        )

    def forward(self, node_atomic_numbers: Tensor) -> ElementEncoding:
        """``node_atomic_numbers`` is ``[n_nodes]``, int64: 0 for a padding
        atom, an element of the table otherwise."""
        index = torch.searchsorted(self.atomic_numbers, node_atomic_numbers)
        one_hot = torch.nn.functional.one_hot(index, self.num_elements).to(
            self.weight.dtype
        )
        features = (one_hot @ self.weight) * self.normalization
        return ElementEncoding(index=index, one_hot=one_hot, features=features)

    def initialize_weights(self, seed: int) -> None:
        """A standard normal, unscaled, since the forward applies the fan-in."""
        with torch.no_grad():
            self.weight.copy_(standard_normal_like(self.weight, seed))

    def to_canonical(self) -> dict[str, Tensor]:
        """The element table and the embedding, ``[n_elements, num_channels]``,
        its rows in the table's order."""
        return {
            "atomic_numbers": self.atomic_numbers.detach(),
            "weight": self.weight.detach(),
        }

    def load_canonical(self, state: Mapping[str, Tensor]) -> None:
        """Put a saved table and embedding back.

        Raises:
            ValueError: If the saved table is not ascending with each element
                once. It is refused rather than sorted, since the saved
                weight's rows follow it. Nothing of this module is loaded then.
        """
        _check_saved_table(state["atomic_numbers"])
        with torch.no_grad():
            self.atomic_numbers.copy_(state["atomic_numbers"])
            self.weight.copy_(state["weight"])

    def extra_repr(self) -> str:
        return (
            f"atomic_numbers={self.atomic_numbers.tolist()}, "
            f"num_channels={self.weight.shape[1]}"
        )


def _check_saved_table(table: Tensor) -> None:
    """Raise unless a saved ``table`` is ascending with each element once."""
    entries = table.tolist()
    if list(entries) != list(element_table(entries)):
        raise ValueError(
            f"atomic_numbers: the element table {entries} is not strictly "
            f"ascending, so no model saved it. It is refused rather than "
            f"sorted: the saved weight's rows follow it, and sorting it would "
            f"move each row to another element."
        )


class RadialEmbeddingBlock(torch.nn.Module):
    """The radial basis and the cutoff envelope of every edge, with the
    distance transform.

    The basis and the envelope are one op, the one the backend built from a
    :data:`~mace_core.kernels.specs.RadialBasisSpec`; the block adds the
    distance transform, which the model holds.

    The envelope is computed on the **raw** edge lengths and the basis on the
    transformed ones. Both are returned, separately: the radial features
    ``[n_edges, num_basis]`` and the envelope ``[n_edges, 1]``. Each
    interaction multiplies the envelope in where its kind says.
    """

    def __init__(
        self,
        radial_basis: torch.nn.Module,
        distance_transform: DistanceTransform,
    ):
        super().__init__()
        self.radial = radial_basis
        self.distance_transform = distance_transform

    def forward(
        self,
        edge_lengths: torch.Tensor,
        node_atomic_numbers: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``edge_lengths`` is ``[n_edges, 1]`` in Angstrom.

        Returns ``(edge_radial_features, edge_cutoff)``: the bare basis on
        the transformed lengths, ``[n_edges, num_basis]``, and the envelope on
        the raw lengths, ``[n_edges, 1]``.
        """
        transformed = self.distance_transform(
            edge_lengths, node_atomic_numbers, edge_index
        )
        return self.radial(transformed, edge_lengths)


class EdgeEmbedding(torch.nn.Module):
    """What every layer reads off the edges: the spherical harmonics and the
    radial embedding.

    One forward gives one :class:`~mace_torch.nn.edges.EdgeInputs`, which
    computes each quantity the first time a layer reads it.

    Args:
        backend: The kernel backend.
        harmonics: The spherical harmonics of the edge directions.
        radial: The radial basis with its cutoff envelope.
        distance_transform: The transform of the lengths the basis is
            evaluated on, which the model holds.

    Raises:
        ValueError: If the harmonics and the radial basis differ in precision.
    """

    def __init__(
        self,
        backend: KernelBackend,
        harmonics: SphericalHarmonicsSpec,
        radial: RadialBasisSpec,
        distance_transform: DistanceTransform,
    ) -> None:
        super().__init__()
        if harmonics.precision != radial.precision:
            raise ValueError(
                f"the radial basis is built in {radial.precision!r} and the "
                f"spherical harmonics in {harmonics.precision!r}."
            )
        self.precision: Precision = radial.precision
        #: One copy of each degree of the edge attributes.
        self.edge_attribute_irreps = Irreps.spherical_harmonics(harmonics.lmax)
        #: The radial embedding's width.
        self.num_radial = radial.num_basis
        #: The kernel specifications every edge convolution starts from:
        #: the radial basis with its envelope, the harmonics and the distance
        #: transform. An interaction hands them to the span factory with its
        #: own.
        self.kernel_specs: tuple[KernelSpec, ...] = (
            radial,
            harmonics,
            DistanceTransformSpec(
                kind=distance_transform.kind, precision=radial.precision
            ),
        )
        self.spherical_harmonics = require_built(backend, harmonics)
        self.radial_embedding = RadialEmbeddingBlock(
            require_built(backend, radial), distance_transform
        )

    def forward(
        self, graph: Mapping[str, Tensor], sender: Tensor, receiver: Tensor
    ) -> EdgeInputs:
        """The edge vectors of ``graph``, with what every layer derives from
        them. ``sender`` and ``receiver`` are the rows of its edge index."""
        return EdgeInputs(
            edge_vectors(graph, sender, receiver),
            graph["node_atomic_numbers"],
            graph["edge_index"],
            self.spherical_harmonics,
            self.radial_embedding,
        )
