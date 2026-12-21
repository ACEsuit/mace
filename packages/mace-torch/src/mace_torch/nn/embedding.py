"""Node and edge embeddings: the element embedding and the edge embedding.

Both are the first thing a MACE model does with a graph. The element embedding
maps each atom's element to a vector of scalar channels. The edge embedding
holds what every layer reads off an edge: the spherical harmonics of its
direction, and the radial embedding, which maps its length to a vector of
radial features and the smooth cutoff envelope that goes with them.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import SupportsIndex

import torch
from mace_core.clebsch_gordan.irreps import Irreps
from mace_core.kernels.precision import Precision
from mace_core.kernels.specs import (
    DistanceTransformSpec,
    KernelSpec,
    RadialBasisSpec,
    SphericalHarmonicsSpec,
)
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
    "element_table",
]

DistanceTransform = IdentityTransform | AgnesiTransform | SoftTransform


#: The heaviest element an element table may hold.
_LAST_ELEMENT = 118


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

    It saves both: the table is fitted from the data or inherited from a
    foundation model, and the embedding is learned. The table holds the
    elements it is built with in ascending atomic number, each once, and its
    order is the order of the weight's rows. A node's column is
    found by searching the table, so the table this module holds, built with or
    loaded, is the one every forward uses, and nothing is derived from it and
    kept. Atomic number 0, a padding atom, sorts below every element and takes
    the first column.

    The embedding is ``one_hot @ weight / sqrt(n_elements)``, legacy's
    equivariant linear map on scalars with its fan-in applied in the forward.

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
        _check_saved_table(state["atomic_numbers"], "atomic_numbers")
        with torch.no_grad():
            self.atomic_numbers.copy_(state["atomic_numbers"])
            self.weight.copy_(state["weight"])

    def extra_repr(self) -> str:
        return (
            f"atomic_numbers={self.atomic_numbers.tolist()}, "
            f"num_channels={self.weight.shape[1]}"
        )


def element_table(atomic_numbers: Iterable[SupportsIndex]) -> tuple[int, ...]:
    """The elements ``atomic_numbers`` names, ascending and each once.

    Raises:
        ValueError: Naming ``atomic_numbers``, for the reasons
            :func:`_element_table` gives.
    """
    try:
        return _element_table(atomic_numbers)
    except ValueError as error:
        raise ValueError(f"atomic_numbers: {error}") from None


def _element_table(atomic_numbers: Iterable[SupportsIndex]) -> tuple[int, ...]:
    """The elements ``atomic_numbers`` names, ascending and each once.

    Raises:
        ValueError: If ``atomic_numbers`` is not an iterable of atomic
            numbers, names no element, or holds an entry that is not an
            integer from 1 to 118. Zero marks a padding atom and is never an
            element, and a boolean is not an integer here. A mapping, a string
            and bytes are refused rather than read as their keys, characters
            or bytes.
    """
    if isinstance(atomic_numbers, Tensor):
        atomic_numbers = atomic_numbers.tolist()
    if isinstance(atomic_numbers, (Mapping, str, bytes)):
        raise ValueError(
            f"the element table is a sequence of atomic numbers, not a "
            f"{type(atomic_numbers).__name__}."
        )
    try:
        entries = list(atomic_numbers)
    except TypeError:
        raise ValueError(
            f"the element table is a sequence of atomic numbers, not "
            f"{atomic_numbers!r}."
        ) from None
    invalid = [entry for entry in entries if not _is_integer(entry)]
    if invalid:
        raise ValueError(
            f"the element table {entries!r} holds {invalid!r}, which are not "
            f"atomic numbers."
        )
    numbers = [operator.index(entry) for entry in entries]
    if not numbers:
        raise ValueError(
            "the element table is empty; a model names at least one element."
        )
    outside = [z for z in numbers if not 1 <= z <= _LAST_ELEMENT]
    if outside:
        raise ValueError(
            f"the element table {numbers} holds {outside}, outside the atomic "
            f"numbers 1 to {_LAST_ELEMENT}. Padding atoms carry 0, which is "
            f"never an element."
        )
    return tuple(sorted(set(numbers)))


def _is_integer(entry: object) -> bool:
    """Whether ``entry`` has an exact integer value through ``__index__``, as a
    numpy integer does, and is not a boolean."""
    if isinstance(entry, bool):
        return False
    try:
        operator.index(entry)  # ty: ignore[invalid-argument-type]
    except TypeError:
        return False
    return True


def _check_saved_table(table: Tensor, name: str) -> None:
    """Raise, naming ``name``, unless a saved ``table`` is ascending with each
    element once."""
    entries = table.tolist()
    try:
        elements = _element_table(entries)
        if list(entries) != list(elements):
            raise ValueError(
                f"the element table {entries} is not strictly ascending, so "
                f"no model saved it. It is refused rather than sorted: the "
                f"saved weight's rows follow it, and sorting it would move "
                f"each row to another element."
            )
    except ValueError as error:
        raise ValueError(f"{name}: {error}") from None


class RadialEmbeddingBlock(torch.nn.Module):
    """The radial basis and the cutoff envelope of every edge, with the
    distance transform.

    The basis and the envelope are one op, the one the backend built from a
    :data:`~mace_core.kernels.specs.RadialBasisSpec`; the block adds the
    distance transform, which the model holds.

    The envelope is computed on the **raw** edge lengths and the basis on the
    transformed ones. Both are returned, always, and never their product: the
    radial features ``[n_edges, num_basis]`` and the envelope ``[n_edges, 1]``.
    Each interaction multiplies the envelope in where its kind says.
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

    It builds its two ops from their kernel specifications and owns them, as
    an interaction block owns its own. One forward gives one
    :class:`~mace_torch.nn.edges.EdgeInputs`, which computes each quantity
    the first time a layer reads it.

    Args:
        backend: The kernel backend. Consulted at construction only.
        harmonics: The spherical harmonics of the edge directions.
        radial: The radial basis with its cutoff envelope.
        distance_transform: The transform of the lengths the basis is
            evaluated on, which the model holds.
    """

    def __init__(
        self,
        backend,
        harmonics: SphericalHarmonicsSpec,
        radial: RadialBasisSpec,
        distance_transform: DistanceTransform,
    ) -> None:
        super().__init__()
        self.precision: Precision = radial.precision
        #: One copy of each degree of the edge attributes.
        self.edge_attribute_irreps = Irreps.spherical_harmonics(harmonics.lmax)
        #: The radial embedding's width.
        self.num_radial = radial.num_basis
        #: The kernel specifications of what every edge convolution starts
        #: from: the radial basis with its envelope, the harmonics and the
        #: distance transform, which is the kind ``none`` when the lengths
        #: are left as they are. An interaction hands them to the span
        #: factory with its own.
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
