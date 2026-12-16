"""What a neighbour-list provider declares about its output.

A provider declares a :class:`NeighborListCapabilities` as its optional
``capabilities`` attribute: the device kinds its edges can live on, and what
its edge list guarantees before any adapter. One that declares none searches
on the host and guarantees nothing, which every provider can do.
"""

from __future__ import annotations

from dataclasses import field
from typing import Annotated, Any

from pydantic import Field
from pydantic.dataclasses import dataclass

from mace_core.kernels.capabilities import EDGE_FEATURES, EdgeFeature

__all__ = ["LIST_FEATURES", "NeighborListCapabilities", "neighbor_capabilities"]

#: The features an edge list can carry by itself. The runs are fields an
#: :class:`~mace_core.edges.EdgeOrder` builds on the batch, not a property of
#: a list.
LIST_FEATURES: frozenset[str] = frozenset(
    feature for feature in EDGE_FEATURES if not feature.endswith("_runs")
)


@dataclass(frozen=True)
class NeighborListCapabilities:
    """What a neighbour-list provider declares about its output.

    A frozen pydantic dataclass: a set or list given for a frozenset is kept
    as one, and a value outside its type is refused on construction.

    Attributes:
        devices: Device kinds its output can live on (``"cpu"``, ``"cuda"``),
            at least one. A provider of ``mace.neighbor_backends.torch`` lists
            every kind it searches on; the host is the default.
        features: What its edge list guarantees before any adapter, from
            :data:`LIST_FEATURES`.
    """

    devices: Annotated[frozenset[str], Field(min_length=1)] = field(
        default_factory=lambda: frozenset({"cpu"})
    )
    features: frozenset[EdgeFeature] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        beyond = sorted(self.features - LIST_FEATURES)
        if beyond:
            raise ValueError(
                f"a neighbour-list provider declares {beyond}. Runs are fields an "
                f"EdgeOrder builds on the batch, so a list guarantees only "
                f"{sorted(LIST_FEATURES)}."
            )


def neighbor_capabilities(backend: Any, name: str) -> NeighborListCapabilities:
    """What ``backend`` declares as its ``capabilities``, or the default.

    Args:
        backend: A built provider.
        name: The name it is registered under, for the message.

    Raises:
        ValueError: if it declares something that is not a
            :class:`NeighborListCapabilities`.
    """
    declared = getattr(backend, "capabilities", None)
    if declared is None:
        return NeighborListCapabilities()
    if not isinstance(declared, NeighborListCapabilities):
        raise ValueError(
            f"the neighbour-list provider {name!r} declares capabilities "
            f"{declared!r}, which is not a NeighborListCapabilities."
        )
    return declared
