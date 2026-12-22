"""What a neighbour-list provider declares about its output.

A provider declares a :class:`NeighborListCapabilities` as its optional
``capabilities`` attribute: the device kinds its edges can live on. One that
declares none searches on the host, which every provider can do.
"""

from __future__ import annotations

from dataclasses import field
from typing import Annotated, Any

from pydantic import Field
from pydantic.dataclasses import dataclass

__all__ = ["NeighborListCapabilities", "neighbor_capabilities"]


@dataclass(frozen=True)
class NeighborListCapabilities:
    """What a neighbour-list provider declares about its output.

    A frozen pydantic dataclass: a set or list given for a frozenset is kept
    as one, and a value outside its type is refused on construction.

    Attributes:
        devices: Device kinds its output can live on (``"cpu"``, ``"cuda"``),
            at least one. A provider of ``mace.neighbor_backends.torch`` lists
            every kind it searches on; the host is the default.
    """

    devices: Annotated[frozenset[str], Field(min_length=1)] = field(
        default_factory=lambda: frozenset({"cpu"})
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
