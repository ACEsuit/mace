"""The padding policies: how a batch is padded to fixed or bucketed sizes.

They sit below :mod:`mace_core.graph.info`, since a padded batch's
:class:`~mace_core.graph.PaddingInfo` records the policy it was padded under,
and :mod:`mace_core.graph.padding` applies them.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from mace_core.config.base import ConfigSection

__all__ = ["AutoPadding", "FixedPadding", "NoPadding", "PaddingPolicy"]


class NoPadding(ConfigSection):
    """Leave the batch as it is: dynamic shapes, eager training."""

    kind: Literal["none"] = "none"


class FixedPadding(ConfigSection):
    """Pad every batch to the same sizes.

    Attributes:
        nodes_budget: Padded node count.
        edges_budget: Padded edge count.
        graphs_budget: Padded structure count.
        extra_budgets: Padded size of each own dimension of the layout's batch
            requirements, by name (``<prefix>:<name>``). Fixed before the
            first step, like the other three.
        on_overflow: ``grow`` raises a budget a batch does not fit to the
            smallest that fits, which costs one recompile; ``error`` raises
            :class:`PaddingOverflowError`.
    """

    kind: Literal["fixed"] = "fixed"
    nodes_budget: int = Field(ge=1)
    edges_budget: int = Field(ge=0)
    graphs_budget: int = Field(ge=1)
    extra_budgets: dict[str, Annotated[int, Field(ge=1)]] = Field(default_factory=dict)
    on_overflow: Literal["grow", "error"] = "grow"


class AutoPadding(ConfigSection):
    """Size the budgets from the batch as the frozen calculator does: the edge
    budget is ``int(n_edges * headroom)`` rounded up to a multiple of
    ``edge_multiple``, and when that leaves padding edges they go on one
    padding structure with one atom. A batch requirement's own dimension is
    sized by the same rule. A batch whose edges were searched and that has no
    edge and no own dimension is not padded. A batch built without edges, for
    a device search, keeps one padding atom and structure for the padding
    edges the join adds (:func:`~mace_core.graph.reserves_padding_atom`).

    Attributes:
        edge_multiple: The edge budget is a multiple of this.
        headroom: The real edge count is scaled by this, then truncated,
            before rounding up.
    """

    kind: Literal["auto"] = "auto"
    edge_multiple: int = Field(default=64, ge=1)
    headroom: float = Field(default=1.25, ge=1.0, allow_inf_nan=False)


PaddingPolicy = Annotated[
    NoPadding | FixedPadding | AutoPadding, Field(discriminator="kind")
]
