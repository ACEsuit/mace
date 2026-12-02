"""Experimental, non-self-consistent local multipole models (ELEC-3)."""

from typing import Annotated, Literal

from pydantic import Field, model_validator

from mace_core.config.base import ConfigSection


def check_atomic_input_name(name: str) -> None:
    """Refuse a per-atom custom input named like something the graph or the
    data already carries.

    Such an input is batched as an embedding feature beside the graph, so its
    name cannot be a graph schema key, a default property such as ``charges``
    or ``total_charge``, or a field of the structure itself.

    Raises:
        ValueError: naming the input.
    """
    from mace_core.data.configuration import RESERVED_PROPERTY_NAMES
    from mace_core.elements.default_keys import DefaultKeys
    from mace_core.graph.layout import feature_field
    from mace_core.graph.schema import GRAPH_CORE

    if (
        not name
        or "." in name
        or name in RESERVED_PROPERTY_NAMES
        or name in GRAPH_CORE
        or name in {key.convention_name for key in DefaultKeys}
    ):
        raise ValueError(
            f"{name!r} cannot name a per-atom input: an input needs a name of "
            f"its own, e.g. oxidation_state; graph fields, default properties "
            f"and dotted names are reserved"
        )
    feature_field(name, "atom", ())


class LocalChargeConfig(ConfigSection):
    """Direct local multipoles; widths in Å, density components in e Å**l."""

    kind: Literal["lc_mace"] = "lc_mace"
    multipole_max_l: int = Field(default=0, ge=0, le=1)
    multipole_width: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    energy_self_interaction: bool = False


class LocalSplitChargeConfig(ConfigSection):
    """Conservative bond transfers around supplied formal charges, in e.

    Choose either a declared per-atom input or a table keyed by atomic number.
    Formal charges are inputs, never fitted targets or an inferred total.
    """

    kind: Literal["lsc_mace"] = "lsc_mace"
    multipole_max_l: int = Field(default=0, ge=0, le=1)
    multipole_width: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    energy_self_interaction: bool = False
    formal_charge_input: str | None = None
    formal_charges: dict[int, Annotated[float, Field(allow_inf_nan=False)]] | None = (
        None
    )
    transfer: Literal["plain", "oxidation_dependent"] = "plain"
    oxidation_mixer: Literal["none", "sum", "product"] = "none"
    oxidation_range: tuple[
        Annotated[float, Field(allow_inf_nan=False)],
        Annotated[float, Field(allow_inf_nan=False)],
    ] = (-4.0, 4.0)
    polarizability: bool = False

    @model_validator(mode="after")
    def _one_charge_source(self):
        if self.oxidation_range[0] >= self.oxidation_range[1]:
            raise ValueError("local_sources.oxidation_range requires lower < upper")
        if (
            self.transfer == "plain"
            and self.oxidation_mixer == "none"
            and self.oxidation_range != (-4.0, 4.0)
        ):
            raise ValueError(
                "local_sources.oxidation_range requires an oxidation mixer "
                "or transfer='oxidation_dependent'"
            )
        if (self.formal_charge_input is None) == (self.formal_charges is None):
            raise ValueError(
                "local_sources requires exactly one of formal_charge_input "
                "(a declared per-atom input) or formal_charges (atomic number → e)"
            )
        if self.formal_charge_input is not None:
            check_atomic_input_name(self.formal_charge_input)
        if self.formal_charges is not None and (
            not self.formal_charges
            or any(not 1 <= number <= 118 for number in self.formal_charges)
        ):
            raise ValueError("formal_charges requires atomic numbers in [1, 118]")
        return self


LocalSourcesConfig = Annotated[
    LocalChargeConfig | LocalSplitChargeConfig, Field(discriminator="kind")
]
