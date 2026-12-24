"""The irreps a readout of the node features gives.

A readout connects an irrep only to the same irrep. Read linearly, a layer
gives the irreps it carries; read through the gated middle, only those the
middle keeps too, and none without scalars for the gate to act on.
"""

from mace_core.clebsch_gordan.irreps import Irrep, Irreps

__all__ = ["gated_middle", "reachable_irreps"]


def gated_middle(mlp_irreps: str, irreps_out: str) -> str:
    """The terms of ``mlp_irreps`` whose irrep ``irreps_out`` has; ``""``
    when none is left."""
    produced = {irrep for _, irrep in Irreps.parse(irreps_out).terms}
    return "+".join(
        f"{multiplicity}x{irrep}"
        for multiplicity, irrep in Irreps.parse(mlp_irreps).terms
        if irrep in produced
    )


def reachable_irreps(
    irreps_in: str, irreps_out: str, middle: str, *, gated: bool
) -> set[Irrep]:
    """The irreps of ``irreps_out`` a readout of ``irreps_in`` gives, linearly
    or through the gated ``middle``."""
    available = {irrep for _, irrep in Irreps.parse(irreps_in).terms}
    reachable = available & {irrep for _, irrep in Irreps.parse(irreps_out).terms}
    if not gated:
        return reachable
    if not middle or Irrep(0, 1) not in available:
        return set()
    return reachable & {irrep for _, irrep in Irreps.parse(middle).terms}
