"""Precision names bound to torch dtypes, for the device a model is built for.

:mod:`mace_core` names a dtype and never holds a framework's dtype object. This
module turns the names a model is configured with into torch dtypes, and is the
one place that knows which devices hold float64, so that a model's dtypes can
be resolved once, before it is built.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import cast

import torch
from mace_core.kernels.precision import ModelPrecision, Precision

__all__ = [
    "TORCH_DTYPES",
    "ModelDtypes",
    "holds_float64",
    "model_dtypes",
    "torch_dtype",
]

#: The torch dtype of each precision name a model computes in, one entry per
#: :data:`~mace_core.kernels.precision.ModelPrecision`. Keyed by the per-op
#: :data:`Precision` because every op looks its own precision up here.
TORCH_DTYPES: dict[Precision, torch.dtype] = {
    "float64": torch.float64,
    "float32": torch.float32,
}

#: Device types that cannot hold a float64 tensor.
_NO_FLOAT64 = frozenset({"mps"})


def holds_float64(device: torch.device | str) -> bool:
    """Whether a tensor on ``device`` can be float64."""
    return torch.device(device).type not in _NO_FLOAT64


def torch_dtype(name: str, argument: str = "precision") -> torch.dtype:
    """The torch dtype of a precision name.

    Raises:
        ValueError: Naming ``argument``, if the name is not one a model
            computes in.
    """
    if name not in TORCH_DTYPES:
        raise ValueError(
            f"{argument}={name!r} is not one of the dtypes a model computes in, "
            f"{sorted(TORCH_DTYPES)}."
        )
    return TORCH_DTYPES[name]


@dataclass(frozen=True)
class ModelDtypes:
    """The dtypes a model is built with, and the device they were resolved for.

    Attributes:
        compute: The dtype of the inputs, the weights and every sum over a
            structure.
        node_energies: The dtype the per-atom energies are added up and
            returned in, and the sums of a structure's total energy are
            taken in, never narrower than ``compute``.
        isolated_atom_energies: The dtype of the E0 table: float64 on a device
            that holds it, whatever the model computes in, since an
            isolated-atom energy of thousands of eV rounded at build is not
            recovered by a later cast.
        device: Where the model lives. A device without float64 is refused
            any dtype of eight bytes.
    """

    compute: torch.dtype
    node_energies: torch.dtype
    isolated_atom_energies: torch.dtype
    device: torch.device = field(kw_only=True)

    @property
    def precision(self) -> ModelPrecision:
        """The name of ``compute``, which the ops a model builds take."""
        return cast(
            "ModelPrecision",
            next(name for name, dtype in TORCH_DTYPES.items() if dtype == self.compute),
        )

    def __post_init__(self) -> None:
        computed_in = set(TORCH_DTYPES.values())
        for name in ("compute", "node_energies", "isolated_atom_energies"):
            value = getattr(self, name)
            if value not in computed_in:
                raise ValueError(
                    f"{name}={value} is not one of the dtypes a model computes "
                    f"in, {sorted(map(str, computed_in))}."
                )
            if value.itemsize < self.compute.itemsize:
                raise ValueError(
                    f"{name}={value} is narrower than compute={self.compute}; "
                    f"energies are held and added up at least as wide as they "
                    f"are computed."
                )
            if not holds_float64(self.device) and value.itemsize == 8:
                raise ValueError(
                    f"{name}={value} on {self.device.type}, which has no float64; "
                    f"build the model in 'float32' there."
                )


def model_dtypes(
    precision: str, node_energy_dtype: str, device: torch.device | str
) -> ModelDtypes:
    """A model's dtypes on ``device``, from the names it is configured with.

    On a device without float64 (MPS), the E0 table and float64 per-atom
    energies fall back to ``precision`` with a warning, as the frozen tree's
    ``safe_double`` does. A model computed in float64 cannot fall back, and is
    refused there by :class:`ModelDtypes`.

    Raises:
        ValueError: If a name is not one a model computes in, or, from
            :class:`ModelDtypes`, if ``node_energy_dtype`` is narrower than
            ``precision`` or ``precision`` is float64 on a device without it.
    """
    compute = torch_dtype(precision, "precision")
    node_energies = torch_dtype(node_energy_dtype, "node_energy_dtype")
    device = torch.device(device)
    if holds_float64(device):
        return ModelDtypes(compute, node_energies, torch.float64, device=device)
    narrowed = ModelDtypes(compute, compute, compute, device=device)
    held_narrower = "the isolated-atom energies are held"
    if node_energies == torch.float64:
        held_narrower += ", and the per-atom energies added up,"
    warnings.warn(
        f"{device.type} has no float64: {held_narrower} in {precision!r}.",
        stacklevel=2,
    )
    return narrowed
