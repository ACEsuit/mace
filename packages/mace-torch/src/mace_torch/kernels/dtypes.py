"""Precision names bound to torch dtypes, for the device a model is built for.

:mod:`mace_core` names a dtype and never holds a framework's dtype object. This
module turns the names a model is configured with into torch dtypes, and is the
one place that knows which devices hold float64, so that a model's dtypes are
resolved once, when it is built, and every module is handed the result.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import torch

__all__ = [
    "TORCH_DTYPES",
    "ModelDtypes",
    "holds_float64",
    "model_dtypes",
    "torch_dtype",
]

#: The torch dtype of each precision name a model computes in.
TORCH_DTYPES = {"float64": torch.float64, "float32": torch.float32}

#: Device types that cannot hold a float64 tensor.
_NO_FLOAT64 = frozenset({"mps"})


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


def holds_float64(device: torch.device | str) -> bool:
    """Whether a tensor on ``device`` can be float64. MPS cannot."""
    return torch.device(device).type not in _NO_FLOAT64


@dataclass(frozen=True)
class ModelDtypes:
    """The dtypes a model is built with, for one device.

    Attributes:
        compute: The dtype of the inputs, the weights and every sum over a
            structure.
        node_energies: The dtype the per-atom energies are added up and
            returned in, never narrower than ``compute``.
        isolated_atom_energies: The dtype of the E0 table: float64 on a device
            that holds it, whatever the model computes in, since an
            isolated-atom energy of thousands of eV rounded at build is not
            recovered by a later cast.
    """

    compute: torch.dtype
    node_energies: torch.dtype
    isolated_atom_energies: torch.dtype


def model_dtypes(
    precision: str = "float64",
    node_energy_dtype: str = "float64",
    device: torch.device | str = "cpu",
) -> ModelDtypes:
    """A model's dtypes on ``device``, from the names it is configured with.

    On a device without float64, float64 per-atom energies fall back to
    ``precision`` with a warning, as the frozen tree's ``safe_double`` does,
    and the E0 table is held at ``precision`` too. A model computed in float64
    cannot fall back, and is refused there.

    Raises:
        ValueError: If a name is not one a model computes in, if
            ``node_energy_dtype`` is narrower than ``precision``, or if
            ``precision`` is float64 on a device without it.
    """
    compute = torch_dtype(precision, "precision")
    node_energies = torch_dtype(node_energy_dtype, "node_energy_dtype")
    if node_energies.itemsize < compute.itemsize:
        raise ValueError(
            f"node_energy_dtype={node_energy_dtype!r} is narrower than "
            f"precision={precision!r}; the per-atom energies are added up at "
            f"least as wide as they are computed."
        )
    if holds_float64(device):
        return ModelDtypes(compute, node_energies, torch.float64)
    device_type = torch.device(device).type
    if compute == torch.float64:
        raise ValueError(
            f"precision='float64' on {device_type}, which has no float64; "
            f"build the model in 'float32' there."
        )
    if node_energies == torch.float64:
        warnings.warn(
            f"{device_type} has no float64: the isolated-atom energies are "
            f"held, and the per-atom energies added up, in {precision!r}.",
            stacklevel=2,
        )
    return ModelDtypes(compute, compute, compute)
