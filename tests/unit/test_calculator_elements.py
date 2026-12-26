"""Tests for element coverage validation in MACE calculators (#1917)."""

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk
from e3nn import o3

from mace import modules
from mace.calculators import MACECalculator, MagneticMACECalculator
from mace.tools import AtomicNumberTable


@pytest.fixture(scope="module", name="water_model")
def fixture_water_model():
    table = AtomicNumberTable([1, 8])
    torch.manual_seed(0)
    return modules.MACE(
        r_max=5.0,
        num_bessel=8,
        num_polynomial_cutoff=5,
        max_ell=2,
        interaction_cls=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        interaction_cls_first=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        num_interactions=2,
        num_elements=2,
        hidden_irreps=o3.Irreps("8x0e + 8x1o"),
        MLP_irreps=o3.Irreps("8x0e"),
        gate=torch.nn.functional.silu,
        atomic_energies=np.array([1.0, 3.0]),
        avg_num_neighbors=3.0,
        atomic_numbers=table.zs,
        correlation=2,
        radial_type="gaussian",
    ).double()


def _make_atoms(symbol: str) -> Atoms:
    if symbol == "Po":
        return bulk("Po", "sc", a=3.35)
    if symbol == "H2O":
        return Atoms(
            "H2O",
            positions=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
        )
    if symbol == "H2OPo":
        return Atoms(
            "H2OPo",
            positions=[
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
            ],
        )
    return Atoms(symbol, positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])


@pytest.mark.parametrize("calc_cls", [MACECalculator, MagneticMACECalculator])
@pytest.mark.parametrize(
    "structure,expected_pattern",
    [
        ("Po", r"^Po \(Z=84\) is not supported by this model, which covers: H, O$"),
        ("H2OPo", r"^Po \(Z=84\) is not supported by this model, which covers: H, O$"),
        (
            "CPo",
            r"^C \(Z=6\), Po \(Z=84\) are not supported by this model, which covers: H, O$",
        ),
    ],
)
def test_calculator_raises_clear_error_for_unsupported_elements(
    water_model, calc_cls, structure, expected_pattern, monkeypatch
):
    calc = calc_cls(models=water_model, device="cpu", default_dtype="float64")
    atoms = _make_atoms(structure)

    # Validation must fail before neighborhood/graph construction runs.
    monkeypatch.setattr(
        "mace.data.atomic_data.get_neighborhood",
        lambda *args, **kwargs: pytest.fail("get_neighborhood should not be called"),
    )

    atoms.calc = calc
    with pytest.raises(ValueError, match=expected_pattern):
        atoms.get_potential_energy()
    with pytest.raises(ValueError, match=expected_pattern):
        calc.get_descriptors(atoms)
    with pytest.raises(ValueError, match=expected_pattern):
        calc.get_hessian(atoms)
    if calc_cls is MACECalculator:
        with pytest.raises(ValueError, match=expected_pattern):
            calc.get_hessian_operator(atoms)


def test_calculator_allows_supported_elements(water_model):
    calc = MACECalculator(models=water_model, device="cpu", default_dtype="float64")
    atoms = _make_atoms("H2O")
    atoms.calc = calc
    energy = atoms.get_potential_energy()
    assert np.isfinite(energy)
