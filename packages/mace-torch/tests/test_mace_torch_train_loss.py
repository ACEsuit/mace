"""The weighted loss: every weight a batch carries, and the per-atom
normalisation of a quantity of a whole structure."""

import pytest
import torch
from mace_core.graph.layout import STRUCTURE_WEIGHT, weight_key
from mace_core.observables import DEFAULT_CATALOGUE, ObservableSpec
from mace_core.outputs import MACEOutput
from mace_torch.train import weighted_loss

ENERGY = DEFAULT_CATALOGUE.observable("energy")
FORCES, STRESS = DEFAULT_CATALOGUE.requested_derivatives()

#: Two structures, of two atoms and of three.
GRAPH = {"ptr": torch.tensor([0, 2, 5]), "batch": torch.tensor([0, 0, 1, 1, 1])}


def _batch(
    structure_weight=(1.0, 1.0), energy_weight=(1.0, 1.0), forces_weight=(1.0, 1.0)
):
    """Energies off by 2 and by 3, one per atom of each structure, and every
    force component off by 1."""
    output = MACEOutput(total_energy=torch.tensor([2.0, 3.0]), forces=torch.ones(5, 3))
    targets = {
        STRUCTURE_WEIGHT: torch.tensor(structure_weight),
        "energy": torch.zeros(2),
        weight_key("energy"): torch.tensor(energy_weight),
        "forces": torch.zeros(5, 3),
        weight_key("forces"): torch.tensor(forces_weight),
    }
    return output, targets


def test_an_energy_is_compared_per_atom():
    output, targets = _batch()
    assert weighted_loss(output, GRAPH, targets, [(ENERGY, 1.0)]) == pytest.approx(1.0)


def test_the_loss_weight_scales_its_term():
    output, targets = _batch()
    loss = weighted_loss(output, GRAPH, targets, [(ENERGY, 2.0), (FORCES, 10.0)])
    assert loss == pytest.approx(2.0 + 10.0)


def test_a_structure_of_weight_zero_does_not_train():
    output, targets = _batch(structure_weight=(0.0, 1.0))
    assert weighted_loss(output, GRAPH, targets, [(ENERGY, 1.0)]) == pytest.approx(0.5)
    # Its atoms' forces take the structure's weight: 3 of 5 atoms count.
    assert weighted_loss(output, GRAPH, targets, [(FORCES, 1.0)]) == pytest.approx(0.6)


def test_a_label_weight_scales_only_its_own_label():
    output, targets = _batch(energy_weight=(0.25, 1.0), forces_weight=(0.0, 1.0))
    assert weighted_loss(output, GRAPH, targets, [(ENERGY, 1.0)]) == pytest.approx(
        0.625
    )
    assert weighted_loss(output, GRAPH, targets, [(FORCES, 1.0)]) == pytest.approx(0.6)


def test_a_stress_label_of_a_structure_with_no_periodic_axis_does_not_train():
    """The engine reports no stress for it, so its label has nothing to be
    compared with. One periodic axis is enough. A stress is not compared per
    atom: it does not grow with the structure."""
    output = MACEOutput(stress=torch.ones(2, 3, 3))
    targets = {
        STRUCTURE_WEIGHT: torch.ones(2),
        "stress": torch.zeros(2, 3, 3),
        weight_key("stress"): torch.ones(2),
    }
    pbc = torch.tensor([[False, False, True], [False, False, False]])
    graph = {**GRAPH, "pbc": pbc}
    assert weighted_loss(output, graph, targets, [(STRESS, 1.0)]) == pytest.approx(0.5)
    targets["stress"][1] = 7.0
    assert weighted_loss(output, graph, targets, [(STRESS, 1.0)]) == pytest.approx(0.5)


def test_a_quantity_is_per_volume_by_its_declaration_and_not_its_name():
    cauchy = STRESS.model_copy(update={"name": "cauchy_stress"})
    plain = STRESS.model_copy(update={"per_volume": False})
    pbc = torch.tensor([[False, False, True], [False, False, False]])
    graph = {**GRAPH, "pbc": pbc}

    def loss(declaration):
        name = declaration.name
        targets = {
            STRUCTURE_WEIGHT: torch.ones(2),
            name: torch.zeros(2, 3, 3),
            weight_key(name): torch.ones(2),
        }
        output = MACEOutput()
        output.set(name, torch.ones(2, 3, 3))
        return weighted_loss(output, graph, targets, [(declaration, 1.0)])

    assert loss(cauchy) == pytest.approx(0.5)
    # Per atom and on both structures: (1/4 + 1/9) / 2.
    assert loss(plain) == pytest.approx((1 / 4 + 1 / 9) / 2)


DIPOLE = ObservableSpec(name="dipole", irreps="1o", per_atom=False, units="e*Å")


@pytest.mark.parametrize(
    ("dipole_weight", "expected"), [((1.0, 1.0), 1.0), ((0.0, 1.0), 0.5)]
)
def test_a_vector_of_a_whole_structure_is_compared_per_atom(dipole_weight, expected):
    """Dipoles off by 2 and by 3 in every component, over two and three atoms."""
    output = MACEOutput(
        dipole=torch.tensor([[2.0, 2.0, 2.0], [3.0, 3.0, 3.0]]),
    )
    targets = {
        STRUCTURE_WEIGHT: torch.ones(2),
        "dipole": torch.zeros(2, 3),
        weight_key("dipole"): torch.tensor(dipole_weight),
    }
    loss = weighted_loss(output, GRAPH, targets, [(DIPOLE, 1.0)])
    assert loss == pytest.approx(expected)
