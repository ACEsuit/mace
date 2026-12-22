"""The derivative engine: forces from the energy, the graph left as it was."""

import pytest
import torch
from conftest import assert_close, clusters, fp64_only, tiny_model
from mace_core.observables import (
    DEFAULT_CATALOGUE,
    InputSpec,
    ObservableCatalogue,
    ObservableSpec,
)
from mace_core.outputs import MACEOutput
from mace_torch.physics import compute_outputs

FORCES, _ = DEFAULT_CATALOGUE.requested_derivatives()

POSITIONS = InputSpec(name="positions", irreps="1o", per_atom=True, units="Å")


def _catalogue(*observables):
    return ObservableCatalogue(inputs=(POSITIONS,), observables=observables)


def _scalar(name, irreps="0e"):
    return ObservableSpec(
        name=name,
        irreps=irreps,
        per_atom=False,
        units="eV",
        derivatives=({"wrt": "positions"},),
    )


def _two_scalars(graph):
    """A model of two scalars of the positions with known gradients, sharing
    an intermediate that saves tensors for its backward: the sum of the
    squares of ``sin(positions)`` and of their cubes."""
    sine = graph["positions"].sin()
    return MACEOutput(
        total_energy=sine.square().sum().reshape(1),
        extras={"charge": sine.pow(3).sum().reshape(1)},
    )


@fp64_only
def test_the_forces_are_minus_the_gradient_of_the_energy(dtype):
    """Central differences of the energy, one coordinate at a time."""
    model, graph = tiny_model(), clusters(0, 1)
    forces = compute_outputs(model, graph, [FORCES], differentiated_twice=False).forces
    step = 1e-5
    expected = torch.zeros_like(graph["positions"])
    for atom in range(graph["positions"].shape[0]):
        for axis in range(3):
            energies = []
            for sign in (1, -1):
                moved = graph["positions"].clone()
                moved[atom, axis] += sign * step
                energies.append(model({**graph, "positions": moved}).total_energy.sum())
            expected[atom, axis] = -(energies[0] - energies[1]) / (2 * step)
    torch.testing.assert_close(forces, expected, atol=1e-7, rtol=1e-6)


def test_the_forces_can_be_trained_on():
    model, graph = tiny_model(), clusters(0)
    forces = compute_outputs(model, graph, [FORCES], differentiated_twice=True).forces
    assert forces is not None
    forces.square().sum().backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and any(g.abs().sum() > 0 for g in gradients)


def test_without_derivatives_only_the_model_output_is_returned():
    model, graph = tiny_model(), clusters(0)
    output = compute_outputs(model, graph, [], differentiated_twice=False)
    assert output.forces is None
    energy, expected = output.total_energy, model(graph).total_energy
    assert energy is not None and expected is not None
    assert_close(energy, expected.detach())


def test_an_energy_alone_is_attached_only_to_be_trained_on():
    model, graph = tiny_model(), clusters(0)

    def energy(differentiated_twice):
        output = compute_outputs(
            model, graph, [], differentiated_twice=differentiated_twice
        )
        assert output.total_energy is not None
        return output.total_energy

    assert not energy(False).requires_grad
    assert energy(True).requires_grad
    with torch.no_grad():
        assert not energy(True).requires_grad


def test_an_output_the_model_did_not_compute_is_detached_too():
    """Such as a weight returned as it is, which calling the model with
    gradients off does not detach."""
    weight = torch.ones(1, requires_grad=True)
    output = compute_outputs(
        lambda graph: MACEOutput(total_energy=weight),
        {},
        [],
        differentiated_twice=False,
    )
    assert output.total_energy is not None
    assert not output.total_energy.requires_grad
    with torch.no_grad():
        output = compute_outputs(
            lambda graph: MACEOutput(total_energy=weight),
            {},
            [],
            differentiated_twice=True,
        )
    assert output.total_energy is not None
    assert not output.total_energy.requires_grad


@pytest.mark.parametrize("differentiated_twice", [False, True])
def test_two_differentiated_scalars_each_get_their_own_gradient(differentiated_twice):
    derivatives = _catalogue(
        _scalar("energy"), _scalar("charge")
    ).requested_derivatives()
    positions = torch.arange(6, dtype=torch.float64).reshape(2, 3) / 7
    output = compute_outputs(
        _two_scalars,
        {"positions": positions},
        derivatives,
        differentiated_twice=differentiated_twice,
    )
    by_name = {derivative.of: derivative for derivative in derivatives}
    sine, cosine = positions.sin(), positions.cos()
    torch.testing.assert_close(
        output.get(by_name["energy"].name),
        by_name["energy"].sign * 2 * sine * cosine,
    )
    torch.testing.assert_close(
        output.get(by_name["charge"].name),
        by_name["charge"].sign * 3 * sine.square() * cosine,
    )


def test_any_declared_input_the_graph_carries_is_differentiated_against():
    field = InputSpec(name="field", irreps="1o", per_atom=False, units="V/Å")
    energy = ObservableSpec(
        name="energy",
        irreps="0e",
        per_atom=False,
        units="eV",
        derivatives=({"wrt": "field", "name": "polarization", "sign": -1},),
    )
    (polarization,) = ObservableCatalogue(
        inputs=(POSITIONS, field), observables=(energy,)
    ).requested_derivatives()
    graph = {"field": torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])}

    def model(graph):
        return MACEOutput(total_energy=graph["field"].square().sum(-1))

    output = compute_outputs(model, graph, [polarization], differentiated_twice=False)
    assert_close(output.get("polarization"), -2 * graph["field"])


def test_a_derivative_of_a_per_atom_scalar_is_refused():
    """One backward pass gives the sum over the atoms, not one value each."""
    site_energy = ObservableSpec(
        name="site_energy",
        irreps="0e",
        per_atom=True,
        units="eV",
        derivatives=({"wrt": "strain"},),
    )
    (derivative,) = ObservableCatalogue(
        inputs=DEFAULT_CATALOGUE.inputs, observables=(site_energy,)
    ).requested_derivatives()
    with pytest.raises(NotImplementedError, match="not a single scalar per structure"):
        compute_outputs(_two_scalars, {}, [derivative], differentiated_twice=False)


def test_a_derivative_of_a_quantity_that_is_not_a_scalar_is_refused_by_name():
    (derivative,) = _catalogue(_scalar("moment", irreps="1o")).requested_derivatives()
    with pytest.raises(NotImplementedError, match=r"'moment'.*not a single scalar"):
        compute_outputs(
            _two_scalars,
            {"positions": torch.zeros(2, 3)},
            [derivative],
            differentiated_twice=False,
        )
