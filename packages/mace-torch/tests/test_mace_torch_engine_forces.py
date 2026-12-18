"""The derivative engine: forces from the energy, the graph left as it was."""

import pytest
import torch
from conftest import assert_close, clusters, fp64_only, tiny_model
from mace_core.observables import (
    DEFAULT_CATALOGUE,
    InputSpec,
    ObservableCatalogue,
    ObservableSpec,
    uncomputable_reason,
)
from mace_core.outputs import MACEOutput
from mace_torch.physics import compute_outputs
from mace_torch.physics import outputs as engine

FORCES, STRESS = DEFAULT_CATALOGUE.requested_derivatives()

POSITIONS = InputSpec(name="pos", irreps="1o", per_atom=True, units="Å")


def _catalogue(*observables):
    return ObservableCatalogue(inputs=(POSITIONS,), observables=observables)


def _scalar(name, irreps="0e"):
    return ObservableSpec(
        name=name,
        irreps=irreps,
        per_atom=False,
        units="eV",
        derivatives=({"wrt": "pos"},),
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


def test_the_graph_is_read_and_never_written():
    model, graph = tiny_model(), clusters(0)
    before = {key: value.clone() for key, value in graph.items()}
    compute_outputs(model, graph, [FORCES], differentiated_twice=True)
    assert graph.keys() == before.keys()
    for key, value in graph.items():
        assert torch.equal(value, before[key]), key
    assert not graph["positions"].requires_grad


def test_the_forces_can_be_trained_on():
    model, graph = tiny_model(), clusters(0)
    forces = compute_outputs(model, graph, [FORCES], differentiated_twice=True).forces
    assert forces is not None
    forces.square().sum().backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and any(g.abs().sum() > 0 for g in gradients)


def test_without_derivatives_the_model_output_is_returned_as_it_is():
    model, graph = tiny_model(), clusters(0)
    output = compute_outputs(model, graph, [], differentiated_twice=False)
    assert output.forces is None
    energy, expected = output.total_energy, model(graph).total_energy
    assert energy is not None and expected is not None
    assert_close(energy.detach(), expected.detach())


def test_a_derivative_against_the_strain_is_refused_by_name():
    model, graph = tiny_model(), clusters(0)
    with pytest.raises(NotImplementedError, match=r"'stress'.*'strain'"):
        compute_outputs(model, graph, [STRESS], differentiated_twice=False)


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


def test_a_derivative_of_a_quantity_that_is_not_a_scalar_is_refused_by_name():
    (derivative,) = _catalogue(_scalar("moment", irreps="1o")).requested_derivatives()
    with pytest.raises(NotImplementedError, match=r"'moment'.*not a single scalar"):
        compute_outputs(
            _two_scalars,
            {"positions": torch.zeros(2, 3)},
            [derivative],
            differentiated_twice=False,
        )


def test_the_engine_differentiates_against_exactly_the_inputs_core_accepts():
    """The core predicate is torch-free and the engine holds the leaves: a
    widened predicate without a leaf, or a leaf the predicate refuses, fails
    here rather than computing the wrong gradient."""
    accepted = {
        spec.name
        for spec in DEFAULT_CATALOGUE.inputs
        if uncomputable_reason(DEFAULT_CATALOGUE.derivative("energy", spec.name))
        is None
    }
    assert accepted == set(engine._LEAVES)
