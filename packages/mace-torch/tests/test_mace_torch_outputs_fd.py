"""The derivative engine under strain: the stress against finite differences
and against an energy with a known strain derivative."""

import gc
import itertools
import weakref

import numpy as np
import pytest
import torch
from conftest import ELEMENTS, R_MAX, assert_close, fp64_only, tiny_model
from mace_core.observables import DEFAULT_CATALOGUE, InputSpec, ObservableCatalogue
from mace_core.outputs import MACEOutput
from mace_torch.nn.edges import edge_vectors
from mace_torch.physics import apply_strain, compute_outputs, engine_function

FORCES, STRESS = DEFAULT_CATALOGUE.requested_derivatives()


def crystals(*seeds, n_atoms=3):
    """Triclinic periodic structures batched, then one molecule with a zero
    cell. Every pair of an atom and an image closer than the cutoff is an
    edge."""
    dtype = torch.get_default_dtype()
    fields = {key: [] for key in ("positions", "senders", "receivers", "unit_shifts")}
    cells, ptr = [], [0]
    for seed in (*seeds, None):
        rng = np.random.default_rng(seed)
        periodic = seed is not None
        cell = (3.4 * np.eye(3) + rng.uniform(-0.4, 0.4, (3, 3))) * periodic
        positions = rng.uniform(0, 1, (n_atoms, 3)) @ (cell if periodic else np.eye(3))
        for image in itertools.product((-1, 0, 1) if periodic else (0,), repeat=3):
            vectors = positions[None] - positions[:, None] + np.array(image) @ cell
            lengths = np.linalg.norm(vectors, axis=-1)
            sender, receiver = np.nonzero((lengths < R_MAX) & (lengths > 0))
            fields["senders"].append(sender + ptr[-1])
            fields["receivers"].append(receiver + ptr[-1])
            fields["unit_shifts"].append(np.tile(image, (len(sender), 1)))
        fields["positions"].append(positions)
        cells.append(cell)
        ptr.append(ptr[-1] + n_atoms)
    stacked = {key: np.concatenate(value) for key, value in fields.items()}
    batch = np.repeat(np.arange(len(cells)), n_atoms)
    cell = torch.tensor(np.stack(cells), dtype=dtype)
    unit_shifts = torch.tensor(stacked["unit_shifts"], dtype=dtype)
    return {
        "positions": torch.tensor(stacked["positions"], dtype=dtype),
        "node_atomic_numbers": torch.tensor(ELEMENTS)[torch.arange(len(batch)) % 3],
        "edge_index": torch.tensor(
            np.stack([stacked["senders"], stacked["receivers"]])
        ),
        "unit_shifts": unit_shifts,
        "shifts": torch.einsum(
            "ei,eij->ej", unit_shifts, cell[batch[stacked["senders"]]]
        ),
        "cell": cell,
        "pbc": torch.tensor([[seed is not None] * 3 for seed in (*seeds, None)]),
        "batch": torch.tensor(batch),
        "ptr": torch.tensor(ptr),
    }


def deformed(graph, deformation):
    """``graph`` with every position and cell vector times ``deformation``,
    written out here and not through the engine."""
    cell = graph["cell"] @ deformation
    sender = graph["edge_index"][0]
    return {
        **graph,
        "positions": graph["positions"] @ deformation,
        "cell": cell,
        "shifts": torch.einsum(
            "ei,eij->ej", graph["unit_shifts"], cell[graph["batch"][sender]]
        ),
    }


def springs(graph):
    """Half the sum of the squared edge lengths of each structure, whose
    strain derivative is the sum of the edges' outer products."""
    sender, receiver = graph["edge_index"]
    squared = edge_vectors(graph, sender, receiver).square().sum(-1)
    energy = torch.zeros(graph["cell"].shape[0], dtype=squared.dtype)
    return MACEOutput(
        total_energy=energy.index_add(0, graph["batch"][sender], squared) / 2
    )


def computed(model, graph, derivatives, *, differentiated_twice=False):
    """The engine's outputs by observable name."""
    output = compute_outputs(
        model, graph, derivatives, differentiated_twice=differentiated_twice
    )
    values = {name: output.get(name) for name in output.names()}
    return {name: value for name, value in values.items() if value is not None}


def volumes(graph):
    return torch.linalg.det(graph["cell"]).abs().view(-1, 1, 1)


@fp64_only
def test_the_stress_is_the_strain_derivative_of_the_energy_over_the_volume(dtype):
    """Central differences of each structure's energy, one strain component at
    a time. The molecule's stress is zero."""
    model, graph = tiny_model(), crystals(0, 1)
    output = computed(model, graph, [STRESS, FORCES])
    step = 1e-5
    expected = torch.zeros_like(graph["cell"])
    for a, b in itertools.product(range(3), repeat=2):
        strain = torch.zeros(3, 3)
        strain[a, b] += step / 2
        strain[b, a] += step / 2
        plus, minus = (
            model(deformed(graph, torch.eye(3) + sign * strain)).total_energy
            for sign in (1, -1)
        )
        expected[:, a, b] = (plus - minus) / (2 * step)
    expected[:-1] /= volumes(graph)[:-1]
    expected[-1] = 0.0
    torch.testing.assert_close(output["stress"], expected, atol=1e-7, rtol=1e-6)
    assert output["stress"][:-1].abs().max() > 1e-4
    forces = computed(model, graph, [FORCES])["forces"]
    assert_close(output["forces"], forces)


@fp64_only
def test_an_energy_with_a_known_strain_derivative_gives_it_back(dtype):
    graph = crystals(0, 1)
    sender, receiver = graph["edge_index"]
    vectors = edge_vectors(graph, sender, receiver)
    outer = torch.zeros_like(graph["cell"]).index_add(
        0, graph["batch"][sender], vectors[:, :, None] * vectors[:, None, :]
    )
    output = computed(springs, graph, [FORCES, STRESS])
    assert_close(output["stress"][:-1], (outer / volumes(graph))[:-1])
    assert_close(output["stress"][-1], torch.zeros(3, 3))


@fp64_only
def test_one_structure_alone_has_the_stress_it_has_in_a_batch(dtype):
    """A single structure takes its own path through the strain."""
    graph = crystals(0, n_atoms=4)
    edges = graph["batch"][graph["edge_index"][0]] == 0
    alone = {
        **{
            key: graph[key][:4] for key in ("positions", "node_atomic_numbers", "batch")
        },
        **{key: graph[key][edges] for key in ("unit_shifts", "shifts")},
        **{key: graph[key][:1] for key in ("cell", "pbc")},
        "edge_index": graph["edge_index"][:, edges],
        "ptr": graph["ptr"][:2],
    }
    batched = computed(tiny_model(), graph, [FORCES, STRESS])
    single = computed(tiny_model(), alone, [FORCES, STRESS])
    assert_close(single["stress"], batched["stress"][:1])
    assert_close(single["forces"], batched["forces"][:4])


@fp64_only
def test_the_virials_are_minus_the_stress_times_the_volume(dtype):
    virials = STRESS.model_copy(
        update={"name": "virials", "sign": -1, "per_volume": False}
    )
    graph = crystals(0)
    output = computed(springs, graph, [STRESS, virials])
    assert_close(output["virials"][:-1], (-output["stress"] * volumes(graph))[:-1])
    assert (
        output["stress"][0].diagonal().min() > 0 > output["virials"][0].diagonal().max()
    )


@fp64_only
def test_only_the_symmetric_part_of_a_strain_is_applied(dtype):
    graph = crystals(0)
    supplied = 0.01 * torch.randn(2, 3, 3, generator=torch.Generator().manual_seed(0))
    strain = (supplied + supplied.transpose(1, 2)) / 2
    strained = apply_strain(graph, supplied)
    for g in range(2):
        atoms = graph["batch"] == g
        one = deformed(graph, torch.eye(3) + strain[g])
        assert_close(strained["positions"][atoms], one["positions"][atoms])
        assert_close(strained["cell"][g], one["cell"][g])


def test_the_graph_is_read_and_never_written_under_strain():
    graph = crystals(0)
    before = {key: value.clone() for key, value in graph.items()}
    compute_outputs(tiny_model(), graph, [FORCES, STRESS], differentiated_twice=True)
    assert graph.keys() == before.keys()
    for key, value in graph.items():
        assert torch.equal(value, before[key]), key
        assert not value.requires_grad, key


def test_the_outputs_are_detached_unless_differentiated_twice():
    model, graph = tiny_model(), crystals(0)
    output = computed(model, graph, [FORCES, STRESS])
    assert not any(value.requires_grad for value in output.values())

    output = computed(model, graph, [FORCES, STRESS], differentiated_twice=True)
    assert all(value.requires_grad for value in output.values())
    output["stress"].square().sum().backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(g.isfinite().all() for g in gradients)
    assert any(g.abs().sum() > 0 for g in gradients)


def test_a_derivative_against_an_input_the_quantity_ignores_is_refused():
    weight = torch.ones(1, requires_grad=True)

    def constant(graph):
        return MACEOutput(total_energy=weight * torch.ones(graph["cell"].shape[0]))

    with pytest.raises(ValueError, match=r"'energy' does not depend on.*'positions'"):
        computed(constant, crystals(0), [FORCES, STRESS])


def test_a_derivative_of_a_constant_is_refused_the_same_way():
    def constant(graph):
        return MACEOutput(total_energy=torch.ones(graph["cell"].shape[0]))

    with pytest.raises(ValueError, match=r"'energy' does not depend on.*'positions'"):
        computed(constant, crystals(0), [FORCES, STRESS])


@pytest.mark.parametrize("call", [compute_outputs, engine_function])
def test_a_derivative_against_the_cell_is_refused(call):
    """The shifts were built from the cell and would not follow it."""
    cell = InputSpec(name="cell", irreps="0e+1e+2e", per_atom=False, units="Å")
    energy = DEFAULT_CATALOGUE.observable("energy")
    catalogue = ObservableCatalogue(
        inputs=(*DEFAULT_CATALOGUE.inputs, cell),
        observables=(energy.model_copy(update={"derivatives": ()}),),
    )
    arguments = {} if call is compute_outputs else {"leaves": {}}
    with pytest.raises(NotImplementedError, match="the graph field 'cell'"):
        call(
            tiny_model(),
            crystals(0),
            derivatives=[catalogue.derivative("energy", "cell")],
            differentiated_twice=False,
            **arguments,
        )


def test_a_structure_without_a_volume_has_zero_stress_and_finite_gradients(dtype):
    """One structure for each reason, after a crystal that has a stress: a
    flat cell, no periodic direction, and a cell so thin that the stress
    would overflow."""
    graph = crystals(0, 1, 2, 3)
    graph["cell"][1, 2] = 0.0
    graph["pbc"][2] = False
    graph["cell"][3, 2] *= 1e-30
    against = [graph[name].requires_grad_(True) for name in ("positions", "cell")]
    stress = computed(springs, graph, [STRESS], differentiated_twice=True)["stress"]
    assert stress[0].abs().max() > 0
    assert torch.equal(stress[1:], torch.zeros_like(stress[1:]))
    for gradient in torch.autograd.grad(stress.sum(), against):
        assert torch.isfinite(gradient).all()


@fp64_only
def test_a_derivative_is_per_volume_by_its_declaration_and_not_its_name(dtype):
    cauchy = STRESS.model_copy(update={"name": "cauchy_stress"})
    plain = STRESS.model_copy(update={"per_volume": False})
    graph = crystals(0)
    stress = computed(springs, graph, [STRESS])["stress"]
    assert_close(computed(springs, graph, [cauchy])["cauchy_stress"], stress)
    undivided = computed(springs, graph, [plain])["stress"]
    assert_close(undivided[:-1], (stress * volumes(graph))[:-1])


def test_a_stress_that_is_not_a_number_is_not_reported_as_zero():
    def broken(graph):
        energy = springs(graph).total_energy
        assert energy is not None
        return MACEOutput(total_energy=energy * torch.nan)

    stress = computed(broken, crystals(0), [STRESS])["stress"]
    assert stress[0].isnan().all()


@pytest.mark.parametrize("derivatives", [[], [FORCES], [FORCES, STRESS]])
def test_a_supplied_strain_is_refused_whatever_is_differentiated(derivatives):
    """Zero included: the strain is the engine's own leaf."""
    model, graph = tiny_model(), crystals(0)
    graph["strain"] = torch.zeros_like(graph["cell"])
    with pytest.raises(ValueError, match="the batch carries a 'strain'"):
        computed(model, graph, derivatives)


def test_the_graph_is_freed_after_inference():
    """Every output is detached, so nothing holds the leaf. Without the
    strain, the positions the model reads are the leaf itself."""
    model, leaves = tiny_model(), []

    def watched(graph):
        leaves.append(weakref.ref(graph["positions"]))
        return model(graph)

    attached = computed(watched, crystals(0), [FORCES], differentiated_twice=True)
    gc.collect()
    assert leaves.pop()() is not None
    del attached
    output = computed(watched, crystals(0), [FORCES])
    gc.collect()
    assert leaves.pop()() is None
    assert not any(value.requires_grad for value in output.values())


def test_the_derivatives_are_computed_without_gradients_but_not_in_inference_mode():
    model, graph = tiny_model(), crystals(0)
    expected = computed(model, graph, [FORCES, STRESS])
    with torch.no_grad():
        output = computed(model, graph, [FORCES, STRESS])
    for name, value in expected.items():
        assert torch.equal(output[name], value)
        assert not output[name].requires_grad
    with (
        torch.inference_mode(),
        pytest.raises(RuntimeError, match=r"Use torch.no_grad\(\) instead"),
    ):
        computed(model, graph, [FORCES])


@pytest.mark.skipif(
    not hasattr(torch._dynamo.config, "trace_autograd_ops"),
    reason="this PyTorch cannot trace autograd.grad",
)
@pytest.mark.parametrize("differentiated_twice", [False, True])
def test_the_engine_function_traces_as_one_graph(differentiated_twice):
    """Traced only, with the backend that runs the trace as it is. Tracing
    ``autograd.grad`` is a setting of the tracer that whoever compiles the
    function turns on."""
    model, graph = tiny_model(), crystals(0)
    leaves = {
        "positions": graph["positions"].detach().requires_grad_(True),
        "strain": torch.zeros_like(graph["cell"]).requires_grad_(True),
    }

    def function(graph, leaves):
        return engine_function(
            model,
            graph,
            leaves,
            [FORCES, STRESS],
            differentiated_twice=differentiated_twice,
        )

    with torch._dynamo.config.patch(trace_autograd_ops=True):
        traced = torch.compile(function, fullgraph=True, backend="eager")
        output = traced(graph, leaves)
    expected = function(graph, leaves)
    for name in ("energy", "forces", "stress"):
        assert_close(output.get(name).detach(), expected.get(name).detach())
        assert output.get(name).requires_grad == differentiated_twice


def test_structures_without_an_edge_have_zero_forces_and_stress():
    graph = crystals(0)
    graph["edge_index"] = graph["edge_index"][:, :0]
    graph["shifts"], graph["unit_shifts"] = (
        graph["shifts"][:0],
        graph["unit_shifts"][:0],
    )
    output = computed(tiny_model(), graph, [FORCES, STRESS])
    assert torch.equal(output["forces"], torch.zeros_like(graph["positions"]))
    assert torch.equal(output["stress"], torch.zeros_like(graph["cell"]))


@fp64_only
def test_the_forces_and_the_stress_can_be_differentiated_again(dtype):
    """The engine function is pure in its leaves, so its derivatives are
    checked as functions of them."""
    model, graph = tiny_model(), crystals(0, n_atoms=2)

    def derivatives(positions, strain):
        output = engine_function(
            model,
            graph,
            {"positions": positions, "strain": strain},
            [FORCES, STRESS],
            differentiated_twice=True,
        )
        return output.forces, output.stress

    leaves = (
        graph["positions"].clone().requires_grad_(True),
        torch.zeros_like(graph["cell"]).requires_grad_(True),
    )
    assert torch.autograd.gradcheck(derivatives, leaves, atol=1e-6)
