"""The output layer: readouts built from declarations, their per-head layout,
and the typed output. Its numbers against the frozen tree are in
tests/parity/test_output_layer_parity.py."""

import re
from typing import Any

import pytest
import torch
from conftest import (
    ELEMENTS,
    RESIDUAL,
    assert_close,
    cluster,
    clusters,
    layers,
    precision,
    rotation_matrix,
    transform_features,
)
from mace_core.clebsch_gordan import symmetric_matrix_basis
from mace_core.config import (
    ModelConfig,
    OutputsConfig,
    ReadoutConfig,
    ScaleShiftConfig,
)
from mace_core.data import ResolvedE0s, ResolvedScaleShift
from mace_core.observables import (
    DEFAULT_CATALOGUE,
    InputSpec,
    ObservableCatalogue,
    ObservableSpec,
)
from mace_core.outputs import MACEOutput
from mace_core.units import DEBYE_FROM_SI
from mace_torch.backends.reference import ReferenceBackend
from mace_torch.kernels import (
    canonical_state,
    initialize_model_weights,
    load_canonical_state,
    segment_sum,
)
from mace_torch.kernels.dtypes import model_dtypes
from mace_torch.models import MACEOutputs, ObservableReadout
from mace_torch.models.readouts import gated_middle, group_irreps
from mace_torch.nn.backbone import MACEBackbone

#: The comparisons read values; the head tests ask for their gradients.
pytestmark = pytest.mark.usefixtures("no_gradients")

HEADS = ("pbe", "mp2")
BACKEND = ReferenceBackend()

#: A per-atom rank-2 observable declared in configuration only.
TENSOR = ObservableSpec(name="site_tensor", irreps="0e+2e", per_atom=True, units="1")
#: A per-structure vector.
VECTOR = ObservableSpec(name="moment", irreps="1o", per_atom=False, units="1")


def _energy_values(num_heads=1):
    heads = HEADS[:num_heads]
    return {
        "atomic_numbers": torch.tensor(ELEMENTS),
        "e0s": ResolvedE0s(
            values={head: {1: -13.6, 6: -1030.0, 8: -2041.3} for head in heads},
            provenance=dict.fromkeys(heads, "table"),
        ),
        "scale_shift": ResolvedScaleShift(
            heads=heads, scale=(1.7, 0.6)[:num_heads], shift=(0.3, -0.4)[:num_heads]
        ),
        "zbl_in_scale_shift": True,
    }


ONE_LAYER = layers(RESIDUAL, correlation=2)


def _dtypes():
    return model_dtypes(precision(), "float64", "cpu")


def _config(observables=DEFAULT_CATALOGUE, num_heads=1, readout=None, **config):
    options: dict[str, Any] = {
        "r_max": 3.0,
        "layers": layers(RESIDUAL, RESIDUAL, correlation=2),
        "num_channels": 4,
        "max_L": 2,
        "max_ell": 3,
        "radial_mlp": (8,),
    } | config
    return ModelConfig(
        **options,
        observables=observables,
        readout=readout or ReadoutConfig(mlp_irreps="8x0e"),
        scale_shift={head: ScaleShiftConfig() for head in HEADS[:num_heads]},
    )


def _model(
    observables=DEFAULT_CATALOGUE,
    num_heads=1,
    readout=None,
    seed=0,
    input_moments=None,
    **config,
):
    model_config = _config(observables, num_heads, readout, **config)
    backbone = MACEBackbone(
        BACKEND,
        model_config,
        ELEMENTS,
        avg_num_neighbors=3.0,
        precision=precision(),
        input_moments=input_moments,
    )
    names = [spec.name for spec in observables.observables]
    outputs = MACEOutputs(
        BACKEND,
        model_config,
        backbone.layer_irreps,
        _dtypes(),
        **(
            _energy_values(num_heads)
            | {"atomic_numbers": backbone.element_embedding.atomic_numbers}
            if "energy" in names
            else {}
        ),
    )
    initialize_model_weights(backbone, seed)
    initialize_model_weights(outputs, seed + 1)
    return backbone, outputs


def _run(model, graph):
    backbone, outputs = model
    return outputs(graph, backbone(graph))


def _two_structures(heads=(0, 0)):
    graph = clusters(0, 1)
    graph["head"] = torch.tensor(heads)
    return graph


def _per_structure(values, graph):
    return segment_sum(values, graph["batch"], graph["ptr"].shape[0] - 1)


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


def test_every_layer_is_read_out_and_the_last_through_the_gate():
    _, outputs = _model()
    readout = outputs.observables["energy"].readout
    assert readout.used_layer_indices == (0, 1)
    assert [hasattr(m, "linear_in") for m in readout.heads[0].maps] == [False, True]


def test_the_last_layer_alone_can_be_read_out():
    _, outputs = _model(readout=ReadoutConfig(mlp_irreps="8x0e", layers="last"))
    assert outputs.observables["energy"].readout.used_layer_indices == (1,)


def test_a_one_layer_model_reads_out_linearly():
    _, outputs = _model(layers=ONE_LAYER)
    readout = outputs.observables["energy"].readout
    assert readout.used_layer_indices == (0,)
    assert not hasattr(readout.heads[0].maps[0], "linear_in")


@pytest.mark.parametrize("num_layers", [1, 2])
def test_every_layer_can_be_read_out_through_the_gate(num_layers):
    readout = (
        _model(
            readout=ReadoutConfig(mlp_irreps="8x0e", layers="all_gated"),
            layers=layers(*[RESIDUAL] * num_layers, correlation=2),
        )[1]
        .observables["energy"]
        .readout
    )
    assert readout.used_layer_indices == tuple(range(num_layers))
    assert all(
        hasattr(readout_map, "linear_in") for readout_map in readout.heads[0].maps
    )


def test_a_rank_two_observable_declared_in_configuration_gets_a_readout():
    """Nothing but the declaration: the readout appears, per atom, with the
    six components of ``0e+2e``, in `extras` under its own name."""
    catalogue = ObservableCatalogue(
        inputs=DEFAULT_CATALOGUE.inputs,
        observables=(*DEFAULT_CATALOGUE.observables, TENSOR),
    )
    output = _run(_model(catalogue), cluster())
    assert isinstance(output, MACEOutput)
    assert output.extras["site_tensor"].shape == (6, 6)
    assert output.extras["site_tensor"][:, 1:].abs().max() > 0


def _readout_of(declarations, layer_irreps):
    """A readout of layers given directly: a configuration cannot declare an
    observable its node features lack, and a readout is built from the
    layers it is handed."""
    return ObservableReadout(
        BACKEND,
        declarations,
        layer_irreps,
        1,
        ReadoutConfig(mlp_irreps="8x0e"),
        precision(),
    )


def test_an_irrep_no_layer_carries_is_refused_at_construction():
    """Scalar node features cannot give a vector: the readout would be zero
    there, and a loss on it could never go down."""
    with pytest.raises(ValueError, match=r"'moment' declares '1o'.*\['1o'\]"):
        _readout_of([VECTOR], ["4x0e", "4x0e"])


def test_a_model_of_one_layer_has_no_gated_middle_to_blame():
    with pytest.raises(ValueError, match="Widen the node features, or") as error:
        _readout_of([VECTOR], ["4x0e"])
    assert "middle" not in str(error.value)


def test_gated_layers_alone_cannot_give_what_only_earlier_layers_carry():
    catalogue = ObservableCatalogue(
        inputs=DEFAULT_CATALOGUE.inputs, observables=(VECTOR,)
    )
    _, outputs = _model(catalogue)
    assert outputs.observables["moment"].readout.used_layer_indices == (0,)
    for read in ("last", "all_gated"):
        with pytest.raises(ValueError, match="read more layers linearly"):
            _model(catalogue, readout=ReadoutConfig(mlp_irreps="8x0e", layers=read))


def test_the_energy_values_are_given_exactly_when_the_energy_is_declared():
    backbone, _ = _model()
    vector_only = _config(
        ObservableCatalogue(inputs=DEFAULT_CATALOGUE.inputs, observables=(VECTOR,))
    )
    with pytest.raises(ValueError, match="the only one that reads them"):
        MACEOutputs(
            BACKEND, vector_only, backbone.layer_irreps, _dtypes(), **_energy_values()
        )
    with pytest.raises(ValueError, match="the only one that reads them"):
        MACEOutputs(
            BACKEND,
            vector_only,
            backbone.layer_irreps,
            _dtypes(),
            zbl_in_scale_shift=True,
        )
    with pytest.raises(ValueError, match=r"\['e0s', 'scale_shift'\] was not given"):
        MACEOutputs(
            BACKEND,
            _config(),
            backbone.layer_irreps,
            _dtypes(),
            atomic_numbers=torch.tensor(ELEMENTS),
        )


def test_the_scale_and_shift_are_for_the_configs_heads():
    backbone, _ = _model()
    values = _energy_values(1)
    values["scale_shift"] = ResolvedScaleShift(
        heads=("mp2",), scale=(1.0,), shift=(0.0,)
    )
    with pytest.raises(ValueError, match="the config's scale_shift names"):
        MACEOutputs(BACKEND, _config(), backbone.layer_irreps, _dtypes(), **values)


@pytest.mark.parametrize("irreps", ["1o", "1x1o"])
def test_a_structure_dipole_fills_the_dipole_field(irreps):
    """However the vector is spelled."""
    dipole = ObservableSpec(name="dipole", irreps=irreps, per_atom=False, units="e*A")
    output = _run(_model(ObservableCatalogue(observables=(dipole,))), _two_structures())
    assert output.dipole is not None and output.dipole.shape == (2, 3)
    assert "dipole" not in output.extras


# ---------------------------------------------------------------------------
# The output
# ---------------------------------------------------------------------------


def test_the_energy_fills_its_fields_and_the_rest_its_extras():
    catalogue = ObservableCatalogue(
        inputs=DEFAULT_CATALOGUE.inputs,
        observables=(*DEFAULT_CATALOGUE.observables, VECTOR),
    )
    output = _run(_model(catalogue), _two_structures())
    assert output.total_energy is not None and output.total_energy.shape == (2,)
    assert output.node_energies is not None and output.node_energies.shape == (12,)
    assert set(output.extras) == {"interaction_energy", "moment"}
    assert output.extras["moment"].shape == (2, 3)


def test_a_structure_level_observable_is_the_sum_of_its_atoms():
    per_atom = ObservableSpec(name="moment", irreps="1o", per_atom=True, units="1")
    graph = _two_structures()
    summed = _run(_model(ObservableCatalogue(observables=(VECTOR,))), graph)
    atoms = _run(_model(ObservableCatalogue(observables=(per_atom,))), graph)
    assert_close(
        summed.extras["moment"], _per_structure(atoms.extras["moment"], graph), "sum"
    )


def test_an_absent_head_is_head_zero():
    model = _model(num_heads=2)
    graph = _two_structures((0, 0))
    with_head = _run(model, graph)
    del graph["head"]
    assert torch.equal(_run(model, graph).total_energy, with_head.total_energy)


# ---------------------------------------------------------------------------
# Symmetry
# ---------------------------------------------------------------------------


def test_the_energy_is_invariant_and_a_vector_rotates():
    catalogue = ObservableCatalogue(
        inputs=DEFAULT_CATALOGUE.inputs,
        observables=(*DEFAULT_CATALOGUE.observables, VECTOR, TENSOR),
    )
    model = _model(catalogue)
    graph = cluster(4)
    rotation = rotation_matrix(5)
    dtype = graph["positions"].dtype
    moved = dict(graph)
    moved["positions"] = graph["positions"] @ rotation.T.to(dtype) + torch.tensor(
        [1.3, -0.7, 2.2], dtype=dtype
    )
    before, after = _run(model, graph), _run(model, moved)
    assert before.extras["moment"].abs().max() > 0
    assert before.extras["site_tensor"][:, 1:].abs().max() > 0
    assert_close(after.total_energy, before.total_energy, "energy")
    assert_close(after.node_energies, before.node_energies, "node energies")
    assert_close(
        after.extras["moment"],
        transform_features(before.extras["moment"], "1o", rotation, parity=1),
        "vector",
    )
    assert_close(
        after.extras["site_tensor"],
        transform_features(before.extras["site_tensor"], "0e+2e", rotation, parity=1),
        "rank two",
    )


def test_an_inverted_structure_flips_the_vector_and_not_the_energy():
    catalogue = ObservableCatalogue(
        inputs=DEFAULT_CATALOGUE.inputs,
        observables=(*DEFAULT_CATALOGUE.observables, VECTOR),
    )
    model = _model(catalogue)
    graph = cluster(6)
    inverted = dict(graph)
    inverted["positions"] = -graph["positions"]
    before, after = _run(model, graph), _run(model, inverted)
    assert before.extras["moment"].abs().max() > 0
    assert_close(after.total_energy, before.total_energy, "energy")
    assert_close(after.extras["moment"], -before.extras["moment"], "vector")


# ---------------------------------------------------------------------------
# Heads
# ---------------------------------------------------------------------------


def _reached(model, graph):
    """The readout weights a batch sends gradient to, by name and index."""
    backbone, outputs = model
    readout = outputs.observables["energy"].readout
    readout.zero_grad()
    with torch.enable_grad():
        outputs(graph, backbone(graph)).total_energy.sum().backward()
    return {
        (name, index)
        for name, parameter in readout.named_parameters()
        for index in map(tuple, torch.nonzero(parameter.grad).tolist())
    }


def test_each_head_reaches_its_own_readout_weights():
    """Disjoint sets, each as large as a one-head model's, so a structure
    trains its own head's readout and no other."""
    model = _model(num_heads=2)
    first = _reached(model, _two_structures((0, 0)))
    second = _reached(model, _two_structures((1, 1)))
    assert first and not first & second
    alone = _reached(_model(num_heads=1), _two_structures((0, 0)))
    assert len(first) == len(second) == len(alone)


# ---------------------------------------------------------------------------
# One head's readout on its own
# ---------------------------------------------------------------------------

LAYERS = ("4x0e+4x1o+4x2e", "4x0e+4x1o")
MIDDLE = ReadoutConfig(mlp_irreps="3x0e+3x1o")
#: Scalars and a vector, so the gated last layer has both a SiLU and gates.
MIXED = ObservableSpec(name="mixed", irreps="0e+1o", per_atom=True, units="1")


def _readout(num_heads, seed):
    readout = ObservableReadout(
        BACKEND, [MIXED], LAYERS, num_heads, MIDDLE, precision=precision()
    )
    initialize_model_weights(readout, seed)
    return readout


def _features(seed=0):
    generator = torch.Generator().manual_seed(seed)
    dtype = torch.get_default_dtype()
    return [
        torch.randn(5, 36, generator=generator, dtype=dtype),
        torch.randn(5, 16, generator=generator, dtype=dtype),
    ]


def _on_head(readout, features, head):
    return torch.stack(readout(features, torch.full((5,), head)))


def test_a_head_loaded_from_a_one_head_readout_reads_out_the_same():
    """A head starts from another model's by loading that head's state."""
    one, three = _readout(1, seed=1), _readout(3, seed=2)
    load_canonical_state(three.heads[1], canonical_state(one.heads[0]))
    features = _features()
    assert_close(_on_head(three, features, 1), _on_head(one, features, 0), "head 1")


def test_each_node_reads_its_own_heads_values():
    readout = _readout(3, seed=3)
    features = _features(1)
    node_head = torch.tensor([2, 0, 1, 1, 0])
    mixed = torch.stack(readout(features, node_head))
    for node, head in enumerate(node_head.tolist()):
        assert torch.equal(mixed[:, node], _on_head(readout, features, head)[:, node])


@pytest.mark.parametrize("name", ["values", "type", "update"])
def test_an_observable_named_like_an_attribute_of_the_container_is_refused(name):
    spec = ObservableSpec(name=name, irreps="0e", per_atom=True, units="1")
    with pytest.raises(ValueError, match=f"observable '{name}' is named like"):
        _model(
            ObservableCatalogue(inputs=DEFAULT_CATALOGUE.inputs, observables=(spec,))
        )


# ---------------------------------------------------------------------------
# Readout groups, dipoles and symmetric matrices
# ---------------------------------------------------------------------------

DIPOLE = ObservableSpec(name="dipole", irreps="1o", per_atom=False, units="e*A")
CHARGES = ObservableSpec(name="charges", irreps="0e", per_atom=True, units="e")
ALPHA = ObservableSpec(name="polarizability", irreps="0e+2e", per_atom=False, units="1")
CHARGES_INPUT = InputSpec(name="charges", irreps="0e", per_atom=True, units="e")
TOTAL_CHARGE = InputSpec(
    name="total_charge", irreps="0e", per_atom=False, units="e", absent_value=0.0
)


def test_a_group_is_one_term_per_irrep_its_members_in_order():
    """The frozen dielectric readout's ``2x0e+1o+2e``: charge, trace,
    dipole, traceless part."""
    irreps, members = group_irreps([CHARGES, ALPHA, DIPOLE])
    assert irreps == "2x0e+1x1o+1x2e"
    assert members == {
        "charges": [0],
        "polarizability": [1, 5, 6, 7, 8, 9],
        "dipole": [2, 3, 4],
    }


def test_an_observable_is_reported_in_the_order_it_is_declared():
    """The readout lays the components out by degree, odd before even, so
    ``1o+0e`` is computed as ``0e+1o`` and reported back in its own order."""
    swapped = ObservableSpec(name="mixed", irreps="1o+0e", per_atom=True, units="1")
    declared = ObservableReadout(
        BACKEND, [swapped], LAYERS, 1, MIDDLE, precision=precision()
    )
    initialize_model_weights(declared, 4)
    in_gate_order = _readout(1, seed=4)
    features = _features(2)
    node_head = torch.zeros(5, dtype=torch.long)
    for mine, theirs in zip(
        declared(features, node_head), in_gate_order(features, node_head), strict=True
    ):
        assert torch.equal(mine, theirs[:, [1, 2, 3, 0]])


def test_the_gated_middle_keeps_what_the_output_has():
    assert gated_middle("4x0e+4x1o+4x2e", "1x0e+1x1o") == "4x0e+4x1o"
    assert gated_middle("8x0e", "1x1o") == ""


def test_a_middle_with_nothing_of_the_output_reads_out_no_last_layer():
    """Scalars cannot give a vector, so the frozen dipole model's last
    readout is zero and is not built here."""
    _, outputs = _model(
        ObservableCatalogue(observables=(DIPOLE,)),
        readout=ReadoutConfig(mlp_irreps="8x0e"),
    )
    assert outputs.observables["dipole"].readout.used_layer_indices == (0,)


def _dielectric(num_heads=1):
    return _model(
        ObservableCatalogue(
            inputs=(TOTAL_CHARGE,), observables=(CHARGES, DIPOLE, ALPHA)
        ),
        num_heads=num_heads,
        readout=ReadoutConfig(
            mlp_irreps="4x0e+4x1o+4x2e",
            groups=(("charges", "polarizability", "dipole"),),
        ),
        outputs=OutputsConfig(
            dipole_charges="predicted",
            symmetric_matrices=("polarizability",),
            atomic_contributions={"dipole": "atomic_dipoles"},
        ),
    )


def test_a_group_is_read_out_once_for_every_member():
    _, outputs = _dielectric()
    assert list(outputs.observables) == ["charges+polarizability+dipole"]
    group = outputs.observables["charges+polarizability+dipole"]
    assert group.readout.component_sizes == (1, 6, 3)
    with pytest.raises(RuntimeError, match="its group computes it"):
        group.members["dipole"](cluster(), None, None)


def test_a_group_reads_each_structures_own_head():
    model = _dielectric(num_heads=2)
    graph = _two_structures((0, 1))
    graph["total_charge"] = torch.tensor([1.0, -2.0], dtype=graph["positions"].dtype)
    mixed = _run(model, graph)
    first = _run(model, graph | {"head": torch.tensor([0, 0])})
    second = _run(model, graph | {"head": torch.tensor([1, 1])})
    for name in ("charges", "atomic_dipoles"):
        assert torch.equal(mixed.extras[name][:6], first.extras[name][:6])
        assert torch.equal(mixed.extras[name][6:], second.extras[name][6:])
    assert torch.equal(
        mixed.extras["polarizability"][0], first.extras["polarizability"][0]
    )
    assert torch.equal(
        mixed.extras["polarizability"][1], second.extras["polarizability"][1]
    )
    assert not torch.equal(first.extras["charges"], second.extras["charges"])


def test_predicted_charges_sum_to_each_structures_total_charge():
    graph = _two_structures()
    graph["total_charge"] = torch.tensor([1.0, -2.0], dtype=graph["positions"].dtype)
    output = _run(_dielectric(), graph)
    charges = output.extras["charges"]
    assert charges.shape == (12,)
    assert_close(torch.stack([charges[:6].sum(), charges[6:].sum()]), [1.0, -2.0], "Q")
    charge_part = torch.stack(
        [
            (charges[:6, None] * graph["positions"][:6]).sum(0),
            (charges[6:, None] * graph["positions"][6:]).sum(0),
        ]
    )
    atoms = output.extras["atomic_dipoles"]
    summed = torch.stack([atoms[:6].sum(0), atoms[6:].sum(0)])
    assert_close(output.dipole, summed + charge_part, "dipole")


@pytest.mark.parametrize(
    ("units", "factor"),
    [("Debye", 1.0 / DEBYE_FROM_SI), ("e*A", 1.0)],
)
def test_the_charge_part_is_added_in_the_dipoles_unit(units, factor):
    """The structure's own charges, their dipole converted from e*A by the
    SI Debye for a dipole in Debye, as the frozen dipole models add it."""
    graph = _two_structures()
    graph["charges"] = torch.linspace(-0.5, 0.5, 12, dtype=graph["positions"].dtype)
    dipole = DIPOLE.model_copy(update={"units": units})
    output = _run(
        _model(
            ObservableCatalogue(inputs=(CHARGES_INPUT,), observables=(dipole,)),
            readout=ReadoutConfig(),
            outputs=OutputsConfig(
                dipole_charges="input",
                atomic_contributions={"dipole": "atomic_dipoles"},
            ),
        ),
        graph,
    )
    atoms = output.extras["atomic_dipoles"]
    assert output.dipole is not None
    charge_part = output.dipole - torch.stack([atoms[:6].sum(0), atoms[6:].sum(0)])
    expected = torch.stack(
        [
            (graph["charges"][:6, None] * graph["positions"][:6]).sum(0),
            (graph["charges"][6:, None] * graph["positions"][6:]).sum(0),
        ]
    )
    assert_close(charge_part, expected * factor, units)


def test_a_symmetric_matrix_is_its_components_in_the_basis_and_rotates():
    model = _dielectric()
    graph = cluster(7)
    graph["total_charge"] = torch.zeros(1, dtype=graph["positions"].dtype)
    rotation = rotation_matrix(8)
    dtype = graph["positions"].dtype
    moved = dict(graph)
    moved["positions"] = graph["positions"] @ rotation.T.to(dtype)
    before, after = _run(model, graph), _run(model, moved)
    basis = torch.tensor(symmetric_matrix_basis(), dtype=dtype)
    components = before.extras["polarizability_sh"]
    assert components.shape == (1, 6)
    assert_close(
        before.extras["polarizability"],
        torch.einsum("kij,gk->gij", basis, components),
        "matrix",
    )
    rotation = rotation.to(dtype)
    assert_close(
        after.extras["polarizability"],
        rotation @ before.extras["polarizability"] @ rotation.T,
        "rotated matrix",
    )
    assert_close(after.dipole, before.dipole @ rotation.T, "rotated dipole")
    assert_close(after.extras["charges"], before.extras["charges"], "charges")
    assert_close(
        after.extras["atomic_dipoles"],
        before.extras["atomic_dipoles"] @ rotation.T,
        "rotated atomic dipoles",
    )


@pytest.mark.parametrize("total_charge", [0.0, 1.0])
def test_a_dielectric_model_under_inversion_and_translation(total_charge):
    """Inverted, the dipole flips and the charges and polarizability do not;
    translated by ``t``, only the dipole moves, by ``Q t``."""
    model = _dielectric()
    graph = cluster(11)
    dtype = graph["positions"].dtype
    graph["total_charge"] = torch.full((1,), total_charge, dtype=dtype)
    inverted, translated = dict(graph), dict(graph)
    inverted["positions"] = -graph["positions"]
    shift = torch.tensor([0.4, -1.1, 0.7], dtype=dtype)
    translated["positions"] = graph["positions"] + shift
    before = _run(model, graph)
    flipped, moved = _run(model, inverted), _run(model, translated)
    assert_close(flipped.dipole, -before.dipole, "inverted dipole")
    for output, what in ((flipped, "inverted"), (moved, "translated")):
        for name in ("charges", "polarizability"):
            assert_close(output.extras[name], before.extras[name], f"{what} {name}")
    assert_close(moved.dipole, before.dipole + total_charge * shift, "Q t")


@pytest.mark.parametrize(
    ("outputs", "message"),
    [
        (
            {"symmetric_matrices": ("polarizability",)},
            "would both be reported as 'polarizability_sh'",
        ),
        (
            {"atomic_contributions": {"polarizability": "forces"}},
            "'forces' is a field of the output",
        ),
    ],
)
def test_a_reported_value_that_would_overwrite_another_is_refused(outputs, message):
    shadow = ObservableSpec(
        name="polarizability_sh", irreps="0e", per_atom=False, units="1"
    )
    observables = (ALPHA, shadow) if "symmetric_matrices" in outputs else (ALPHA,)
    with pytest.raises(ValueError, match=re.escape(message)):
        _model(
            ObservableCatalogue(observables=observables),
            readout=ReadoutConfig(),
            outputs=OutputsConfig(**outputs),
        )


def test_a_contribution_reported_as_the_interaction_energy_is_refused():
    catalogue = ObservableCatalogue(
        inputs=DEFAULT_CATALOGUE.inputs,
        observables=(*DEFAULT_CATALOGUE.observables, ALPHA),
    )
    with pytest.raises(
        ValueError, match="would both be reported as 'interaction_energy'"
    ):
        _model(
            catalogue,
            readout=ReadoutConfig(),
            outputs=OutputsConfig(
                atomic_contributions={"polarizability": "interaction_energy"}
            ),
        )


def test_a_contribution_reported_under_an_observables_name_is_refused():
    shadow = ObservableSpec(name="site_alpha", irreps="0e", per_atom=True, units="1")
    with pytest.raises(ValueError, match="would both be reported as 'site_alpha'"):
        _model(
            ObservableCatalogue(observables=(ALPHA, shadow)),
            readout=ReadoutConfig(),
            outputs=OutputsConfig(
                atomic_contributions={"polarizability": "site_alpha"}
            ),
        )


def test_the_last_layer_carries_the_irreps_the_observables_have():
    """Every layer before it carries every irrep of ``max_L``."""
    energy, _ = _model()
    assert energy.layer_irreps == ("4x0e+4x1o+4x2e", "4x0e")
    dipole, _ = _model(ObservableCatalogue(observables=(DIPOLE,)))
    assert dipole.layer_irreps[-1] == "4x1o"
    dielectric, _ = _dielectric()
    assert dielectric.layer_irreps[-1] == "4x0e+4x1o+4x2e"


def test_a_last_layer_without_scalars_is_not_read_through_the_gate():
    """A dipole alone leaves the last layer its vectors only: the gate has no
    scalars to act on, and the readout would be zero."""
    _, outputs = _model(
        ObservableCatalogue(observables=(DIPOLE,)),
        readout=ReadoutConfig(mlp_irreps="8x0e+8x1o"),
    )
    assert outputs.observables["dipole"].readout.used_layer_indices == (0,)


def test_reading_out_only_a_last_layer_that_gives_nothing_names_the_middle():
    with pytest.raises(
        ValueError, match=r"through the middle 'nothing' kept of mlp_irreps='8x0e'"
    ):
        _model(
            ObservableCatalogue(observables=(DIPOLE,)),
            readout=ReadoutConfig(mlp_irreps="8x0e", layers="last"),
        )


def test_the_charge_part_takes_the_models_dtype_not_the_graphs():
    graph = cluster(12)
    graph["total_charge"] = torch.ones(1, dtype=torch.float64)
    output = _run(_dielectric(), graph)
    assert output.dipole is not None
    assert output.extras["charges"].dtype == torch.get_default_dtype()
    assert output.dipole.dtype == torch.get_default_dtype()
