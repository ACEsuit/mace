"""The output layer: readouts built from declarations, their per-head layout,
and the typed output. Its numbers against the frozen tree are in
tests/parity/test_output_layer_parity.py."""

from typing import Any

import pytest
import torch
from conftest import (
    ELEMENTS,
    assert_close,
    cluster,
    clusters,
    precision,
    rotation_matrix,
    transform_features,
)
from mace_core.config import ModelConfig, ReadoutConfig, ScaleShiftConfig
from mace_core.data import ResolvedE0s, ResolvedScaleShift
from mace_core.observables import (
    DEFAULT_CATALOGUE,
    ObservableCatalogue,
    ObservableSpec,
)
from mace_core.outputs import MACEOutput
from mace_torch.backends.reference import ReferenceBackend
from mace_torch.kernels import (
    canonical_state,
    initialize_model_weights,
    load_canonical_state,
    segment_sum,
)
from mace_torch.kernels.dtypes import model_dtypes
from mace_torch.models import MACEOutputs, ObservableReadout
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


def _dtypes():
    return model_dtypes(precision(), "float64", "cpu")


def _config(observables=DEFAULT_CATALOGUE, num_heads=1, readout=None, **config):
    options: dict[str, Any] = {
        "r_max": 3.0,
        "num_interactions": 2,
        "num_channels": 4,
        "max_L": 2,
        "max_ell": 3,
        "correlation": 2,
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
    **config,
):
    model_config = _config(observables, num_heads, readout, **config)
    backbone = MACEBackbone(
        BACKEND,
        model_config,
        ELEMENTS,
        avg_num_neighbors=3.0,
        precision=precision(),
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
    _, outputs = _model(num_interactions=1)
    readout = outputs.observables["energy"].readout
    assert readout.used_layer_indices == (0,)
    assert not hasattr(readout.heads[0].maps[0], "linear_in")


@pytest.mark.parametrize("num_interactions", [1, 2])
def test_every_layer_can_be_read_out_through_the_gate(num_interactions):
    readout = (
        _model(
            readout=ReadoutConfig(mlp_irreps="8x0e", layers="all_gated"),
            num_interactions=num_interactions,
        )[1]
        .observables["energy"]
        .readout
    )
    assert readout.used_layer_indices == tuple(range(num_interactions))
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


def test_an_irrep_no_layer_carries_is_refused_at_construction():
    """Scalar node features cannot give a vector: the readout would be zero
    there, and a loss on it could never go down."""
    catalogue = ObservableCatalogue(
        inputs=DEFAULT_CATALOGUE.inputs, observables=(VECTOR,)
    )
    with pytest.raises(ValueError, match=r"'moment' declares '1o'.*\['1o'\]"):
        _model(catalogue, max_L=0)


def test_gated_layers_alone_cannot_give_what_only_earlier_layers_carry():
    catalogue = ObservableCatalogue(
        inputs=DEFAULT_CATALOGUE.inputs, observables=(VECTOR,)
    )
    _, outputs = _model(catalogue)
    assert outputs.observables["moment"].readout.used_layer_indices == (0,)
    for layers in ("last", "all_gated"):
        with pytest.raises(ValueError, match="read more layers linearly"):
            _model(catalogue, readout=ReadoutConfig(mlp_irreps="8x0e", layers=layers))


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
MIDDLE = ReadoutConfig(mlp_irreps="3x0e")
#: Scalars and a vector: the gated last layer reads out the scalars, the
#: first layer both.
MIXED = ObservableSpec(name="mixed", irreps="0e+1o", per_atom=True, units="1")


def _readout(num_heads, seed):
    readout = ObservableReadout(
        BACKEND, MIXED, LAYERS, num_heads, MIDDLE, precision=precision()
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
