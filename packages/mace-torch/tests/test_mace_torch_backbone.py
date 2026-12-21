"""The backbone: equivariance, a read-only forward, padding, the layer steps
a caller with ghosts drives, descriptors, compile, and what it asks of the
backend.

Every test builds through the reference backend and runs once per dtype, the
model built in the dtype the suite is running in.
"""

import ast
import dataclasses
import inspect
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch
from conftest import (
    DENSITY,
    DENSITY_RESIDUAL,
    ELEMENTS,
    PLAIN,
    R_MAX,
    RESIDUAL,
    assert_close,
    cluster,
    clusters,
    fp64_only,
    graph_of,
    layers,
    precision,
    rotation_matrix,
    transform_features,
)
from conftest import (
    small_config as _config,
)
from mace_core.config import (
    AgnesiTransformConfig,
    AgnosticInteractionConfig,
    BesselBasisConfig,
    ChebyshevBasisConfig,
    GaussianBasisConfig,
    ModelConfig,
    NoDistanceTransformConfig,
    NonlinearInteractionConfig,
    SoftTransformConfig,
)
from mace_core.kernels import (
    BackendCapabilities,
    BesselBasisSpec,
    ChannelwiseTPConvSpec,
    DistanceTransformSpec,
    EnvelopePlacement,
    NormalizedSiluMLPSpec,
    RadialBasisSpec,
    RadialMLPSpec,
    SphericalHarmonicsSpec,
    UnsupportedKernelSpecError,
)
from mace_core.observables import ObservableCatalogue, ObservableSpec
from mace_torch.backends.reference import ReferenceBackend, ReferenceLinear
from mace_torch.kernels import (
    canonical_state,
    initialize_model_weights,
    load_canonical_state,
)
from mace_torch.kernels.ops import equivariant_linear
from mace_torch.models.build import build_backbone
from mace_torch.nn import backbone as backbone_module
from mace_torch.nn.backbone import (
    LayerInputs,
    MACEBackbone,
    NodeFeatures,
)
from mace_torch.nn.edges import EdgeInputs
from mace_torch.nn.interaction import (
    InteractionBlock,
    NonLinearInteractionBlock,
    ResidualInteractionBlock,
)
from mace_torch.nn.product_basis import EquivariantProductBasisBlock

NN = Path(backbone_module.__file__).parent

#: Every interaction variant in scope, as the two layer kinds that build it.
VARIANTS: dict[str, dict[str, Any]] = {
    "plain_then_residual": {"layers": layers(PLAIN, RESIDUAL, correlation=2)},
    "residual": {"layers": layers(RESIDUAL, RESIDUAL, correlation=2)},
    "density": {"layers": layers(DENSITY, DENSITY_RESIDUAL, correlation=2)},
    "nonlinear": {
        "layers": layers(
            NonlinearInteractionConfig(edge_irreps="4x0e"),
            NonlinearInteractionConfig(edge_irreps="4x0e+4x1o"),
            correlation=2,
        )
    },
}

#: The residual interaction with the envelope on the radial network's output.
OUTPUT_ENVELOPE = AgnosticInteractionConfig(envelope="output")

#: The same with a learned density.
DENSITY_OUTPUT_ENVELOPE = AgnosticInteractionConfig(density=True, envelope="output")


pytestmark = pytest.mark.usefixtures("no_gradients")


#: A dipole and nothing else, so the last layer keeps its vectors only.
DIPOLE_ALONE = ObservableCatalogue(
    observables=(
        ObservableSpec(name="dipole", irreps="1o", per_atom=False, units="e*A"),
    )
)


def _backbone(
    backend: Any = None,
    seed: int = 0,
    avg_num_neighbors: float = 3.0,
    **overrides: Any,
) -> MACEBackbone:
    model = build_backbone(
        _config(**overrides),
        ELEMENTS,
        avg_num_neighbors=avg_num_neighbors,
        precision=precision(),
        backend=backend or ReferenceBackend(),
    )
    initialize_model_weights(model, seed)
    return model


def _padded(graph, n_atoms: int, n_edges: int) -> dict[str, torch.Tensor]:
    """``graph`` with inert padding appended, as the backbone's contract has it.

    One padding structure of ``n_atoms`` atoms of atomic number 0, and
    ``n_edges`` self-loops among them whose shift puts them at twice the
    cutoff, where the envelope is exactly zero.
    """
    dtype = graph["positions"].dtype
    n_real = graph["positions"].shape[0]
    padding_nodes = n_real + torch.arange(n_edges) % n_atoms
    shift = torch.zeros(n_edges, 3, dtype=dtype)
    shift[:, 0] = 2.0 * R_MAX
    return {
        "positions": torch.cat(
            [graph["positions"], torch.zeros(n_atoms, 3, dtype=dtype)]
        ),
        "node_atomic_numbers": torch.cat(
            [graph["node_atomic_numbers"], torch.zeros(n_atoms, dtype=torch.int64)]
        ),
        "edge_index": torch.cat(
            [graph["edge_index"], torch.stack([padding_nodes, padding_nodes])], dim=1
        ),
        "shifts": torch.cat([graph["shifts"], shift]),
        "batch": torch.cat(
            [graph["batch"], torch.full((n_atoms,), int(graph["batch"].max()) + 1)]
        ),
        "ptr": torch.cat([graph["ptr"], graph["ptr"][-1:] + n_atoms]),
    }


def _moved(graph, positions=None, shifts=None) -> dict[str, torch.Tensor]:
    moved = dict(graph)
    if positions is not None:
        moved["positions"] = positions
    if shifts is not None:
        moved["shifts"] = shifts
    return moved


# ---------------------------------------------------------------------------
# Equivariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_rotated_inputs_give_wigner_rotated_features(variant):
    model = _backbone(**VARIANTS[variant])
    graph = cluster()
    rotation = rotation_matrix(11)
    dtype = graph["positions"].dtype
    rotated = _moved(
        graph,
        graph["positions"] @ rotation.T.to(dtype),
        graph["shifts"] @ rotation.T.to(dtype),
    )
    before, after = model(graph).layers, model(rotated).layers
    for layer, irreps in enumerate(model.layer_irreps):
        expected = transform_features(before[layer], irreps, rotation, parity=1)
        assert_close(after[layer], expected, f"{variant} layer {layer}")
    # The invariant channels do not move at all.
    assert_close(
        model.atomic_descriptors(model(rotated)),
        model.atomic_descriptors(model(graph)),
        "invariants",
    )


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_inverted_inputs_flip_exactly_the_odd_irreps(variant):
    model = _backbone(**VARIANTS[variant])
    graph = cluster(1)
    inverted = _moved(graph, -graph["positions"], -graph["shifts"])
    before, after = model(graph).layers, model(inverted).layers
    identity = torch.eye(3, dtype=torch.float64)
    for layer, irreps in enumerate(model.layer_irreps):
        expected = transform_features(before[layer], irreps, identity, parity=-1)
        assert_close(after[layer], expected, f"{variant} layer {layer}")


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_translated_inputs_give_the_same_features(variant):
    model = _backbone(**VARIANTS[variant])
    graph = cluster(2)
    translation = torch.tensor([[1.7, -0.4, 3.1]], dtype=graph["positions"].dtype)
    moved = _moved(graph, graph["positions"] + translation)
    for ours, theirs in zip(model(moved).layers, model(graph).layers, strict=True):
        assert_close(ours, theirs, f"{variant} translation")


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_permuted_nodes_give_permuted_features(variant):
    model = _backbone(**VARIANTS[variant])
    graph = cluster(3)
    permutation = torch.tensor([3, 0, 5, 1, 4, 2])
    inverse = torch.argsort(permutation)
    permuted = dict(graph)
    for key in ("positions", "node_atomic_numbers"):
        permuted[key] = graph[key][permutation]
    permuted["edge_index"] = inverse[graph["edge_index"]]
    for ours, theirs in zip(model(permuted).layers, model(graph).layers, strict=True):
        assert_close(ours, theirs[permutation], f"{variant} permutation")


# ---------------------------------------------------------------------------
# The forward reads, resolves nothing, and permutes nothing
# ---------------------------------------------------------------------------


class _ReadKeys(Mapping):
    """A graph that records every key read, through any accessor.

    ``get`` and ``in`` go through ``__getitem__``, and anything that walks the
    keys is recorded as reading all of them.
    """

    def __init__(self, graph):
        self._graph = dict(graph)
        self.read: set[str] = set()

    def __getitem__(self, key):
        self.read.add(key)
        return self._graph[key]

    def __iter__(self):
        self.read.update(self._graph)
        return iter(self._graph)

    def __len__(self):
        return len(self._graph)


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_the_forward_reads_four_keys_whatever_else_the_graph_carries(variant):
    graph = _ReadKeys(
        {**cluster(), "magmom": torch.zeros(6, 3), "total_charge": torch.zeros(1)}
    )
    _backbone(**VARIANTS[variant])(graph)
    assert graph.read == {"positions", "node_atomic_numbers", "edge_index", "shifts"}


def test_the_forward_never_writes_into_the_graph():
    model = _backbone()
    graph = cluster()
    snapshot = {
        key: (value, value.clone())
        for key, value in graph.items()
        if torch.is_tensor(value)
    }
    keys = set(graph)
    model(graph)
    assert set(graph) == keys
    for key, (value, copy) in snapshot.items():
        assert graph[key] is value, key
        assert torch.equal(value, copy), key


# ---------------------------------------------------------------------------
# The envelope and the cutoff
# ---------------------------------------------------------------------------


def _atom_leaving_at(distance: float) -> dict[str, torch.Tensor]:
    """A central atom with one neighbour at ``distance`` and one that stays
    inside the cutoff. The two neighbours are never within each other's."""
    return graph_of(
        [([8, 1, 1], [[0.0, 0.0, 0.0], [distance, 0.0, 0.0], [-1.6, 0.0, 0.0]])]
    )


@fp64_only
@pytest.mark.parametrize(
    "radial_basis",
    [BesselBasisConfig(num_basis=8), GaussianBasisConfig(num_basis=8)],
    ids=["bessel", "gaussian"],
)
@pytest.mark.parametrize(
    "interactions",
    [
        (NonlinearInteractionConfig(), NonlinearInteractionConfig()),
        (RESIDUAL, RESIDUAL),
        (OUTPUT_ENVELOPE, OUTPUT_ENVELOPE),
        (DENSITY, DENSITY_RESIDUAL),
        (DENSITY_OUTPUT_ENVELOPE, DENSITY_OUTPUT_ENVELOPE),
        (DENSITY, NonlinearInteractionConfig()),
    ],
    ids=[
        "nonlinear",
        "envelope-on-the-basis",
        "envelope-on-the-output",
        "density-envelope-on-the-basis",
        "density-envelope-on-the-output",
        "mixed",
    ],
)
def test_the_features_are_continuous_as_an_edge_leaves_the_cutoff(
    interactions, radial_basis
):
    """An atom just inside the cutoff is an atom just outside it. A nonlinear
    layer's radial network also reads the element embeddings, which do not
    vanish at the cutoff, so it is only continuous with the envelope on the
    network's output, the one placement it has.

    The neighbour that stays gives the central atom a message for its density
    to divide, and ``beta`` is set because a nonlinear layer ignores its
    density at the initial zero. The Bessel functions are zero at the cutoff
    themselves; the Gaussians are not, so there only the envelope makes the
    edge vanish."""
    model = _backbone(
        seed=8, layers=layers(*interactions, correlation=2), radial_basis=radial_basis
    )
    for block in model.interactions:
        if isinstance(block, NonLinearInteractionBlock):
            block.beta.fill_(0.5)
    inside = _atom_leaving_at(R_MAX * (1 - 1e-9))
    outside = _atom_leaving_at(R_MAX * (1 + 1e-9))
    assert (inside["edge_index"].shape[1], outside["edge_index"].shape[1]) == (4, 2)
    for near, far in zip(model(inside).layers, model(outside).layers, strict=True):
        assert_close(near, far, "at the cutoff")
    # The edge is not invisible: well inside the cutoff the features differ.
    assert not torch.allclose(
        model(_atom_leaving_at(0.5 * R_MAX)).layers[-1], model(outside).layers[-1]
    )


@pytest.mark.parametrize("density", [False, True], ids=["average", "density"])
@pytest.mark.parametrize("placements", [("basis", "output"), ("output", "basis")])
def test_each_layer_applies_its_own_envelope_placement(placements, density):
    """The layers share one set of edge inputs, and each still computes what
    it computes in a model whose layers all have its placement. The placement
    adds no weights, so models of one seed hold the same ones."""
    graph = cluster()

    def model_of(*envelopes: EnvelopePlacement) -> MACEBackbone:
        interactions = [
            AgnosticInteractionConfig(density=density, envelope=envelope)
            for envelope in envelopes
        ]
        return _backbone(layers=layers(*interactions, correlation=2))

    mixed = model_of(*placements)(graph).layers
    features, _ = model_of(*placements).embed(graph)
    for index, placement in enumerate(placements):
        other = placements[1 - index]
        same, different = (
            uniform.layer(index, features, uniform.embed(graph)[1])
            for uniform in (model_of(placement, placement), model_of(other, other))
        )
        assert torch.equal(mixed[index], same), f"layer {index}"
        assert not torch.allclose(mixed[index], different), f"layer {index}"
        features = mixed[index]


def test_no_kind_is_dispatched_by_a_string_or_a_table():
    """A config union and a specification kind are matched on their class,
    so a kind added without its case is a type error and not a fallback."""
    sources = [
        *sorted(NN.glob("*.py")),
        NN.parent / "backends" / "reference.py",
        NN.parent / "models" / "build.py",
    ]
    found = []
    for path in sources:
        for node in ast.walk(ast.parse(path.read_text())):
            compared = (
                [node.left, *node.comparators] if isinstance(node, ast.Compare) else []
            )
            looked_up = [node.slice] if isinstance(node, ast.Subscript) else []
            matched = [node.subject] if isinstance(node, ast.Match) else []
            for operand in (*compared, *looked_up, *matched):
                if isinstance(operand, ast.Attribute) and operand.attr == "kind":
                    found.append(f"{path.name}:{operand.lineno}")
    assert found == []


# ---------------------------------------------------------------------------
# Precision
# ---------------------------------------------------------------------------


def test_no_module_of_the_model_reads_the_process_default_dtype():
    """Every model module and every module a backend builds takes its
    precision as an argument, so the process default decides nothing about a
    model."""
    readers = [
        str(path.relative_to(NN.parent))
        for package in ("nn", "backends", "kernels", "models")
        for path in sorted((NN.parent / package).rglob("*.py"))
        if re.search(r"\b[gs]et_default_dtype\b", path.read_text())
    ]
    assert readers == []


@pytest.mark.parametrize(
    "distance_transform",
    [AgnesiTransformConfig(trainable=True), SoftTransformConfig()],
    ids=["agnesi", "soft"],
)
def test_a_model_is_the_same_under_any_process_default(distance_transform, dtype):
    """A model built in one precision under the other process default is the
    model built under its own: float64 under float32, and float32 under
    float64."""
    graph = cluster()
    expected = _backbone(distance_transform=distance_transform)(graph).layers
    built_in = precision()
    other = torch.float32 if dtype == torch.float64 else torch.float64
    torch.set_default_dtype(other)  # the fixture restores it
    built = build_backbone(
        _config(distance_transform=distance_transform),
        ELEMENTS,
        avg_num_neighbors=3.0,
        precision=built_in,
        backend=ReferenceBackend(),
    )
    initialize_model_weights(built, 0)
    held = {
        name: tensor.dtype
        for name, tensor in [*built.named_parameters(), *built.named_buffers()]
        if tensor.is_floating_point()
    }
    assert set(held.values()) == {dtype}, held
    for ours, theirs in zip(built(graph).layers, expected, strict=True):
        assert ours.dtype == dtype
        assert torch.equal(ours, theirs)


# ---------------------------------------------------------------------------
# The element one-hot
# ---------------------------------------------------------------------------


def _table_one_hot(atomic_numbers: torch.Tensor) -> torch.Tensor:
    columns = torch.tensor([ELEMENTS.index(int(z)) for z in atomic_numbers])
    return torch.nn.functional.one_hot(columns, len(ELEMENTS)).to(
        torch.get_default_dtype()
    )


def test_the_one_hot_and_the_index_are_the_element_tables():
    graph = cluster()
    features = _backbone()(graph)
    assert torch.equal(
        features.node_attrs, _table_one_hot(graph["node_atomic_numbers"])
    )
    assert torch.equal(features.element_index, features.node_attrs.argmax(dim=-1))


def test_the_one_hot_is_in_the_models_precision():
    model = _backbone()
    assert model(cluster()).node_attrs.dtype == torch.get_default_dtype()


@pytest.mark.parametrize(
    ("atomic_numbers", "message"),
    [
        ((1, 119), r"atomic_numbers: .*holds \[119\]"),
        (iter((0, 1)), "element table"),
    ],
    ids=["outside", "iterator"],
)
def test_the_element_table_is_checked_at_build(atomic_numbers, message):
    """The check itself is the element embedding's, tested there."""
    with pytest.raises(ValueError, match=message):
        build_backbone(
            _config(),
            atomic_numbers,
            avg_num_neighbors=1.0,
            precision="float64",
            backend=ReferenceBackend(),
        )


def test_nothing_the_backbone_keeps_beyond_its_saved_state_depends_on_the_table():
    """A lookup derived from the table and kept would go stale when a saved
    state replaces the table."""

    def kept(model):
        saved = set(model.state_dict())
        return {
            name: tensor for name, tensor in model.named_buffers() if name not in saved
        }

    first = build_backbone(
        _config(),
        (1, 6, 8),
        avg_num_neighbors=1.0,
        precision="float64",
        backend=ReferenceBackend(),
    )
    second = build_backbone(
        _config(),
        (3, 29, 79),
        avg_num_neighbors=1.0,
        precision="float64",
        backend=ReferenceBackend(),
    )
    first_kept, second_kept = kept(first), kept(second)
    assert first_kept.keys() == second_kept.keys()
    for name, tensor in first_kept.items():
        assert torch.equal(tensor, second_kept[name]), name


def test_a_backbone_built_at_one_table_computes_at_the_table_it_loads():
    """Only the table's length is fixed at build: a state for another table
    of that length gives the backbone built at that table, padding included."""
    source = _trained("residual")
    other = (3, 29, 79)
    state = canonical_state(source)
    state["element_embedding"] = {
        **state["element_embedding"],
        "atomic_numbers": torch.tensor(other),
    }
    built_at_other = build_backbone(
        _config(**VARIANTS["residual"]),
        other,
        avg_num_neighbors=3.7,
        precision=precision(),
        backend=ReferenceBackend(),
    )
    loaded_into_original = _backbone(**VARIANTS["residual"])
    load_canonical_state(built_at_other, state)
    load_canonical_state(loaded_into_original, state)
    graph = _padded(cluster(), n_atoms=2, n_edges=2)
    graph["node_atomic_numbers"] = torch.tensor([3, 29, 79, 29, 3, 79, 0, 0])
    results = []
    with torch.enable_grad():
        for model in (loaded_into_original, built_at_other):
            positions = graph["positions"].clone().requires_grad_(True)
            layers = model({**graph, "positions": positions}).layers
            (gradient,) = torch.autograd.grad(layers[-1].sum(), positions)
            results.append((layers, gradient))
    (ours, our_gradient), (theirs, their_gradient) = results
    for our_layer, their_layer in zip(ours, theirs, strict=True):
        assert torch.equal(our_layer, their_layer)
    assert torch.equal(our_gradient, their_gradient)


def test_a_backbone_built_from_a_saved_table_loads_its_state():
    """What a checkpoint loader does: the table is read from the state before
    the model is built."""
    source = _trained("residual")
    state = canonical_state(source)
    target = build_backbone(
        _config(**VARIANTS["residual"]),
        state["element_embedding"]["atomic_numbers"],
        avg_num_neighbors=1.0,
        precision=precision(),
        backend=ReferenceBackend(),
    )
    load_canonical_state(target, state)
    graph = cluster()
    for ours, theirs in zip(target(graph).layers, source(graph).layers, strict=True):
        assert torch.equal(ours, theirs)


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {
            "radial_basis": GaussianBasisConfig(),
            "distance_transform": SoftTransformConfig(),
        },
        {"distance_transform": AgnesiTransformConfig()},
        {"radial_basis": ChebyshevBasisConfig()},
        {"layers": layers(NonlinearInteractionConfig(), DENSITY, correlation=2)},
    ],
    ids=["bessel", "gaussian_soft", "agnesi", "chebyshev", "nonlinear_density"],
)
def test_the_checkpoint_holds_only_learned_weights_and_fitted_statistics(overrides):
    """What the configuration fixes is rebuilt from it and never saved.

    A saved constant would be overwritten by the checkpoint's value while the
    configuration, and so the neighbour list, kept its own: a checkpoint for
    another `r_max` would load without error and compute with two cutoffs.
    """
    model = _backbone(**overrides)
    parameters = {name for name, _ in model.named_parameters()}
    saved = set(model.state_dict()) - parameters
    assert "element_embedding.atomic_numbers" in saved
    assert {key.rsplit(".", 1)[-1] for key in saved} <= {
        "atomic_numbers",
        "neighbours",
    }, saved


#: Every option that changes which tensors the backbone saves.
SAVED_STATE_VARIANTS: dict[str, dict[str, Any]] = {
    **VARIANTS,
    "bessel_trainable": {"radial_basis": BesselBasisConfig(trainable=True)},
    "gaussian_trainable": {"radial_basis": GaussianBasisConfig(trainable=True)},
    "chebyshev": {"radial_basis": ChebyshevBasisConfig()},
    "agnesi_trainable": {"distance_transform": AgnesiTransformConfig(trainable=True)},
    "soft_trainable": {"distance_transform": SoftTransformConfig(trainable=True)},
    "agnostic_product": {"use_agnostic_product": True},
    "envelope_on_the_output": {
        "layers": layers(OUTPUT_ENVELOPE, OUTPUT_ENVELOPE, correlation=2)
    },
}


def _trained(variant: str) -> MACEBackbone:
    """A backbone whose every saved number differs from a freshly built one's,
    trainable constants and the neighbour count included."""
    model = _backbone(seed=1, avg_num_neighbors=3.7, **SAVED_STATE_VARIANTS[variant])
    generator = torch.Generator().manual_seed(5)
    for parameter in model.parameters():
        noise = torch.randn(parameter.shape, generator=generator)
        parameter.add_(0.01 * noise.to(parameter.dtype))
    return model


@pytest.mark.parametrize("variant", sorted(SAVED_STATE_VARIANTS))
def test_a_saved_state_rebuilds_the_backbone_bit_for_bit(variant):
    """The second backbone starts from other weights and another neighbour
    count, so a tensor the state leaves out is one the two disagree on."""
    source = _trained(variant)
    target = _backbone(seed=2, avg_num_neighbors=1.0, **SAVED_STATE_VARIANTS[variant])
    load_canonical_state(target, canonical_state(source))
    source_state, target_state = source.state_dict(), target.state_dict()
    assert source_state.keys() == target_state.keys()
    for key, tensor in source_state.items():
        assert torch.equal(tensor, target_state[key]), key
    graph = cluster()
    for ours, theirs in zip(source(graph).layers, target(graph).layers, strict=True):
        assert torch.equal(ours, theirs)


@pytest.mark.parametrize("variant", sorted(SAVED_STATE_VARIANTS))
def test_the_saved_state_holds_the_element_table_once(variant):
    state = canonical_state(_backbone(**SAVED_STATE_VARIANTS[variant]))
    assert [
        (path, name)
        for path, tensors in state.items()
        for name in tensors
        if name == "atomic_numbers"
    ] == [("element_embedding", "atomic_numbers")]
    assert state["element_embedding"]["atomic_numbers"].tolist() == list(ELEMENTS)
    assert state["element_embedding"]["weight"].shape == (len(ELEMENTS), 4)


class _ReversedLinear(ReferenceLinear):
    """The reference linear holding its weight reversed, as a backend with
    its own layout would, and converting at the canonical boundary."""

    def forward(self, features):
        return equivariant_linear(
            features,
            self.weight.flip(0) * self.path_normalization,
            self.row,
            self.column,
            self.source,
            self.bias,
            self.bias_row,
            self.dim_out,
        )

    def to_canonical(self):
        return {"weight": self.weight.detach().flip(0), "bias": self.bias.detach()}

    def load_canonical(self, state):
        super().load_canonical({**state, "weight": state["weight"].flip(0)})


class _DerivedBackend(ReferenceBackend):
    name = "derived"

    def make_linear(self, kernel_spec):
        return _ReversedLinear(kernel_spec)


@fp64_only
def test_one_saved_state_builds_with_any_backend():
    """The backend is chosen by whoever builds the model: it is not part of
    the config, and what is saved is the canonical layout, not the layout a
    backend holds."""
    source = _trained("residual")
    target = build_backbone(
        _config(**VARIANTS["residual"]),
        ELEMENTS,
        avg_num_neighbors=1.0,
        precision=precision(),
        backend=_DerivedBackend(),
    )
    load_canonical_state(target, canonical_state(source))
    assert any(isinstance(module, _ReversedLinear) for module in target.modules())
    graph = cluster()
    for ours, theirs in zip(target(graph).layers, source(graph).layers, strict=True):
        assert_close(ours, theirs, "derived backend")


def test_the_element_embedding_draws_its_weights_with_the_ops():
    model = build_backbone(
        _config(),
        ELEMENTS,
        avg_num_neighbors=1.0,
        precision="float64",
        backend=ReferenceBackend(),
    )
    assert "element_embedding" in initialize_model_weights(model, 0)
    assert float(model.element_embedding.weight.abs().max()) > 0.0


def test_the_neighbour_count_is_saved_where_it_is_read():
    """A block that normalizes by a learned density has no neighbour count."""
    plain = canonical_state(_backbone(avg_num_neighbors=3.7))
    density = canonical_state(_backbone(**VARIANTS["density"]))
    assert float(
        plain["interactions.1.body.normalization"]["neighbours"]
    ) == pytest.approx(3.7)
    assert not [path for path, saved in density.items() if "neighbours" in saved]


def test_untrained_constants_are_not_saved():
    """A basis or transform built without ``trainable`` is rebuilt from the config."""
    state = canonical_state(_backbone(distance_transform=AgnesiTransformConfig()))
    assert not [path for path in state if path.startswith("edge_embedding")]


def test_trained_constants_are_saved():
    state = canonical_state(
        _backbone(distance_transform=AgnesiTransformConfig(trainable=True))
    )
    assert [path for path in state if path.startswith("edge_embedding")] == [
        "edge_embedding.radial_embedding.distance_transform"
    ]


def test_a_table_its_module_refuses_is_reported_under_the_modules_path():
    """The table is checked by the module that loads it, so the error names
    the module's path and the table."""
    target = _backbone(seed=2, avg_num_neighbors=1.0)
    state = canonical_state(_trained("residual"))
    state["element_embedding"] = {
        **state["element_embedding"],
        "atomic_numbers": torch.tensor([8, 6, 1]),
    }
    with pytest.raises(
        ValueError, match=r"^element_embedding: atomic_numbers: .*not strictly"
    ):
        load_canonical_state(target, state)


def _state_without(state, path, name):
    changed = {key: dict(value) for key, value in state.items()}
    del changed[path][name]
    return changed


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda state: _state_without(
                state, "interactions.0.body.normalization", "neighbours"
            ),
            "interactions.0.body.normalization: missing 'neighbours'",
        ),
        (
            lambda state: {**state, "extra": {"weight": torch.zeros(1)}},
            "extra: no module here saves state",
        ),
        (
            lambda state: {**state, "edge_embedding.radial_embedding": {}},
            "edge_embedding.radial_embedding: no module here saves state",
        ),
        (
            lambda state: {**state, "": {}},
            "<root>: no module here saves state",
        ),
        (
            lambda state: {
                **state,
                "interactions.0.body.normalization": {
                    **state["interactions.0.body.normalization"],
                    "extra": torch.zeros(1),
                },
            },
            "interactions.0.body.normalization: unexpected 'extra'",
        ),
        (
            lambda state: {
                **state,
                "element_embedding": {
                    **state["element_embedding"],
                    "weight": torch.zeros(5),
                },
            },
            "'weight' has shape (5,)",
        ),
    ],
)
def test_a_state_that_does_not_fit_is_refused_and_nothing_is_loaded(change, message):
    target = _backbone(seed=2, avg_num_neighbors=1.0)
    before = {key: tensor.clone() for key, tensor in target.state_dict().items()}
    with pytest.raises(ValueError, match=re.escape(message)):
        load_canonical_state(target, change(canonical_state(_trained("residual"))))
    for key, tensor in target.state_dict().items():
        assert torch.equal(tensor, before[key]), key


# ---------------------------------------------------------------------------
# Ops the backend declines
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("op", ["spherical_harmonics", "radial_basis"])
def test_an_edge_op_the_backend_declined_is_refused_at_build(op):
    backend = ReferenceBackend()
    setattr(backend, f"make_{op}", lambda kernel_spec: None)
    with pytest.raises(UnsupportedKernelSpecError, match=f"declined '{op}'"):
        _backbone(backend)


class _Recording:
    """The reference backend, counting every factory call."""

    def __init__(self, span=None, bases=frozenset({"reduced", "full"})):
        self._backend = ReferenceBackend()
        self.calls: list[str] = []
        self.spans: list[tuple] = []
        self._span = span
        self._bases = bases
        self.name = "recording"

    def capabilities(self) -> BackendCapabilities:
        declared = self._backend.capabilities()
        return type(declared)(
            ops=declared.ops,
            devices=declared.devices,
            dtypes=declared.dtypes,
            max_lmax=declared.max_lmax,
            layouts=declared.layouts,
            bases=self._bases,
            supports_double_backward=declared.supports_double_backward,
        )

    def make_interaction_layer(self, kernel_specs):
        self.calls.append("make_interaction_layer")
        self.spans.append(kernel_specs)
        return self._span

    def __getattr__(self, name):
        factory = getattr(self._backend, name)

        def recorded(kernel_spec):
            self.calls.append(name)
            self.capabilities().require(kernel_spec, self.name)
            return factory(kernel_spec)

        return recorded


def test_the_forward_builds_and_resolves_nothing():
    backend = _Recording()
    model = _backbone(backend)
    made = len(backend.calls)
    model(cluster())
    assert len(backend.calls) == made


#: The modules a model's forward runs through that hold no kernel of their
#: own: every module of ``nn`` but the radial and gate arithmetic.
BLOCK_MODULES = sorted(
    path.name
    for path in NN.glob("*.py")
    if path.name not in ("__init__.py", "radial.py")
)


@pytest.mark.parametrize("name", BLOCK_MODULES)
def test_the_blocks_carry_no_dispatch_probe_or_layout_move(name):
    """The frozen tree's dispatch lives inside its blocks; none of it may."""
    forbidden = (
        "conv_fusion",
        "is_scripting",
        "compile_mode",
        "torch.jit",
        ".permute(",
        ".transpose(",
        "forward =",
    )
    source = (NN / name).read_text(encoding="utf-8")
    assert [token for token in forbidden if token in source] == []


def test_the_block_modules_are_the_ones_a_model_is_made_of():
    assert {"backbone.py", "interaction.py", "normalization.py"} <= set(BLOCK_MODULES)


@pytest.mark.parametrize(
    "block", [InteractionBlock, ResidualInteractionBlock, NonLinearInteractionBlock]
)
def test_every_block_takes_the_edges_as_one_object(block):
    assert list(inspect.signature(block.forward).parameters)[1:] == [
        "node_features",
        "edges",
        "node_attrs",
        "sender",
        "receiver",
        "num_nodes",
    ]


# ---------------------------------------------------------------------------
# The edges are lazy
# ---------------------------------------------------------------------------


class _Counting(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.count = 0

    def forward(self, *args):
        self.count += 1
        return self.inner(*args)


def test_an_edge_quantity_nobody_reads_is_never_computed():
    model = _backbone()
    graph = cluster()
    harmonics = _Counting(model.edge_embedding.spherical_harmonics)
    radial = _Counting(model.edge_embedding.radial_embedding)
    vectors = (
        graph["positions"][graph["edge_index"][1]]
        - graph["positions"][graph["edge_index"][0]]
    )
    edges = EdgeInputs(
        vectors, graph["node_atomic_numbers"], graph["edge_index"], harmonics, radial
    )
    assert (harmonics.count, radial.count) == (0, 0)
    _ = edges.attributes
    _ = edges.attributes
    assert (harmonics.count, radial.count) == (1, 0)
    _ = edges.radial
    _ = edges.envelope
    assert (harmonics.count, radial.count) == (1, 1)


# ---------------------------------------------------------------------------
# The span request
# ---------------------------------------------------------------------------


def test_every_block_asks_for_its_span_once_naming_every_member():
    backend = _Recording()
    model = _backbone(
        backend, distance_transform=AgnesiTransformConfig(), **VARIANTS["density"]
    )
    assert backend.calls.count("make_interaction_layer") == len(model.interactions)
    for members in backend.spans:
        for required in (
            RadialBasisSpec,
            SphericalHarmonicsSpec,
            DistanceTransformSpec,
            RadialMLPSpec,
            ChannelwiseTPConvSpec,
        ):
            assert any(isinstance(member, required) for member in members), required


@pytest.mark.parametrize(
    ("transform", "kind"),
    [
        (NoDistanceTransformConfig(), "none"),
        (AgnesiTransformConfig(), "agnesi"),
        (SoftTransformConfig(), "soft"),
    ],
)
def test_every_span_request_names_a_distance_transform(transform, kind):
    """No transform is the kind ``none``, not a member left out, so a span
    never infers the transform from what it was not handed."""
    backend = _Recording()
    _backbone(backend, distance_transform=transform)
    for members in backend.spans:
        (named,) = [m for m in members if isinstance(m, DistanceTransformSpec)]
        assert named.kind == kind


def test_each_layer_records_its_envelope_placement_on_its_radial_network():
    """Per agnostic layer and nowhere else: the radial basis does not say,
    and a span reads the placement from the network that makes the path
    weights. The nonlinear layer's network has no placement to record."""
    backend = _Recording()
    model = _backbone(
        backend,
        layers=layers(
            RESIDUAL, OUTPUT_ENVELOPE, NonlinearInteractionConfig(), correlation=2
        ),
    )
    placements = [
        {m.envelope for m in members if isinstance(m, NormalizedSiluMLPSpec)}
        for members in backend.spans
    ]
    assert placements == [{"basis"}, {"output"}, set()]
    assert not hasattr(model.edge_embedding.kernel_specs[0], "apply_cutoff")
    for block in model.interactions:
        assert not hasattr(block, "envelope_outside")


@pytest.mark.parametrize(
    "options",
    [
        {"radial_basis": ChebyshevBasisConfig(num_basis=8, include_constant=True)},
        {"radial_basis": BesselBasisConfig(num_basis=8, trainable=True)},
    ],
    ids=["chebyshev-constant", "trainable-bessel"],
)
def test_the_span_request_states_every_option_of_the_radial_basis(options):
    """The radial basis a span is asked about is the one the model built: an
    option of the basis section that changed what it computes reaches the
    specification, so a backend that does not handle it can decline."""
    backend = _Recording()
    model = _backbone(backend, **options)
    asked = {
        member
        for members in backend.spans
        for member in members
        if isinstance(member, RadialBasisSpec)
    }
    assert asked == {model.edge_embedding.kernel_specs[0]}
    (spec,) = asked
    basis = options["radial_basis"]
    for option in ("include_constant", "trainable"):
        assert getattr(spec, option, None) == getattr(basis, option, None)


def test_the_radial_embedding_is_the_backends_op():
    backend = _Recording()
    model = _backbone(backend)
    assert "make_radial_basis" in backend.calls
    assert "make_spherical_harmonics" in backend.calls
    radial = model.edge_embedding.kernel_specs[0]
    assert isinstance(radial, BesselBasisSpec)
    assert radial.cutoff == R_MAX


def test_an_accepted_span_changes_nothing_the_reference_computes():
    graph = cluster()
    plain = _backbone(seed=9)
    offered = _backbone(_Recording(span=torch.nn.Identity()), seed=9)
    for ours, theirs in zip(offered(graph).layers, plain(graph).layers, strict=True):
        assert torch.equal(ours, theirs)


def test_a_span_holding_state_is_refused():
    with pytest.raises(ValueError, match="holds"):
        _backbone(_Recording(span=torch.nn.Linear(2, 2)))


# ---------------------------------------------------------------------------
# The Clebsch-Gordan basis
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("basis", ["reduced", "full"])
def test_the_basis_reaches_every_contraction_unchanged(basis):
    config = _config(clebsch_gordan_basis=basis)
    assert ModelConfig.model_validate(config.model_dump(mode="json")) == config
    model = build_backbone(
        config,
        ELEMENTS,
        avg_num_neighbors=1.0,
        precision=precision(),
        backend=ReferenceBackend(),
    )
    products = cast(list[EquivariantProductBasisBlock], list(model.products))
    assert [product.contraction.kernel_spec.basis for product in products] == [
        basis,
        basis,
    ]


def test_a_full_basis_model_builds_only_on_a_backend_that_declares_it():
    reduced_only = _Recording(bases=frozenset({"reduced"}))
    _backbone(reduced_only)
    with pytest.raises(UnsupportedKernelSpecError, match="full"):
        _backbone(_Recording(bases=frozenset({"reduced"})), clebsch_gordan_basis="full")


# ---------------------------------------------------------------------------
# Padding
# ---------------------------------------------------------------------------


#: Each place an envelope is multiplied in, which is what makes padding inert.
PADDED_VARIANTS: dict[str, dict[str, Any]] = {
    **VARIANTS,
    "residual_output_envelope": {
        "layers": layers(OUTPUT_ENVELOPE, OUTPUT_ENVELOPE, correlation=2)
    },
    "density_output_envelope": {
        "layers": layers(
            AgnosticInteractionConfig(density=True, envelope="output"),
            AgnosticInteractionConfig(density=True, envelope="output"),
            correlation=2,
        )
    },
}


@pytest.mark.parametrize("variant", sorted(PADDED_VARIANTS))
def test_a_padded_batch_gives_identical_features_on_the_real_slots(variant):
    model = _backbone(**PADDED_VARIANTS[variant])
    water = ([8, 1, 1], [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    methane_fragment = ([6, 1], [[0.0, 0.0, 0.0], [1.1, 0.0, 0.0]])
    batch = graph_of([water, methane_fragment])
    padded = _padded(batch, n_atoms=4, n_edges=9)
    n_real = batch["positions"].shape[0]
    # The same numbers up to rounding, not bit for bit: a matrix product over
    # more rows may tile its sums differently.
    for ours, theirs in zip(model(padded).layers, model(batch).layers, strict=True):
        assert_close(ours[:n_real], theirs, "real slots")


# ---------------------------------------------------------------------------
# The layer steps, and a caller that owns only some of the nodes
# ---------------------------------------------------------------------------

#: Every node's features ``[n_nodes, width]`` from the local nodes'
#: ``[num_local, width]``: what a caller with ghosts does between two layers.
Exchange = Callable[[torch.Tensor], torch.Tensor]


def run_steps(
    model: MACEBackbone,
    graph: Mapping[str, torch.Tensor],
    num_local: int | None = None,
    exchange: Exchange | None = None,
) -> NodeFeatures:
    """The backbone run one layer at a time, as a caller with ghosts runs it:
    the exchange is the caller's, before every layer past the first."""
    features, inputs = model.embed(graph)
    layers = []
    for index in range(len(model.interactions)):
        if index > 0 and exchange is not None:
            features = exchange(features)
        features = model.layer(index, features, inputs, num_local)
        layers.append(features)
    return model.collect(layers, inputs, num_local)


def whole_run_exchange(full_layers: tuple[torch.Tensor, ...], num_local: int):
    """An exchange that fills the ghosts from a whole-system run, as a real
    one would from the domains that own them. Returns it with the list of the
    layers it was called after."""
    calls: list[int] = []

    def exchange(features: torch.Tensor) -> torch.Tensor:
        layer = len(calls)
        calls.append(layer)
        return torch.cat([features, full_layers[layer][num_local:]], dim=0)

    return exchange, calls


def domain_of(graph: Mapping[str, torch.Tensor], num_local: int):
    """``graph`` as the domain owning its first ``num_local`` nodes sees it:
    every edge into its own atoms, from local and ghost senders alike, and
    none into the ghosts."""
    domain = dict(graph)
    keep = graph["edge_index"][1] < num_local
    domain["edge_index"] = graph["edge_index"][:, keep]
    domain["shifts"] = graph["shifts"][keep]
    return domain


def assert_same_features(ours: NodeFeatures, theirs: NodeFeatures) -> None:
    """Bit for bit, in every field."""
    assert len(ours.layers) == len(theirs.layers)
    for index, (mine, other) in enumerate(zip(ours.layers, theirs.layers, strict=True)):
        assert torch.equal(mine, other), f"layer {index}"
    for field in dataclasses.fields(NodeFeatures):
        mine, other = getattr(ours, field.name), getattr(theirs, field.name)
        if isinstance(mine, torch.Tensor):
            assert torch.equal(mine, other), field.name


#: Each interaction variant, and what else changes what the steps hand on.
STEP_CASES: dict[str, dict[str, Any]] = {
    **VARIANTS,
    "agnostic_product": {"use_agnostic_product": True},
    "three_layers": {"layers": layers(RESIDUAL, RESIDUAL, RESIDUAL, correlation=2)},
    "one_layer": {"layers": layers(RESIDUAL, correlation=2)},
}


@pytest.mark.parametrize("case", sorted(STEP_CASES))
def test_forward_is_the_steps_in_order(case):
    model = _backbone(seed=4, **STEP_CASES[case])
    graph = clusters(0, 1)
    assert_same_features(model(graph), run_steps(model, graph))


def test_embed_returns_what_the_first_layer_reads_and_every_layer_shares():
    model = _backbone()
    graph = cluster()
    features, inputs = model.embed(graph)
    assert isinstance(inputs, LayerInputs)
    assert features is inputs.embedding
    assert features.shape == (6, model.num_features)
    assert inputs.num_nodes == 6
    assert torch.equal(inputs.sender, graph["edge_index"][0])
    assert torch.equal(inputs.receiver, graph["edge_index"][1])
    with pytest.raises(dataclasses.FrozenInstanceError):
        inputs.num_nodes = 3  # ty: ignore[invalid-assignment]


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_a_domain_with_ghosts_reproduces_its_local_atoms(variant):
    graph = cluster(5)
    model = _backbone(seed=2, **VARIANTS[variant])
    full = model(graph)
    exchange, calls = whole_run_exchange(full.layers, num_local=3)
    features = run_steps(model, domain_of(graph, 3), num_local=3, exchange=exchange)
    assert calls == [0]
    for ours, theirs in zip(features.layers, full.layers, strict=True):
        assert ours.shape[0] == 3
        assert_close(ours, theirs[:3], f"{variant} local atoms")
    for field in dataclasses.fields(NodeFeatures):
        ours, theirs = getattr(features, field.name), getattr(full, field.name)
        if isinstance(ours, torch.Tensor):
            assert ours.shape[0] == 3, field.name
            assert torch.equal(ours, theirs[:3]), field.name


def _periodic_graph() -> dict[str, torch.Tensor]:
    """Four atoms in a cubic cell a little wider than the cutoff, with every
    edge to an image in the 26 neighbouring cells."""
    dtype = torch.get_default_dtype()
    length = 3.4
    positions = np.random.default_rng(11).uniform(0.0, length, size=(4, 3))
    images = np.array(
        [[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    )
    senders, receivers, shifts = [], [], []
    for sender in range(4):
        for receiver in range(4):
            for image in images:
                # The sender's image sits at its position minus the shift.
                shift = -length * image
                distance = np.linalg.norm(
                    positions[receiver] - positions[sender] + shift
                )
                if 0.0 < distance < R_MAX:
                    senders.append(sender)
                    receivers.append(receiver)
                    shifts.append(shift)
    return {
        "positions": torch.tensor(positions, dtype=dtype),
        "node_atomic_numbers": torch.tensor([8, 1, 1, 6]),
        "edge_index": torch.tensor([senders, receivers], dtype=torch.int64),
        "shifts": torch.tensor(np.array(shifts), dtype=dtype),
        "batch": torch.zeros(4, dtype=torch.int64),
        "ptr": torch.tensor([0, 4]),
    }


def _with_images_as_ghosts(periodic: Mapping[str, torch.Tensor]):
    """A periodic graph rewritten without shifts: every image a local atom
    receives from becomes a ghost node after the local ones, at its owner's
    position minus the shift. Returns the graph and each ghost's owner."""
    sender, receiver = periodic["edge_index"]
    crossing = periodic["shifts"].abs().sum(dim=-1) > 0
    keys = torch.cat([sender[:, None].to(periodic["shifts"]), periodic["shifts"]], 1)
    ghosts, ghost_of_edge = torch.unique(keys[crossing], dim=0, return_inverse=True)
    owner = ghosts[:, 0].to(torch.int64)
    num_local = periodic["positions"].shape[0]
    domain_sender = sender.clone()
    domain_sender[crossing] = num_local + ghost_of_edge
    graph = {
        "positions": torch.cat(
            [periodic["positions"], periodic["positions"][owner] - ghosts[:, 1:]]
        ),
        "node_atomic_numbers": torch.cat(
            [periodic["node_atomic_numbers"], periodic["node_atomic_numbers"][owner]]
        ),
        "edge_index": torch.stack([domain_sender, receiver]),
        "shifts": torch.zeros_like(periodic["shifts"]),
        "batch": torch.zeros(num_local + len(owner), dtype=torch.int64),
        "ptr": torch.tensor([0, num_local + len(owner)]),
    }
    return graph, owner


@fp64_only
@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_gradients_pass_through_the_steps_and_the_callers_exchange(variant):
    """Forces need the ghosts' gradients back at their owners. Here each
    ghost is a periodic image of a local atom and the exchange gathers its
    features from that atom, so the caller's run is the periodic one and its
    gradient has to be."""
    model = _backbone(seed=6, **VARIANTS[variant])
    with torch.enable_grad():
        periodic = _periodic_graph()
        periodic["positions"].requires_grad_(True)
        whole = model(periodic).layers[-1]
        (expected,) = torch.autograd.grad(whole.sum(), periodic["positions"])

        local_positions = periodic["positions"].detach().clone().requires_grad_(True)
        graph, owner = _with_images_as_ghosts(
            {**periodic, "positions": local_positions}
        )
        assert len(owner) > 0
        features = run_steps(
            model,
            graph,
            num_local=4,
            exchange=lambda local: torch.cat([local, local[owner]], dim=0),
        )
        (gradient,) = torch.autograd.grad(features.layers[-1].sum(), local_positions)
    assert_close(features.layers[-1], whole.detach(), f"{variant} features")
    assert expected.abs().max() > 1e-6
    assert_close(gradient, expected, f"{variant} gradient")


def test_a_layer_given_too_few_rows_names_the_exchange():
    model = _backbone()
    graph = cluster(5)
    features, inputs = model.embed(domain_of(graph, 3))
    local = model.layer(0, features, inputs, num_local=3)
    with pytest.raises(ValueError, match=r"3 node\(s\).*6.*exchange"):
        model.layer(1, local, inputs, num_local=3)


class _ReadsItsOwnWidth(torch.nn.Module):
    """An interaction that reads a tensor of another width than the layer
    before it returns, as one folded for inference would."""

    def __init__(self, interaction: torch.nn.Module, width: int) -> None:
        super().__init__()
        self.interaction = interaction
        self.width = width

    def forward(self, features, *rest):
        return self.interaction(features[:, : self.width], *rest)


def test_a_layer_does_not_refuse_an_exchanged_tensor_on_its_width():
    model = _backbone(seed=5)
    graph = cluster()
    expected = model(graph)
    features, inputs = model.embed(graph)
    features = model.layer(0, features, inputs)
    width = features.shape[1]
    model.interactions[1] = _ReadsItsOwnWidth(model.interactions[1], width)
    wider = torch.cat([features, torch.ones(features.shape[0], 5).to(features)], dim=1)
    # Up to rounding, not bit for bit: the interaction reads a slice.
    assert_close(model.layer(1, wider, inputs), expected.layers[1], "wider")


def test_a_plain_first_layer_gives_an_isolated_atom_no_features():
    """It has no input skip, so nothing reaches an atom without neighbours. A
    residual first layer, the default, carries the element embedding to it."""
    alone = graph_of([([8], [[0.0, 0.0, 0.0]])])
    assert alone["edge_index"].shape[1] == 0
    plain_first = _backbone(seed=3, layers=layers(PLAIN, RESIDUAL))
    for layer in plain_first(alone).layers:
        assert torch.count_nonzero(layer) == 0
    residual_first = _backbone(seed=3, layers=ModelConfig().layers)
    assert all(layer.abs().max() > 0 for layer in residual_first(alone).layers)


# ---------------------------------------------------------------------------
# Descriptors
# ---------------------------------------------------------------------------


def test_the_invariant_descriptors_are_each_layers_scalars():
    model = _backbone(layers=layers(RESIDUAL, RESIDUAL, RESIDUAL, correlation=2))
    features = model(cluster())
    channels = model.num_features
    every = model.atomic_descriptors(features)
    assert every.shape[1] == 3 * channels
    for layer in range(3):
        assert torch.equal(
            every[:, layer * channels : (layer + 1) * channels],
            features.layers[layer][:, :channels],
        )
    assert torch.equal(
        model.atomic_descriptors(features, num_layers=2), every[:, : 2 * channels]
    )


def test_the_full_descriptors_are_the_layers_side_by_side():
    model = _backbone()
    features = model(cluster())
    full = model.atomic_descriptors(features, invariants_only=False)
    widths = [layer.shape[1] for layer in features.layers]
    assert full.shape[1] == sum(widths)
    # The last layer carries only its scalars.
    assert widths[-1] == model.num_features
    assert torch.equal(
        model.atomic_descriptors(features, num_layers=1, invariants_only=False),
        features.layers[0],
    )


def test_a_layer_without_scalars_gives_no_invariant_descriptors():
    """A model of a dipole alone ends in a layer of vectors."""
    model = _backbone(observables=DIPOLE_ALONE)
    features = model(cluster())
    descriptors = model.atomic_descriptors(features)
    assert torch.equal(descriptors, features.layers[0][:, : model.num_features])
    with pytest.raises(ValueError, match="carries scalars"):
        one_layer = _backbone(
            layers=layers(RESIDUAL, correlation=2), observables=DIPOLE_ALONE
        )
        one_layer.atomic_descriptors(one_layer(cluster()))


def test_a_layer_count_out_of_range_is_refused():
    model = _backbone()
    features = model(cluster())
    with pytest.raises(ValueError, match="num_layers"):
        model.atomic_descriptors(features, num_layers=3)


# ---------------------------------------------------------------------------
# Compile
# ---------------------------------------------------------------------------


@fp64_only
@pytest.mark.parametrize("variant", ["residual", "nonlinear"])
def test_the_backbone_compiles_whole(variant):
    from torch._dynamo import reset
    from torch._dynamo.testing import CompileCounter

    model = _backbone(**VARIANTS[variant])
    graph = cluster()
    reset()
    counter = CompileCounter()
    compiled = torch.compile(model, backend=counter, fullgraph=True)
    result = compiled(graph)
    assert isinstance(result, NodeFeatures)
    eager = model(graph)
    for ours, theirs in zip(result.layers, eager.layers, strict=True):
        assert_close(ours, theirs, f"{variant} compiled")
    assert torch.equal(result.node_attrs, eager.node_attrs)
    assert torch.equal(result.element_index, eager.element_index)
    assert counter.frame_count == 1


@fp64_only
@pytest.mark.parametrize("variant", ["residual", "nonlinear"])
def test_each_step_compiles_whole_on_its_own(variant):
    """A decomposed run compiles the steps separately, its exchange between
    the compiled regions. One frame per step: ``embed``, each layer, and
    ``collect``."""
    from torch._dynamo import reset
    from torch._dynamo.testing import CompileCounter

    model = _backbone(**VARIANTS[variant])
    graph = domain_of(cluster(5), 3)
    eager = model(cluster(5))
    exchange, _ = whole_run_exchange(eager.layers, num_local=3)
    reset()
    counter = CompileCounter()
    embed = torch.compile(model.embed, backend=counter, fullgraph=True)
    layer = torch.compile(model.layer, backend=counter, fullgraph=True)
    collect = torch.compile(model.collect, backend=counter, fullgraph=True)

    features, inputs = embed(graph)
    assert isinstance(inputs, LayerInputs)
    assert counter.frame_count == 1
    layers = []
    for index in range(len(model.interactions)):
        if index > 0:
            features = exchange(features)
        features = layer(index, features, inputs, 3)
        layers.append(features)
        assert counter.frame_count == 2 + index
    result = collect(layers, inputs, 3)
    assert isinstance(result, NodeFeatures)
    assert counter.frame_count == 2 + len(model.interactions)
    for ours, theirs in zip(result.layers, eager.layers, strict=True):
        assert_close(ours, theirs[:3], f"{variant} compiled steps")
    assert torch.equal(result.node_attrs, eager.node_attrs[:3])
    assert torch.equal(result.element_index, eager.element_index[:3])
    assert torch.equal(result.embedding, eager.embedding[:3])
