"""The element embedding and the radial embedding block.

The radial block's forward runs three steps in an order that is load-bearing
and invisible from outside unless asserted: the cutoff is computed on the RAW
edge lengths, then the distance transform, then the basis. With an Agnesi
transform, an envelope computed from the transformed lengths would differ by
0.87 at r = 0.9 Ang, a different model rather than a rounding difference.
"""

import math

import numpy as np
import pytest
import torch
from conftest import fp64_only, precision
from mace_core.config import (
    AgnesiTransformConfig,
    BesselBasisConfig,
    ChebyshevBasisConfig,
    GaussianBasisConfig,
    ModelConfig,
    NoDistanceTransformConfig,
    PolynomialCutoffConfig,
    SoftTransformConfig,
)
from mace_core.data import Configuration
from mace_core.graph import SampleError, graph_layout, graph_sample
from mace_core.kernels.specs import BesselBasisSpec, SphericalHarmonicsSpec
from mace_torch.backends.radial import (
    BesselBasis,
    ChebyshevBasis,
    GaussianBasis,
    PolynomialCutoff,
)
from mace_torch.backends.reference import ReferenceBackend
from mace_torch.models.build import build_distance_transform, radial_basis_spec
from mace_torch.nn.embedding import (
    EdgeEmbedding,
    ElementEmbedding,
    RadialEmbeddingBlock,
)
from mace_torch.nn.radial import (
    AgnesiTransform,
    IdentityTransform,
    SoftTransform,
)

EMBEDDING_R_MAX = 3.0
RADIAL_BASES = {
    "bessel": BesselBasisConfig(num_basis=4),
    "gaussian": GaussianBasisConfig(num_basis=4),
    "chebyshev": ChebyshevBasisConfig(num_basis=4),
}
DISTANCE_TRANSFORMS = {
    "none": NoDistanceTransformConfig(),
    "agnesi": AgnesiTransformConfig(),
    "soft": SoftTransformConfig(),
}


def _embedding_inputs():
    lengths = torch.tensor([[0.9], [1.7], [2.5]])
    node_atomic_numbers = torch.tensor([1, 6])
    edge_index = torch.tensor([[0, 1, 0], [1, 0, 1]])
    return lengths, node_atomic_numbers, edge_index


def _radial_op(config, cutoff_order=6, r_max=EMBEDDING_R_MAX):
    """The reference backend's op for the basis the section names, under an
    envelope of ``cutoff_order``."""
    model = ModelConfig(
        r_max=r_max,
        radial_basis=config,
        cutoff=PolynomialCutoffConfig(polynomial_order=cutoff_order),
    )
    spec = radial_basis_spec(model, precision=precision())
    return ReferenceBackend().make_radial_basis(spec)


def _block(
    radial_basis: str = "bessel",
    distance_transform: str = "none",
) -> RadialEmbeddingBlock:
    return RadialEmbeddingBlock(
        radial_basis=_radial_op(RADIAL_BASES[radial_basis]),
        distance_transform=build_distance_transform(
            DISTANCE_TRANSFORMS[distance_transform], precision=precision()
        ),
    )


# ---------------------------------------------------------------------------
# ElementEmbedding
# ---------------------------------------------------------------------------


def _element_embedding(atomic_numbers=(1, 6, 8), num_channels=5, seed=0):
    embedding = ElementEmbedding(atomic_numbers, num_channels, precision())
    embedding.initialize_weights(seed)
    return embedding


@pytest.mark.parametrize(
    "atomic_numbers",
    [
        [8, 1, 8, 6, 1],
        {8, 1, 6},
        np.array([6, 8, 1], dtype=np.int64),
        torch.tensor([8, 6, 1]),
    ],
    ids=["repeats", "set", "array", "tensor"],
)
def test_the_table_is_the_elements_ascending_each_once(atomic_numbers):
    embedding = ElementEmbedding(atomic_numbers, 5, precision())
    assert embedding.atomic_numbers.tolist() == [1, 6, 8]
    assert embedding.weight.shape == (3, 5)


def test_the_table_reaches_the_last_element():
    assert ElementEmbedding([118, 1], 5, "float64").atomic_numbers.tolist() == [1, 118]


@pytest.mark.parametrize(
    ("atomic_numbers", "message"),
    [
        ([], "empty"),
        ([0, 1], r"holds \[0\], outside"),
        ([1, 119], r"holds \[119\], outside"),
        ([-1, 8], r"holds \[-1\], outside"),
        ([1, 6.5], r"holds \[6\.5\], which are not atomic numbers"),
        (["8"], r"holds \['8'\], which are not atomic numbers"),
        ([True, 8], r"holds \[True\], which are not atomic numbers"),
        (torch.tensor([True, False]), r"holds \[True, False\], which are not"),
        ({8: "O", 1: "H"}, "not a dict"),
        ("18", "not a str"),
        (b"\x01\x08", "not a bytes"),
        (None, "not None"),
        (8, "not 8"),
    ],
    ids=[
        "empty",
        "padding",
        "beyond-118",
        "negative",
        "float",
        "string",
        "boolean",
        "boolean-tensor",
        "mapping",
        "str",
        "bytes",
        "none",
        "scalar",
    ],
)
def test_a_table_that_names_no_elements_is_refused_at_build(atomic_numbers, message):
    with pytest.raises(ValueError, match=f"^atomic_numbers: .*{message}"):
        ElementEmbedding(atomic_numbers, 5, "float64")


def test_each_node_takes_its_elements_column_and_row():
    """The output of node i is the row of its element, scaled by the
    `1/sqrt(n_elements)` fan-in; the one-hot and the index say which row."""
    embedding = _element_embedding()
    encoding = embedding(torch.tensor([8, 1, 8, 6]))
    assert encoding.index.tolist() == [2, 0, 2, 1]
    assert torch.equal(encoding.one_hot, torch.eye(3)[[2, 0, 2, 1]])
    torch.testing.assert_close(
        encoding.features, embedding.weight[[2, 0, 2, 1]] / math.sqrt(3)
    )


def test_the_one_hot_keeps_the_tables_width_without_its_last_element():
    encoding = _element_embedding()(torch.tensor([1, 6, 1]))
    assert encoding.one_hot.shape == (3, 3)


def test_a_padding_atom_takes_the_first_column():
    assert _element_embedding()(torch.tensor([0, 8])).index.tolist() == [0, 2]


def test_the_initial_embedding_is_a_unit_normal_drawn_from_its_seed():
    embedding = _element_embedding((1, 6, 7, 8), num_channels=4096, seed=3)
    assert embedding.weight.std().item() == pytest.approx(1.0, rel=0.05)
    assert embedding.weight.mean().item() == pytest.approx(0.0, abs=0.02)
    again = _element_embedding((1, 6, 7, 8), num_channels=4096, seed=3)
    assert torch.equal(embedding.weight, again.weight)


def test_the_embedding_saves_its_table_and_its_weight():
    embedding = _element_embedding()
    state = embedding.to_canonical()
    assert state.keys() == {"atomic_numbers", "weight"}
    assert state["atomic_numbers"].tolist() == [1, 6, 8]
    assert state["atomic_numbers"].dtype == torch.int64
    assert state["weight"].shape == (3, 5)


def test_a_loaded_table_is_the_one_the_forward_searches():
    embedding = _element_embedding()
    embedding.load_canonical(
        {"atomic_numbers": torch.tensor([3, 29, 79]), "weight": embedding.weight}
    )
    assert embedding(torch.tensor([79, 3])).index.tolist() == [2, 0]


@pytest.mark.parametrize(
    ("atomic_numbers", "message"),
    [
        ([6, 1, 8], "not strictly ascending"),
        ([1, 1, 6], "not strictly ascending"),
        ([0, 1, 6], r"holds \[0\], outside"),
        ([1.0, 6.7, 8.2], "not atomic numbers"),
    ],
    ids=["unsorted", "repeated", "padding", "float"],
)
def test_a_saved_table_that_is_not_a_models_is_refused_and_not_loaded(
    atomic_numbers, message
):
    """A saved table is never sorted: the saved weight's rows follow it."""
    embedding = _element_embedding()
    before = {name: tensor.clone() for name, tensor in embedding.state_dict().items()}
    with pytest.raises(ValueError, match=f"^atomic_numbers: .*{message}"):
        embedding.load_canonical(
            {
                "atomic_numbers": torch.tensor(atomic_numbers),
                "weight": torch.zeros_like(embedding.weight),
            }
        )
    for name, tensor in embedding.state_dict().items():
        assert torch.equal(tensor, before[name]), name


@fp64_only
def test_the_embedding_compiles_whole_at_any_node_count():
    from torch._dynamo import reset
    from torch._dynamo.testing import CompileCounter

    embedding = _element_embedding()
    reset()
    counter = CompileCounter()
    compiled = torch.compile(embedding, backend=counter, fullgraph=True, dynamic=True)
    for numbers in ([8, 1, 1], [6, 0, 8, 1, 1]):
        ours = compiled(torch.tensor(numbers))
        theirs = embedding(torch.tensor(numbers))
        assert torch.equal(ours.index, theirs.index)
        assert torch.equal(ours.features, theirs.features)
    assert counter.frame_count == 1


def test_a_layout_from_the_embeddings_table_refuses_an_element_outside_it():
    """The structure's elements are checked once, when its sample is built,
    against the table the model holds."""
    embedding = _element_embedding()
    layout = graph_layout(embedding.atomic_numbers, cutoff=3.0)
    assert layout.atomic_numbers == (1, 6, 8)
    gold = Configuration(atomic_numbers=np.array([8, 79]), positions=np.zeros((2, 3)))
    with pytest.raises(
        SampleError, match=r"elements \[79\], .*element table \[1, 6, 8\]"
    ):
        graph_sample(gold, None, layout)


# ---------------------------------------------------------------------------
# RadialEmbeddingBlock: the two-tensor contract and the order of its steps
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("radial_basis", RADIAL_BASES)
@pytest.mark.parametrize("distance_transform", DISTANCE_TRANSFORMS)
def test_the_block_returns_the_bare_basis_and_the_envelope_apart(
    radial_basis, distance_transform, dtype
):
    """Features `[n_edges, num_basis]` and envelope `[n_edges, 1]`, always
    and never their product: each interaction multiplies the envelope in
    where its kind says."""
    lengths, node_atomic_numbers, edge_index = _embedding_inputs()
    block = _block(radial_basis, distance_transform)
    features, envelope = block(lengths, node_atomic_numbers, edge_index)
    assert features.shape == (3, 4)
    assert envelope.shape == (3, 1)
    assert features.dtype == envelope.dtype == dtype
    reference = PolynomialCutoff(dtype=dtype, r_max=EMBEDDING_R_MAX, polynomial_order=6)
    assert torch.equal(envelope, reference(lengths))
    # The envelope is not all ones inside the cutoff, and the features do
    # not carry it.
    assert not torch.equal(features * envelope, features)


@pytest.mark.parametrize("distance_transform", ["agnesi", "soft"])
def test_the_cutoff_is_computed_before_the_distance_transform(distance_transform):
    lengths, node_atomic_numbers, edge_index = _embedding_inputs()
    block = _block(distance_transform=distance_transform)
    _, cutoff = block(lengths, node_atomic_numbers, edge_index)

    reference = PolynomialCutoff(
        dtype=torch.get_default_dtype(), r_max=EMBEDDING_R_MAX, polynomial_order=6
    )
    transform = {"agnesi": AgnesiTransform, "soft": SoftTransform}[distance_transform](
        precision=precision()
    )
    transformed = transform(lengths, node_atomic_numbers, edge_index)

    assert torch.equal(cutoff, reference(lengths))
    assert not torch.allclose(cutoff, reference(transformed))


def test_the_basis_sees_the_transformed_lengths():
    lengths, node_atomic_numbers, edge_index = _embedding_inputs()
    block = _block(distance_transform="agnesi")
    features, _ = block(lengths, node_atomic_numbers, edge_index)
    transformed = AgnesiTransform(precision=precision())(
        lengths, node_atomic_numbers, edge_index
    )
    reference = BesselBasis(
        dtype=torch.get_default_dtype(), r_max=EMBEDDING_R_MAX, num_basis=4
    )
    assert torch.equal(features, reference(transformed))
    assert not torch.allclose(features, reference(lengths))


def test_a_padding_edge_contributes_exactly_nothing():
    """A self-loop edge shifted by 2*r_max has length 2*r_max and embeds to
    exactly zero through an exactly zero envelope, wherever an interaction
    multiplies it in."""
    padded = torch.tensor([[2 * EMBEDDING_R_MAX]])
    node_atomic_numbers = torch.tensor([1])
    edge_index = torch.tensor([[0], [0]])
    bare, cutoff = _block()(padded, node_atomic_numbers, edge_index)
    assert torch.equal(cutoff, torch.zeros_like(cutoff))
    assert torch.equal(bare * cutoff, torch.zeros_like(bare))
    assert (bare != 0).any()  # the bare basis itself does not vanish


# ---------------------------------------------------------------------------
# The builders: config section -> specification or module
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("config", "expected_module"),
    [
        (
            BesselBasisConfig(num_basis=5, trainable=True),
            lambda: BesselBasis(
                dtype=torch.get_default_dtype(),
                r_max=EMBEDDING_R_MAX,
                num_basis=5,
                trainable=True,
            ),
        ),
        (
            GaussianBasisConfig(num_basis=5, trainable=True),
            lambda: GaussianBasis(
                dtype=torch.get_default_dtype(),
                r_max=EMBEDDING_R_MAX,
                num_basis=5,
                trainable=True,
            ),
        ),
        (
            ChebyshevBasisConfig(num_basis=5, include_constant=True),
            lambda: ChebyshevBasis(num_basis=5, include_constant=True),
        ),
    ],
    ids=["bessel", "gaussian", "chebyshev"],
)
def test_a_basis_config_builds_the_module_it_names(config, expected_module):
    """Every field reaches the module through the specification: same class,
    same buffers and parameters, same numbers. The expected module is a factory
    so that it is built under the test's default dtype, not at collection."""
    built = _radial_op(config).basis
    _assert_same_module(built, expected_module())


@pytest.mark.parametrize(
    ("config", "expected_module"),
    [
        (
            AgnesiTransformConfig(
                exponent_q=1.1, exponent_p=4.0, amplitude=0.9, trainable=True
            ),
            lambda: AgnesiTransform(
                precision=precision(),
                exponent_q=1.1,
                exponent_p=4.0,
                amplitude=0.9,
                trainable=True,
            ),
        ),
        (
            SoftTransformConfig(steepness=3.0, trainable=True),
            lambda: SoftTransform(precision=precision(), steepness=3.0, trainable=True),
        ),
    ],
    ids=["agnesi", "soft"],
)
def test_a_transform_config_builds_the_module_it_names(config, expected_module):
    _assert_same_module(
        build_distance_transform(config, precision=precision()), expected_module()
    )


def test_the_kind_none_builds_the_transform_that_changes_nothing():
    """No transform is a transform, so nothing downstream asks whether there
    is one. It holds nothing and saves nothing."""
    transform = build_distance_transform(
        NoDistanceTransformConfig(), precision=precision()
    )
    assert isinstance(transform, IdentityTransform)
    lengths, node_atomic_numbers, edge_index = _embedding_inputs()
    assert transform(lengths, node_atomic_numbers, edge_index) is lengths
    assert not list(transform.state_dict())


def test_the_cutoff_config_builds_the_envelope_at_the_given_radius():
    built = _radial_op(BesselBasisConfig(), cutoff_order=3, r_max=4.0).cutoff
    _assert_same_module(
        built,
        PolynomialCutoff(
            dtype=torch.get_default_dtype(), r_max=4.0, polynomial_order=3
        ),
    )


def _assert_same_module(built, expected):
    assert type(built) is type(expected)
    assert built.extra_repr() == expected.extra_repr()
    built_state, expected_state = built.state_dict(), expected.state_dict()
    assert built_state.keys() == expected_state.keys()
    for name, tensor in expected_state.items():
        assert torch.equal(built_state[name], tensor), name
    assert [name for name, _ in built.named_parameters()] == [
        name for name, _ in expected.named_parameters()
    ]


@fp64_only
@pytest.mark.parametrize("radial_basis", RADIAL_BASES)
@pytest.mark.parametrize("distance_transform", DISTANCE_TRANSFORMS)
def test_radial_embedding_passes_gradgradcheck(radial_basis, distance_transform):
    """Force training differentiates twice through the whole block, in both
    of its outputs."""
    block = _block(radial_basis=radial_basis, distance_transform=distance_transform)
    _, node_atomic_numbers, edge_index = _embedding_inputs()
    lengths = torch.tensor([[0.9], [1.7], [2.5]], requires_grad=True)

    def function(lengths_):
        return block(lengths_, node_atomic_numbers, edge_index)

    assert torch.autograd.gradcheck(function, (lengths,))
    assert torch.autograd.gradgradcheck(function, (lengths,))


def test_an_edge_embedding_refuses_harmonics_of_another_precision():
    other = "float32" if precision() == "float64" else "float64"
    with pytest.raises(ValueError, match="the spherical harmonics in"):
        EdgeEmbedding(
            ReferenceBackend(),
            SphericalHarmonicsSpec(lmax=2, precision=other),
            BesselBasisSpec(
                num_basis=8,
                cutoff=EMBEDDING_R_MAX,
                cutoff_order=5,
                precision=precision(),
            ),
            IdentityTransform(),
        )
