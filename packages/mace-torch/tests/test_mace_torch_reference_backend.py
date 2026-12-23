"""The reference backend: every factory, the force path, and the checkpoint.

The force path test is the one that matters. It differentiates an energy
through spherical harmonics, the radial basis and its MLP, a tensor product and
a scatter, with respect to positions, and then differentiates that again. Every
op in the chain has to carry a differentiable backward or the second derivative
is silently wrong, and training on forces is exactly that second derivative.
"""

import importlib.metadata
import importlib.util

import pytest

if importlib.util.find_spec("torch") is None:  # pragma: no cover
    pytest.skip("the reference backend needs torch", allow_module_level=True)

import torch
from mace_core.clebsch_gordan.irreps import Irreps
from mace_core.clebsch_gordan.reduced_basis import (
    reduced_symmetric_tensor_product_basis,
)
from mace_core.kernels import (
    BesselBasisSpec,
    ChannelwiseTPConvSpec,
    ChebyshevBasisSpec,
    FullyConnectedTPSpec,
    GaussianBasisSpec,
    LayerNormSiluMLPSpec,
    LinearSpec,
    NormalizedSiluMLPSpec,
    SegmentReduceSpec,
    SphericalHarmonicsSpec,
    SymmetricContractionSpec,
    UnsupportedKernelSpecError,
)
from mace_torch.backends.reference import (
    ReferenceBackend,
    ReferenceSymmetricContraction,
)


@pytest.fixture(autouse=True)
def double_precision():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    yield
    torch.set_default_dtype(previous)


@pytest.fixture
def backend():
    return ReferenceBackend()


# ---------------------------------------------------------------------------
# What it declares
# ---------------------------------------------------------------------------


def test_it_declares_every_op_and_a_second_derivative(backend):
    capabilities = backend.capabilities()
    assert "symmetric_contraction" in capabilities.ops
    assert "spherical_harmonics" in capabilities.ops
    assert capabilities.supports_double_backward
    assert "mul_ir" in capabilities.layouts


def test_it_refuses_a_precision_it_did_not_declare(backend):
    with pytest.raises(UnsupportedKernelSpecError, match="does not support"):
        backend.make_linear(LinearSpec(precision="bfloat16"))


def test_it_fuses_nothing_and_says_so_rather_than_failing(backend):
    """`None` from the span factory is the normal answer: build the layer op by
    op. A backend that could fuse a whole layer returns one here."""
    assert backend.make_interaction_layer(()) is None


# ---------------------------------------------------------------------------
# The linear map
# ---------------------------------------------------------------------------


def test_the_linear_weight_count_matches_what_the_kernel_spec_promised(backend):
    kernel_spec = LinearSpec(
        irreps_in="4x0e+2x1o", irreps_out="3x0e+2x1o", has_bias=True
    )
    built = backend.make_linear(kernel_spec)
    assert built.weight.numel() + built.bias.numel() == kernel_spec.weight_numel


def test_the_linear_map_does_not_mix_one_irrep_into_another(backend):
    """The equivariance, stated as the thing it forbids: however the weights are
    set, a 1o input cannot move a 0e output."""
    built = backend.make_linear(
        LinearSpec(irreps_in="2x0e+2x1o", irreps_out="2x0e+2x1o")
    )
    with torch.no_grad():
        built.weight.uniform_(-1, 1)
    scalars_only = torch.zeros(1, 8)
    scalars_only[0, :2] = torch.randn(2)
    vectors_only = torch.zeros(1, 8)
    vectors_only[0, 2:] = torch.randn(6)
    assert torch.allclose(built(vectors_only)[0, :2], torch.zeros(2))
    assert torch.allclose(built(scalars_only)[0, 2:], torch.zeros(6))


def test_a_bias_lands_only_on_the_scalars(backend):
    built = backend.make_linear(
        LinearSpec(irreps_in="2x0e", irreps_out="2x0e+1x1o", has_bias=True)
    )
    with torch.no_grad():
        built.bias.fill_(3.0)
    out = built(torch.zeros(1, 2))
    assert torch.allclose(out[0, :2], torch.full((2,), 3.0))
    assert torch.allclose(out[0, 2:], torch.zeros(3))


# ---------------------------------------------------------------------------
# A batch without nodes
# ---------------------------------------------------------------------------


def test_a_batch_without_nodes_passes_through_the_grouped_ops(backend):
    channels = 2
    convolution = backend.make_channelwise_tp_conv(
        ChannelwiseTPConvSpec(
            irreps_node="0e+1o",
            irreps_edge="0e+1o",
            irreps_out="0e+1o",
            num_features=channels,
        )
    )
    paths = convolution.kernel_spec.irreps_paths
    contraction = backend.make_symmetric_contraction(
        SymmetricContractionSpec(
            irreps_in=paths,
            irreps_out="0e+1o",
            correlation=2,
            num_elements=1,
            num_features=channels,
        )
    )
    no_edges = torch.zeros(0, dtype=torch.long)
    messages = convolution(
        torch.zeros(0, channels * 4),
        torch.zeros(0, 4),
        torch.zeros(0, len(convolution.kernel_spec.paths), channels),
        no_edges,
        no_edges,
        0,
    )
    assert messages.shape == (0, channels * Irreps.parse(paths).dimension)
    assert contraction(messages, no_edges).shape == (0, channels * 4)


# ---------------------------------------------------------------------------
# The force path, differentiated twice
# ---------------------------------------------------------------------------


@pytest.fixture
def chain(backend):
    """A miniature of the real pipeline, built once.

    Built once and reused on purpose: gradcheck calls the function many times
    and compares the results, so a chain that re-randomized its weights on
    every call would be a different function each time. The first version of
    this test did exactly that and failed for that reason rather than for a
    wrong derivative.
    """
    harmonics = backend.make_spherical_harmonics(SphericalHarmonicsSpec(lmax=1))
    radial = backend.make_radial_basis(BesselBasisSpec(num_basis=8, cutoff=5.0))
    # One weight per coupling path and channel, read off the built
    # convolution, which is what exposing `num_paths` is for.
    channels = 2
    convolution = backend.make_channelwise_tp_conv(
        ChannelwiseTPConvSpec(
            irreps_node="0e+1o",
            irreps_edge="0e+1o",
            irreps_out="0e+1o",
            num_features=channels,
        )
    )
    mlp = backend.make_radial_mlp(
        NormalizedSiluMLPSpec(channels=(8, 16, convolution.num_paths * channels))
    )
    mlp.initialize_weights(0)
    contraction = backend.make_symmetric_contraction(
        SymmetricContractionSpec(
            irreps_in=convolution.kernel_spec.irreps_paths,
            irreps_out="0e",
            correlation=2,
            num_elements=1,
            num_features=2,
        )
    )
    reduce = backend.make_segment_reduce(SegmentReduceSpec())
    with torch.no_grad():
        for parameter in contraction.weights:
            parameter.uniform_(-1, 1)

    def energy(positions, sender, receiver):
        vectors = positions[receiver] - positions[sender]
        lengths = vectors.norm(dim=-1, keepdim=True)
        attributes = harmonics(vectors)
        basis, envelope = radial(lengths, lengths)
        weights = mlp(basis * envelope).view(-1, convolution.num_paths, channels)
        # Grouped: the scalar of every channel first, then the vectors.
        features = torch.zeros(positions.shape[0], channels * 4, dtype=positions.dtype)
        features[:, :channels] = 1.0
        messages = convolution(
            features, attributes, weights, sender, receiver, positions.shape[0]
        )
        nodes = torch.zeros(positions.shape[0], dtype=torch.long)
        site = contraction(messages, nodes)
        return reduce(site, nodes, 1).sum()

    return energy


def test_forces_come_out_of_the_chain_and_differentiate_twice(chain):
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [0.0, 1.3, 0.0]], requires_grad=True
    )
    sender = torch.tensor([0, 1, 0, 2, 1, 2])
    receiver = torch.tensor([1, 0, 2, 0, 2, 1])

    energy = chain(positions, sender, receiver)
    (forces,) = torch.autograd.grad(energy, positions, create_graph=True)
    assert forces.shape == positions.shape
    assert torch.isfinite(forces).all()

    # The second derivative, which is what training on forces needs. A backward
    # that is not itself differentiable would fail here rather than give a
    # wrong number, which is the whole reason for the check.
    (second,) = torch.autograd.grad(forces.pow(2).sum(), positions)
    assert torch.isfinite(second).all()
    assert second.abs().max() > 0

    def total(p):
        return chain(p, sender, receiver)

    assert torch.autograd.gradcheck(total, (positions,))
    assert torch.autograd.gradgradcheck(total, (positions,))


def test_the_forces_sum_to_zero(chain):
    """Newton's third law, which the chain has to satisfy for free: the energy
    depends on the positions only through differences, so the gradient sums to
    zero. A broken scatter or a mixed-up sender and receiver breaks it."""
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [0.0, 1.3, 0.0]], requires_grad=True
    )
    sender = torch.tensor([0, 1, 0, 2, 1, 2])
    receiver = torch.tensor([1, 0, 2, 0, 2, 1])
    energy = chain(positions, sender, receiver)
    (forces,) = torch.autograd.grad(energy, positions)
    assert forces.sum(0).abs().max() < 1e-10


# ---------------------------------------------------------------------------
# The checkpoint boundary
# ---------------------------------------------------------------------------


def test_the_linear_weights_round_trip_through_a_fresh_instance(backend):
    kernel_spec = LinearSpec(irreps_in="4x0e", irreps_out="2x0e+1x1o", has_bias=True)
    written = backend.make_linear(kernel_spec)
    with torch.no_grad():
        written.weight.uniform_(-1, 1)
        written.bias.uniform_(-1, 1)
    features = torch.randn(3, 4)
    read = backend.make_linear(kernel_spec)
    read.load_canonical(written.to_canonical())
    assert torch.allclose(read(features), written(features))


# ---------------------------------------------------------------------------
# The radial MLP
# ---------------------------------------------------------------------------

RADIAL_MLP_SPECS = {
    "normalized_silu": NormalizedSiluMLPSpec,
    "layer_norm_silu": LayerNormSiluMLPSpec,
}
RADIAL_MLP_KINDS = sorted(RADIAL_MLP_SPECS)

RADIAL_BASIS_SPECS = {
    "bessel": BesselBasisSpec,
    "gaussian": GaussianBasisSpec,
    "chebyshev": ChebyshevBasisSpec,
}


def _drawn_mlp(backend, kind, channels=(8, 16, 12), precision="float64"):
    mlp = backend.make_radial_mlp(
        RADIAL_MLP_SPECS[kind](channels=channels, precision=precision)
    )
    mlp.initialize_weights(1)
    return mlp


@pytest.mark.parametrize("kind", RADIAL_MLP_KINDS)
def test_the_radial_mlp_holds_the_weights_its_kernel_spec_counts(backend, kind):
    mlp = _drawn_mlp(backend, kind, channels=(8, 16, 16, 12))
    assert sum(p.numel() for p in mlp.parameters()) == mlp.kernel_spec.weight_numel
    assert sum(t.numel() for t in mlp.to_canonical().values()) == (
        mlp.kernel_spec.weight_numel
    )


@pytest.mark.parametrize("kind", RADIAL_MLP_KINDS)
def test_the_radial_mlp_round_trips_through_a_fresh_instance(backend, kind):
    written = _drawn_mlp(backend, kind)
    with torch.no_grad():
        for parameter in written.parameters():
            parameter.uniform_(-1, 1)
    read = backend.make_radial_mlp(written.kernel_spec)
    read.load_canonical(written.to_canonical())
    radial = torch.randn(5, 8)
    assert torch.equal(read(radial), written(radial))


@pytest.mark.parametrize("kind", RADIAL_MLP_KINDS)
def test_the_radial_mlp_differentiates_twice_in_input_and_weights(backend, kind):
    """The forces reach the MLP through its input, and force training then
    differentiates them with respect to its weights."""
    mlp = _drawn_mlp(backend, kind, channels=(4, 5, 3))
    parameters = list(mlp.parameters())
    radial = torch.randn(3, 4, requires_grad=True)

    def apply(radial, *weights):
        names = [name for name, _ in mlp.named_parameters()]
        state = dict(zip(names, weights, strict=True))
        return torch.func.functional_call(mlp, state, (radial,))

    inputs = (radial, *(p.detach().clone().requires_grad_(True) for p in parameters))
    assert torch.autograd.gradcheck(apply, inputs)
    assert torch.autograd.gradgradcheck(apply, inputs)


@pytest.mark.parametrize("kind", RADIAL_MLP_KINDS)
def test_the_radial_mlp_compiles_whole_for_every_edge_count(backend, kind):
    """No graph break, and the edge count enters as a symbolic dimension."""
    from torch._dynamo import reset
    from torch._dynamo.testing import CompileCounter

    mlp = _drawn_mlp(backend, kind)
    reset()
    counter = CompileCounter()
    compiled = torch.compile(mlp, backend=counter, fullgraph=True, dynamic=True)
    for edges in (3, 7, 12, 20, 33):
        radial = torch.randn(edges, 8)
        assert torch.allclose(compiled(radial), mlp(radial))
    assert counter.frame_count <= 2


@pytest.mark.parametrize("kind", RADIAL_MLP_KINDS)
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_the_radial_mlp_holds_its_kernel_spec_precision(backend, kind, precision):
    mlp = _drawn_mlp(backend, kind, precision=precision)
    expected = {"float32": torch.float32, "float64": torch.float64}[precision]
    assert all(p.dtype == expected for p in mlp.parameters())
    assert mlp(torch.randn(4, 8, dtype=expected)).dtype == expected


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def test_the_reference_is_declared_as_an_entry_point_that_resolves():
    """Discovery must work for the mandatory backend exactly as it does for a
    third-party one: `mace_core` names no backend anywhere.

    Read from the installed metadata rather than from `pyproject.toml`, because
    what the registry searches is what pip wrote. A declaration this package
    ships and the install does not carry would pass a reading of the file and
    fail every discovery.
    """
    entries = importlib.metadata.entry_points(group="mace.kernel_backends.torch")
    declared = {entry.name: entry for entry in entries}
    assert "reference" in declared, sorted(declared)
    assert declared["reference"].value == (
        "mace_torch.backends.reference:ReferenceBackend"
    )
    assert declared["reference"].load() is ReferenceBackend


@pytest.mark.parametrize(
    ("factory", "kernel_spec", "reason"),
    [
        (
            "make_fully_connected_tp",
            FullyConnectedTPSpec(
                irreps_in1="4x0e", irreps_in2="1x1o", irreps_out="4x0e"
            ),
            "only against scalars",
        ),
        ("make_segment_reduce", SegmentReduceSpec(reduction="max"), "'sum'"),
        ("make_segment_reduce", SegmentReduceSpec(reduction="mean"), "'sum'"),
        (
            "make_radial_basis",
            GaussianBasisSpec(num_basis=1),
            "at least two functions",
        ),
    ],
    ids=["skip against a vector", "segment max", "segment mean", "one gaussian"],
)
def test_what_the_factory_refuses_supports_refuses_too(
    backend, factory, kernel_spec, reason
):
    """A build that asks first and builds second must not be told yes and then
    fail. These two shapes used to pass `supports` and raise in the factory.
    A wrong skip connection is a wrong model that still trains, so the unbuilt
    case raises instead of returning something plausible."""
    assert not backend.capabilities().supports(kernel_spec)
    with pytest.raises(UnsupportedKernelSpecError, match=reason):
        getattr(backend, factory)(kernel_spec)


def test_the_contraction_constructor_refuses_a_basis_it_does_not_know(backend):
    """The kernel specification refuses a typo itself, so this needs one forced past it.
    The constructor still looks the basis up rather than reading "reduced or
    else full", so nothing reaching it can select the full basis by accident."""
    kernel_spec = SymmetricContractionSpec(irreps_in="0e+1o", irreps_out="0e")
    object.__setattr__(kernel_spec, "basis", "Reduced")
    with pytest.raises(ValueError, match="'Reduced'"):
        ReferenceSymmetricContraction(kernel_spec)


# ---------------------------------------------------------------------------
# Output irreps the contraction has to cover
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("irreps_out", ["0e", "1o", "0e+1o", "0e+1o+2e", "1o+1e"])
def test_the_contraction_builds_every_output_the_layers_ask_for(backend, irreps_out):
    """A mixed output is the normal case, not an exotic one.

    Each output irrep has its own component count, so one stacked basis over
    all of them is a join of arrays whose second axis differs: `0e+1o` did not
    build at all. Two same-sized irreps are worse than that, because they join
    without complaint and then write into one shared slice instead of adjacent
    ones, which is a model that trains and is wrong.
    """
    kernel_spec = SymmetricContractionSpec(
        irreps_in="0e+1o",
        irreps_out=irreps_out,
        correlation=3,
        num_elements=2,
        num_features=4,
    )
    operation = backend.make_symmetric_contraction(kernel_spec)
    operation.initialize_weights(3)
    features = torch.randn(5, 4 * Irreps.parse("0e+1o").dimension)
    elements = torch.randint(0, 2, (5,))
    assert operation(features, elements).shape == (
        5,
        4 * Irreps.parse(irreps_out).dimension,
    )


def test_an_output_irrep_no_body_order_reaches_is_still_built(backend):
    """`2e` is unreachable from `0e+1o` at body order one, so that order's
    basis is empty. Inferring its trailing extent with `-1` cannot work on an
    empty array, and the whole contraction failed to build over it."""
    kernel_spec = SymmetricContractionSpec(
        irreps_in="0e+1o",
        irreps_out="2e",
        correlation=2,
        num_elements=1,
        num_features=2,
    )
    operation = backend.make_symmetric_contraction(kernel_spec)
    assert operation.weights[0].shape[1] == 0
    assert operation.weights[1].shape[1] > 0


def test_the_skip_connection_advertises_the_weights_it_holds(backend):
    """The kernel specification's count is what a capability filter reads and what sizes
    a checkpoint, and it used to be whatever the caller passed."""
    kernel_spec = FullyConnectedTPSpec(
        irreps_in1="4x0e+4x1o", irreps_in2="2x0e", irreps_out="4x0e+4x1o"
    )
    operation = backend.make_fully_connected_tp(kernel_spec)
    assert kernel_spec.weight_numel == operation.weight.numel()
    assert kernel_spec.weight_numel == operation.to_canonical()["weight"].numel()


# ---------------------------------------------------------------------------
# The radial bases, differentiated twice
# ---------------------------------------------------------------------------

#: Where a pair can legitimately sit and the arithmetic is most exposed. The
#: cutoff itself is reachable: the neighbour list admits a distance equal to it.
RADIAL_PROBES = (1e-8, 0.5, 2.5, 5.0 - 1e-12, 5.0)


@pytest.mark.parametrize("kind", ["bessel", "gaussian", "chebyshev"])
@pytest.mark.parametrize("length", RADIAL_PROBES)
def test_a_radial_basis_differentiates_twice_everywhere_it_is_reached(
    backend, kind, length
):
    """Force training differentiates the force, so a second derivative that
    comes back NaN at one pair poisons the whole gradient and reports nothing.

    The Chebyshev basis is why this exists. Evaluated as ``cos(n * acos(x))``
    it is smooth in value and in first derivative, because the clamp zeroes the
    gradient at the endpoints, and its *second* derivative was NaN at a pair
    exactly at the cutoff. The polynomial itself has no singularity there; the
    closed form put one in.
    """
    operation = backend.make_radial_basis(
        RADIAL_BASIS_SPECS[kind](num_basis=8, cutoff=5.0)
    )
    lengths = torch.tensor([[length]], requires_grad=True)
    basis, envelope = operation(lengths, lengths)
    values = basis * envelope
    assert torch.isfinite(values).all()

    (first,) = torch.autograd.grad(values.sum(), lengths, create_graph=True)
    assert torch.isfinite(first).all(), f"{kind} first derivative at {length}"
    (second,) = torch.autograd.grad(first.sum(), lengths)
    assert torch.isfinite(second).all(), f"{kind} second derivative at {length}"


def test_the_chebyshev_basis_is_the_polynomial_it_claims_to_be(backend):
    """The op is ``T_1 .. T_n`` of the raw length, beside the cutoff envelope.

    The length is not folded into ``[-1, 1]``, because legacy never folded it:
    a checkpoint trained with this basis saw the ``cosh`` branch, so the
    reference has to reproduce it. Compared against torch's own polynomials,
    with the envelope at order five, the legacy command line's default, so
    the kernel specification's ``cutoff_order`` is shown to be read rather than the
    module default of six.
    """
    from mace_torch.backends.radial import polynomial_envelope

    operation = backend.make_radial_basis(
        ChebyshevBasisSpec(num_basis=8, cutoff=5.0, cutoff_order=5)
    )
    lengths = torch.linspace(0.05, 4.95, 40).reshape(-1, 1)
    orders = torch.arange(1, 9, dtype=lengths.dtype)
    polynomials = torch.special.chebyshev_polynomial_t(lengths, orders)
    envelope = polynomial_envelope(lengths, torch.tensor(5.0), 5)
    basis, cutoff = operation(lengths, lengths)
    torch.testing.assert_close(basis, polynomials)
    torch.testing.assert_close(cutoff, envelope)


def test_the_contraction_writes_its_paths_in_the_enumerated_order(backend):
    """The canonical path order is body order outermost, output irrep within.

    The weights are stored the other way round, because that is how the forward
    consumes them, so a file that took the storage order would hold the
    canonical paths permuted. The round trip through one object cannot catch
    it, since it splits by the counts it wrote itself: what catches it is
    deriving the counts from the basis, the way another backend would.
    """
    kernel_spec = SymmetricContractionSpec(
        irreps_in="0e+1o",
        irreps_out="0e+1o",
        correlation=3,
        num_elements=2,
        num_features=4,
    )
    operation = backend.make_symmetric_contraction(kernel_spec)
    operation.initialize_weights(5)

    derived = [
        int(array.shape[0])
        for order in range(1, kernel_spec.correlation + 1)
        for array in reduced_symmetric_tensor_product_basis(
            kernel_spec.irreps_in, order, kernel_spec.irreps_out
        ).values()
    ]
    written = [int(count) for count in operation.to_canonical()["path_counts"]]
    assert written == derived
    assert sum(written) == kernel_spec.path_count


def test_a_mixed_contraction_round_trips_through_a_fresh_instance(backend):
    """The round trip that matters is into another object, not back into the
    one that wrote the file."""
    kernel_spec = SymmetricContractionSpec(
        irreps_in="0e+1o",
        irreps_out="0e+1o",
        correlation=3,
        num_elements=2,
        num_features=4,
    )
    written = backend.make_symmetric_contraction(kernel_spec)
    written.initialize_weights(7)
    restored = backend.make_symmetric_contraction(kernel_spec)
    restored.load_canonical(written.to_canonical())

    features = torch.randn(6, 4 * Irreps.parse("0e+1o").dimension)
    elements = torch.randint(0, 2, (6,))
    assert torch.equal(written(features, elements), restored(features, elements))


# ---------------------------------------------------------------------------
# Precision
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("kind", ["bessel", "gaussian", "chebyshev"])
def test_a_radial_basis_computes_in_its_kernel_spec_precision(backend, precision, kind):
    """Not in the process default, which this file sets to float64. A float32
    kernel specification used to build float64 buffers here and return float64."""
    operation = backend.make_radial_basis(RADIAL_BASIS_SPECS[kind](precision=precision))
    lengths = torch.tensor([[1.5]], dtype=torch.float64)
    basis, envelope = operation(lengths, lengths)
    assert basis.dtype == envelope.dtype == getattr(torch, precision)
    assert all(
        buffer.dtype == getattr(torch, precision)
        for buffer in operation.buffers()
        if buffer.is_floating_point()
    )


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_the_harmonics_compute_in_their_kernel_spec_precision(backend, precision):
    operation = backend.make_spherical_harmonics(
        SphericalHarmonicsSpec(lmax=2, precision=precision)
    )
    vectors = torch.tensor([[0.3, -0.5, 0.8]], dtype=torch.float64)
    assert operation(vectors).dtype == getattr(torch, precision)
