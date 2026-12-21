"""The interaction blocks, one at a time.

What each block asks the backend for, where its skip goes, how it
normalizes, and how the nonlinear block starts. The whole-backbone properties,
equivariance among them, are in the backbone's suite.
"""

import inspect

import pytest
import torch
from conftest import assert_close, precision
from mace_core.clebsch_gordan.irreps import Irreps
from mace_core.kernels import (
    BesselBasisSpec,
    DistanceTransformSpec,
    SphericalHarmonicsSpec,
    UnsupportedKernelSpecError,
)
from mace_torch.backends.reference import ReferenceBackend
from mace_torch.kernels import initialize_model_weights
from mace_torch.nn.edges import EdgeInputs
from mace_torch.nn.gate import Gate, gate_input_irreps
from mace_torch.nn.interaction import (
    InteractionBlock,
    NonLinearInteractionBlock,
    ResidualInteractionBlock,
)
from mace_torch.nn.normalization import (
    AverageNeighbourNormalization,
    LearnedDensityNormalization,
)

BACKEND = ReferenceBackend()


pytestmark = pytest.mark.usefixtures("no_gradients")


class _Edges(EdgeInputs):
    """Fixed edge inputs, without the modules that would compute them."""

    def __init__(
        self, radial: torch.Tensor, attributes: torch.Tensor, envelope: float
    ) -> None:
        super().__init__(
            torch.zeros(radial.shape[0], 3),
            torch.zeros(0),
            torch.zeros(2, 0),
            torch.nn.Identity(),
            torch.nn.Identity(),
        )
        self._radial = radial
        self._attributes = attributes
        self._envelope = torch.full((radial.shape[0], 1), envelope)


def _inputs(
    num_features: int, irreps_node: str, num_elements: int = 2, envelope: float = 1.0
):
    generator = torch.Generator().manual_seed(0)
    num_nodes, num_edges = 4, 7
    node_features = torch.randn(
        num_nodes,
        num_features * Irreps.parse(irreps_node).dimension,
        generator=generator,
    )
    attributes = torch.randn(num_edges, 9, generator=generator)
    radial = torch.randn(num_edges, 5, generator=generator)
    node_attrs = torch.nn.functional.one_hot(
        torch.tensor([0, 1, 1, 0]), num_elements
    ).to(torch.get_default_dtype())
    sender = torch.tensor([0, 1, 2, 3, 0, 2, 1])
    receiver = torch.tensor([1, 0, 3, 2, 2, 0, 3])
    return (
        node_features,
        _Edges(radial, attributes, envelope),
        node_attrs,
        sender,
        receiver,
        num_nodes,
    )


#: The edge convolution every block here starts from, as an edge embedding
#: names it.
EDGE_MEMBERS = (
    BesselBasisSpec(num_basis=5, cutoff=3.0),
    SphericalHarmonicsSpec(lmax=2),
    DistanceTransformSpec(),
)


def _block(
    kind,
    backend=BACKEND,
    learned_density=False,
    avg_num_neighbors=1.0,
    envelope="basis",
    **options,
):
    common = {
        "irreps_node": "0e+1o",
        "irreps_edge": "0e+1o+2e",
        "irreps_target": "0e+1o+2e",
        "num_radial": 5,
        "num_features": 3,
        "num_elements": 2,
        "radial_hidden": (8,),
        "edge_members": EDGE_MEMBERS,
        "precision": precision(),
    }
    common.update(options)
    if kind is NonLinearInteractionBlock:
        common.setdefault("irreps_up", "0e+1o")
        common.setdefault("num_up_features", 2)
    else:
        common["envelope"] = envelope
        common["normalization"] = (
            LearnedDensityNormalization(backend, 5, envelope, precision())
            if learned_density
            else AverageNeighbourNormalization(avg_num_neighbors, precision())
        )
    block = kind(backend, **common)
    initialize_model_weights(block, 1)
    return block


class _DecliningBackend(ReferenceBackend):
    """A backend that leaves radial networks to the reference.

    Either every one, or only the one-number density networks, so that each
    place a block builds a radial network is reached by one case.
    """

    def __init__(self, density_only: bool) -> None:
        super().__init__()
        self.density_only = density_only

    def make_radial_mlp(self, kernel_spec):
        if self.density_only and kernel_spec.channels[-1] != 1:
            return super().make_radial_mlp(kernel_spec)
        return None


@pytest.mark.parametrize(
    ("kind", "options", "density_only"),
    [
        (InteractionBlock, {}, False),
        (InteractionBlock, {"learned_density": True}, True),
        (ResidualInteractionBlock, {"irreps_skip_out": "0e+1o"}, False),
        (NonLinearInteractionBlock, {"irreps_skip_out": "0e+1o"}, False),
        (NonLinearInteractionBlock, {"irreps_skip_out": "0e+1o"}, True),
    ],
)
def test_a_block_refuses_a_radial_network_its_backend_declined(
    kind, options, density_only
):
    with pytest.raises(UnsupportedKernelSpecError, match="declined 'radial_mlp'"):
        _block(kind, backend=_DecliningBackend(density_only), **options)


def test_the_plain_block_applies_its_skip_to_the_message_and_carries_none():
    block = _block(InteractionBlock)
    inputs = _inputs(3, "0e+1o")
    message, carried = block(*inputs)
    assert carried is None
    expected = block.skip(block.body(inputs[0], inputs[1], *inputs[3:]), inputs[2])
    assert_close(message, expected, "skip of the message")


def test_the_residual_block_carries_the_skip_of_its_input():
    block = _block(ResidualInteractionBlock, irreps_skip_out="0e+1o")
    inputs = _inputs(3, "0e+1o")
    message, carried = block(*inputs)
    assert_close(carried, block.skip(inputs[0], inputs[2]), "carried skip")
    assert message.shape[1] == 3 * Irreps.parse("0e+1o+2e").dimension


def test_the_average_normalization_divides_after_the_linear():
    block = _block(
        ResidualInteractionBlock, irreps_skip_out="0e", avg_num_neighbors=1.0
    )
    inputs = _inputs(3, "0e+1o")
    once, _ = block(*inputs)
    block.body.normalization.neighbours.fill_(4.0)
    quartered, _ = block(*inputs)
    assert_close(quartered, once / 4.0, "divided by the average")


def test_a_learned_density_replaces_the_average():
    block = _block(ResidualInteractionBlock, irreps_skip_out="0e", learned_density=True)
    assert isinstance(block.body.normalization, LearnedDensityNormalization)
    assert not [key for key in block.state_dict() if key.endswith("neighbours")]


@pytest.mark.parametrize("envelope", ["basis", "output"])
def test_an_envelope_of_zero_cuts_every_edge_wherever_it_is_multiplied_in(envelope):
    block = _block(ResidualInteractionBlock, irreps_skip_out="0e", envelope=envelope)
    assert block.body.envelope == envelope
    assert block.body.radial_mlp.kernel_spec.envelope == envelope
    whole, _ = block(*_inputs(3, "0e+1o"))
    cut, _ = block(*_inputs(3, "0e+1o", envelope=0.0))
    assert_close(cut, torch.zeros_like(cut), "an envelope of zero cuts every edge")
    assert whole.abs().max() > 0


def test_the_two_envelope_placements_are_two_functions():
    """Both vanish at the cutoff; inside it one scales what the radial
    network reads and the other what it returns."""
    blocks = [
        _block(ResidualInteractionBlock, irreps_skip_out="0e", envelope=envelope)
        for envelope in ("basis", "output")
    ]
    results = [block(*_inputs(3, "0e+1o", envelope=0.5))[0] for block in blocks]
    assert not torch.allclose(*results)
    # With an envelope of one they are the same function.
    same = [block(*_inputs(3, "0e+1o"))[0] for block in blocks]
    assert_close(same[0], same[1], "an envelope of one")


def test_the_nonlinear_block_puts_the_envelope_on_its_networks_output():
    """It has no choice to make: its networks read the element embeddings,
    which do not vanish at the cutoff."""
    assert "envelope" not in inspect.signature(NonLinearInteractionBlock).parameters


def test_the_nonlinear_block_starts_where_the_frozen_tree_does():
    block = _block(NonLinearInteractionBlock, irreps_skip_out="0e+1o")
    assert float(block.alpha) == 20.0
    assert float(block.beta) == 0.0
    for embedding in (block.sender_embedding, block.receiver_embedding):
        weight = embedding.to_canonical()["weight"]
        assert weight.abs().max() <= 1e-3
        assert weight.abs().max() > 0


def test_the_nonlinear_block_reads_both_elements():
    block = _block(NonLinearInteractionBlock, irreps_skip_out="0e+1o")
    block.load_canonical({"alpha": torch.tensor(1.0), "beta": torch.tensor(0.5)})
    inputs = list(_inputs(3, "0e+1o"))
    before, _ = block(*inputs)
    swapped = inputs[2].flip(-1)
    inputs[2] = swapped
    after, _ = block(*inputs)
    assert not torch.allclose(before, after)


def test_the_gate_scales_each_copy_by_its_own_gate():
    irreps = "2x0e+2x1o"
    assert gate_input_irreps(irreps) == "4x0e+2x1o"
    gate = Gate(irreps)
    features = torch.randn(3, 4 + 6, generator=torch.Generator().manual_seed(2))
    out = gate(features)
    assert out.shape == (3, 2 + 6)
    vectors = features[:, 4:].reshape(3, 2, 3)
    gated = out[:, 2:].reshape(3, 2, 3)
    ratio = gated / vectors
    assert_close(ratio - ratio[:, :, :1], torch.zeros_like(ratio), "one gate per copy")


@pytest.mark.parametrize("activation", ["sigmoid", "silu"])
def test_each_gate_goes_through_the_activation_named(activation):
    """The nonlinear interaction gates through a sigmoid and the readouts
    through a SiLU, each with its unit-second-moment factor."""
    from mace_core.kernels.canonical import SILU_SECOND_MOMENT_SCALE
    from mace_torch.nn.gate import SIGMOID_SECOND_MOMENT_SCALE

    gate = Gate("1x0e+1x1o", gate_activation=activation)
    features = torch.randn(3, 2 + 3, generator=torch.Generator().manual_seed(3))
    gates = features[:, 1:2]
    expected = (
        SIGMOID_SECOND_MOMENT_SCALE * torch.sigmoid(gates)
        if activation == "sigmoid"
        else SILU_SECOND_MOMENT_SCALE * torch.nn.functional.silu(gates)
    )
    assert_close(gate(features)[:, 1:], features[:, 2:] * expected, activation)


def test_an_activation_a_gate_does_not_know_is_refused():
    with pytest.raises(ValueError, match="gate_activation='sigmod'"):
        Gate("1x0e+1x1o", gate_activation="sigmod")  # ty: ignore[invalid-argument-type]


def test_an_odd_scalar_cannot_be_gated():
    with pytest.raises(ValueError, match="odd scalar"):
        Gate("2x0o")


@pytest.mark.parametrize(
    "irreps_out", ["2x1o+3x0e", "2x0e+2x2e+2x1o", "2x0e+2x1e+2x1o"]
)
def test_an_unsorted_gate_output_is_refused(irreps_out):
    with pytest.raises(ValueError, match="sorted"):
        Gate(irreps_out)
