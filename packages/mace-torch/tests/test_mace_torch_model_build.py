"""The model builder: one neighbour normalisation over every head, on the
device its dtypes name."""

from typing import Any

import pytest
from conftest import (
    ELEMENTS,
    PLAIN,
    RESIDUAL,
    layers,
    precision,
    small_config,
    tiny_model,
)
from mace_core.config import (
    AgnesiTransformConfig,
    AgnosticInteractionConfig,
    BesselBasisConfig,
    ChebyshevBasisConfig,
    GaussianBasisConfig,
    ModelConfig,
    PolynomialCutoffConfig,
)
from mace_core.kernels.precision import Precision
from mace_core.kernels.specs import (
    BesselBasisSpec,
    ChebyshevBasisSpec,
    DistanceTransformSpec,
    GaussianBasisSpec,
    SphericalHarmonicsSpec,
)
from mace_torch.backends.reference import ReferenceBackend
from mace_torch.kernels import canonical_state
from mace_torch.models.build import (
    LayerShape,
    build_backbone,
    build_edge_embedding,
    layer_shapes,
    radial_basis_spec,
)
from mace_torch.nn.backbone import MACEBackbone
from mace_torch.nn.interaction import Convolution
from mace_torch.nn.normalization import (
    AverageNeighbourNormalization,
    LearnedDensityNormalization,
)
from mace_torch.nn.product_basis import EquivariantProductBasisBlock

BACKEND = ReferenceBackend()


def test_the_model_is_built_on_the_device_its_dtypes_name():
    model = tiny_model(device="meta")
    tensors = [*model.parameters(), *model.buffers()]
    assert tensors
    assert {tensor.device.type for tensor in tensors} == {"meta"}


# ---------------------------------------------------------------------------
# Construction is the builders', and the backbone takes built parts
# ---------------------------------------------------------------------------


def _config(**overrides) -> ModelConfig:
    """The small model with a plain first layer, and vectors at most."""
    settings: dict[str, Any] = {
        "layers": layers(PLAIN, RESIDUAL, correlation=2),
        "max_L": 1,
        "max_ell": 2,
    }
    return small_config(**(settings | overrides))


def _built(built_in: Precision | None = None, **overrides) -> MACEBackbone:
    return build_backbone(
        _config(**overrides),
        ELEMENTS,
        avg_num_neighbors=3.0,
        backend=BACKEND,
        precision=built_in or precision(),
    )


def test_a_built_backbone_has_every_learned_weight_at_zero():
    """Building draws nothing: a weight is drawn or loaded afterwards."""
    learned = list(_built().parameters())
    assert learned
    assert all(not parameter.any() for parameter in learned)


def test_the_edge_embeddings_saved_paths_are_under_the_edge_embedding():
    backbone = _built(
        radial_basis=BesselBasisConfig(trainable=True),
        distance_transform=AgnesiTransformConfig(trainable=True),
    )
    saved = {path for path in canonical_state(backbone) if "edge" in path}
    assert saved == {
        "edge_embedding.radial_embedding.radial.basis",
        "edge_embedding.radial_embedding.distance_transform",
    }


# ---------------------------------------------------------------------------
# What each builder hands its part
# ---------------------------------------------------------------------------


def test_the_layer_shapes_chain_from_the_scalars_to_what_the_heads_read():
    first, last = layer_shapes(_config(max_L=1, max_ell=2))
    assert first == LayerShape(
        irreps_in="1x0e",
        irreps_message="1x0e+1x1o+1x2e",
        irreps_out="1x0e+1x1o",
    )
    assert last == LayerShape(
        irreps_in="1x0e+1x1o",
        irreps_message="1x0e+1x1o+1x2e",
        irreps_out="1x0e",
    )


def test_a_single_layer_is_both_the_first_and_the_last():
    (only,) = layer_shapes(_config(layers=layers(PLAIN, correlation=2)))
    assert only.irreps_in == "1x0e"
    assert only.irreps_out == "1x0e"


@pytest.mark.parametrize(
    ("radial_basis", "spec_class", "option"),
    [
        (BesselBasisConfig(num_basis=6, trainable=True), BesselBasisSpec, "trainable"),
        (
            GaussianBasisConfig(num_basis=6, trainable=True),
            GaussianBasisSpec,
            "trainable",
        ),
        (
            ChebyshevBasisConfig(num_basis=6, include_constant=True),
            ChebyshevBasisSpec,
            "include_constant",
        ),
    ],
    ids=["bessel", "gaussian", "chebyshev"],
)
def test_every_radial_basis_gives_its_kernel_spec(radial_basis, spec_class, option):
    config = _config(
        r_max=4.5,
        radial_basis=radial_basis,
        cutoff=PolynomialCutoffConfig(polynomial_order=4),
    )
    spec = radial_basis_spec(config, precision=precision())
    assert type(spec) is spec_class
    assert (spec.cutoff, spec.cutoff_order, spec.num_basis) == (4.5, 4, 6)
    assert spec.precision == precision()
    assert spec == spec_class(
        num_basis=6,
        cutoff=4.5,
        cutoff_order=4,
        precision=precision(),
        **{option: True},
    )


def test_the_edge_embedding_says_what_it_gives_and_what_a_span_starts_from():
    config = _config(
        max_ell=2,
        radial_basis=BesselBasisConfig(num_basis=5),
        distance_transform=AgnesiTransformConfig(),
    )
    embedding = build_edge_embedding(config, backend=BACKEND, precision=precision())
    assert str(embedding.edge_attribute_irreps) == "1x0e+1x1o+1x2e"
    assert embedding.num_radial == 5
    assert embedding.precision == precision()
    radial, harmonics, transform = embedding.kernel_specs
    assert radial == radial_basis_spec(config, precision=precision())
    assert harmonics == SphericalHarmonicsSpec(lmax=2, precision=precision())
    assert transform == DistanceTransformSpec(kind="agnesi", precision=precision())


@pytest.mark.parametrize("envelope", ["basis", "output"])
def test_a_learned_density_takes_its_blocks_envelope_placement(envelope):
    interaction = AgnosticInteractionConfig(density=True, envelope=envelope)
    backbone = _built(layers=layers(interaction, interaction, correlation=2))
    for block in backbone.interactions:
        body = block.body
        assert isinstance(body, Convolution)
        assert isinstance(body.normalization, LearnedDensityNormalization)
        assert body.radial_mlp.kernel_spec.envelope == envelope
        assert body.normalization.density_mlp.kernel_spec.envelope == envelope
        # The density network is a member of the span the backend is asked for.
        assert body.normalization.kernel_specs[0] in body.span_members
        assert body.span_members[: len(backbone.edge_embedding.kernel_specs)] == (
            backbone.edge_embedding.kernel_specs
        )


def test_a_block_without_a_learned_density_divides_by_the_count_it_was_built_with():
    backbone = _built()
    for block in backbone.interactions:
        body = block.body
        assert isinstance(body, Convolution)
        assert isinstance(body.normalization, AverageNeighbourNormalization)
        assert float(body.normalization.neighbours) == 3.0
        assert body.span_members[-1] == body.convolution.kernel_spec


@pytest.mark.parametrize(("agnostic", "rows"), [(False, len(ELEMENTS)), (True, 1)])
def test_an_agnostic_product_holds_one_row_of_weights(agnostic, rows):
    backbone = _built(use_agnostic_product=agnostic)
    for product in backbone.products:
        assert isinstance(product, EquivariantProductBasisBlock)
        assert product.shares_weights is agnostic
        assert product.contraction.kernel_spec.num_elements == rows
