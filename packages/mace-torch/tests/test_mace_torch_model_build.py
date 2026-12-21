"""The model builder: one neighbour normalisation over every head, on the
device its dtypes name."""

import ast
import inspect
import re
import shutil
import subprocess
from pathlib import Path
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
    tiny_statistics,
)
from mace_core.config import (
    AgnesiTransformConfig,
    AgnosticInteractionConfig,
    BesselBasisConfig,
    ChebyshevBasisConfig,
    ContinuousFeatureConfig,
    GaussianBasisConfig,
    ModelConfig,
    PolynomialCutoffConfig,
)
from mace_core.graph.layout import input_field
from mace_core.kernels.precision import Precision
from mace_core.kernels.specs import DistanceTransformSpec, SphericalHarmonicsSpec
from mace_core.observables import InputSpec, ObservableCatalogue, ObservableSpec
from mace_torch.backends.reference import ReferenceBackend
from mace_torch.kernels import canonical_state
from mace_torch.models import build as build_module
from mace_torch.models.build import (
    LayerShape,
    build_backbone,
    build_convolution,
    build_edge_embedding,
    build_interaction,
    layer_shapes,
    radial_basis_spec,
)
from mace_torch.nn import backbone as backbone_module
from mace_torch.nn.backbone import MACEBackbone
from mace_torch.nn.feature_embedding import JointFeatureEmbedding
from mace_torch.nn.interaction import Convolution
from mace_torch.nn.normalization import (
    AverageNeighbourNormalization,
    LearnedDensityNormalization,
)
from mace_torch.nn.product_basis import EquivariantProductBasisBlock

BACKEND = ReferenceBackend()

#: A dipole and nothing else, so the last layer keeps its vectors only.
DIPOLE_ALONE = ObservableCatalogue(
    observables=(
        ObservableSpec(name="dipole", irreps="1o", per_atom=False, units="e*A"),
    )
)


def test_the_neighbour_normalisation_is_taken_over_every_head():
    """Summed counts, not the mean of the heads' means: 40 + 20 edges over
    10 + 20 receivers is 2, where the mean of 4 and 1 would be 2.5."""
    model = tiny_model(
        statistics={
            "pbe": tiny_statistics(n_edges=40, n_receivers=10),
            "mp2": tiny_statistics(n_edges=20, n_receivers=20),
        }
    )
    normalisations = {
        float(buffer)
        for name, buffer in model.named_buffers()
        if name.endswith(".neighbours")
    }
    assert normalisations == {2.0}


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


def _parts(built_in: Precision | None = None, **overrides) -> dict:
    """The parts of the backbone ``_config(**overrides)`` builds, as the
    backbone takes them."""
    built = _built(built_in, **overrides)
    return {
        "element_embedding": built.element_embedding,
        "edge_embedding": built.edge_embedding,
        "interactions": list(built.interactions),
        "products": list(built.products),
    }


def _other_precision() -> Precision:
    return "float32" if precision() == "float64" else "float64"


def _feature_embedding(
    num_channels: int, built_in: Precision | None = None
) -> JointFeatureEmbedding:
    temperature = InputSpec(name="elec_temp", irreps="0e", per_atom=False, units="1")
    feature = ContinuousFeatureConfig(
        name="elec_temp", embedding_dim=4, normalization="none"
    )
    return JointFeatureEmbedding(
        [(feature, input_field(temperature))], num_channels, built_in or precision()
    )


def test_the_backbone_takes_only_built_parts():
    assert list(inspect.signature(MACEBackbone.__init__).parameters) == [
        "self",
        "element_embedding",
        "edge_embedding",
        "interactions",
        "products",
        "feature_embedding",
    ]


def _backbone_tree() -> ast.Module:
    return ast.parse(Path(backbone_module.__file__).read_text(encoding="utf-8"))


def test_the_backbone_module_constructs_nothing_from_a_configuration():
    """No builder, no kernel specification, no backend factory, no config
    kept, and no branch on a block's type."""
    tree = _backbone_tree()
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    for forbidden in (
        "mace_core.config",
        "mace_core.kernels.specs",
        "mace_torch.backends",
        "mace_torch.models",
    ):
        assert not {module for module in imported if module.startswith(forbidden)}
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    attributes = {
        node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    }
    functions = {
        node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
    }
    assert "isinstance" not in names
    assert not {name for name in names | attributes if name.endswith("Spec")}
    assert not {name for name in attributes if name.startswith("make_")}
    assert "require_built" not in names
    assert not {name for name in names | attributes if name in ("config", "backend")}
    assert not {name for name in functions if name.startswith(("_build", "build"))}


def test_the_backbone_reads_only_what_a_part_says_about_itself():
    """Never an op inside a block: the check is the same for every kind."""
    check = next(
        node
        for node in ast.walk(_backbone_tree())
        if isinstance(node, ast.FunctionDef) and node.name == "_check_parts_fit"
    )
    parts = {
        "element_embedding",
        "edge_embedding",
        "feature_embedding",
        "interaction",
        "product",
        "part",
    }
    read = {
        node.attr
        for node in ast.walk(check)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id in parts
    }
    assert read == {
        "irreps_in",
        "irreps_out",
        "irreps_carried",
        "edge_attribute_irreps",
        "num_radial",
        "precision",
    }


def test_parts_that_fit_make_the_backbone_the_builder_makes():
    built = _built()
    assembled = MACEBackbone(**_parts())
    assert assembled.layer_irreps == built.layer_irreps == ("4x0e+4x1o", "4x0e")
    assert canonical_state(assembled).keys() == canonical_state(built).keys()


def _with(parts: dict, **replaced) -> dict:
    return parts | replaced


def _with_one(parts: dict, key: str, index: int, replacement) -> dict:
    changed = list(parts[key])
    changed[index] = replacement
    return parts | {key: changed}


MISMATCHES = {
    "a product basis for every interaction": (
        lambda: _with(_parts(), products=_parts()["products"][:1]),
        "2 interaction(s) and 1 product basis block(s)",
    ),
    "at least one layer": (
        lambda: _with(_parts(), interactions=[], products=[]),
        "0 interaction(s) and 0 product basis block(s)",
    ),
    "the element embedding's width": (
        lambda: _with(
            _parts(), element_embedding=_parts(num_channels=8)["element_embedding"]
        ),
        "interaction 0 reads '4x0e', and the element embedding returns '8x0e'",
    ),
    "an interaction's message": (
        lambda: _with(_parts(), products=_parts(max_ell=3)["products"]),
        "product basis 0 reads '4x0e+4x1o+4x2e+4x3o', and interaction 0 "
        "returns '4x0e+4x1o+4x2e'",
    ),
    "the previous layer's features": (
        lambda: _with(_parts(), products=_parts(max_L=0)["products"]),
        "interaction 1 reads '4x0e+4x1o', and product basis 0 returns '4x0e'",
    ),
    "the carried skip": (
        lambda: _with_one(
            _parts(),
            "products",
            1,
            _parts(observables=DIPOLE_ALONE)["products"][1],
        ),
        "interaction 1 carries the skip '4x0e' to product basis 1, which "
        "returns '4x1o'",
    ),
    "the edge attributes": (
        lambda: _with(_parts(), edge_embedding=_parts(max_ell=3)["edge_embedding"]),
        "interaction 0 reads the edge attributes '1x0e+1x1o+1x2e', and the edge "
        "embedding gives '1x0e+1x1o+1x2e+1x3o'",
    ),
    "the radial width": (
        lambda: _with(
            _parts(),
            edge_embedding=_parts(radial_basis=BesselBasisConfig(num_basis=5))[
                "edge_embedding"
            ],
        ),
        "interaction 0 reads 8 radial feature(s), and the edge embedding gives 5",
    ),
    "the feature embedding's width": (
        lambda: _with(_parts(), feature_embedding=_feature_embedding(8)),
        "it returns '8x0e' while the element embedding returns '4x0e'",
    ),
}


@pytest.mark.parametrize("mismatch", sorted(MISMATCHES))
def test_parts_that_do_not_fit_are_refused_naming_both_sides(mismatch):
    parts, message = MISMATCHES[mismatch]
    with pytest.raises(ValueError, match=re.escape(message)):
        MACEBackbone(**parts())


#: Each part built in the other precision, and the name the refusal gives it.
OTHER_PRECISION_PARTS = {
    "the element embedding": lambda other: _with(
        _parts(), element_embedding=_parts(other)["element_embedding"]
    ),
    "the edge embedding": lambda other: _with(
        _parts(), edge_embedding=_parts(other)["edge_embedding"]
    ),
    "the feature embedding": lambda other: _with(
        _parts(), feature_embedding=_feature_embedding(4, other)
    ),
    "interaction 1": lambda other: _with_one(
        _parts(), "interactions", 1, _parts(other)["interactions"][1]
    ),
    "product basis 0": lambda other: _with_one(
        _parts(), "products", 0, _parts(other)["products"][0]
    ),
}


@pytest.mark.parametrize("part", sorted(OTHER_PRECISION_PARTS))
def test_a_part_built_in_another_precision_is_refused_by_name(part):
    other = _other_precision()
    with pytest.raises(ValueError, match=re.escape(f"'{part}': '{other}'")):
        MACEBackbone(**OTHER_PRECISION_PARTS[part](other))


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


def test_the_neighbour_count_is_not_optional():
    """Every builder that divides by the dataset's count requires it."""
    for builder in (build_backbone, build_interaction, build_convolution):
        parameter = inspect.signature(builder).parameters["avg_num_neighbors"]
        assert parameter.default is inspect.Parameter.empty, builder.__name__
        assert parameter.annotation == "float", builder.__name__
    with pytest.raises(TypeError, match="avg_num_neighbors"):
        build_backbone(  # ty: ignore[missing-argument]
            _config(), ELEMENTS, backend=BACKEND, precision=precision()
        )


# ---------------------------------------------------------------------------
# What each builder hands its part
# ---------------------------------------------------------------------------


def test_the_layer_shapes_chain_from_the_scalars_to_what_the_heads_read():
    first, last = layer_shapes(_config(max_L=1, max_ell=2))
    assert first == LayerShape(
        first=True,
        irreps_in="1x0e",
        irreps_message="1x0e+1x1o+1x2e",
        irreps_out="1x0e+1x1o",
    )
    assert last == LayerShape(
        first=False,
        irreps_in="1x0e+1x1o",
        irreps_message="1x0e+1x1o+1x2e",
        irreps_out="1x0e",
    )


def test_a_single_layer_is_both_the_first_and_the_last():
    (only,) = layer_shapes(_config(layers=layers(PLAIN, correlation=2)))
    assert only.first
    assert only.irreps_in == "1x0e"
    assert only.irreps_out == "1x0e"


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
    assert radial == radial_basis_spec(
        config.radial_basis, config.cutoff, config.r_max, precision=precision()
    )
    assert harmonics == SphericalHarmonicsSpec(lmax=2, precision=precision())
    assert transform == DistanceTransformSpec(kind="agnesi", precision=precision())


@pytest.mark.parametrize(
    "radial_basis",
    [BesselBasisConfig(), GaussianBasisConfig(), ChebyshevBasisConfig()],
    ids=lambda config: config.kind,
)
def test_every_radial_basis_takes_the_cutoff_and_its_order(radial_basis):
    spec = radial_basis_spec(
        radial_basis,
        PolynomialCutoffConfig(polynomial_order=4),
        4.5,
        precision=precision(),
    )
    assert (spec.cutoff, spec.cutoff_order) == (4.5, 4)
    assert spec.num_basis == radial_basis.num_basis
    assert spec.precision == precision()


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


def test_every_builder_match_is_closed():
    """Each ``match`` of the builders ends in an ``assert_never`` arm, which
    is what turns a variant without a case into a type error."""
    tree = ast.parse(Path(build_module.__file__).read_text(encoding="utf-8"))
    matches = [node for node in ast.walk(tree) if isinstance(node, ast.Match)]
    assert len(matches) >= 3
    for match in matches:
        last = match.cases[-1]
        assert ast.unparse(last.pattern) == "_ as unreachable", match.lineno
        assert last.guard is None, match.lineno
        assert [ast.unparse(statement) for statement in last.body] == [
            "assert_never(unreachable)"
        ], match.lineno


#: A union with a variant its closed ``match`` has no case for. Written to a
#: temporary file and type-checked there, so the tree itself stays clean.
_UNION_WITHOUT_A_BUILDER_CASE = """
from dataclasses import dataclass
from typing import assert_never


@dataclass(frozen=True)
class Agnostic:
    kind: str = "agnostic"


@dataclass(frozen=True)
class Nonlinear:
    kind: str = "nonlinear"


@dataclass(frozen=True)
class Added:
    kind: str = "added"


def build_interaction(config: Agnostic | Nonlinear | Added) -> str:
    match config:
        case Agnostic():
            return "agnostic block"
        case Nonlinear():
            return "nonlinear block"
        case _ as unreachable:
            assert_never(unreachable)
"""


def test_a_union_variant_without_a_builder_case_fails_the_type_check(tmp_path):
    """Every builder's ``match`` ends in ``assert_never``, so a variant added
    to a configuration union without a case is a type error."""
    ty = shutil.which("ty")
    if ty is None:
        pytest.skip("ty is not installed")
    fixture = tmp_path / "union_without_a_builder_case.py"
    fixture.write_text(_UNION_WITHOUT_A_BUILDER_CASE, encoding="utf-8")
    checked = subprocess.run(
        [ty, "check", str(fixture)], capture_output=True, text=True, check=False
    )
    reported = checked.stdout + checked.stderr
    assert checked.returncode != 0
    assert "assert_never" in reported
    assert "Added" in reported
