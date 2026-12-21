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
    R_MAX,
    RESIDUAL,
    layers,
    tiny_model,
    tiny_statistics,
)
from mace_core.config import (
    AgnesiTransformConfig,
    BesselBasisConfig,
    ContinuousFeatureConfig,
    ModelConfig,
)
from mace_core.graph.layout import input_field
from mace_core.kernels.precision import Precision
from mace_core.observables import InputSpec
from mace_torch.backends.reference import ReferenceBackend
from mace_torch.kernels import canonical_state
from mace_torch.models.build import (
    build_backbone,
    build_edge_embedding,
    build_element_embedding,
    build_interaction,
    build_product,
    layer_shapes,
)
from mace_torch.nn import backbone as backbone_module
from mace_torch.nn.backbone import MACEBackbone
from mace_torch.nn.feature_embedding import JointFeatureEmbedding

BACKEND = ReferenceBackend()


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
    options: dict[str, Any] = {
        "r_max": R_MAX,
        "layers": layers(PLAIN, RESIDUAL, correlation=2),
        "num_channels": 4,
        "max_L": 1,
        "max_ell": 2,
        "radial_mlp": (8,),
    }
    return ModelConfig(**(options | overrides))


def _parts(precision: Precision = "float64", **overrides) -> dict:
    """The built parts of ``_config(**overrides)``, as the backbone takes
    them."""
    config = _config(**overrides)
    element = build_element_embedding(config, ELEMENTS, precision=precision)
    edge = build_edge_embedding(config, backend=BACKEND, precision=precision)
    shaped = list(zip(config.layers, layer_shapes(config), strict=True))
    return {
        "element_embedding": element,
        "edge_embedding": edge,
        "interactions": [
            build_interaction(
                layer.interaction,
                shape,
                config,
                edge,
                num_elements=element.num_elements,
                avg_num_neighbors=3.0,
                backend=BACKEND,
                precision=precision,
            )
            for layer, shape in shaped
        ],
        "products": [
            build_product(
                layer.correlation,
                shape,
                config,
                num_elements=element.num_elements,
                backend=BACKEND,
                precision=precision,
            )
            for layer, shape in shaped
        ],
    }


def _feature_embedding(num_channels: int) -> JointFeatureEmbedding:
    temperature = InputSpec(name="elec_temp", irreps="0e", per_atom=False, units="1")
    feature = ContinuousFeatureConfig(
        name="elec_temp", embedding_dim=4, normalization="none"
    )
    return JointFeatureEmbedding(
        [(feature, input_field(temperature))], num_channels, "float64"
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


def test_the_backbone_module_constructs_nothing_from_a_configuration():
    """No builder, no kernel specification, no backend factory, no config
    kept, and no branch on a block's type."""
    source = Path(backbone_module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert not {module for module in imported if module.startswith("mace_core.config")}
    assert "mace_core.kernels.specs" not in imported
    assert "mace_torch.backends" not in imported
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
    assert not {name for name in functions if name.startswith("_build")}


def test_the_backbone_reads_only_what_a_part_says_about_itself():
    """Never an op inside a block: the check is the same for every kind."""
    source = inspect.getsource(backbone_module._check_parts_fit)
    read = set(re.findall(r"(?:interaction|product|_embedding|part)\.(\w+)", source))
    assert read == {
        "irreps_in",
        "irreps_out",
        "edge_attribute_irreps",
        "num_radial",
        "precision",
    }


def test_parts_that_fit_make_the_backbone_the_builder_makes():
    built = build_backbone(
        _config(), ELEMENTS, avg_num_neighbors=3.0, backend=BACKEND, precision="float64"
    )
    assembled = MACEBackbone(**_parts())
    assert assembled.layer_irreps == built.layer_irreps == ("4x0e+4x1o", "4x0e")
    assert canonical_state(assembled).keys() == canonical_state(built).keys()


def _with(parts: dict, **replaced) -> dict:
    return parts | replaced


MISMATCHES = {
    "a product basis for every interaction": (
        lambda: _with(_parts(), products=_parts()["products"][:1]),
        "2 interaction(s) and 1 product basis block(s)",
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
    "one precision": (
        lambda: _with(
            _parts(), element_embedding=_parts("float32")["element_embedding"]
        ),
        "'the element embedding': 'float32'",
    ),
}


@pytest.mark.parametrize("mismatch", sorted(MISMATCHES))
def test_parts_that_do_not_fit_are_refused_naming_both_sides(mismatch):
    parts, message = MISMATCHES[mismatch]
    with pytest.raises(ValueError, match=re.escape(message)):
        MACEBackbone(**parts())


def test_a_built_backbone_has_every_learned_weight_at_zero():
    """Building draws nothing: a weight is drawn or loaded afterwards."""
    backbone = build_backbone(
        _config(), ELEMENTS, avg_num_neighbors=3.0, backend=BACKEND, precision="float64"
    )
    learned = [parameter for parameter in backbone.parameters()]
    assert learned
    assert all(not parameter.any() for parameter in learned)


def test_the_edge_embeddings_saved_paths_are_under_the_edge_embedding():
    backbone = build_backbone(
        _config(
            radial_basis=BesselBasisConfig(trainable=True),
            distance_transform=AgnesiTransformConfig(trainable=True),
        ),
        ELEMENTS,
        backend=BACKEND,
        precision="float64",
    )
    saved = {path for path in canonical_state(backbone) if "edge" in path}
    assert saved == {
        "edge_embedding.radial_embedding.radial.basis",
        "edge_embedding.radial_embedding.distance_transform",
    }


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
