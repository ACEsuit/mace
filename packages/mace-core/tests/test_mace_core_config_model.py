"""The sections of the model schema, the radial embedding's and the model's
own: what a config writes, what it defaults to, and what it is refused.

How a tagged union loads, exports and reports errors is the config base's and
is tested there (`test_mace_core_config_kinds.py`); this file pins only what
these sections add: the defaults, the kind names and the size bounds."""

import re

import pytest
from mace_core.config import (
    AgnesiTransformConfig,
    BaseConfig,
    BesselBasisConfig,
    ChebyshevBasisConfig,
    DistanceTransformConfig,
    GaussianBasisConfig,
    ModelConfig,
    NoDistanceTransformConfig,
    PolynomialCutoffConfig,
    RadialBasisConfig,
    SoftTransformConfig,
)
from pydantic import ValidationError

#: A warning the test did not ask for is a failure.
pytestmark = pytest.mark.filterwarnings("error")


class RadialRoot(BaseConfig):
    """The three sections as a model config will hold them."""

    radial_basis: RadialBasisConfig = BesselBasisConfig()
    distance_transform: DistanceTransformConfig = NoDistanceTransformConfig()
    cutoff: PolynomialCutoffConfig = PolynomialCutoffConfig()


def error_locations(excinfo):
    return [".".join(map(str, error["loc"])) for error in excinfo.value.errors()]


def test_the_defaults_are_the_legacy_command_line_defaults():
    """`--radial_type bessel --num_radial_basis 8 --distance_transform None
    --num_cutoff_basis 5`. The flag sized every kind of basis, so each one
    defaults to 8; the Gaussian class default of 128 is not the CLI default."""
    config = RadialRoot.from_dict({})
    assert config.radial_basis == BesselBasisConfig(num_basis=8, trainable=False)
    assert config.distance_transform == NoDistanceTransformConfig()
    assert config.cutoff == PolynomialCutoffConfig(polynomial_order=5)
    for section in (GaussianBasisConfig, ChebyshevBasisConfig):
        assert section().num_basis == 8


@pytest.mark.parametrize(
    ("field", "written", "expected"),
    [
        (
            "radial_basis",
            {"kind": "bessel", "trainable": True},
            BesselBasisConfig(trainable=True),
        ),
        (
            "radial_basis",
            {"kind": "gaussian", "num_basis": 16},
            GaussianBasisConfig(num_basis=16),
        ),
        (
            "radial_basis",
            {"kind": "chebyshev", "include_constant": True},
            ChebyshevBasisConfig(include_constant=True),
        ),
        ("distance_transform", {"kind": "none"}, NoDistanceTransformConfig()),
        (
            "distance_transform",
            {"kind": "agnesi", "amplitude": 1.2},
            AgnesiTransformConfig(amplitude=1.2),
        ),
        (
            "distance_transform",
            {"kind": "soft", "steepness": 2.0},
            SoftTransformConfig(steepness=2.0),
        ),
    ],
    ids=["bessel", "gaussian", "chebyshev", "none", "agnesi", "soft"],
)
def test_the_kind_picks_the_section(field, written, expected):
    assert getattr(RadialRoot.from_dict({field: written}), field) == expected


@pytest.mark.parametrize(
    ("written", "location"),
    [
        ({"radial_basis": {"kind": "bessel", "num_basis": 0}}, "radial_basis.bessel"),
        (
            {"radial_basis": {"kind": "gaussian", "num_basis": 1}},
            "radial_basis.gaussian",
        ),
        ({"cutoff": {"polynomial_order": 0}}, "cutoff"),
    ],
    ids=["bessel-empty", "gaussian-one-centre", "cutoff-order-zero"],
)
def test_sizes_the_module_cannot_build_are_errors(written, location):
    """A Gaussian basis needs two centres: its width divides by
    `num_basis - 1`."""
    with pytest.raises(ValidationError) as excinfo:
        RadialRoot.from_dict(written)
    assert all(where.startswith(location) for where in error_locations(excinfo))


# ---------------------------------------------------------------------------
# The model section
# ---------------------------------------------------------------------------


def test_the_model_section_defaults_to_the_reduced_basis_and_round_trips():
    config = ModelConfig()
    assert config.clebsch_gordan_basis == "reduced"
    assert (config.interaction_first, config.interaction) == (None, "residual")
    dumped = config.model_dump(mode="json")
    assert ModelConfig.model_validate(dumped) == config
    full = ModelConfig(clebsch_gordan_basis="full")
    assert ModelConfig.model_validate(full.model_dump(mode="json")) == full


def test_interaction_names_every_layer_unless_the_first_is_set_apart():
    every = ModelConfig(num_interactions=3, interaction="density")
    assert [every.interaction_of(layer) for layer in range(3)] == ["density"] * 3
    first = ModelConfig(num_interactions=3, interaction_first="plain")
    assert [first.interaction_of(layer) for layer in range(3)] == [
        "plain",
        "residual",
        "residual",
    ]


@pytest.mark.parametrize("layer", [True, 0.0])
def test_a_layer_that_is_not_an_integer_is_refused(layer):
    with pytest.raises(TypeError, match="layer is an integer"):
        ModelConfig().interaction_of(layer)


@pytest.mark.parametrize("layer", [-1, 2])
def test_a_layer_the_model_does_not_have_is_refused(layer):
    with pytest.raises(ValueError, match=f"layer {layer} is not one of the 2"):
        ModelConfig(num_interactions=2).interaction_of(layer)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("clebsch_gordan_basis", "cueq"),
        ("interaction", "attention_residual"),
        ("num_interactions", 0),
    ],
)
def test_the_model_section_refuses_what_it_does_not_build(field, value):
    with pytest.raises(ValidationError):
        ModelConfig(**{field: value})


@pytest.mark.parametrize(
    "options",
    [
        {"edge_irreps": "8x0e+8x1o"},
        {"edge_irreps": "8x0e+8x1o", "interaction_first": "nonlinear"},
        {"interaction_first": "nonlinear", "use_edge_irreps_first": True},
        {
            "edge_irreps": "8x0e+8x1o",
            "interaction": "nonlinear",
            "interaction_first": "residual",
            "use_edge_irreps_first": True,
        },
    ],
)
def test_an_edge_irreps_setting_no_layer_reads_is_refused(options):
    with pytest.raises(ValidationError, match="edge_irreps"):
        ModelConfig(**options)


@pytest.mark.parametrize("edge_irreps", ["8x0e+4x1o", "8x0e+8x1o+4x2e"])
def test_edge_irreps_with_mixed_multiplicities_are_refused(edge_irreps):
    with pytest.raises(ValidationError, match=r"multiplicities \[4, 8\]"):
        ModelConfig(edge_irreps=edge_irreps, interaction="nonlinear")


@pytest.mark.parametrize("edge_irreps", ["8x0e+8xq", ""])
def test_edge_irreps_that_do_not_parse_are_refused_by_name(edge_irreps):
    with pytest.raises(
        ValidationError, match=re.escape(f"edge_irreps={edge_irreps!r}: ")
    ):
        ModelConfig(edge_irreps=edge_irreps, interaction="nonlinear")


def test_a_first_layer_convolving_scalars_needs_a_scalar_term():
    with pytest.raises(ValidationError, match="no '0e' term"):
        ModelConfig(
            edge_irreps="8x1o",
            interaction="nonlinear",
            use_edge_irreps_first=True,
        )
    ModelConfig(edge_irreps="8x1o", interaction="nonlinear")


def test_edge_irreps_are_accepted_where_a_nonlinear_layer_reads_them():
    ModelConfig(edge_irreps="8x0e+8x1o", interaction="nonlinear")
    ModelConfig(
        edge_irreps="8x0e+8x1o", interaction="nonlinear", use_edge_irreps_first=True
    )
    ModelConfig(
        edge_irreps="8x0e+8x1o",
        interaction_first="nonlinear",
        use_edge_irreps_first=True,
    )


# ---------------------------------------------------------------------------
# Where the cutoff envelope is applied
# ---------------------------------------------------------------------------


class ModelRoot(BaseConfig):
    """The model section as a whole config holds it."""

    model: ModelConfig = ModelConfig()


@pytest.mark.parametrize(
    ("options", "resolved"),
    [
        ({}, True),
        ({"interaction": "density"}, True),
        ({"interaction_first": "plain", "interaction": "density_residual"}, True),
        ({"interaction": "nonlinear"}, False),
        ({"interaction_first": "nonlinear"}, False),
        ({"interaction_first": "residual", "interaction": "nonlinear"}, False),
        # The one layer is the first, so the `nonlinear` block is never built.
        (
            {
                "num_interactions": 1,
                "interaction_first": "residual",
                "interaction": "nonlinear",
            },
            True,
        ),
    ],
)
def test_apply_cutoff_unset_resolves_from_the_layers(options, resolved):
    for written in (options, {**options, "apply_cutoff": None}):
        config = ModelConfig.model_validate(written)
        assert config.apply_cutoff is resolved
        assert ModelConfig.model_validate(config.model_dump(mode="json")) == config


def test_the_resolved_export_holds_apply_cutoff_and_the_user_export_does_not():
    root = ModelRoot.from_dict({"model": {"interaction": "nonlinear"}})
    assert root.to_resolved_dict()["model"]["apply_cutoff"] is False
    assert ModelRoot.from_dict(root.to_resolved_dict()) == root
    assert root.to_user_dict() == {"model": {"interaction": "nonlinear"}}
    written = ModelRoot.from_dict({"model": {"apply_cutoff": False}})
    assert written.to_user_dict() == {"model": {"apply_cutoff": False}}


def test_a_user_config_edited_to_a_nonlinear_layer_resolves_again():
    """The user export of a config that never wrote `apply_cutoff` does not
    carry the value it resolved to, so the edit is not refused."""
    user = ModelRoot.from_dict({"model": {}}).to_user_dict()
    user["model"]["interaction"] = "nonlinear"
    assert ModelRoot.from_dict(user).model.apply_cutoff is False


def test_a_copy_edited_to_a_nonlinear_layer_resolves_again():
    """A copy passes on only the fields the section was given, so a value it
    resolved is resolved again against the edit, and a written one is kept."""
    edited = ModelConfig().model_copy(update={"interaction": "nonlinear"})
    assert edited.apply_cutoff is False
    assert "apply_cutoff" not in edited.model_fields_set
    with pytest.raises(ValidationError, match="energy jumps"):
        ModelConfig(apply_cutoff=True).model_copy(update={"interaction": "nonlinear"})


@pytest.mark.parametrize(
    "options",
    [
        {"interaction": "nonlinear"},
        {"interaction_first": "nonlinear"},
        {"interaction_first": "nonlinear", "interaction": "residual"},
    ],
)
def test_apply_cutoff_with_a_nonlinear_layer_is_refused(options):
    with pytest.raises(ValidationError, match="energy jumps"):
        ModelConfig.model_validate({**options, "apply_cutoff": True})
    written = {**options, "apply_cutoff": False}
    assert ModelConfig.model_validate(written).apply_cutoff is False


def test_apply_cutoff_is_kept_as_written_without_a_nonlinear_layer():
    assert ModelConfig(interaction="density", apply_cutoff=False).apply_cutoff is False
    assert ModelConfig(interaction="density", apply_cutoff=True).apply_cutoff is True


def test_an_invalid_model_section_reports_its_own_error_alone():
    """Resolving `apply_cutoff` reads the layers, and a section whose layers do
    not validate is reported as it would be without it."""
    with pytest.raises(ValidationError) as excinfo:
        ModelConfig.model_validate({"interaction": "attention"})
    assert error_locations(excinfo) == ["interaction"]


def test_custom_feature_storage_survives_model_serialization_without_schema_rows():
    model = ModelConfig.model_validate(
        {
            "graph_features": [
                {
                    "name": "site_state",
                    "per": "atom",
                    "kind": "continuous",
                    "embedding_dim": 2,
                },
                {
                    "name": "temperature",
                    "per": "graph",
                    "kind": "continuous",
                    "embedding_dim": 2,
                },
                {
                    "name": "total_charge",
                    "kind": "categorical",
                    "embedding_dim": 2,
                    "num_classes": 3,
                },
            ]
        }
    )
    assert ModelConfig.model_validate_json(
        model.model_dump_json()
    ).feature_storages == {"site_state": "atom", "temperature": "graph"}
    with pytest.raises(ValueError, match="repeats"):
        ModelConfig(graph_features=(model.graph_features[0], model.graph_features[0]))


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"name": "positions"}, "schema"),
        ({"name": "energy"}, "schema"),
        ({"name": "conditioning_present"}, "schema"),
        ({"name": "bad.name"}, "name"),
        ({"name": ""}, "name"),
        ({"name": "total_charge", "per": "atom"}, "per graph"),
        ({"name": "external_field", "input_dim": 1}, "3 components"),
        ({"kind": "categorical"}, "num_classes"),
        ({"input_dim": 0}, "input_dim"),
    ],
)
def test_feature_config_refuses_reserved_names_and_invalid_shapes(changes, match):
    from mace_core.config.model import GraphFeatureConfig

    with pytest.raises(ValueError, match=match):
        GraphFeatureConfig.model_validate(
            {
                "name": "conditioning",
                "kind": "continuous",
                "embedding_dim": 2,
                **changes,
            }
        )


@pytest.mark.parametrize("name", ["field_update", "field_readout"])
def test_inert_polar_selectors_are_not_configuration_fields(name):
    with pytest.raises(ValidationError, match=name):
        ModelConfig(polar={name: "unused"})


@pytest.mark.parametrize(
    "conflict", ["storage", "dimension", "keys", "label", "categorical"]
)
def test_model_data_and_catalogue_agree_on_feature_meaning(conflict):
    from mace_core.config.resolved import ResolvedConfig

    input_spec = {
        "name": "conditioning",
        "per_atom": False,
        "irreps": "0e",
        "units": "unit",
        "differentiable": True,
    }
    feature = {"name": "conditioning", "kind": "continuous", "embedding_dim": 2}
    document = {
        "catalogue": {"inputs": [input_spec], "observables": []},
        "model": {"graph_features": [feature]},
    }
    if conflict == "storage":
        feature["per"] = "atom"
    elif conflict == "dimension":
        feature["input_dim"] = 2
    elif conflict == "keys":
        document["data"] = {"embedding_specs": {"conditioning": {"per": "atom"}}}
    elif conflict == "label":
        document.pop("catalogue")
        feature["name"] = "dipole"
    else:
        feature.update(kind="categorical", num_classes=2)
    with pytest.raises(ValueError, match=r"conditioning|dipole"):
        ResolvedConfig.model_validate(document)


def test_polar_feature_norms_match_the_projection():
    with pytest.raises(ValidationError, match="feature_norms"):
        ModelConfig(
            polar={
                "feature_max_l": 1,
                "feature_widths": (1.0, 2.0),
                "feature_norms": (1.0,),
            }
        )


@pytest.mark.parametrize("gate", ["silu", "tanh", "abs", "None"])
def test_readout_activation_round_trips(gate):
    config = ModelConfig(readout={"gate": gate})
    assert (
        ModelConfig.model_validate_json(config.model_dump_json()).readout.gate == gate
    )


@pytest.mark.parametrize("family", ["qeq", "fixed_point_scf"])
def test_single_variant_settings_need_no_kind(family):
    config = ModelConfig.model_validate({"model": family, family: {}})
    assert "kind" not in config.model_dump()[family]
    assert ModelConfig.model_validate_json(config.model_dump_json()) == config
    with pytest.raises(ValidationError, match=f"model.{family} requires"):
        ModelConfig.model_validate({"model": "scale_shift", family: {}})


def test_unknown_readout_activation_is_refused():
    with pytest.raises(ValidationError, match="gate"):
        ModelConfig(readout={"gate": "tahn"})
