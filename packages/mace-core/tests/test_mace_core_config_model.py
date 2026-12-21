"""The sections of the model schema, the radial embedding's and the model's
own: what a config writes, what it defaults to, and what it is refused.

How a tagged union loads, exports and reports errors is the config base's and
is tested there (`test_mace_core_config_kinds.py`); this file pins only what
these sections add: the defaults, the kind names and the size bounds."""

import re

import pytest
from mace_core.config import (
    AgnesiTransformConfig,
    AgnosticInteractionConfig,
    BaseConfig,
    BesselBasisConfig,
    CategoricalFeatureConfig,
    ChebyshevBasisConfig,
    ContinuousFeatureConfig,
    DistanceTransformConfig,
    GaussianBasisConfig,
    LayerConfig,
    ModelConfig,
    NoDistanceTransformConfig,
    NonlinearInteractionConfig,
    NoPairRepulsionConfig,
    OutputsConfig,
    PolynomialCutoffConfig,
    RadialBasisConfig,
    ReadoutConfig,
    ScaleShiftConfig,
    SoftTransformConfig,
    ZBLPairRepulsionConfig,
)
from mace_core.observables import (
    DEFAULT_CATALOGUE,
    ObservableCatalogue,
    ObservableSpec,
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
    dumped = config.model_dump(mode="json")
    assert ModelConfig.model_validate(dumped) == config
    full = ModelConfig(clebsch_gordan_basis="full")
    assert ModelConfig.model_validate(full.model_dump(mode="json")) == full


def test_the_default_model_has_two_default_layers():
    """So a file that lists its layers to change one setting changes nothing
    else."""
    config = ModelConfig()
    assert config == ModelConfig.model_validate({"layers": [{}, {}]})
    for layer in config.layers:
        assert layer.interaction == AgnosticInteractionConfig(
            density=False, residual=True
        )
        assert layer.correlation == 3


def test_each_layer_names_its_own_interaction_and_correlation():
    config = ModelConfig.model_validate(
        {
            "layers": [
                {"interaction": {"kind": "agnostic", "density": True}},
                {"interaction": {"kind": "nonlinear", "edge_irreps": "8x0e+8x1o"}},
                {"correlation": 2},
            ]
        }
    )
    assert [layer.interaction.kind for layer in config.layers] == [
        "agnostic",
        "nonlinear",
        "agnostic",
    ]
    assert [layer.correlation for layer in config.layers] == [3, 3, 2]
    assert ModelConfig.model_validate(config.model_dump(mode="json")) == config


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("clebsch_gordan_basis", "cueq"),
        ("layers", []),
        ("layers", [{"interaction": {"kind": "attention"}}]),
        ("layers", [{"interaction": {"kind": "agnostic", "edge_irreps": "8x0e"}}]),
        ("layers", [{"correlation": 0}]),
        ("num_interactions", 2),
        # Chosen by whoever builds the model, as the device is.
        ("backend", "cueq"),
    ],
)
def test_the_model_section_refuses_what_it_does_not_build(field, value):
    with pytest.raises(
        ValidationError, match=rf"^\d+ validation errors? .*\n{field}\b"
    ):
        ModelConfig(**{field: value})


def _nonlinear_layers(*sections: dict) -> ModelConfig:
    """A model of one nonlinear layer per section, first to last."""
    return ModelConfig.model_validate(
        {
            "layers": [
                {"interaction": {"kind": "nonlinear", **section}}
                for section in sections
            ]
        }
    )


@pytest.mark.parametrize("edge_irreps", ["8x0e+8x1o", "8x1o"])
def test_a_nonlinear_first_layer_convolving_more_than_scalars_is_refused(
    edge_irreps,
):
    with pytest.raises(ValidationError, match=r"layers\.0\.interaction\.edge_irreps"):
        _nonlinear_layers({"edge_irreps": edge_irreps})


@pytest.mark.parametrize("edge_irreps", ["8x0e+4x1o", "8x0e+8x1o+4x2e"])
def test_edge_irreps_with_mixed_multiplicities_are_refused(edge_irreps):
    with pytest.raises(ValidationError, match=r"multiplicities \[4, 8\]"):
        NonlinearInteractionConfig(edge_irreps=edge_irreps)


@pytest.mark.parametrize("edge_irreps", ["8x0e+8xq", ""])
def test_edge_irreps_that_do_not_parse_are_refused_by_name(edge_irreps):
    with pytest.raises(
        ValidationError, match=re.escape(f"edge_irreps={edge_irreps!r}: ")
    ):
        NonlinearInteractionConfig(edge_irreps=edge_irreps)


@pytest.mark.parametrize("envelope", ["basis", "output"])
def test_an_agnostic_interaction_says_where_its_envelope_goes(envelope):
    section = AgnosticInteractionConfig(envelope=envelope)
    assert section.envelope == envelope
    restored = LayerConfig.model_validate(
        LayerConfig(interaction=section).model_dump(mode="json")
    )
    assert restored.interaction == section


def test_the_envelope_is_on_the_basis_unless_the_section_says_otherwise():
    assert AgnosticInteractionConfig().envelope == "basis"


def test_an_envelope_placement_that_does_not_exist_is_refused():
    with pytest.raises(ValidationError, match="envelope"):
        AgnosticInteractionConfig(envelope="input")  # ty: ignore[invalid-argument-type]


def test_the_nonlinear_interaction_has_no_envelope_to_place():
    with pytest.raises(ValidationError, match="envelope"):
        LayerConfig.model_validate(
            {"interaction": {"kind": "nonlinear", "envelope": "basis"}}
        )


def test_edge_irreps_are_accepted_where_a_nonlinear_layer_reads_them():
    _nonlinear_layers({}, {"edge_irreps": "8x0e+8x1o"})
    _nonlinear_layers({"edge_irreps": "8x0e"}, {"edge_irreps": "8x0e+8x1o"})
    _nonlinear_layers({"edge_irreps": "8x0e"})


def test_a_nonlinear_layer_convolves_its_edge_irreps_or_its_node_features():
    read = {"irreps_node": "0e+1o", "num_features": 16}
    assert NonlinearInteractionConfig().convolved(**read) == ("1x0e+1x1o", 16)
    narrowed = NonlinearInteractionConfig(edge_irreps="8x0e+8x1o")
    assert narrowed.convolved(**read) == ("1x0e+1x1o", 8)
    scalars = NonlinearInteractionConfig(edge_irreps="4x0e")
    assert scalars.convolved(irreps_node="0e", num_features=16) == ("1x0e", 4)


# ---------------------------------------------------------------------------
# Scale and shift
# ---------------------------------------------------------------------------


def test_a_dipole_scale_with_an_energy_shift_is_refused():
    with pytest.raises(ValidationError, match="cannot shift"):
        ScaleShiftConfig(scale="rms_dipoles", shift="mean")


def test_scale_shift_is_one_entry_per_named_head():
    config = ModelConfig.model_validate(
        {
            "scale_shift": {
                "pbe": {"scale": "std", "shift": "mean"},
                "mp2": {"scale": "none"},
            }
        }
    )
    assert config.scale_shift == {
        "pbe": ScaleShiftConfig(scale="std", shift="mean"),
        "mp2": ScaleShiftConfig(scale="none", shift="none"),
    }
    assert ModelConfig.model_validate(config.model_dump(mode="json")) == config


@pytest.mark.parametrize(
    ("scale_shift", "message"),
    [
        ({}, "at least 1 item"),
        ({" ": {"scale": "std"}}, "empty or only whitespace"),
        ({"pbe": {"scale": "rms"}}, "rms"),
        ({"pbe": {"shift": "median"}}, "median"),
    ],
)
def test_scale_shift_refuses_what_names_no_head_or_no_method(scale_shift, message):
    with pytest.raises(ValidationError, match=message):
        ModelConfig.model_validate({"scale_shift": scale_shift})


# ---------------------------------------------------------------------------
# Observables and readouts
# ---------------------------------------------------------------------------


def test_a_declared_observable_round_trips_with_the_model_section():
    document = {
        "observables": {
            "observables": [
                {"name": "energy", "irreps": "0e", "per_atom": False, "units": "eV"},
                {"name": "dipole", "irreps": "1o", "per_atom": False, "units": "e*A"},
            ]
        }
    }
    config = ModelConfig.model_validate(document)
    assert [spec.name for spec in config.observables.observables] == [
        "energy",
        "dipole",
    ]
    assert ModelConfig.model_validate(config.model_dump(mode="json")) == config


@pytest.mark.parametrize(
    ("mlp_irreps", "message"),
    [
        ("8x0o", "has an odd scalar"),
        ("8x1o+8x0e", "is not sorted"),
        ("8x0e+8x0e", "one term per irrep"),
        ("8xq", "mlp_irreps='8xq'"),
    ],
)
def test_a_middle_the_gate_cannot_hold_is_refused(mlp_irreps, message):
    with pytest.raises(ValidationError, match=re.escape(message)):
        ReadoutConfig(mlp_irreps=mlp_irreps)


# ---------------------------------------------------------------------------
# Where each observable lands in the output
# ---------------------------------------------------------------------------


def _with(*observables):
    return ModelConfig(
        observables=ObservableCatalogue(
            inputs=DEFAULT_CATALOGUE.inputs, observables=observables
        )
    )


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        (
            ObservableSpec(
                name="node_energies", irreps="0e", per_atom=True, units="eV"
            ),
            "'node_energies' field, which only the energy fills",
        ),
        (
            ObservableSpec(
                name="interaction_energy", irreps="0e", per_atom=False, units="eV"
            ),
            "an entry the declared energy writes",
        ),
        (
            ObservableSpec(name="dipole", irreps="1o", per_atom=True, units="e*A"),
            "declared '1o', per atom",
        ),
        (
            ObservableSpec(name="dipole", irreps="1e", per_atom=False, units="e*A"),
            "declared '1e', per structure",
        ),
    ],
)
def test_an_observable_that_would_overwrite_another_value_is_refused(spec, message):
    """In either order of the declarations: the result would otherwise depend
    on which one is written last."""
    energy = DEFAULT_CATALOGUE.observables[0]
    for observables in ((energy, spec), (spec, energy)):
        with pytest.raises(ValidationError, match=re.escape(message)):
            _with(*observables)


def test_interaction_energy_is_a_free_name_without_the_energy():
    _with(
        ObservableSpec(
            name="interaction_energy", irreps="0e", per_atom=False, units="eV"
        )
    )


@pytest.mark.parametrize(
    ("irreps", "per_atom", "message"),
    [("1o", False, "'1o', per structure"), ("0e", True, "'0e', per atom")],
)
def test_the_energy_is_one_scalar_per_structure(irreps, per_atom, message):
    energy = ObservableSpec(name="energy", irreps=irreps, per_atom=per_atom, units="eV")
    with pytest.raises(
        ValidationError, match=re.escape(f"'energy' is declared {message}")
    ):
        _with(energy)


@pytest.mark.parametrize("name", ["forces", "stress", "virials"])
def test_an_observable_filling_a_derivatives_field_is_refused(name):
    """With the energy declared the catalogue already refuses ``forces``;
    without it, the model config does."""
    spec = ObservableSpec(name=name, irreps="1o", per_atom=True, units="eV/A")
    with pytest.raises(ValidationError, match=f"'{name}' field"):
        _with(spec)


@pytest.mark.parametrize("irreps", ["1o", "1x1o"])
def test_a_structure_dipole_is_accepted_however_it_is_spelled(irreps):
    _with(ObservableSpec(name="dipole", irreps=irreps, per_atom=False, units="e*A"))


def test_a_model_declaring_no_observable_is_refused():
    with pytest.raises(ValidationError, match="declares no observable"):
        ModelConfig(observables=ObservableCatalogue(observables=()))


def test_the_last_layer_alone_is_refused_for_a_one_layer_model():
    ModelConfig(readout=ReadoutConfig(layers="last"))
    with pytest.raises(ValidationError, match="nothing else to leave out"):
        ModelConfig(layers=(LayerConfig(),), readout=ReadoutConfig(layers="last"))


# ---------------------------------------------------------------------------
# The last layer and the reporting of observables
# ---------------------------------------------------------------------------

_ENERGY = {"name": "energy", "irreps": "0e", "per_atom": False, "units": "eV"}
_DIPOLE = {"name": "dipole", "irreps": "1o", "per_atom": False, "units": "e*A"}
_CHARGES = {"name": "charges", "irreps": "0e", "per_atom": True, "units": "e"}
_ALPHA = {"name": "polarizability", "irreps": "0e+2e", "per_atom": False, "units": "1"}
_TOTAL_IN = {"name": "total_charge", "irreps": "0e", "per_atom": False, "units": "e"}


def _document(observables, inputs=(), **settings):
    """A model document, each setting in the section that holds it."""
    outputs = {k: v for k, v in settings.items() if k in OutputsConfig.model_fields}
    readout = {k: v for k, v in settings.items() if k not in outputs}
    return {
        "observables": {"inputs": list(inputs), "observables": observables},
        "readout": readout,
        "outputs": outputs,
    }


@pytest.mark.parametrize(
    ("observables", "last"),
    [
        ([_ENERGY], "1x0e"),
        ([_DIPOLE], "1x1o"),
        ([_ENERGY, _DIPOLE], "1x0e+1x1o"),
        ([_DIPOLE, _ENERGY], "1x0e+1x1o"),
        ([_ALPHA], "1x0e+1x2e"),
        ([_CHARGES, _DIPOLE, _ALPHA], "1x0e+1x1o+1x2e"),
    ],
)
def test_the_last_layer_returns_the_irreps_the_observables_have(observables, last):
    """In the order of the node features, whatever the order declared."""
    config = ModelConfig.model_validate({"max_L": 2, **_document(observables)})
    assert config.last_layer_irreps == last


def test_the_default_model_ends_in_scalars():
    assert ModelConfig().last_layer_irreps == "1x0e"


def test_an_observable_beyond_max_L_is_refused_with_the_max_L_it_needs():
    with pytest.raises(ValidationError) as refused:
        ModelConfig.model_validate({"max_L": 1, **_document([_DIPOLE, _ALPHA])})
    message = str(refused.value)
    assert "'polarizability' declares '0e+2e'" in message
    assert "max_L=1" in message
    assert "needs max_L=2 or higher" in message


@pytest.mark.parametrize(
    ("observables", "settings", "message"),
    [
        (
            [_DIPOLE],
            {"mlp_irreps": "16x0e+16x1o", "layers": "last"},
            "readout.layers='last' reads only the last layer, which has no scalars",
        ),
        (
            [_DIPOLE],
            {"mlp_irreps": "16x0e", "layers": "all_gated"},
            "mlp_irreps='16x0e' lacks ['1o']",
        ),
        (
            [_CHARGES, _DIPOLE],
            {"mlp_irreps": "16x0e", "layers": "last"},
            "mlp_irreps='16x0e' lacks ['1o']",
        ),
    ],
    ids=["no-scalars-for-the-gate", "all-gated", "last"],
)
def test_an_irrep_the_gated_layers_cannot_give_is_refused(
    observables, settings, message
):
    """A dipole that no layer read out gives would be exactly zero."""
    with pytest.raises(ValidationError, match=re.escape(message)):
        ModelConfig.model_validate({"max_L": 1, **_document(observables, **settings)})


def test_an_irrep_a_linear_layer_reads_or_the_middle_keeps_is_accepted():
    """The gate needs scalars beside the dipole in the last layer."""
    ModelConfig.model_validate({"max_L": 1, **_document([_DIPOLE], mlp_irreps="16x0e")})
    ModelConfig.model_validate(
        {
            "max_L": 1,
            **_document([_ENERGY, _DIPOLE], mlp_irreps="16x0e+16x1o", layers="last"),
        }
    )


def test_each_layer_returns_every_irrep_of_max_L_and_the_last_what_is_read():
    config = ModelConfig.model_validate({"max_L": 2, **_document([_DIPOLE])})
    assert config.layer_irreps == ("1x0e+1x1o+1x2e", "1x1o")


def test_an_observable_of_a_parity_no_node_feature_has_is_refused():
    axial = {"name": "moment", "irreps": "1e", "per_atom": True, "units": "1"}
    with pytest.raises(ValidationError) as refused:
        ModelConfig.model_validate({"max_L": 3, **_document([axial])})
    message = str(refused.value)
    assert "'moment' declares '1e'" in message
    assert "no max_L gives it" in message


@pytest.mark.parametrize(
    ("document", "message"),
    [
        (
            _document([_DIPOLE], groups=[["dipole", "spin"]]),
            "'spin' is not a declared observable",
        ),
        (
            _document([_CHARGES], dipole_charges="input"),
            "'dipole' is not a declared observable",
        ),
        (
            _document([_DIPOLE | {"per_atom": True}], dipole_charges="input"),
            "is not declared '1o' per structure",
        ),
        (
            _document([_DIPOLE], dipole_charges="input"),
            "'charges' is not a declared input",
        ),
        (
            _document([_DIPOLE], dipole_charges="predicted"),
            "'charges' is not a declared observable",
        ),
        (
            _document(
                [_DIPOLE, _CHARGES | {"irreps": "1o"}], dipole_charges="predicted"
            ),
            "is not declared '0e' per atom",
        ),
        (
            _document([_DIPOLE, _CHARGES], dipole_charges="predicted"),
            "'total_charge' is not a declared input",
        ),
        (
            _document(
                [_ENERGY],
                atomic_contributions={"energy": "site_energies"},
            ),
            "node_energies already",
        ),
        (_document([_DIPOLE], symmetric_matrices=["dipole"]), "'0e+2e' per structure"),
        (
            _document([_CHARGES], atomic_contributions={"charges": "atomic_charges"}),
            "'charges', which is not declared per structure",
        ),
    ],
)
def test_the_readout_and_outputs_name_what_the_model_declares(document, message):
    with pytest.raises(ValidationError, match=re.escape(message)):
        ModelConfig.model_validate(document)


def test_the_dielectric_readout_is_a_configuration():
    config = ModelConfig.model_validate(
        {
            "max_L": 2,
            **_document(
                [_CHARGES, _DIPOLE, _ALPHA],
                [_TOTAL_IN],
                mlp_irreps="4x0e+4x1o+4x2e",
                groups=[["charges", "polarizability", "dipole"]],
                dipole_charges="predicted",
                symmetric_matrices=["polarizability"],
                atomic_contributions={"dipole": "atomic_dipoles"},
            ),
        }
    )
    assert ModelConfig.model_validate(config.model_dump(mode="json")) == config


@pytest.mark.parametrize(
    ("readout", "message"),
    [
        ({"groups": [["dipole"]]}, "two members at least"),
        ({"groups": [["dipole", "charges"], ["charges", "x"]]}, "more than one"),
        ({"groups": [["dipole", "dipole"]]}, "names ['dipole'] twice"),
    ],
)
def test_a_readout_that_contradicts_itself_is_refused(readout, message):
    with pytest.raises(ValidationError, match=re.escape(message)):
        ReadoutConfig.model_validate(readout)


def test_a_matrix_named_twice_is_refused():
    with pytest.raises(
        ValidationError,
        match=re.escape("symmetric_matrices names ['polarizability'] twice"),
    ):
        OutputsConfig(symmetric_matrices=("polarizability", "polarizability"))


def test_an_irreps_spelled_with_its_multiplicity_is_the_same_irreps():
    ModelConfig.model_validate(
        _document(
            [_DIPOLE | {"irreps": "1x1o", "units": "Debye"}],
            [_CHARGES],
            dipole_charges="input",
        )
    )


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("a.b", "is not usable"),
        ("", "is not usable"),
        ("d_dipole_d_positions", "spelled like a generated derivative"),
    ],
)
def test_a_contribution_is_reported_under_a_usable_name(name, message):
    with pytest.raises(ValidationError, match=message):
        OutputsConfig(atomic_contributions={"dipole": name})


def _charged_dipole(mode, units):
    inputs = [_CHARGES] if mode == "input" else [_TOTAL_IN]
    observables = [_DIPOLE | {"units": units}]
    if mode == "predicted":
        observables.append(_CHARGES)
    return _document(observables, inputs, dipole_charges=mode)


@pytest.mark.parametrize("mode", ["input", "predicted"])
@pytest.mark.parametrize("units", ["e*A", "Debye"])
def test_either_charge_source_adds_its_part_in_a_known_dipole_unit(mode, units):
    ModelConfig.model_validate(_charged_dipole(mode, units))


@pytest.mark.parametrize("mode", ["input", "predicted"])
def test_a_dipole_unit_without_a_factor_from_e_angstrom_is_refused(mode):
    with pytest.raises(ValidationError, match=re.escape("'a.u.' is not a dipole unit")):
        ModelConfig.model_validate(_charged_dipole(mode, "a.u."))


def test_a_dipole_without_a_charge_part_may_be_in_any_unit():
    ModelConfig.model_validate(_document([_DIPOLE | {"units": "a.u."}]))


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("interaction_energy", "would both be reported as 'interaction_energy'"),
        ("node_energies", "fill the output's 'node_energies' field"),
        ("dipole", "fill the output's 'dipole' field"),
        ("stress", "holds the energy's against 'strain' with sign 1"),
    ],
)
def test_a_derivative_named_like_another_reported_value_is_refused(name, message):
    charge = {
        "name": "q",
        "irreps": "0e",
        "per_atom": False,
        "units": "e",
        "derivatives": [{"wrt": "positions", "name": name, "sign": 1}],
    }
    positions = {"name": "positions", "irreps": "1o", "per_atom": True, "units": "A"}
    with pytest.raises(ValidationError, match=re.escape(message)):
        ModelConfig.model_validate(_document([_ENERGY, charge], [positions]))


@pytest.mark.parametrize(
    ("wrt", "name", "sign"),
    [("positions", "stress", 1), ("strain", "forces", -1), ("positions", "forces", 1)],
)
def test_an_energy_derivative_fills_a_field_only_as_that_field_is_defined(
    wrt, name, sign
):
    energy = {
        "name": "energy",
        "irreps": "0e",
        "per_atom": False,
        "units": "eV",
        "derivatives": [
            {"wrt": wrt, "name": name, "sign": sign}
            | ({"per_volume": False} if wrt == "strain" else {})
        ],
    }
    inputs = [
        {"name": "positions", "irreps": "1o", "per_atom": True, "units": "A"},
        {"name": "strain", "irreps": "0e+2e", "per_atom": False, "units": "1"},
    ]
    with pytest.raises(ValidationError, match=f"fills the output's '{name}' field"):
        ModelConfig.model_validate(_document([energy], inputs))


def test_a_derivative_named_energy_is_refused_without_an_energy():
    charge = {
        "name": "q",
        "irreps": "0e",
        "per_atom": False,
        "units": "e",
        "derivatives": [{"wrt": "positions", "name": "energy", "sign": 1}],
    }
    positions = {"name": "positions", "irreps": "1o", "per_atom": True, "units": "A"}
    with pytest.raises(
        ValidationError, match=re.escape("fill the output's 'total_energy' field")
    ):
        ModelConfig.model_validate(_document([charge], [positions]))


@pytest.mark.parametrize(("name", "sign"), [("stress", 1), ("virials", -1)])
def test_the_stress_is_per_volume_and_the_virials_are_not(name, sign):
    def validate(per_volume):
        derivative = {
            "wrt": "strain",
            "name": name,
            "sign": sign,
            "per_volume": per_volume,
        }
        energy = {
            "name": "energy",
            "irreps": "0e",
            "per_atom": False,
            "units": "eV",
            "derivatives": [derivative],
        }
        strain = {"name": "strain", "irreps": "0e+2e", "per_atom": False, "units": "1"}
        ModelConfig.model_validate(_document([energy], [strain]))

    validate(per_volume=name == "stress")
    with pytest.raises(ValidationError, match=f"fills the output's '{name}' field"):
        validate(per_volume=name != "stress")


def test_the_energys_virials_are_its_negative_strain_derivative():
    energy = {
        "name": "energy",
        "irreps": "0e",
        "per_atom": False,
        "units": "eV",
        "derivatives": [
            {"wrt": "strain", "name": "virials", "sign": -1, "per_volume": False}
        ],
    }
    strain = {"name": "strain", "irreps": "0e+2e", "per_atom": False, "units": "1"}
    ModelConfig.model_validate(_document([energy], [strain]))


def test_a_contribution_named_like_a_derivative_is_refused():
    dipole = _DIPOLE | {
        "derivatives": [{"wrt": "positions", "name": "atomic_dipoles", "sign": 1}]
    }
    with pytest.raises(ValidationError, match="would both be reported"):
        ModelConfig.model_validate(
            _document(
                [dipole],
                [{"name": "positions", "irreps": "1o", "per_atom": True, "units": "A"}],
                atomic_contributions={"dipole": "atomic_dipoles"},
            )
        )


def test_a_middle_irrep_no_observable_has_is_refused():
    """A gated readout keeps the middle's irreps its output has, so a vector
    in the middle of an energy model would be dropped without a word."""
    with pytest.raises(ValidationError, match=re.escape("has ['8x1o']")):
        ModelConfig.model_validate(_document([_ENERGY], mlp_irreps="8x0e+8x1o"))
    ModelConfig.model_validate(_document([_DIPOLE], mlp_irreps="8x0e+8x1o"))


# ---------------------------------------------------------------------------
# Embedding features
# ---------------------------------------------------------------------------

_TEMPERATURE_IN = {"name": "elec_temp", "irreps": "0e", "per_atom": False, "units": "1"}
_SPIN_IN = {"name": "total_spin", "irreps": "0e", "per_atom": False, "units": "1"}
_TEMPERATURE = {"kind": "continuous", "name": "elec_temp", "embedding_dim": 4}


def _input(name, irreps="0e", per_atom=False, absent_value=None):
    return {
        "name": name,
        "irreps": irreps,
        "per_atom": per_atom,
        "units": "1",
        "absent_value": absent_value,
    }


def _featured(inputs, features, **settings):
    """An energy model declaring ``inputs`` and embedding ``features``."""
    return _document([_ENERGY], inputs, **settings) | {"embedding_features": features}


def test_a_feature_kind_picks_its_section_with_its_defaults():
    config = ModelConfig.model_validate(
        _featured(
            [_SPIN_IN, _input("quant", per_atom=True)],
            [
                {
                    "kind": "categorical",
                    "name": "total_spin",
                    "num_classes": 100,
                    "embedding_dim": 32,
                },
                {"kind": "continuous", "name": "quant", "embedding_dim": 32},
            ],
        )
    )
    spin, quant = config.embedding_features
    assert spin == CategoricalFeatureConfig(
        name="total_spin", num_classes=100, embedding_dim=32, offset=0
    )
    assert quant == ContinuousFeatureConfig(name="quant", embedding_dim=32, bias=True)
    assert ModelConfig.model_validate(config.model_dump(mode="json")) == config


@pytest.mark.parametrize(
    "declared",
    [_input("fermi_level"), _input("charges", per_atom=True)],
    ids=lambda declared: declared["name"],
)
def test_a_declared_scalar_input_can_be_embedded(declared):
    """Its level is the input's."""
    feature = {"kind": "continuous", "name": declared["name"], "embedding_dim": 4}
    ModelConfig.model_validate(_featured([declared], [feature]))


@pytest.mark.parametrize(
    ("inputs", "features", "message"),
    [
        ([], [_TEMPERATURE], "'elec_temp' is not declared in observables.inputs"),
        (
            [_TEMPERATURE_IN],
            [_TEMPERATURE | {"name": "forces"}],
            "The declared inputs that can be embedded are ['elec_temp']",
        ),
        ([_TEMPERATURE_IN], [_TEMPERATURE] * 2, "declared more than once"),
        ([], [{"kind": "ordinal", "name": "x", "embedding_dim": 4}], "ordinal"),
        ([], [{"kind": "categorical", "name": "x", "embedding_dim": 4}], "num_classes"),
        *(
            (
                [_input("field", irreps)],
                [feature],
                f"embeds one scalar, and the input is declared {irreps!r}",
            )
            for irreps in ("1o", "1e", "3x0e", "0e+2e", "0o")
            for feature in (
                {"kind": "continuous", "name": "field", "embedding_dim": 4},
                {
                    "kind": "categorical",
                    "name": "field",
                    "num_classes": 2,
                    "embedding_dim": 4,
                },
            )
        ),
    ],
)
def test_a_feature_the_model_cannot_embed_is_refused(inputs, features, message):
    with pytest.raises(ValidationError, match=re.escape(message)):
        ModelConfig.model_validate(_featured(inputs, features))


@pytest.mark.parametrize(
    ("declared", "message"),
    [
        (_input("batch"), "named like a key of the graph core"),
        (_input("cell", "0e+1e+2e"), "named like a key of the graph core"),
        (_input("shifts", "1o"), "named like a key of the graph core"),
        (_input("positions", "1e", per_atom=True), "Declare it as the default"),
        (_input("positions", "1o"), "Declare it as the default"),
        (_input("strain", "0e+2e", absent_value=0.0), "Declare it as the default"),
        (_input("energy_weight"), "ends like a presence flag or a loss weight"),
        (_input("x_present"), "ends like a presence flag or a loss weight"),
        (_input("weight"), "named like a field of a structure"),
        (_input("config_type"), "named like a field of a structure"),
        (_input("elec_temp", per_atom=True), "the data stores it as ('n_graphs',)"),
        (_input("total_charge", per_atom=True), "the data stores it as ('n_graphs',)"),
        (_input("elec_temp", "1o"), "which span 3 components"),
    ],
    ids=lambda case: case["name"] if isinstance(case, dict) else "",
)
def test_a_declared_input_no_batch_can_carry_is_refused(declared, message):
    """Embedded or not, at configuration time."""
    with pytest.raises(ValidationError, match=re.escape(message)):
        ModelConfig.model_validate(_document([_ENERGY], [declared]))
    feature = {"kind": "continuous", "name": declared["name"], "embedding_dim": 4}
    with pytest.raises(ValidationError, match=re.escape(message)):
        ModelConfig.model_validate(_featured([declared], [feature]))


@pytest.mark.parametrize("irreps", ["1o", "1x1o"])
def test_the_positions_are_declared_in_any_spelling_and_units(irreps):
    ModelConfig.model_validate(
        _document([_ENERGY], [_input("positions", irreps, per_atom=True)])
    )


def test_a_label_no_derivative_passes_through_is_refused():
    """A table row has no derivative against the label that picked it."""
    charge_response = {
        **_ENERGY,
        "derivatives": [{"wrt": "total_charge", "name": "charge_response", "sign": 1}],
    }
    charge = {
        "kind": "categorical",
        "name": "total_charge",
        "num_classes": 5,
        "offset": 2,
        "embedding_dim": 4,
    }
    document = _document([charge_response], [_input("total_charge")])
    with pytest.raises(ValidationError, match="'total_charge' is a label"):
        ModelConfig.model_validate(document | {"embedding_features": [charge]})
    continuous = {"kind": "continuous", "name": "total_charge", "embedding_dim": 4}
    ModelConfig.model_validate(document | {"embedding_features": [continuous]})
    with pytest.raises(ValidationError, match="which the model does not read"):
        ModelConfig.model_validate(document)


@pytest.mark.parametrize("name", ["positions", "batch"])
def test_a_feature_named_like_a_graph_field_is_refused(name):
    feature = {"kind": "continuous", "name": name, "embedding_dim": 4}
    with pytest.raises(ValidationError, match="which cannot be embedded"):
        ModelConfig.model_validate(_featured([], [feature]))


def test_an_embedding_readout_reads_out_the_energy_of_embedding_features():
    ModelConfig.model_validate(
        _featured([_TEMPERATURE_IN], [_TEMPERATURE], from_embedding=True)
    )
    with pytest.raises(ValidationError, match="'energy' is not a declared observable"):
        ModelConfig.model_validate(
            _document([_DIPOLE], [_TEMPERATURE_IN], from_embedding=True)
            | {"embedding_features": [_TEMPERATURE]}
        )
    with pytest.raises(
        ValidationError, match="without an embedding feature is the element"
    ):
        ModelConfig.model_validate({"readout": {"from_embedding": True}})


def _label(name, num_classes, offset):
    return {
        "kind": "categorical",
        "name": name,
        "num_classes": num_classes,
        "offset": offset,
        "embedding_dim": 4,
    }


@pytest.mark.parametrize(
    ("absent", "num_classes", "offset", "message"),
    [
        (None, 2, -1, "holds the classes 1 to 2, and padding writes 0"),
        (None, 2, 2, "holds the classes -2 to -1, and padding writes 0"),
        (0.0, 5, -1, "carries the input's absent value 0, which"),
        (1.0, 2, -2, "carries the input's absent value 1, which"),
        (0.5, 2, 0, "carries the input's absent value 0.5, which"),
    ],
)
def test_a_table_without_a_row_for_the_absent_value_is_refused(
    absent, num_classes, offset, message
):
    """Padding, and a structure without the value, write a value the table
    must hold, or the model fails on a padded batch."""
    document = _featured(
        [_input("site_label", per_atom=True, absent_value=absent)],
        [_label("site_label", num_classes, offset)],
    )
    with pytest.raises(ValidationError, match=re.escape(message)):
        ModelConfig.model_validate(document)


def test_a_total_spin_table_may_start_at_the_closed_shell():
    """A total spin absent as 1 lets its table start at 1."""
    config = ModelConfig.model_validate(
        _featured(
            [_input("total_spin", absent_value=1.0)], [_label("total_spin", 2, -1)]
        )
    )
    assert config.input_classes() == {"total_spin": (1, 3)}


def test_the_standardized_inputs_are_the_continuous_ones_scaled_by_their_moments():
    def continuous(name, normalization):
        return {
            "kind": "continuous",
            "name": name,
            "embedding_dim": 4,
            "normalization": normalization,
        }

    config = ModelConfig.model_validate(
        _featured(
            [_input("total_spin", absent_value=1.0), _input("hot"), _input("raw")],
            [
                _label("total_spin", 2, -1),
                continuous("hot", "standard"),
                continuous("raw", "none"),
            ],
        )
    )
    assert config.standardized_inputs() == ("hot",)


def test_a_continuous_feature_is_standardized_unless_it_says_none():
    assert ContinuousFeatureConfig(name="elec_temp", embedding_dim=4).normalization == (
        "standard"
    )
    with pytest.raises(ValidationError, match="normalization"):
        ContinuousFeatureConfig.model_validate(
            {"name": "elec_temp", "embedding_dim": 4, "normalization": "minmax"}
        )


def test_a_model_has_no_pair_repulsion_unless_it_names_one():
    assert ModelConfig(r_max=5.0).pair_repulsion == NoPairRepulsionConfig()


@pytest.mark.parametrize("scaled", [False, True])
def test_the_zbl_repulsion_round_trips_with_where_it_is_added(scaled):
    config = ModelConfig(r_max=5.0, pair_repulsion={"kind": "zbl", "scaled": scaled})
    assert config.pair_repulsion == ZBLPairRepulsionConfig(scaled=scaled)
    assert ModelConfig.model_validate(config.model_dump(mode="json")) == config


def test_a_pair_repulsion_of_an_unknown_kind_is_refused():
    with pytest.raises(ValidationError, match="pair_repulsion"):
        ModelConfig(r_max=5.0, pair_repulsion={"kind": "lennard_jones"})


def test_a_pair_repulsion_needs_a_declared_energy():
    dipole = ObservableSpec(name="dipole", irreps="1o", per_atom=False, units="e*A")
    with pytest.raises(ValidationError, match=r"pair_repulsion: .*energy"):
        ModelConfig(
            r_max=5.0,
            max_L=1,
            observables=ObservableCatalogue(observables=(dipole,)),
            pair_repulsion={"kind": "zbl"},
        )


@pytest.mark.parametrize(
    ("radial_basis", "option"),
    [
        (BesselBasisConfig(num_basis=6, trainable=True), "trainable"),
        (GaussianBasisConfig(num_basis=6, trainable=True), "trainable"),
        (ChebyshevBasisConfig(num_basis=6, include_constant=True), "include_constant"),
    ],
    ids=lambda value: getattr(value, "kind", value),
)
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_every_radial_basis_gives_its_kernel_spec(radial_basis, option, precision):
    spec = radial_basis.kernel_spec(cutoff=4.5, cutoff_order=4, precision=precision)
    assert type(spec).__name__.lower() == f"{radial_basis.kind}basisspec"
    assert (spec.cutoff, spec.cutoff_order) == (4.5, 4)
    assert spec.num_basis == 6
    assert getattr(spec, option) is True
    assert spec.precision == precision
