"""The training config's root: its sections, and the rules across them."""

import pytest
from mace_core.config import (
    CheckpointWeights,
    DataConfig,
    E0sAverage,
    E0sTable,
    ModelConfig,
    RandomWeights,
    TrainingConfig,
    ValidationFile,
    ValidationFraction,
)
from pydantic import ValidationError

#: The default catalogue's positions, which a test catalogue extends.
POSITIONS = {"name": "pos", "irreps": "1o", "per_atom": True, "units": "Å"}

ENERGY = {
    "name": "energy",
    "irreps": "0e",
    "per_atom": False,
    "units": "eV",
    "derivatives": [{"wrt": "pos", "name": "forces", "sign": -1}],
}


def _document(**sections):
    document = {
        "data": {
            "heads": {"water": {"train_file": "a.xyz", "e0s": {"kind": "average"}}}
        },
        "loss": {"weights": {"energy": 1.0, "forces": 10.0}},
        "runtime": {"work_dir": "run"},
    }
    document.update(sections)
    return document


def _heads(*names):
    return {
        name: {"train_file": f"{name}.xyz", "e0s": {"kind": "average"}}
        for name in names
    }


def _catalogue(*observables, inputs=()):
    return {"inputs": [POSITIONS, *inputs], "observables": list(observables)}


# ---------------------------------------------------------------------------
# The heads
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("names", [("water",), ("pbe", "mp2", "ccsd")])
def test_the_heads_are_declared_once_under_data_in_their_order(names):
    config = TrainingConfig.from_dict(_document(data={"heads": _heads(*names)}))
    assert list(config.model.scale_shift) == list(names)


@pytest.mark.parametrize("as_object", [False, True], ids=["mapping", "object"])
def test_heads_written_in_both_sections_follow_the_data_order(as_object):
    """No saved state depends on the order yet, so a permutation is put in
    the data order rather than refused."""
    scale_shift = {"mp2": {}, "pbe": {}}
    model = (
        ModelConfig(scale_shift=scale_shift)
        if as_object
        else {"scale_shift": scale_shift}
    )
    config = TrainingConfig.from_dict(
        _document(data={"heads": _heads("pbe", "mp2")}, model=model)
    )
    assert list(config.model.scale_shift) == ["pbe", "mp2"]


@pytest.mark.parametrize(
    "scale_shift", [{"vacuum": {}}, {"pbe": {}}, {"pbe": {}, "mp2": {}, "x": {}}]
)
def test_heads_written_in_both_sections_name_the_same_heads(scale_shift):
    document = _document(
        data={"heads": _heads("pbe", "mp2")}, model={"scale_shift": scale_shift}
    )
    with pytest.raises(ValidationError, match=r"Declare the heads under data\.heads"):
        TrainingConfig.from_dict(document)


def test_sections_given_as_objects_take_the_data_heads():
    document = _document(data={"heads": _heads("pbe", "mp2")})
    config = TrainingConfig(
        model=ModelConfig(num_channels=8),
        data=DataConfig.model_validate(document["data"]),
        loss=document["loss"],
        runtime=document["runtime"],
    )
    assert list(config.model.scale_shift) == ["pbe", "mp2"]
    assert config.model.num_channels == 8


# ---------------------------------------------------------------------------
# What the loss trains
# ---------------------------------------------------------------------------


def test_a_loss_weight_names_a_quantity_the_catalogue_declares():
    document = _document(loss={"weights": {"energy": 1.0, "dipole": 1.0}})
    with pytest.raises(
        ValidationError,
        match=r"names \['dipole'\], which the observable catalogue does not "
        r"declare; it declares \['energy', 'forces', 'stress'\]",
    ):
        TrainingConfig.from_dict(document)


def test_a_weight_on_a_derivative_against_an_input_the_engine_skips_is_refused():
    """The default catalogue declares the stress, which the engine does not
    differentiate yet, so the refusal comes before any data is read."""
    document = _document(loss={"weights": {"energy": 1.0, "stress": 1.0}})
    with pytest.raises(
        ValidationError,
        match=r"loss\.weights\.stress trains a derivative the engine cannot compute: "
        r"'stress' is the derivative of 'energy' with respect to 'strain', and the "
        r"derivative engine differentiates only with respect to \['pos'\] so far\. "
        r"Drop the weight\.",
    ):
        TrainingConfig.from_dict(document)


def test_a_weight_on_the_derivative_of_a_quantity_that_is_not_a_scalar_is_refused():
    moment = {
        "name": "moment",
        "irreps": "1o",
        "per_atom": False,
        "units": "1",
        "derivatives": [{"wrt": "pos"}],
    }
    model = {"observables": _catalogue(ENERGY, moment)}
    derivatives = ModelConfig.model_validate(model).observables.requested_derivatives()
    name = next(d.name for d in derivatives if d.of == "moment")
    document = _document(model=model, loss={"weights": {"energy": 1.0, name: 1.0}})
    with pytest.raises(ValidationError, match="not a single scalar"):
        TrainingConfig.from_dict(document)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("loss", {"weights": {"energy": float("inf")}}),
        ("loss", {"weights": {"energy": "inf"}}),
        ("loss", {"weights": {"energy": float("nan")}}),
        ("loss", {"weights": {"energy": 0.0}}),
        ("optimizer", {"learning_rate": float("inf")}),
        ("optimizer", {"learning_rate": "inf"}),
        ("optimizer", {"learning_rate": 0.0}),
    ],
)
def test_a_weight_or_learning_rate_that_trains_no_usable_model_is_refused(field, value):
    with pytest.raises(ValidationError, match=field):
        TrainingConfig.from_dict(_document(**{field: value}))


def test_a_model_without_an_energy_is_refused():
    dipole = {"name": "dipole", "irreps": "1o", "per_atom": False, "units": "e*Å"}
    document = _document(
        model={"observables": _catalogue(dipole)}, loss={"weights": {"dipole": 1.0}}
    )
    with pytest.raises(ValidationError, match=r"declares no 'energy'"):
        TrainingConfig.from_dict(document)


MY_TEMP = {"name": "my_temp", "irreps": "0e", "per_atom": False, "units": "K"}
MY_PROP = {"name": "my_prop", "irreps": "0e", "per_atom": False, "units": "1"}


@pytest.mark.parametrize(
    ("model", "weights", "message"),
    [
        (
            {"observables": _catalogue(ENERGY, inputs=[MY_TEMP])},
            {"energy": 1.0},
            r"declares the inputs \['my_temp'\], which the data stage does not read: "
            r"it reads the quantities forces \(file key REF_forces\), .*elec_temp "
            r"\(file key elec_temp\) only",
        ),
        (
            {"observables": _catalogue(ENERGY, MY_PROP)},
            {"energy": 1.0, "my_prop": 1.0},
            r"loss\.weights trains \['my_prop'\], which the data stage does not read",
        ),
    ],
    ids=["input", "observable"],
)
def test_a_name_the_data_stage_reads_under_no_default_key_is_refused(
    model, weights, message
):
    document = _document(model=model, loss={"weights": weights})
    with pytest.raises(ValidationError, match=message):
        TrainingConfig.from_dict(document)


# ---------------------------------------------------------------------------
# The other sections
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("precision", ["float16", "bfloat16"])
def test_a_precision_no_model_computes_in_is_refused(precision):
    document = _document(runtime={"work_dir": "run", "precision": precision})
    with pytest.raises(ValidationError, match=r"runtime\.precision"):
        TrainingConfig.from_dict(document)


def test_a_negative_seed_is_refused():
    document = _document(runtime={"work_dir": "run", "seed": -1})
    with pytest.raises(ValidationError, match=r"runtime\.seed"):
        TrainingConfig.from_dict(document)


def test_validation_is_a_fraction_of_the_training_file_by_default():
    config = TrainingConfig.from_dict(_document())
    assert config.data.heads["water"].validation == ValidationFraction(fraction=0.1)


def test_validation_from_a_file_is_parsed_by_its_kind():
    head = {
        "train_file": "a.xyz",
        "validation": {"kind": "file", "path": "b.xyz"},
        "e0s": {"kind": "average"},
    }
    config = TrainingConfig.from_dict(_document(data={"heads": {"water": head}}))
    assert config.data.heads["water"].validation == ValidationFile(path="b.xyz")


def test_the_isolated_atom_energies_are_a_table_or_a_fit():
    head = {"train_file": "a.xyz", "e0s": {"kind": "table", "values": {"1": -13.6}}}
    config = TrainingConfig.from_dict(_document(data={"heads": {"water": head}}))
    assert config.data.heads["water"].e0s == E0sTable(values={1: -13.6})
    head["e0s"] = {"kind": "average"}
    config = TrainingConfig.from_dict(_document(data={"heads": {"water": head}}))
    assert config.data.heads["water"].e0s == E0sAverage()
    head.pop("e0s")
    with pytest.raises(ValidationError, match="e0s"):
        TrainingConfig.from_dict(_document(data={"heads": {"water": head}}))


def test_the_weights_are_drawn_by_default_or_loaded_from_a_checkpoint():
    config = TrainingConfig.from_dict(_document())
    assert config.weights == RandomWeights()
    config = TrainingConfig.from_dict(
        _document(weights={"kind": "checkpoint", "path": "run/checkpoint.pt"})
    )
    assert config.weights == CheckpointWeights(path="run/checkpoint.pt")
    with pytest.raises(ValidationError, match=r"weights\.checkpoint\.path"):
        TrainingConfig.from_dict(_document(weights={"kind": "checkpoint"}))
    with pytest.raises(
        ValidationError, match="does not match any of the expected tags"
    ):
        TrainingConfig.from_dict(_document(weights={"kind": "foundation"}))


def test_the_resolved_config_is_a_fixed_point():
    config = TrainingConfig.from_dict(_document())
    resolved = config.to_resolved_dict()
    assert TrainingConfig.from_dict(resolved).to_resolved_dict() == resolved
    assert TrainingConfig.from_dict(config.to_user_dict()) == config


# ---------------------------------------------------------------------------
# Every observable is trained
# ---------------------------------------------------------------------------

DIPOLE = {"name": "dipole", "irreps": "1o", "per_atom": False, "units": "e*Å"}


def test_an_observable_weighted_through_its_derivative_alone_is_trained():
    config = TrainingConfig.from_dict(_document(loss={"weights": {"forces": 1.0}}))
    assert set(config.loss.weights) == {"forces"}


# ---------------------------------------------------------------------------
# A config built in Python loads back from its records
# ---------------------------------------------------------------------------
