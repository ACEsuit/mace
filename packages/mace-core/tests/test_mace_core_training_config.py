"""The training config's root: its sections, and the rules across them."""

from typing import get_args

import pytest
from mace_core.config import (
    AgnosticInteractionConfig,
    CheckpointModel,
    DataConfig,
    E0sAverage,
    E0sTable,
    LayerConfig,
    ModelConfig,
    NewModel,
    NonlinearInteractionConfig,
    TrainingConfig,
    ValidationFile,
    ValidationFraction,
    apply_overrides,
    head_key_specification,
    parse_overrides,
    read_config_file,
)
from mace_core.metadata import ConfigRecord, ModelMetadata, Provenance, TrainingSummary
from mace_core_demo import dump
from pydantic import BaseModel, ValidationError

#: The default catalogue's positions, which a test catalogue extends.
POSITIONS = {"name": "positions", "irreps": "1o", "per_atom": True, "units": "Å"}

ENERGY = {
    "name": "energy",
    "irreps": "0e",
    "per_atom": False,
    "units": "eV",
    "derivatives": [{"wrt": "positions", "name": "forces", "sign": -1}],
}

DIPOLE = {"name": "dipole", "irreps": "1o", "per_atom": False, "units": "e*Å"}


def _document(head=None, **sections):
    """A valid document with ``sections`` replaced, and the settings of
    ``head`` added to its one head. The run builds a new model that fits the
    isolated-atom energies of every head."""
    document = {
        "data": {"heads": {"water": {"train_file": "a.xyz", **(head or {})}}},
        "loss": {"weights": {"energy": 1.0, "forces": 10.0}},
        "runtime": {"work_dir": "run"},
    }
    document.update(sections)
    document.setdefault("initial_model", _new_model(*document["data"]["heads"]))
    return document


def _new_model(*names):
    return {"kind": "new", "e0s": {name: {"kind": "average"} for name in names}}


def _heads(*names):
    return {name: {"train_file": f"{name}.xyz"} for name in names}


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
        initial_model=document["initial_model"],
        loss=document["loss"],
        runtime=document["runtime"],
    )
    assert list(config.model.scale_shift) == ["pbe", "mp2"]
    assert config.model.num_channels == 8


def test_layers_built_in_code_keep_their_interactions():
    """No interaction names its `kind`, which the config's dumps write."""
    layers = (
        LayerConfig(interaction=AgnosticInteractionConfig(residual=False)),
        LayerConfig(interaction=NonlinearInteractionConfig()),
        LayerConfig(),
    )
    config = TrainingConfig.from_dict(_document(model=ModelConfig(layers=layers)))
    assert config.model.layers == layers
    assert list(config.model.scale_shift) == ["water"]
    assert TrainingConfig.from_dict(config.to_user_dict()) == config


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


def test_a_weight_on_the_derivative_of_a_quantity_that_is_not_a_scalar_is_refused():
    moment = {
        "name": "moment",
        "irreps": "1o",
        "per_atom": False,
        "units": "1",
        "derivatives": [{"wrt": "positions"}],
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
    ],
)
def test_a_loss_weight_that_trains_no_usable_model_is_refused(field, value):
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
            r"declares the inputs \['my_temp'\], which a training run does not "
            r"read: it reads the quantities \['charges', .*'virials'\] only",
        ),
        (
            {"observables": _catalogue(ENERGY, MY_PROP)},
            {"energy": 1.0, "my_prop": 1.0},
            r"loss\.weights trains \['my_prop'\], which a training run does not read",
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


def test_a_lowercase_log_level_is_refused():
    with pytest.raises(ValidationError, match=r"runtime\.log_level"):
        TrainingConfig.from_dict(
            _document(runtime={"work_dir": "run", "log_level": "debug"})
        )


@pytest.mark.parametrize(
    "optimizer",
    [
        {"learning_rate": float("inf")},
        {"learning_rate": "inf"},
        {"learning_rate": 0.0},
        {"betas": [1.0, 0.999]},
        {"betas": [0.9, -0.1]},
        {"betas": [float("nan"), 0.999]},
        {"betas": [0.9]},
    ],
)
def test_an_optimizer_setting_that_trains_no_usable_model_is_refused(optimizer):
    with pytest.raises(ValidationError, match="optimizer"):
        TrainingConfig.from_dict(_document(optimizer=optimizer))


def test_the_decay_rates_start_at_zero():
    config = TrainingConfig.from_dict(_document(optimizer={"betas": [0.0, 0.0]}))
    assert config.optimizer.betas == (0.0, 0.0)


def test_validation_is_a_fraction_of_the_training_file_by_default():
    config = TrainingConfig.from_dict(_document())
    assert config.data.heads["water"].validation == ValidationFraction(fraction=0.1)


def test_validation_from_a_file_is_parsed_by_its_kind():
    head = {
        "train_file": "a.xyz",
        "validation": {"kind": "file", "path": "b.xyz"},
    }
    config = TrainingConfig.from_dict(_document(data={"heads": {"water": head}}))
    assert config.data.heads["water"].validation == ValidationFile(path="b.xyz")


# ---------------------------------------------------------------------------
# The model a run starts from
# ---------------------------------------------------------------------------


def test_a_new_model_takes_its_isolated_atom_energies_from_a_table_or_a_fit():
    table = {"kind": "table", "values": {"1": -13.6}}
    config = TrainingConfig.from_dict(
        _document(
            data={"heads": _heads("pbe", "mp2")},
            initial_model={
                "kind": "new",
                "e0s": {"pbe": table, "mp2": {"kind": "average"}},
            },
        )
    )
    assert config.initial_model == NewModel(
        e0s={"pbe": E0sTable(values={1: -13.6}), "mp2": E0sAverage()}
    )


def test_a_run_says_which_model_it_starts_from():
    document = _document()
    del document["initial_model"]
    with pytest.raises(ValidationError, match=r"initial_model\n  Field required"):
        TrainingConfig.from_dict(document)
    with pytest.raises(
        ValidationError, match=r"initial_model\.new\.e0s\n  Field required"
    ):
        TrainingConfig.from_dict(_document(initial_model={"kind": "new"}))


@pytest.mark.parametrize(
    "names",
    [(), ("pbe",), ("pbe", "mp2", "ccsd"), ("pbe", "mp3")],
    ids=["none", "one missing", "one more", "another name"],
)
def test_a_new_model_has_energies_for_the_data_heads(names):
    document = _document(
        data={"heads": _heads("pbe", "mp2")}, initial_model=_new_model(*names)
    )
    with pytest.raises(
        ValidationError,
        match=r"initial_model\.e0s names the heads .* and data\.heads names "
        r"\['mp2', 'pbe'\]",
    ):
        TrainingConfig.from_dict(document)


def test_a_model_from_a_checkpoint_takes_no_isolated_atom_energies():
    checkpoint = {"kind": "checkpoint", "path": "run/checkpoint.pt"}
    config = TrainingConfig.from_dict(_document(initial_model=checkpoint))
    assert config.initial_model == CheckpointModel(path="run/checkpoint.pt")
    with pytest.raises(ValidationError, match=r"initial_model\.checkpoint\.path"):
        TrainingConfig.from_dict(_document(initial_model={"kind": "checkpoint"}))
    e0s = {"water": {"kind": "average"}}
    with pytest.raises(
        ValidationError,
        match=r"initial_model\.checkpoint\.e0s\n  Extra inputs are not permitted",
    ):
        TrainingConfig.from_dict(_document(initial_model={**checkpoint, "e0s": e0s}))


# ---------------------------------------------------------------------------
# How each head's files are read
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "file_key", "cause"),
    [
        ("energy_key", "dft_energy", "Did you mean 'energy'?"),
        ("temperature", "T", "no property named 'temperature'"),
        ("energy", "", "non-empty string"),
        ("charges", "numbers", "read as part of the structure"),
    ],
    ids=["suffixed", "no such property", "empty file key", "structure key"],
)
@pytest.mark.parametrize("where", ["run", "head"])
def test_a_file_key_names_a_property_of_the_key_table(where, name, file_key, cause):
    heads = _heads("pbe", "mp2")
    data = {"heads": heads}
    if where == "run":
        data["file_keys"] = {name: file_key}
        location = f"data.file_keys.{name}"
    else:
        heads["mp2"]["file_keys"] = {name: file_key}
        location = f"data.heads.mp2.file_keys.{name}"
    with pytest.raises(ValidationError) as excinfo:
        TrainingConfig.from_dict(_document(data=data))
    (error,) = excinfo.value.errors()
    assert ".".join(map(str, error["loc"])).startswith(location)
    assert cause in error["msg"]


def test_every_head_with_a_bad_file_key_is_reported():
    heads = _heads("pbe", "mp2")
    for name in heads:
        heads[name]["file_keys"] = {"temperature": "T"}
    with pytest.raises(ValidationError) as excinfo:
        TrainingConfig.from_dict(_document(data={"heads": heads}))
    assert sorted(error["loc"][2] for error in excinfo.value.errors()) == [
        "mp2",
        "pbe",
    ]


def test_a_head_file_key_takes_precedence_over_the_run_wide_one():
    heads = _heads("pbe", "mp2")
    heads["pbe"]["file_keys"] = {"energy": "pbe_energy"}
    data = {"heads": heads, "file_keys": {"energy": "E", "forces": "F"}}
    config = TrainingConfig.from_dict(_document(data=data))
    pbe = head_key_specification(config.data, "pbe")
    mp2 = head_key_specification(config.data, "mp2")
    assert (pbe.file_key("energy"), pbe.file_key("forces")) == ("pbe_energy", "F")
    assert (mp2.file_key("energy"), mp2.file_key("forces")) == ("E", "F")
    assert mp2.file_key("stress") == "REF_stress"


def test_two_properties_of_a_head_read_from_one_file_key_are_refused():
    """The run-wide key and the head's key are each fine alone."""
    heads = _heads("pbe", "mp2")
    heads["mp2"]["file_keys"] = {"stress": "S"}
    data = {"heads": heads, "file_keys": {"virials": "S"}}
    with pytest.raises(
        ValidationError,
        match=r"file keys of head 'mp2': .*\['stress', 'virials'\] are all read",
    ):
        TrainingConfig.from_dict(_document(data=data))


@pytest.mark.parametrize(
    "weights",
    [{"bulk": -1.0}, {"bulk": float("inf")}, {"bulk": float("nan")}, {"": 1.0}],
    ids=["negative", "infinite", "nan", "empty type"],
)
def test_a_config_type_weight_that_is_no_weight_is_refused(weights):
    document = _document(head={"read_options": {"config_type_weights": weights}})
    with pytest.raises(ValidationError, match=r"read_options\.config_type_weights"):
        TrainingConfig.from_dict(document)


# ---------------------------------------------------------------------------
# Every observable is trained
# ---------------------------------------------------------------------------


def test_an_observable_weighted_through_its_derivative_alone_is_trained():
    config = TrainingConfig.from_dict(_document(loss={"weights": {"forces": 1.0}}))
    assert set(config.loss.weights) == {"forces"}


# ---------------------------------------------------------------------------
# Files, the command line and the model metadata
# ---------------------------------------------------------------------------

#: A model with an input of each embedding kind.
EMBEDDED_MODEL = {
    "observables": _catalogue(
        ENERGY,
        inputs=[
            {"name": "total_charge", "irreps": "0e", "per_atom": False, "units": "e"},
            {"name": "elec_temp", "irreps": "0e", "per_atom": False, "units": "K"},
        ],
    ),
    "embedding_features": [
        {
            "kind": "categorical",
            "name": "total_charge",
            "num_classes": 3,
            "offset": 1,
            "embedding_dim": 4,
        },
        {"kind": "continuous", "name": "elec_temp", "embedding_dim": 4},
    ],
    "radial_basis": {"kind": "gaussian", "num_basis": 6},
    "distance_transform": {"kind": "agnesi"},
}

#: Every variant of every union, and every optional section, set in one of
#: them; the other fields at their defaults or set. The variants are covered
#: by their sum, not their product.
FIXED_POINT_DOCUMENTS = {
    "defaults": _document(),
    "second variants": {
        "model": EMBEDDED_MODEL,
        "data": {
            "heads": {
                "water": {
                    "train_file": "a.xyz",
                    "validation": {"kind": "file", "path": "b.xyz"},
                    "file_keys": {"energy": "water_energy"},
                    "read_options": {
                        "config_type_weights": {"bulk": 2.0, "slab": 0.0},
                        "keep_isolated_atoms": True,
                    },
                }
            },
            "neighbor_list": {"kind": "searched", "backend": "all_pairs"},
            "file_keys": {"forces": "dft_forces"},
        },
        "loss": {"weights": {"energy": 1.0, "forces": 2.0}},
        "optimizer": {"learning_rate": 0.005, "betas": [0.8, 0.99], "amsgrad": False},
        "loop": {"max_num_epochs": 7},
        "runtime": {"work_dir": "run", "log_level": "DEBUG"},
        "initial_model": {"kind": "checkpoint", "path": "run/checkpoint.pt"},
    },
    "third variants": _document(
        initial_model={
            "kind": "new",
            "e0s": {"water": {"kind": "table", "values": {"1": -13.6, "8": -2041.3}}},
        },
        model={
            "observables": _catalogue(ENERGY, DIPOLE),
            "radial_basis": {"kind": "chebyshev", "include_constant": True},
            "distance_transform": {"kind": "soft"},
            "layers": [{"interaction": {"kind": "nonlinear"}}, {}],
            "pair_repulsion": {"kind": "zbl"},
        },
        loss={"weights": {"energy": 1.0, "dipole": 2.0}},
    ),
}


def _sections_set(section):
    """The class of ``section`` and of every section it holds."""
    found = {type(section)}
    for name in type(section).model_fields:
        values = [getattr(section, name)]
        while values:
            value = values.pop()
            if isinstance(value, BaseModel):
                found |= _sections_set(value)
            elif isinstance(value, dict):
                values.extend(value.values())
            elif isinstance(value, (list, tuple)):
                values.extend(value)
    return found


def _variant_sections(section, seen=None):
    """The members of every union under ``section``, and every section an
    optional field holds."""
    seen = set() if seen is None else seen
    variants = set()
    for field in section.model_fields.values():
        held = list(dict.fromkeys(_sections_in(field.annotation)))
        if len(held) > 1 or (held and type(None) in _flat_args(field.annotation)):
            variants.update(held)
        for child in held:
            if child not in seen:
                seen.add(child)
                variants |= _variant_sections(child, seen)
    return variants


def _flat_args(annotation):
    for argument in get_args(annotation):
        yield argument
        yield from _flat_args(argument)


def test_the_fixed_point_documents_set_every_variant():
    configs = [TrainingConfig.from_dict(d) for d in FIXED_POINT_DOCUMENTS.values()]
    instantiated = set().union(*(_sections_set(config) for config in configs))
    missing = _variant_sections(TrainingConfig) - instantiated
    assert not missing, sorted(section.__name__ for section in missing)


@pytest.mark.parametrize(
    "document", FIXED_POINT_DOCUMENTS.values(), ids=FIXED_POINT_DOCUMENTS.keys()
)
@pytest.mark.parametrize("extension", [".yaml", ".json"])
def test_file_to_resolved_to_file_to_resolved_is_a_fixed_point(
    tmp_path, document, extension
):
    """TOML has no null for the unset optional sections, so the resolved
    config is written in the formats that do."""
    config = TrainingConfig.from_dict(document)
    resolved = config.to_resolved_dict()
    path = tmp_path / f"resolved{extension}"
    path.write_text(dump(resolved, extension), encoding="utf-8")
    assert TrainingConfig.load(path).to_resolved_dict() == resolved
    assert TrainingConfig.from_dict(config.to_user_dict()) == config


@pytest.mark.parametrize("extension", [".toml", ".yaml", ".json"])
def test_a_command_line_override_reaches_every_section(tmp_path, extension):
    """Defaults, then the file, then the command line: the file sets the
    learning rate and the command line the decay rates beside it."""
    document = _document(optimizer={"learning_rate": 0.005})
    path = tmp_path / f"config{extension}"
    path.write_text(dump(document, extension), encoding="utf-8")
    overrides = parse_overrides(
        [
            "--model.r_max=4.0",
            "--data.heads.water.file_keys.energy=dft_energy",
            "--data.heads.water.read_options.keep_isolated_atoms=true",
            "--loss.weights.forces=5.0",
            "--optimizer.betas=[0.5, 0.9]",
            "--loop.max_num_epochs=3",
            "--runtime.log_level=DEBUG",
            '--initial_model.e0s.water={"kind": "table", "values": {"1": -13.6}}',
        ]
    )
    config = TrainingConfig.from_dict(
        apply_overrides(read_config_file(path), overrides)
    )
    assert config.model.r_max == 4.0
    water = head_key_specification(config.data, "water")
    assert water.file_key("energy") == "dft_energy"
    assert config.data.heads["water"].read_options.keep_isolated_atoms is True
    assert config.loss.weights == {"energy": 1.0, "forces": 5.0}
    assert config.optimizer.learning_rate == 0.005
    assert config.optimizer.betas == (0.5, 0.9)
    assert config.optimizer.amsgrad is True
    assert config.loop.max_num_epochs == 3
    assert config.runtime.log_level == "DEBUG"
    assert config.initial_model == NewModel(e0s={"water": E0sTable(values={1: -13.6})})


def test_a_misspelt_key_under_a_head_names_the_key_it_resembles():
    document = _document()
    head = document["data"]["heads"]["water"]
    head["trian_file"] = head.pop("train_file")
    with pytest.raises(ValidationError, match="did you mean 'train_file'"):
        TrainingConfig.from_dict(document)


def test_a_misspelt_key_in_a_variant_tagged_like_its_field_is_suggested():
    """``fraction`` is both the variant's tag and its field."""
    document = _document(head={"validation": {"kind": "fraction", "fractoin": 0.2}})
    with pytest.raises(ValidationError, match="did you mean 'fraction'"):
        TrainingConfig.from_dict(document)


def test_the_resolved_config_reads_back_from_the_model_metadata():
    config = TrainingConfig.from_dict(FIXED_POINT_DOCUMENTS["second variants"])
    metadata = ModelMetadata(
        config=ConfigRecord.from_config(config),
        provenance=Provenance(versions={"mace-core": "0.0.0"}),
    )
    back = ModelMetadata.from_json(metadata.to_json())
    assert back.config.resolved == config.to_resolved_dict()
    assert back.config.user == config.to_user_dict()
    assert TrainingConfig.from_dict(back.config.resolved) == config


def _section_field_names(section):
    """Every field name of ``section`` and of the sections under it."""
    names = set()
    for name, field in section.model_fields.items():
        names.add(name)
        for held in _sections_in(field.annotation):
            names |= _section_field_names(held)
    return names


def _sections_in(annotation):
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        yield annotation
    for argument in get_args(annotation):
        yield from _sections_in(argument)


#: Field names the config and the training record share for different
#: quantities: a stage's name in the record, an observable's or an input's
#: name in the model section.
SHARED_FIELD_NAMES = {"name"}


def test_the_training_record_shares_no_field_name_with_the_config():
    """The metadata's training group holds what happened in the run, and the
    config what was asked for. A name comparison is what this checks: a field
    of the record named like a config field, outside the listed pairs."""
    record_names = _section_field_names(TrainingSummary)
    assert record_names, "the training group lost its fields"
    shared = _section_field_names(TrainingConfig) & record_names
    assert shared <= SHARED_FIELD_NAMES, sorted(shared - SHARED_FIELD_NAMES)
