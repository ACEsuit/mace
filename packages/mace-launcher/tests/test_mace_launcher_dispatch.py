"""Engine selection, argv handling and the not-yet-migrated error."""

import importlib
import importlib.util
import sys

import mace_launcher
import pytest
from mace_launcher import DEFAULT_ENGINE, ENGINE_ENV_VAR, TARGETS, _take_engine


def test_every_console_script_has_a_dispatcher():
    """pyproject declares twelve scripts; each must resolve to a callable here."""
    for script in TARGETS:
        attribute = script.removeprefix("mace_")
        # Four scripts are not named after their module, but every one of them
        # is named after its dispatcher, which is what pyproject points at.
        assert hasattr(mace_launcher, attribute), f"{script} has no dispatcher"
        assert callable(getattr(mace_launcher, attribute))


def test_there_are_exactly_twelve_targets():
    assert len(TARGETS) == 12


def test_default_engine_is_legacy_so_an_install_behaves_as_before(monkeypatch):
    monkeypatch.delenv(ENGINE_ENV_VAR, raising=False)
    engine, argv = _take_engine(["--foo", "bar"])
    assert engine == DEFAULT_ENGINE == "legacy"
    assert argv == ["--foo", "bar"]


@pytest.mark.parametrize("spelling", [["--engine", "v1"], ["--engine=v1"]])
def test_engine_flag_is_consumed_before_the_target_sees_argv(spelling, monkeypatch):
    monkeypatch.delenv(ENGINE_ENV_VAR, raising=False)
    engine, argv = _take_engine([*spelling, "--config", "tiny.yaml"])
    assert engine == "v1"
    assert argv == ["--config", "tiny.yaml"]


def test_the_environment_variable_is_the_equivalent_of_the_flag(monkeypatch):
    monkeypatch.setenv(ENGINE_ENV_VAR, "v1")
    engine, argv = _take_engine(["--config", "tiny.yaml"])
    assert engine == "v1"
    assert argv == ["--config", "tiny.yaml"]


def test_the_flag_wins_over_the_environment_variable(monkeypatch):
    monkeypatch.setenv(ENGINE_ENV_VAR, "v1")
    engine, _ = _take_engine(["--engine", "legacy"])
    assert engine == "legacy"


def test_nothing_but_the_engine_flag_is_touched(monkeypatch):
    """The config-file path is the one where an extra argv pass changes precedence."""
    monkeypatch.delenv(ENGINE_ENV_VAR, raising=False)
    original = ["--config", "a.yaml", "--seed", "7", "--name", "--engine-ish"]
    engine, argv = _take_engine(list(original))
    assert engine == "legacy"
    assert argv == original


def test_arguments_after_a_bare_separator_are_left_alone(monkeypatch):
    monkeypatch.delenv(ENGINE_ENV_VAR, raising=False)
    engine, argv = _take_engine(["--", "--engine", "v1"])
    assert engine == "legacy"
    assert argv == ["--", "--engine", "v1"]


def test_an_unknown_engine_is_refused_by_name(monkeypatch):
    monkeypatch.delenv(ENGINE_ENV_VAR, raising=False)
    with pytest.raises(SystemExit) as excinfo:
        _take_engine(["--engine", "jax"])
    assert "jax" in str(excinfo.value)
    assert "legacy" in str(excinfo.value)


def test_engine_flag_without_a_value_is_refused(monkeypatch):
    monkeypatch.delenv(ENGINE_ENV_VAR, raising=False)
    with pytest.raises(SystemExit) as excinfo:
        _take_engine(["--engine"])
    assert "needs a value" in str(excinfo.value)


def _unmigrated_scripts():
    return [
        script
        for script, module in mace_launcher.TARGETS.items()
        if importlib.util.find_spec(f"mace_torch.cli.{module}") is None
    ]


def test_an_unmigrated_capability_names_itself_rather_than_a_module(monkeypatch):
    """A missing v1 CLI is a routine migration state, not an ImportError."""
    unmigrated = _unmigrated_scripts()
    if not unmigrated:
        pytest.skip("every script has a v1 module")
    script = unmigrated[0]
    monkeypatch.setattr(sys, "argv", [script, "--engine", "v1"])
    with pytest.raises(SystemExit) as excinfo:
        mace_launcher._dispatch(script)
    message = str(excinfo.value)
    assert script in message
    assert "not yet available on v1 engine" in message
    assert "--engine legacy" in message


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (
            ModuleNotFoundError("absent", name="mace_torch.cli.fake"),
            "not yet available on v1 engine",
        ),
        (
            ModuleNotFoundError("absent", name="mace_torch"),
            "needs mace-core and mace-torch-v1 installed",
        ),
        (
            ModuleNotFoundError("absent", name="mace_core"),
            "needs mace-core and mace-torch-v1 installed",
        ),
        (ModuleNotFoundError("absent", name="mace_torch_missing_module"), None),
        (ImportError("cannot import name 'x'", name="mace_torch.cli.fake"), None),
    ],
    ids=[
        "target-absent",
        "package-absent",
        "core-absent",
        "target-imports-absent",
        "missing-name",
    ],
)
def test_an_import_error_is_classified_by_what_is_missing(monkeypatch, error, message):
    """Only the target or its packages being absent is a routine state; a
    target that exists and fails its own imports is a bug, and is raised."""

    def import_module(name):
        raise error

    monkeypatch.setitem(mace_launcher.TARGETS, "mace_fake", "fake")
    monkeypatch.setattr(mace_launcher.importlib, "import_module", import_module)
    if message is None:
        with pytest.raises(type(error)) as raised:
            mace_launcher._load_main("mace_fake", "v1")
        assert raised.value is error
    else:
        with pytest.raises(SystemExit, match=message) as excinfo:
            mace_launcher._load_main("mace_fake", "v1")
        assert excinfo.value.__cause__ is error
