"""Each head's scale and shift: the methods' numbers from the measured
statistics, and the per-head record the energy observable is built from."""

import re

import pytest
from mace_core.config import ScaleShiftConfig
from mace_core.data import DatasetStatistics, ResolvedScaleShift, resolve_scale_shift
from pydantic import ValidationError

STATISTICS = {
    "energy_mean": -0.25,
    "energy_std": 0.5,
    "rms_forces": 1.5,
    "rms_dipoles": 0.75,
}


def _statistics(**overrides) -> DatasetStatistics:
    return DatasetStatistics(
        cutoff=5.0,
        atomic_energies={1: -13.6},
        e0_source="table",
        n_edges=10,
        n_receivers=2,
        **{**STATISTICS, **overrides},
    )


def _one_head(config: ScaleShiftConfig, statistics: DatasetStatistics):
    resolved = resolve_scale_shift({"pbe": config}, {"pbe": statistics})
    return resolved.scale[0], resolved.shift[0]


@pytest.mark.parametrize(
    ("scale", "shift", "expected"),
    [
        ("std", "mean", (0.5, -0.25)),
        ("std", "none", (0.5, 0.0)),
        ("rms_forces", "mean", (1.5, -0.25)),
        ("rms_forces", "none", (1.5, 0.0)),
        ("rms_dipoles", "none", (0.75, 0.0)),
        ("none", "mean", (1.0, -0.25)),
        ("none", "none", (1.0, 0.0)),
    ],
)
def test_each_method_takes_its_value_from_its_statistic(scale, shift, expected):
    config = ScaleShiftConfig(scale=scale, shift=shift)
    assert _one_head(config, _statistics()) == expected


@pytest.mark.parametrize(
    ("scale", "shift", "absent"),
    [
        ("std", "none", "energy_std"),
        ("std", "mean", "energy_mean"),
        ("rms_forces", "none", "rms_forces"),
        ("rms_dipoles", "none", "rms_dipoles"),
        ("none", "mean", "energy_mean"),
    ],
)
def test_a_statistic_a_method_needs_and_the_data_lacks_is_an_error(
    scale, shift, absent
):
    config = ScaleShiftConfig(scale=scale, shift=shift)
    message = f"head 'pbe': scale {scale!r} and shift {shift!r} need [{absent!r}]"
    with pytest.raises(ValueError, match=re.escape(message)):
        _one_head(config, _statistics(**{absent: None}))


def test_no_scale_and_no_shift_need_no_statistics():
    unlabelled = DatasetStatistics(
        cutoff=5.0, atomic_energies={}, e0_source="table", n_edges=0, n_receivers=0
    )
    config = ScaleShiftConfig(scale="none", shift="none")
    assert _one_head(config, unlabelled) == (1.0, 0.0)


def test_a_zero_scale_becomes_one_and_says_so(caplog):
    config = ScaleShiftConfig(scale="rms_forces", shift="mean")
    with caplog.at_level("WARNING"):
        result = _one_head(config, _statistics(rms_forces=0.0))
    assert result == (1.0, -0.25)
    assert "head 'pbe': scale 'rms_forces' measured zero" in caplog.text


def test_the_heads_come_in_the_order_the_config_names_them():
    configs = {
        "mp2": ScaleShiftConfig(scale="std", shift="mean"),
        "pbe": ScaleShiftConfig(scale="rms_forces", shift="none"),
    }
    statistics = {"pbe": _statistics(rms_forces=0.6), "mp2": _statistics()}
    assert resolve_scale_shift(configs, statistics) == ResolvedScaleShift(
        heads=("mp2", "pbe"), scale=(0.5, 0.6), shift=(-0.25, 0.0)
    )


@pytest.mark.parametrize("measured", [(), ("pbe", "mp2")])
def test_statistics_for_other_heads_than_the_config_are_refused(measured):
    statistics = {head: _statistics() for head in measured}
    with pytest.raises(ValueError, match="every head has exactly one of each"):
        resolve_scale_shift({"pbe": ScaleShiftConfig()}, statistics)


@pytest.mark.parametrize(
    ("record", "message"),
    [
        (
            {"heads": ("a", "a"), "scale": (1.0, 1.0), "shift": (0.0, 0.0)},
            "repeat a name",
        ),
        (
            {"heads": ("a", "b"), "scale": (1.0,), "shift": (0.0, 0.0)},
            "scale has 1 value",
        ),
        (
            {"heads": ("a", "b"), "scale": (1.0, 1.0), "shift": (0.0,)},
            "shift has 1 value",
        ),
        ({"heads": (), "scale": (), "shift": ()}, "at least 1 item"),
        (
            {"heads": (" ",), "scale": (1.0,), "shift": (0.0,)},
            "empty or only whitespace",
        ),
        ({"heads": ("a",), "scale": (0.0,), "shift": (0.0,)}, "greater than 0"),
        ({"heads": ("a",), "scale": (-2.0,), "shift": (0.0,)}, "greater than 0"),
        ({"heads": ("a",), "scale": (float("nan"),), "shift": (0.0,)}, "finite"),
        ({"heads": ("a",), "scale": (1.0,), "shift": (float("inf"),)}, "finite"),
    ],
)
def test_what_cannot_be_a_scale_and_shift_is_refused(record, message):
    with pytest.raises(ValidationError, match=message):
        ResolvedScaleShift(**record)


def test_the_scale_and_shift_are_put_in_another_head_order_by_name():
    scale_shift = ResolvedScaleShift(
        heads=("pbe", "mp2"), scale=(0.5, 2.0), shift=(0.25, -0.75)
    )
    assert scale_shift.in_order(("mp2", "pbe")) == ResolvedScaleShift(
        heads=("mp2", "pbe"), scale=(2.0, 0.5), shift=(-0.75, 0.25)
    )
    with pytest.raises(ValueError, match=r"the model's are \['pbe'\]"):
        scale_shift.in_order(("pbe",))
