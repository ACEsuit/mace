"""Each head's scale and shift: the methods' numbers from the measured
statistics, and the per-head record the energy head is built from."""

import re

import pytest
from mace_core.config import ScaleShiftConfig
from mace_core.data import DatasetStatistics, ResolvedScaleShift, scale_and_shift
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
        n_edges=10,
        n_receivers=2,
        **{**STATISTICS, **overrides},
    )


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
    assert scale_and_shift(config, _statistics()) == expected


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
    with pytest.raises(ValueError, match=re.escape(f"needs [{absent!r}]")):
        scale_and_shift(config, _statistics(**{absent: None}))


def test_no_scale_and_no_shift_need_no_statistics():
    unlabelled = DatasetStatistics(
        cutoff=5.0, atomic_energies={}, n_edges=0, n_receivers=0
    )
    config = ScaleShiftConfig(scale="none", shift="none")
    assert scale_and_shift(config, unlabelled) == (1.0, 0.0)


def test_a_zero_scale_becomes_one_and_says_so(caplog):
    config = ScaleShiftConfig(scale="rms_forces", shift="mean")
    with caplog.at_level("WARNING"):
        result = scale_and_shift(config, _statistics(rms_forces=0.0))
    assert result == (1.0, -0.25)
    assert "measured zero" in caplog.text


def test_the_record_keeps_the_head_order():
    resolved = ResolvedScaleShift(
        heads=("mp2", "pbe"), scale=(1.7, 0.6), shift=(0.3, -0.4)
    )
    assert resolved.heads == ("mp2", "pbe")
    assert (
        ResolvedScaleShift.model_validate_json(resolved.model_dump_json()) == resolved
    )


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
        ({"heads": (" ",), "scale": (1.0,), "shift": (0.0,)}, "pattern"),
        ({"heads": ("a",), "scale": (0.0,), "shift": (0.0,)}, "greater than 0"),
        ({"heads": ("a",), "scale": (-2.0,), "shift": (0.0,)}, "greater than 0"),
        ({"heads": ("a",), "scale": (float("nan"),), "shift": (0.0,)}, "finite"),
        ({"heads": ("a",), "scale": (1.0,), "shift": (float("inf"),)}, "finite"),
    ],
)
def test_what_cannot_be_a_scale_and_shift_is_refused(record, message):
    with pytest.raises(ValidationError, match=message):
        ResolvedScaleShift(**record)
