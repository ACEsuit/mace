from types import SimpleNamespace

import pytest

from mace.cli.eval_configs import _resolve_head_name


@pytest.mark.parametrize(
    "available_heads,requested,expected",
    [
        (["omat"], None, "omat"),
        (["default"], None, "default"),
        (["pt_head", "Default"], None, "Default"),
        (["pt_head", "default"], None, "default"),
        (["default", "omat"], None, "default"),
        (["pt_head", "omat"], "omat", "omat"),
    ],
)
def test_resolve_head_name_selects_expected_head(available_heads, requested, expected):
    model = SimpleNamespace(heads=available_heads)
    assert _resolve_head_name(model, requested) == expected


@pytest.mark.parametrize(
    "available_heads,requested",
    [
        (["pt_head", "omat"], None),
        (["pt_head", "omat"], "missing"),
    ],
)
def test_resolve_head_name_raises_on_ambiguous_or_missing_head(
    available_heads, requested
):
    model = SimpleNamespace(heads=available_heads)
    with pytest.raises(ValueError):
        _resolve_head_name(model, requested)
