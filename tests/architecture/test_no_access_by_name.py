"""No ``mace_torch`` module reaches a class or an attribute by its name.

The detector is in ``introspection.py``; it is run against sources written to
violate it, so that a green run means the rule holds.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.architecture.introspection import by_name_sites

MACE_TORCH = Path(__file__).resolve().parents[2] / "packages/mace-torch/src/mace_torch"


def test_no_mace_torch_module_reaches_a_class_or_attribute_by_name():
    found = [
        f"{path.relative_to(MACE_TORCH)}:{site}"
        for path in sorted(MACE_TORCH.rglob("*.py"))
        for site in by_name_sites(path.read_text(encoding="utf-8"))
    ]
    assert found == []


@pytest.mark.parametrize(
    "source",
    [
        'type(part).__name__ == "InteractionBlock"',
        "part.__class__.__name__ in NAMES",
        "type(part) is InteractionBlock",
        "match type(part):\n    case _:\n        pass",
        'spec.kind == "agnesi"',
        "TABLE[spec.kind]",
        "match spec.kind:\n    case _:\n        pass",
        'getattr(part, "linear_up")',
        'hasattr(part, "density_mlp")',
        'setattr(part, "neighbours", 1.0)',
    ],
)
def test_each_spelling_is_found(source):
    assert len(by_name_sites(source)) == 1


@pytest.mark.parametrize(
    "source",
    [
        "part.linear_up",
        "getattr(backend, f'make_{spec.op}')",
        "getattr(self, name)",
        "isinstance(value, torch.Tensor)",
        "logger = logging.getLogger(__name__)",
        "match spec:\n    case BesselBasisSpec():\n        pass",
    ],
)
def test_access_by_attribute_or_by_a_computed_name_is_not(source):
    assert by_name_sites(source) == []
