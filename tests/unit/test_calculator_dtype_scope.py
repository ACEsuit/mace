"""Every calculator entry point must run the model at the model's dtype.

Extensions create tensors mid-forward without an explicit dtype and follow the
process-wide default. When that disagrees with the model, the mismatch survives
the forward through type promotion and only fails in the backward, as a dtype
error out of a linalg op -- which is what #1619 chased down for `calculate`.

An entry point is only safe if its model call sits inside a
`default_dtype(self.default_dtype)` block, so this checks the source rather
than exercising each method: several need optional extras or a model type the
unit suite does not build, and an untested entry point is exactly how the gap
reappeared in get_hessian, get_descriptors and get_dielectric_derivatives after
calculate was fixed.
"""

import ast
import inspect

import numpy as np
import pytest
import torch
from ase.io import read

from mace.calculators import MACECalculator
from mace.calculators import mace as mace_calc_module
from tests.golden.anchors import load_anchor
from tests.golden.harness import FIXTURES_DIR
from tests.unit.test_optimizer_param_groups import build_atomic_dielectric_mace

FIELD = [0.1, -0.2, 0.3]


def _unscoped_forwards(class_name):
    tree = ast.parse(inspect.getsource(mace_calc_module))
    cls = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.ClassDef) and n.name == class_name
    )
    scopes = [
        (n.lineno, n.end_lineno)
        for n in ast.walk(cls)
        if isinstance(n, ast.With)
        and "default_dtype" in ast.dump(n.items[0].context_expr)
    ]
    unscoped = []
    for fn in (n for n in cls.body if isinstance(n, ast.FunctionDef)):
        for node in ast.walk(fn):
            is_forward = (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "model"
            )
            if is_forward and not any(a <= node.lineno <= b for a, b in scopes):
                unscoped.append(f"{fn.name} (line {node.lineno})")
    return unscoped


@pytest.mark.parametrize("class_name", ["MACECalculator", "MagneticMACECalculator"])
def test_every_forward_runs_under_the_calculator_dtype(class_name):
    unscoped = _unscoped_forwards(class_name)
    assert not unscoped, (
        f"{class_name} calls the model outside a default_dtype scope in: "
        f"{', '.join(unscoped)}. Wrap the call in "
        "`with torch_tools.default_dtype(self.default_dtype):`"
    )


def _calculator(model_type, dtypes, **kwargs):
    """A committee with one member per dtype, of the given model type."""
    if model_type == "MACE":
        models = [
            load_anchor(name, dtype=dtype)
            for name, dtype in zip(("tiny_mace", "tiny_scaleshift"), dtypes)
        ]
    else:  # the one model get_dielectric_derivatives serves
        torch.manual_seed(0)
        models = [build_atomic_dielectric_mace().to(dtype) for dtype in dtypes]
    return MACECalculator(models=models, device="cpu", model_type=model_type, **kwargs)


GETTERS = [
    ("MACE", "get_hessian"),
    ("MACE", "get_hessian_operator"),
    ("MACE", "get_descriptors"),
    ("DipolePolarizabilityMACE", "get_dielectric_derivatives"),
]


@pytest.mark.parametrize(
    "model_type, entry_point",
    [("MACE", "calculate"), ("DipolePolarizabilityMACE", "calculate"), *GETTERS],
)
def test_every_entry_point_hands_each_member_what_calculate_does(
    model_type, entry_point, monkeypatch
):
    """Each member gets a copy in its dtype, with the calculator's field per graph."""
    atoms = read(FIXTURES_DIR / "water_cluster.xyz")
    atoms.info["external_field"] = np.array([0.0, 0.0, 0.5])
    dtypes = (torch.float64, torch.float32)
    calc = _calculator(model_type, dtypes, external_field=FIELD)
    batches = []
    atoms_to_batch = calc._atoms_to_batch  # pylint: disable=protected-access
    monkeypatch.setattr(
        calc,
        "_atoms_to_batch",
        lambda atoms: batches.append(atoms_to_batch(atoms)) or batches[-1],
    )
    checked = []

    def check_inputs(model, args):
        data = args[0]
        assert data["positions"].dtype == next(model.parameters()).dtype
        # a copy, so compile mode's requires_grad_ cannot leak between members
        assert data["positions"].data_ptr() != batches[-1]["positions"].data_ptr()
        num_graphs = data["ptr"].numel() - 1
        torch.testing.assert_close(
            data["external_field"],
            data["positions"].new_tensor([FIELD] * num_graphs),
            rtol=0,
            atol=0,
        )
        checked.append(model)

    for model in calc.models:  # fresh models, so the hooks need no removal
        model.register_forward_pre_hook(check_inputs)
    getattr(calc, entry_point)(atoms)
    assert checked == calc.models


@pytest.mark.parametrize("model_type, entry_point", GETTERS)
def test_a_padding_graph_never_reaches_a_getter_result(model_type, entry_point):
    """Padded and unpadded calculators return the same per-atom rows."""
    atoms = read(FIXTURES_DIR / "water_cluster.xyz")
    results = []
    for padding in ({}, {"pad_num_atoms": len(atoms) + 5, "pad_num_edges": 500}):
        calc = _calculator(model_type, (torch.float64,), **padding)
        result = getattr(calc, entry_point)(atoms)
        if entry_point == "get_hessian_operator":
            result = result @ np.eye(result.shape[0])
        results.append(result if isinstance(result, tuple) else (result,))
    for plain, padded in zip(*results):
        assert padded.shape == plain.shape
        # Measured up to 4 eps * max|value|: padding only reorders scatter sums
        atol = 1e2 * np.finfo(plain.dtype).eps * np.abs(plain).max()
        np.testing.assert_allclose(padded, plain, rtol=0, atol=atol)
