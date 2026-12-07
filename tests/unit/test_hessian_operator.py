import numpy as np
import pytest
import torch
from ase.io import read
from scipy.sparse.linalg import eigsh

from mace.calculators import MACECalculator
from tests.golden.anchors import load_anchor
from tests.golden.harness import FIXTURES_DIR, MODELS_DIR


def _calculator(dtype="float64"):
    model = load_anchor("tiny_scaleshift", dtype=getattr(torch, dtype))
    return MACECalculator(models=model, device="cpu", default_dtype=dtype)


def _dense(operator):
    return operator @ np.eye(operator.shape[0], dtype=operator.dtype)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("name", ["dimer_short", "water_cluster", "triclinic_bulk"])
def test_operator_matches_get_hessian_and_force_differences(name, dtype):
    """Products, lowest modes and translations agree with the dense Hessian."""
    atoms = read(FIXTURES_DIR / f"{name}.xyz")
    calc = _calculator(dtype)
    operator = calc.get_hessian_operator(atoms)
    num_dof = 3 * len(atoms)
    reference = calc.get_hessian(atoms).reshape(num_dof, num_dof)
    # Measured worst case is ~250 eps * max|H|, the autograd round-off that also
    # makes the dense Hessian asymmetric (water_cluster, both dtypes)
    eps = np.finfo(dtype).eps
    atol = 1e3 * eps * np.abs(reference).max()

    dense = _dense(operator)
    assert operator.dtype == dense.dtype == np.dtype(dtype)
    np.testing.assert_allclose(dense, reference, rtol=0, atol=atol)
    v0 = np.linspace(-1, 1, num_dof, dtype=dtype)
    lowest = eigsh(operator, k=2, which="SA", v0=v0, return_eigenvectors=False)
    # Eigenvalue errors scale with the spectral norm (Weyl). Lanczos sees the
    # round-off of every product, measured up to 440 eps * ||H||_2 (water_cluster,
    # float64), against at most 8 for eigsh on the dense matrix
    np.testing.assert_allclose(
        np.sort(lowest),
        np.linalg.eigvalsh(reference)[:2],
        rtol=0,
        atol=2e3 * eps * np.linalg.norm(reference, 2),
    )
    translations = np.tile(np.eye(3, dtype=dtype), (len(atoms), 1))
    np.testing.assert_allclose(operator @ translations, 0, rtol=0, atol=atol)

    # Central differences of float64 forces, whose O(step**2) truncation error
    # measured at most 6.4e-8 here (it shrinks quadratically down to step=1e-5)
    direction = np.linspace(-0.4, 0.7, num_dof)
    step = 1e-5
    calc_float64 = _calculator()
    forces = []
    for sign in (1, -1):
        displaced = atoms.copy()
        displaced.positions += sign * step * direction.reshape(-1, 3)
        forces.append(calc_float64.get_forces(displaced).ravel())
    finite_difference = (forces[1] - forces[0]) / (2 * step)
    np.testing.assert_allclose(
        operator @ direction,
        finite_difference,
        rtol=0,
        atol=max(3e-7, 1e3 * eps * np.abs(finite_difference).max()),
    )


@pytest.mark.parametrize(
    "dtypes", [(torch.float64, torch.float64), (torch.float64, torch.float32)]
)
def test_committee_hessians_are_the_members_and_the_operator_their_mean(dtypes):
    """A committee, mixed precision included, returns each member's Hessian."""
    atoms = read(FIXTURES_DIR / "water_cluster.xyz")
    models = [
        load_anchor(name, dtype=dtype)
        for name, dtype in zip(("tiny_mace", "tiny_scaleshift"), dtypes)
    ]
    members = [
        MACECalculator(models=model, device="cpu").get_hessian(atoms).reshape(27, 27)
        for model in models
    ]
    committee = MACECalculator(models=models, device="cpu")
    hessians = committee.get_hessian(atoms)
    dense = _dense(committee.get_hessian_operator(atoms))
    # 1e3 eps of the member's dtype, relative to max|H|. A float32 member
    # measured 122 eps off its standalone Hessian (water_cluster): the committee
    # runs it under the float64 default dtype, the standalone under float32
    for hessian, member, dtype in zip(hessians, members, dtypes):
        assert hessian.dtype == member.dtype
        atol = 1e3 * torch.finfo(dtype).eps * np.abs(member).max()
        np.testing.assert_allclose(
            hessian.reshape(27, 27), member, rtol=0, atol=atol
        )
    eps = max(torch.finfo(dtype).eps for dtype in dtypes)
    reference = np.mean(members, axis=0)
    np.testing.assert_allclose(
        dense, reference, rtol=0, atol=1e3 * eps * np.abs(reference).max()
    )


@pytest.mark.parametrize("grad_mode", [torch.inference_mode, torch.no_grad])
def test_operator_is_a_snapshot_usable_without_grad(grad_mode):
    """Built and applied without grad, it keeps the geometry it was given."""
    atoms = read(FIXTURES_DIR / "water_cluster.xyz")
    calc = _calculator()
    reference = calc.get_hessian(atoms).reshape(27, 27)
    with grad_mode():
        operator = calc.get_hessian_operator(atoms)
        atoms.positions[0] += 0.2
        vector = (np.arange(27) * (1 - 0.5j))[::-1]  # complex, negative strides
        product = operator @ vector
    # Measured 7e-13: get_hessian sums its rows in another order (vmap chunks)
    expected = reference @ vector
    atol = 1e3 * np.finfo(float).eps * np.abs(expected).max()
    np.testing.assert_allclose(product, expected, rtol=0, atol=atol)

    isolated = read(FIXTURES_DIR / "isolated_atom.xyz")
    operator = calc.get_hessian_operator(isolated)
    np.testing.assert_array_equal(operator @ np.ones(3), 0)


@pytest.mark.parametrize(
    "model, kwargs, compiled, getters",
    [
        ("tiny_dipoles", {"model_type": "DipoleMACE"}, False, ["get_hessian"]),
        # Flagged rather than compiled: CPU compile raises on torch < 2.7
        ("tiny_scaleshift", {}, True, []),
        (
            "tiny_scaleshift",
            {"compute_bec": True, "external_field": [0, 0, 0.1]},
            False,
            ["get_hessian"],
        ),
    ],
)
def test_unsupported_calculators_raise(model, kwargs, compiled, getters):
    """Non-energy models, compiled models and non-conservative forces raise."""
    calc = MACECalculator(
        model_paths=f"{MODELS_DIR}/{model}.model", device="cpu", **kwargs
    )
    calc.use_compile = compiled
    for getter in ["get_hessian_operator", *getters]:
        with pytest.raises(NotImplementedError):
            getattr(calc, getter)(read(FIXTURES_DIR / "dimer_short.xyz"))
