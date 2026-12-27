"""The radial bases, cutoff, pair repulsion and distance transforms.

The numbers here are the closed forms, committed as decimal literals; they were
produced by the legacy characterization suite (`tests/unit/test_radial.py`) and
are what remains as the module-level pin once the legacy tree is retired. The
live comparison against legacy is `tests/parity/test_radial_parity.py`.

Where the behaviour is exactly representable (a cutoff that returns zero, a
repulsion that switches off past the covalent radii) the assertion is exact
equality, because the padded-batch contract depends on exactly zero.

Every test runs at float32 and float64 (see `conftest.dtype`); a test whose
method needs fp64, such as `gradcheck`, is marked `fp64_only` and runs once.
"""

import itertools

import ase.data
import numpy as np
import pytest
import torch
from conftest import assert_close, fp64_only, precision
from mace_torch.backends.radial import (
    BesselBasis,
    ChebyshevBasis,
    GaussianBasis,
    PolynomialCutoff,
    polynomial_envelope,
)
from mace_torch.nn.radial import (
    AgnesiTransform,
    SoftTransform,
    ZBLBasis,
)

# ===========================================================================
# BesselBasis -- f_n(r) = sqrt(2/r_max) * sin(n*pi*r/r_max) / r
# ===========================================================================

BESSEL_R_MAX, BESSEL_N = 5.0, 4

#: r -> the four basis values, sqrt(2/5) * sin(n*pi*r/5) / r for n = 1..4.
BESSEL_REFERENCE = {
    0.9: [
        0.37654068966260074,
        0.6358476387398435,
        0.6971871458425328,
        0.5414615143319496,
    ],
    1.7: [
        0.3260147103245917,
        0.314117569020157,
        -0.02336012437387206,
        -0.33662522050932886,
    ],
    3.0: [
        0.20050031833584858,
        -0.12391601148672815,
        -0.1239160114867282,
        0.20050031833584855,
    ],
}


def test_bessel_basis_values():
    basis = BesselBasis(
        dtype=torch.get_default_dtype(), r_max=BESSEL_R_MAX, num_basis=BESSEL_N
    )
    distances = torch.tensor([[r] for r in BESSEL_REFERENCE])
    assert_close(basis(distances), list(BESSEL_REFERENCE.values()), "bessel")


def test_bessel_buffers_and_trainability():
    basis = BesselBasis(
        dtype=torch.get_default_dtype(), r_max=BESSEL_R_MAX, num_basis=BESSEL_N
    )
    assert_close(
        basis.frequencies,
        np.pi / BESSEL_R_MAX * np.arange(1, BESSEL_N + 1),
        "bessel frequencies",
    )
    assert_close(basis.prefactor, np.sqrt(2.0 / BESSEL_R_MAX), "prefactor")
    assert not basis.frequencies.requires_grad
    assert BesselBasis(
        dtype=torch.get_default_dtype(), r_max=BESSEL_R_MAX, trainable=True
    ).frequencies.requires_grad


@pytest.mark.parametrize("n_edges", [0, 1, 7])
def test_bessel_shape_and_dtype_contract(n_edges, dtype):
    basis = BesselBasis(
        dtype=torch.get_default_dtype(), r_max=BESSEL_R_MAX, num_basis=BESSEL_N
    )
    out = basis(torch.full((n_edges, 1), 1.3))
    assert out.shape == (n_edges, BESSEL_N)
    assert out.dtype == dtype


def test_bessel_is_finite_and_smooth_at_zero_length():
    """`sin(w r) / r` is 0/0 at r = 0 with limit `w`, and its slope there is zero.
    A zero-length padding edge must embed finitely to second order, since force
    training differentiates twice through the basis."""
    basis = BesselBasis(
        dtype=torch.get_default_dtype(), r_max=BESSEL_R_MAX, num_basis=BESSEL_N
    )
    lengths = torch.tensor([[0.0], [1.3]], requires_grad=True)
    out = basis(lengths)
    assert_close(out[0], basis.prefactor * basis.frequencies, "limit at r = 0")
    (first,) = torch.autograd.grad(out.sum(), lengths, create_graph=True)
    (second,) = torch.autograd.grad(first.sum(), lengths)
    assert first[0].item() == 0.0
    assert torch.isfinite(second).all()
    # the guard does not touch a nonzero length
    plain = basis.prefactor * (torch.sin(basis.frequencies * lengths[1]) / lengths[1])
    assert torch.equal(out[1], plain)


# ===========================================================================
# ChebyshevBasis -- T_n(x) on the raw distance, no rescaling by r_max
# ===========================================================================

#: x -> T_1..T_4 evaluated by the standard recurrence. The entry at 1.7 is
#: characterization, not endorsement: the polynomials are evaluated on the raw
#: distance, so at r > 1 they take the cosh branch and grow without bound. A
#: port that mapped r into [-1, 1] would silently change every model trained
#: with `--radial_type chebyshev`.
CHEBYCHEV_REFERENCE = {
    0.3: [0.3, -0.8200000000000001, -0.7919999999999999, 0.3448],
    -0.5: [-0.5, -0.5, 1.0, -0.5],
    0.9: [0.9, 0.6200000000000001, 0.2160000000000002, -0.2312000000000003],
    1.7: [1.7, 4.779999999999999, 14.552, 44.696799999999996],
}


@pytest.mark.parametrize("include_constant", [True, False])
def test_chebyshev_basis_values_with_and_without_the_constant(include_constant):
    """Both legacy classes read `T_1..T_n`; with the constant it is `T_0..T_{n-1}`.
    Same width either way."""
    basis = ChebyshevBasis(num_basis=4, include_constant=include_constant)
    x = torch.tensor([[v] for v in CHEBYCHEV_REFERENCE])
    out = basis(x)
    assert out.shape == (4, 4)
    if include_constant:
        # T_0..T_3: the constant column, then the first three literals
        expected = [[1.0, *values[:3]] for values in CHEBYCHEV_REFERENCE.values()]
        assert_close(out, expected, "T_0..T_3")
    else:
        assert_close(out, list(CHEBYCHEV_REFERENCE.values()), "T_1..T_4")


# ===========================================================================
# GaussianBasis -- exp(-0.5 * ((r - c_k) / w)^2), c_k linspace(0, r_max)
# ===========================================================================

GAUSSIAN_R_MAX, GAUSSIAN_N = 5.0, 6

GAUSSIAN_REFERENCE = {
    0.9: [
        0.6669768108584744,
        0.9950124791926823,
        0.5460744266397094,
        0.11025052530448522,
        0.008188701014374074,
        0.00022374579372062055,
    ],
    3.0: [
        0.011108996538242306,
        0.1353352832366127,
        0.6065306597126334,
        1.0,
        0.6065306597126334,
        0.1353352832366127,
    ],
}


def test_gaussian_basis_values():
    basis = GaussianBasis(
        dtype=torch.get_default_dtype(), r_max=GAUSSIAN_R_MAX, num_basis=GAUSSIAN_N
    )
    distances = torch.tensor([[r] for r in GAUSSIAN_REFERENCE])
    assert_close(basis(distances), list(GAUSSIAN_REFERENCE.values()), "gaussian")
    # the width is folded into a single coefficient at construction
    assert_close(
        basis.exponent_coefficient,
        -0.5 / (GAUSSIAN_R_MAX / (GAUSSIAN_N - 1)) ** 2,
        "gaussian coefficient",
    )
    assert not basis.centers.requires_grad
    assert GaussianBasis(
        dtype=torch.get_default_dtype(), r_max=GAUSSIAN_R_MAX, trainable=True
    ).centers.requires_grad


def test_a_one_function_gaussian_basis_is_refused_by_name():
    """Its width is the spacing between centres, which one function lacks. The
    frozen tree divides by zero there; this says why instead."""
    with pytest.raises(ValueError, match="num_basis=1"):
        GaussianBasis(
            dtype=torch.get_default_dtype(), r_max=GAUSSIAN_R_MAX, num_basis=1
        )


def test_gaussian_basis_is_not_zero_beyond_r_max():
    """Only the envelope makes a long edge contribute nothing, which is why the
    padding trick depends on `PolynomialCutoff` and not on the basis."""
    basis = GaussianBasis(
        dtype=torch.get_default_dtype(), r_max=GAUSSIAN_R_MAX, num_basis=GAUSSIAN_N
    )
    assert (basis(torch.tensor([[2 * GAUSSIAN_R_MAX]])) > 0.0).all()


# ===========================================================================
# PolynomialCutoff
# ===========================================================================

CUTOFF_R_MAX, CUTOFF_ORDER = 3.0, 6

#: r -> u(r) for p = 6, r_max = 3.
CUTOFF_REFERENCE = {
    0.0: 1.0,
    1.0: 0.9803383630544124,
    1.5: 0.85546875,
    2.0: 0.5317786922725198,
    2.9: 0.001828263342478209,
}


def test_polynomial_cutoff_values():
    cutoff = PolynomialCutoff(
        dtype=torch.get_default_dtype(),
        r_max=CUTOFF_R_MAX,
        polynomial_order=CUTOFF_ORDER,
    )
    distances = torch.tensor([[r] for r in CUTOFF_REFERENCE])
    assert_close(cutoff(distances), [[v] for v in CUTOFF_REFERENCE.values()], "cutoff")


def test_polynomial_cutoff_is_exactly_zero_at_and_beyond_r_max(dtype):
    """Exact equality, in both dtypes. At 2*r_max the polynomial is negative and
    the `(x < r_max)` mask produces -0.0, which compares equal to 0.0 -- assert
    the comparison, never the repr."""
    cutoff = PolynomialCutoff(
        dtype=torch.get_default_dtype(),
        r_max=CUTOFF_R_MAX,
        polynomial_order=CUTOFF_ORDER,
    )
    for distance in (CUTOFF_R_MAX, 2 * CUTOFF_R_MAX, 100 * CUTOFF_R_MAX):
        value = cutoff(torch.tensor(distance, dtype=dtype))
        assert value.item() == 0.0, (distance, value.item())
    inside = cutoff(torch.tensor(CUTOFF_R_MAX * 0.999, dtype=dtype))
    assert inside.item() > 0.0


def test_polynomial_cutoff_derivative_vanishes_at_and_beyond_r_max():
    cutoff = PolynomialCutoff(
        dtype=torch.get_default_dtype(),
        r_max=CUTOFF_R_MAX,
        polynomial_order=CUTOFF_ORDER,
    )
    distances = torch.tensor(
        [CUTOFF_R_MAX, CUTOFF_R_MAX + 0.5, 2 * CUTOFF_R_MAX], requires_grad=True
    )
    (gradient,) = torch.autograd.grad(cutoff(distances).sum(), distances)
    assert torch.equal(gradient, torch.zeros_like(gradient))


@fp64_only
def test_polynomial_cutoff_meets_r_max_with_a_vanishing_slope():
    """The envelope has a triple root at r_max, so its finite-difference slope
    just inside falls off like h^2 as the offset h halves."""
    cutoff = PolynomialCutoff(
        dtype=torch.get_default_dtype(),
        r_max=CUTOFF_R_MAX,
        polynomial_order=CUTOFF_ORDER,
    )

    def central_difference(distance, step=1e-7):
        left = cutoff(torch.tensor(distance - step))
        right = cutoff(torch.tensor(distance + step))
        return abs(float(right - left) / (2 * step))

    offsets = (0.05, 0.025, 0.0125, 0.00625)
    slopes = [central_difference(CUTOFF_R_MAX - h) for h in offsets]
    for coarse, fine in itertools.pairwise(slopes):
        ratio = coarse / fine
        assert 3.5 < ratio < 4.5, f"observed order {np.log2(ratio):.2f}, expected 2"
    assert slopes[-1] < 0.01 * central_difference(CUTOFF_R_MAX / 2)


@pytest.mark.parametrize("order", [2, 5, 6, 8])
def test_polynomial_cutoff_is_one_at_zero_for_every_order(order):
    cutoff = PolynomialCutoff(
        dtype=torch.get_default_dtype(), r_max=CUTOFF_R_MAX, polynomial_order=order
    )
    assert cutoff(torch.tensor(0.0)).item() == 1.0
    assert cutoff(torch.tensor(CUTOFF_R_MAX)).item() == 0.0
    sampled = cutoff(torch.linspace(0.0, CUTOFF_R_MAX, 200))
    assert bool((torch.diff(sampled) <= 0).all())


def test_polynomial_envelope_broadcasts_a_per_edge_r_max():
    """The ZBL term hands the envelope one radius per edge: the result is what
    a cutoff module built with that radius gives, edge by edge."""
    distances = torch.tensor([[1.0], [1.0]])
    per_edge_r_max = torch.tensor([[1.5], [0.5]])
    out = polynomial_envelope(distances, per_edge_r_max, CUTOFF_ORDER)
    inside = PolynomialCutoff(
        dtype=torch.get_default_dtype(), r_max=1.5, polynomial_order=CUTOFF_ORDER
    )
    assert torch.equal(out[0], inside(distances[0]))
    assert out[1].item() == 0.0


# ===========================================================================
# ZBLBasis -- the published Ziegler-Biersack-Littmark screened Coulomb pair
# ===========================================================================
#
#   V(r) = (1/2) * (14.3996 * Z_u * Z_v / r) * phi(r/a) * envelope(r)
#   a    = 0.4543 * 0.529 / (Z_u^0.3 + Z_v^0.3)
#   phi(x) = 0.1818 e^{-3.2x} + 0.5099 e^{-0.9423x}
#          + 0.2802 e^{-0.4028x} + 0.02817 e^{-0.2016x}
#
# The envelope's r_max is the pair's covalent radii sum, not the model cutoff.

#: (Z_u, Z_v, r) -> per-node energy in eV, evaluated from the formula above.
ZBL_REFERENCE = {
    (1, 6, 0.9): 0.04838438085989024,
    (8, 8, 1.2): 0.00924872728685459,
}


@pytest.mark.parametrize("pair", sorted(ZBL_REFERENCE))
def test_zbl_matches_the_published_formula(pair):
    z_u, z_v, distance = pair
    zbl = ZBLBasis(precision=precision(), polynomial_order=6)
    node_atomic_numbers = torch.tensor([z_u, z_v])
    lengths = torch.tensor([[distance], [distance]])
    edge_index = torch.tensor([[0, 1], [1, 0]])
    energies = zbl(lengths, node_atomic_numbers, edge_index)
    # one directed edge lands on each node, each carrying half the pair energy
    assert energies.shape == (2,)
    assert_close(energies, [ZBL_REFERENCE[pair]] * 2, f"zbl {pair}")
    assert_close(energies.sum(), 2 * ZBL_REFERENCE[pair], "zbl total")


def test_zbl_is_exactly_zero_beyond_the_pair_covalent_radii():
    zbl = ZBLBasis(precision=precision(), polynomial_order=6)
    node_atomic_numbers = torch.tensor([1, 6])
    edge_index = torch.tensor([[0, 1], [1, 0]])
    pair_r_max = ase.data.covalent_radii[1] + ase.data.covalent_radii[6]
    assert pair_r_max == pytest.approx(1.07)
    for distance in (pair_r_max, 1.2, 3.0):
        energies = zbl(
            torch.tensor([[distance], [distance]]), node_atomic_numbers, edge_index
        )
        assert torch.equal(energies, torch.zeros(2)), distance
    inside = zbl(
        torch.tensor([[pair_r_max * 0.99], [pair_r_max * 0.99]]),
        node_atomic_numbers,
        edge_index,
    )
    assert (inside > 0.0).all()


def test_zbl_energy_is_scattered_onto_the_receiver():
    zbl = ZBLBasis(precision=precision(), polynomial_order=6)
    # three H atoms, all edges pointing at node 0
    node_atomic_numbers = torch.tensor([1, 1, 1])
    edge_index = torch.tensor([[1, 2], [0, 0]])
    lengths = torch.tensor([[0.6], [0.6]])
    energies = zbl(lengths, node_atomic_numbers, edge_index)
    assert energies.shape == (3,)
    one_edge = zbl(lengths[:1], node_atomic_numbers[:2], edge_index[:, :1])
    assert one_edge[0] > 0.0
    assert_close(energies[0], 2 * one_edge[0], "receiver sum")
    assert torch.equal(energies[1:], torch.zeros(2))


@fp64_only
def test_zbl_computes_in_its_own_dtype_whatever_the_default():
    """The atomic numbers are integers, so the Coulomb product must be cast to
    the model's dtype explicitly: left to promotion it takes the *default*
    dtype, and a float64 model called under a float32 default would round the
    Coulomb constant to float32."""
    zbl = ZBLBasis(precision=precision(), polynomial_order=6)
    node_atomic_numbers = torch.tensor([1, 6])
    lengths = torch.tensor([[0.9], [0.9]])
    edge_index = torch.tensor([[0, 1], [1, 0]])
    reference = zbl(lengths, node_atomic_numbers, edge_index)
    torch.set_default_dtype(torch.float32)  # the fixture restores it
    under_float32_default = zbl(lengths, node_atomic_numbers, edge_index)
    assert under_float32_default.dtype == torch.float64
    assert torch.equal(under_float32_default, reference)


def test_zbl_buffers_and_trainability():
    zbl = ZBLBasis(precision=precision(), polynomial_order=6)
    assert_close(zbl.screening_coefficients, [0.1818, 0.5099, 0.2802, 0.02817], "zbl c")
    assert zbl.screening_length_exponent.item() == pytest.approx(0.300)
    assert zbl.screening_length_prefactor.item() == pytest.approx(0.4543)
    assert not zbl.screening_length_exponent.requires_grad
    assert not zbl.screening_length_prefactor.requires_grad
    trainable = ZBLBasis(precision=precision(), polynomial_order=6, trainable=True)
    assert trainable.screening_length_exponent.requires_grad
    assert trainable.screening_length_prefactor.requires_grad


# ===========================================================================
# Distance transforms
# ===========================================================================

#: r -> transformed r, for an H-C edge (r_0 = 0.535 Ang = half the radii sum).
#: T(r) = 1 / (1 + a * (r/r_0)^q / (1 + (r/r_0)^(q-p)))
AGNESI_REFERENCE = {0.9: 0.3974261261086945, 1.7: 0.2451457879436009}

#: The same edge through the tanh clamp, whose r_0 is the *full* radii sum
#: (1.07 Ang), giving p_0 = 0.8025 and p_1 = 1.4267.
SOFT_REFERENCE = {0.9: 0.8083566107332905, 1.7: 1.699505533439394}


def _hc_edge(distances):
    lengths = torch.tensor([[float(d)] for d in distances])
    node_atomic_numbers = torch.tensor([1, 6])
    edge_index = torch.stack(
        [
            torch.zeros(len(distances), dtype=torch.long),
            torch.ones(len(distances), dtype=torch.long),
        ]
    )
    return lengths, node_atomic_numbers, edge_index


def test_agnesi_transform_values():
    out = AgnesiTransform(precision=precision())(*_hc_edge(AGNESI_REFERENCE))
    assert_close(out, [[v] for v in AGNESI_REFERENCE.values()], "agnesi")


def test_agnesi_transform_is_monotone_decreasing():
    distances = np.linspace(0.2, 6.0, 200)
    out = AgnesiTransform(precision=precision())(*_hc_edge(distances)).squeeze(-1)
    assert bool((torch.diff(out) < 0).all())
    assert float(out[0]) < 1.0


def test_agnesi_small_and_zero_distance_derivatives():
    """Avoid u^(q - p) overflow so value, first, and second derivatives stay finite."""
    prec = precision()
    transform = AgnesiTransform(precision=prec)
    atomic_numbers = torch.tensor([1, 1], dtype=torch.long)  # H-H: r_0 = 0.31 Ang
    edge_index = torch.tensor([[0], [1]], dtype=torch.long)
    for xval in (0.0, 1e-12, 1e-11, 1e-10, 1e-8, 0.31, 1.0):
        x = torch.tensor([[xval]], requires_grad=True)
        y = transform(x, atomic_numbers, edge_index)
        (dy,) = torch.autograd.grad(y.sum(), x, create_graph=True)
        (d2y,) = torch.autograd.grad(dy.sum(), x)
        assert torch.isfinite(y).all(), (prec, xval, y)
        assert torch.isfinite(dy).all(), (prec, xval, dy)
        assert torch.isfinite(d2y).all(), (prec, xval, d2y)
        if xval == 0.0:
            assert y.item() == 1.0
            assert dy.item() == 0.0
            assert d2y.item() == 0.0

    # Trainable parameters must also get finite gradients at x = 0 and x = 1e-12.
    trainable = AgnesiTransform(trainable=True, precision=prec)
    x_small = torch.tensor([[0.0], [1e-12], [0.5]])
    ei = torch.tensor([[0, 0, 0], [1, 1, 1]], dtype=torch.long)
    trainable(x_small, atomic_numbers, ei).sum().backward()
    for param in (trainable.amplitude, trainable.exponent_q, trainable.exponent_p):
        assert param.grad is not None and torch.isfinite(param.grad).all()

    # p < q ordering also stays finite at small and large scaled distances.
    reversed_order = AgnesiTransform(
        exponent_q=4.5, exponent_p=1.2, amplitude=1.5, precision=prec
    )
    x_rev = torch.tensor([[1e-12], [0.31], [1e4]])
    assert torch.isfinite(reversed_order(x_rev, atomic_numbers, ei)).all()


@fp64_only
def test_agnesi_fp32_small_distance_gradient_matches_fp64():
    """At x = 1e-8 Ang (u ~ 3e-8), float32 dy previously lost accuracy by ~5x."""
    atomic_numbers = torch.tensor([1, 1], dtype=torch.long)
    edge_index = torch.tensor([[0], [1]], dtype=torch.long)
    dys: dict[str, float] = {}
    for prec, td in (("float32", torch.float32), ("float64", torch.float64)):
        transform = AgnesiTransform(precision=prec)
        x = torch.tensor([[1e-8]], dtype=td, requires_grad=True)
        (dy,) = torch.autograd.grad(transform(x, atomic_numbers, edge_index).sum(), x)
        dys[prec] = dy.item()
    assert dys["float64"] < 0
    assert dys["float32"] == pytest.approx(dys["float64"], rel=1e-5, abs=0)


def test_soft_transform_values():
    out = SoftTransform(precision=precision())(*_hc_edge(SOFT_REFERENCE))
    assert_close(out, [[v] for v in SOFT_REFERENCE.values()], "soft")


def test_soft_transform_clamps_below_p0_and_is_the_identity_above():
    transform = SoftTransform(precision=precision())
    r_0 = ase.data.covalent_radii[1] + ase.data.covalent_radii[6]
    p_0 = 0.75 * r_0
    short, long = 0.15, 4.0
    out = transform(*_hc_edge([short, long])).squeeze(-1)
    assert float(out[0]) == pytest.approx(p_0, abs=1e-3)
    assert_close(out[1], long, "identity above p_1")


def test_soft_transform_is_monotone_only_above_the_clamp():
    """A real wrinkle of the legacy formula: below p_0 the transform dips about
    5e-4 under p_0 before recovering. Harmless, but a port asserting global
    monotonicity would be asserting something false."""
    transform = SoftTransform(precision=precision())
    r_0 = ase.data.covalent_radii[1] + ase.data.covalent_radii[6]
    p_0 = 0.75 * r_0

    above = np.linspace(p_0, 6.0, 200)
    assert bool((torch.diff(transform(*_hc_edge(above)).squeeze(-1)) > 0).all())

    below = np.linspace(0.05, p_0, 200)
    values = transform(*_hc_edge(below)).squeeze(-1)
    assert not bool((torch.diff(values) > 0).all())
    assert float(values.min()) < p_0


@pytest.mark.parametrize(
    ("build", "learned"),
    [
        (
            lambda trainable: BesselBasis(
                dtype=torch.get_default_dtype(), r_max=5.0, trainable=trainable
            ),
            {"frequencies"},
        ),
        (
            lambda trainable: GaussianBasis(
                dtype=torch.get_default_dtype(), r_max=5.0, trainable=trainable
            ),
            {"centers"},
        ),
        (
            lambda trainable: PolynomialCutoff(
                dtype=torch.get_default_dtype(), r_max=5.0
            ),
            set(),
        ),
        (
            lambda trainable: ZBLBasis(
                precision=precision(), polynomial_order=6, trainable=trainable
            ),
            {"screening_length_exponent", "screening_length_prefactor"},
        ),
        (
            lambda trainable: AgnesiTransform(
                precision=precision(), trainable=trainable
            ),
            {"exponent_q", "exponent_p", "amplitude"},
        ),
        (
            lambda trainable: SoftTransform(precision=precision(), trainable=trainable),
            {"steepness"},
        ),
    ],
    ids=["bessel", "gaussian", "cutoff", "zbl", "agnesi", "soft"],
)
def test_only_what_is_learned_is_saved(build, learned):
    """The constants are rebuilt from the configuration, never loaded."""
    assert set(build(False).state_dict()) == set()
    assert set(build(True).state_dict()) == learned


@pytest.mark.parametrize(
    "build",
    [
        lambda precision: ZBLBasis(precision=precision, trainable=True),
        lambda precision: AgnesiTransform(precision=precision, trainable=True),
        lambda precision: SoftTransform(precision=precision, trainable=True),
    ],
    ids=["zbl", "agnesi", "soft"],
)
def test_constants_take_the_named_precision_under_the_other_default(build, dtype):
    """Every parameter and buffer, persistent or not, is in the named
    precision when the process default is the other one."""
    named = precision()
    torch.set_default_dtype(
        torch.float32 if dtype == torch.float64 else torch.float64
    )  # the fixture restores it
    module = build(named)
    held = {
        name: tensor.dtype
        for name, tensor in [*module.named_parameters(), *module.named_buffers()]
        if tensor.is_floating_point()
    }
    assert set(held.values()) == {dtype}, held


def test_transforms_are_trainable_on_request():
    agnesi = AgnesiTransform(precision=precision(), trainable=True)
    assert agnesi.amplitude.requires_grad
    assert agnesi.exponent_q.requires_grad
    assert agnesi.exponent_p.requires_grad
    assert SoftTransform(precision=precision(), trainable=True).steepness.requires_grad
    assert not SoftTransform(precision=precision()).steepness.requires_grad


# ===========================================================================
# Differentiability: force training runs grad(grad(E)) through the pair term.
# The bases, cutoff and distance transforms are gradchecked as one composed
# block in `test_mace_torch_embedding.py`.
# ===========================================================================


@fp64_only
def test_zbl_passes_gradcheck_and_gradgradcheck():
    zbl = ZBLBasis(precision=precision(), polynomial_order=6)
    node_atomic_numbers = torch.tensor([1, 6, 8])
    edge_index = torch.tensor([[0, 1, 2, 0], [1, 0, 0, 2]])
    lengths = torch.tensor([[0.6], [0.6], [0.5], [0.5]], requires_grad=True)

    def function(lengths_):
        return zbl(lengths_, node_atomic_numbers, edge_index)

    assert torch.autograd.gradcheck(function, (lengths,))
    assert torch.autograd.gradgradcheck(function, (lengths,))
