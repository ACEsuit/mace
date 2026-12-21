"""The kernel contract: kernel specifications, capabilities, and finding a backend.

All of it torch-free, which is the point rather than a side effect: this is the
half of the dispatch layer that both the torch and the jax implementations read,
and a checkpoint records.
"""

import dataclasses
import importlib.util
import subprocess
import sys
from dataclasses import dataclass
from typing import Any

import pytest
from mace_core import entry_points as entry_points_module
from mace_core.clebsch_gordan.irreps import Irrep
from mace_core.kernels import (
    CANONICAL_LAYOUT,
    DISPATCHED_OPS,
    ENTRY_POINT_GROUPS,
    INTERNAL_WEIGHT_OPS,
    KERNEL_SPEC_VERSION,
    REFERENCE_ONLY_OPS,
    SILU_SECOND_MOMENT_SCALE,
    BackendCapabilities,
    BackendNotAvailableError,
    BesselBasisSpec,
    ChannelwiseTPConvSpec,
    ChebyshevBasisSpec,
    DistanceTransformSpec,
    DuplicateBackendError,
    FullyConnectedTPSpec,
    GaussianBasisSpec,
    LayerNormSiluMLPSpec,
    LinearSpec,
    NormalizedSiluMLPSpec,
    RadialBasisSpec,
    RadialMLPSpec,
    SegmentReduceSpec,
    SphericalHarmonicsSpec,
    SymmetricContractionSpec,
    UnsupportedKernelSpecError,
    available_backends,
    canonical_weight_shape,
    exact_silu_second_moment_scale,
    fully_connected_tp_path_normalization,
    get_backend,
    linear_path_normalization,
    radial_mlp_initial_bound,
    radial_mlp_layer_normalization,
    symmetric_contraction_initial_scale,
)

#: Every op the contract names, for a capability under test that should be
#: refused for some other reason than not declaring the op.
EVERY_OP = DISPATCHED_OPS | REFERENCE_ONLY_OPS

# ---------------------------------------------------------------------------
# Kernel specifications
# ---------------------------------------------------------------------------


def test_a_kernel_spec_is_hashable_so_it_can_key_a_cache():
    """Resolution happens once per distinct op, so the kernel specification has to be
    usable as a key. A mutable kernel specification would also mean an op could be built
    against one shape and asked for another."""
    first = LinearSpec(irreps_in="16x0e", irreps_out="8x0e")
    second = LinearSpec(irreps_in="16x0e", irreps_out="8x0e")
    assert hash(first) == hash(second)
    assert len({first, second}) == 1
    with pytest.raises(AttributeError):
        # Through `setattr`, because the assignment is the thing being tested
        # and a checker is right to reject it written out.
        setattr(first, "irreps_in", "1x0e")  # noqa: B010


def test_the_linear_weight_count_is_the_matching_multiplicities():
    """An equivariant linear map connects a term only to a term of the same
    irrep, so 1o never mixes into 0e however wide either is."""
    assert LinearSpec(irreps_in="16x0e", irreps_out="8x0e").weight_numel == 128
    assert LinearSpec(irreps_in="16x0e", irreps_out="8x1o").weight_numel == 0
    mixed = LinearSpec(irreps_in="16x0e+16x1o", irreps_out="32x0e+8x1o")
    assert mixed.weight_numel == 16 * 32 + 16 * 8


def test_a_bias_is_counted_and_only_on_scalars():
    """A bias on anything but 0e would break equivariance, so it is not merely
    unsupported, it is not counted."""
    plain = LinearSpec(irreps_in="16x0e", irreps_out="4x0e+2x1o")
    biased = LinearSpec(irreps_in="16x0e", irreps_out="4x0e+2x1o", has_bias=True)
    assert biased.weight_numel - plain.weight_numel == 4


def test_the_symmetric_contraction_weight_count_is_the_canonical_shape():
    kernel_spec = SymmetricContractionSpec(
        irreps_in="0e+1o+2e+3o",
        irreps_out="0e+1o",
        correlation=3,
        num_elements=2,
        num_features=16,
    )
    assert kernel_spec.path_count == 29
    assert kernel_spec.weight_numel == 2 * 29 * 16
    assert canonical_weight_shape(2, 29, 16) == (2, 29, 16)


def test_the_basis_is_a_recorded_field_and_changes_the_count():
    """The defect this contract removes: on the frozen tree this number changes
    with what happens to be installed. Here it changes only with the field."""
    common: dict[str, Any] = {
        "irreps_in": "0e+1o+2e+3o",
        "irreps_out": "0e+1o",
        "correlation": 3,
        "num_elements": 1,
        "num_features": 1,
    }
    assert SymmetricContractionSpec(**common, basis="reduced").path_count == 29
    assert SymmetricContractionSpec(**common, basis="full").path_count == 86


def test_an_op_whose_weights_come_from_outside_owns_none():
    assert ChannelwiseTPConvSpec().weight_numel == 0


def test_the_normalized_radial_mlp_counts_its_matrices_only():
    """``e3nn``'s ``FullyConnectedNet`` has no bias: 8*64 + 64*64 + 64*192."""
    kernel_spec = NormalizedSiluMLPSpec(channels=(8, 64, 64, 192))
    assert kernel_spec.weight_numel == 8 * 64 + 64 * 64 + 64 * 192


def test_the_layer_norm_radial_mlp_counts_its_biases_and_norms_too():
    """A bias per layer, and a scale and a shift per hidden layer: the last
    layer carries no norm."""
    kernel_spec = LayerNormSiluMLPSpec(channels=(8, 16, 4))
    assert kernel_spec.weight_numel == (8 * 16 + 16) + (16 * 4 + 4) + 2 * 16


def test_radial_mlp_widths_read_from_a_list_still_key_a_cache():
    """A configuration file gives a list, and an unhashable kernel specification cannot
    be resolved once per distinct op."""
    from_list = NormalizedSiluMLPSpec(channels=[8, 16, 4])  # ty: ignore[invalid-argument-type]
    assert from_list.channels == (8, 16, 4)
    assert hash(from_list) == hash(NormalizedSiluMLPSpec(channels=(8, 16, 4)))


@pytest.mark.parametrize("channels", [(8,), (), (8, 0, 4), (8, -1)])
def test_a_radial_mlp_without_an_input_and_an_output_width_is_refused(channels):
    with pytest.raises(ValueError, match="channels="):
        NormalizedSiluMLPSpec(channels=channels)


@pytest.mark.parametrize("basis", ["Reduced", "reduce", "", "cueq"])
def test_a_basis_outside_the_closed_set_is_refused_at_construction(basis):
    """A typo used to select the full basis silently, because the code read
    "reduced or else full". It is model state, so a near miss is an error."""
    with pytest.raises(ValueError, match=repr(basis)):
        SymmetricContractionSpec(basis=basis)


def test_a_basis_typo_is_refused_through_replace_too():
    """`dataclasses.replace` builds a new instance through the constructor, so
    the same check has to run there. Asserted rather than assumed."""
    with pytest.raises(ValueError, match="'Reduced'"):
        dataclasses.replace(SymmetricContractionSpec(), basis="Reduced")


@pytest.mark.parametrize(
    ("kernel_spec", "field", "value"),
    [
        (LinearSpec, "precision", "flaot64"),
        (SegmentReduceSpec, "reduction", "Sum"),
        (DistanceTransformSpec, "kind", "Agnesi"),
        (NormalizedSiluMLPSpec, "envelope", "input"),
    ],
)
def test_every_closed_string_field_refuses_a_value_outside_its_set(
    kernel_spec, field, value
):
    with pytest.raises(ValueError, match=f"{field}={value!r}"):
        kernel_spec(**{field: value})


def test_a_contraction_output_multiplicity_is_refused_by_name():
    """The irreps are per channel. `2x0e` used to build one `0e` and quietly
    drop the second copy, while the declared dimension said two."""
    with pytest.raises(ValueError, match=r"irreps_out='0e\+2x1o'.*multiplicity of 2"):
        SymmetricContractionSpec(irreps_out="0e+2x1o")


@pytest.mark.parametrize(
    ("spec", "supported"),
    [
        (BesselBasisSpec(num_basis=0), False),
        (GaussianBasisSpec(num_basis=0), False),
        (ChebyshevBasisSpec(num_basis=0), False),
        (GaussianBasisSpec(num_basis=1), False),
        (GaussianBasisSpec(num_basis=2), True),
        (BesselBasisSpec(num_basis=1), True),
        (ChebyshevBasisSpec(num_basis=1), True),
    ],
    ids=lambda value: (
        value
        if isinstance(value, bool)
        else f"{type(value).__name__}-{value.num_basis}"
    ),
)
def test_a_radial_basis_too_small_to_define_is_refused_by_every_backend(
    spec, supported
):
    """The base capability check, so no backend can say yes and then fail to
    build. A gaussian's width is the spacing between its centres, which one
    function does not have; the other kinds are defined from one up."""
    assert BackendCapabilities(ops=EVERY_OP).supports(spec) is supported


def test_each_radial_basis_kind_carries_only_the_fields_it_reads():
    """One class per kind, so a backend matches on the class, and no kind
    says whether the envelope is multiplied in: the op returns it apart."""

    def own(spec) -> set[str]:
        shared = {"precision", "num_basis", "cutoff", "cutoff_order"}
        return {field.name for field in dataclasses.fields(spec)} - shared

    assert own(BesselBasisSpec) == {"trainable"}
    assert own(GaussianBasisSpec) == {"trainable"}
    assert own(ChebyshevBasisSpec) == {"include_constant"}
    for spec in (BesselBasisSpec(), GaussianBasisSpec(), ChebyshevBasisSpec()):
        assert isinstance(spec, RadialBasisSpec)
        assert spec.op == "radial_basis"


def test_the_normalized_network_records_where_its_interaction_puts_the_envelope():
    """A span that fuses the interaction reads the placement here."""
    assert NormalizedSiluMLPSpec().envelope == "basis"
    assert NormalizedSiluMLPSpec(envelope="output").envelope == "output"
    assert NormalizedSiluMLPSpec() != NormalizedSiluMLPSpec(envelope="output")
    assert "envelope" not in {
        field.name for field in dataclasses.fields(LayerNormSiluMLPSpec)
    }
    for spec in (NormalizedSiluMLPSpec, LayerNormSiluMLPSpec):
        assert isinstance(spec(), RadialMLPSpec)


def test_no_distance_transform_is_a_kind_of_its_own():
    assert DistanceTransformSpec().kind == "none"
    assert DistanceTransformSpec(kind="agnesi") != DistanceTransformSpec()


def test_the_radial_cutoff_order_is_a_field_with_the_envelope_default():
    """Six is the envelope's own default; a model passes its own, and the
    legacy command line's is five."""
    assert BesselBasisSpec().cutoff_order == 6
    assert BesselBasisSpec(cutoff_order=5).cutoff_order == 5


# ---------------------------------------------------------------------------
# Capabilities
# ---------------------------------------------------------------------------


def test_the_coarse_filter_rejects_a_precision_that_was_not_declared():
    capabilities = BackendCapabilities(ops=EVERY_OP, dtypes=frozenset({"float32"}))
    assert not capabilities.supports(LinearSpec(precision="float64"))
    assert capabilities.supports(LinearSpec(precision="float32"))


def test_a_basis_the_backend_did_not_declare_is_refused_by_name():
    capabilities = BackendCapabilities(ops=EVERY_OP, bases=frozenset({"reduced"}))
    with pytest.raises(UnsupportedKernelSpecError, match="'full' Clebsch-Gordan"):
        capabilities.require(SymmetricContractionSpec(basis="full"), "pretend")


def test_an_op_the_backend_did_not_declare_is_refused():
    """`ops` is a coarse field like the others, and was the one never read."""
    capabilities = BackendCapabilities(ops=frozenset({"linear"}))
    assert capabilities.supports(LinearSpec())
    assert not capabilities.supports(SegmentReduceSpec())
    with pytest.raises(UnsupportedKernelSpecError, match="'segment_reduce'"):
        capabilities.require(SegmentReduceSpec(), "pretend")


def test_a_layout_the_backend_did_not_declare_is_refused_for_ops_with_irreps():
    """An op with irreps reads and writes the canonical layout. One without
    irreps has no layout, so the field does not apply to it."""
    capabilities = BackendCapabilities(ops=EVERY_OP, layouts=frozenset({"ir_mul"}))
    assert not capabilities.supports(LinearSpec())
    assert not capabilities.supports(SymmetricContractionSpec())
    assert capabilities.supports(SegmentReduceSpec())
    assert capabilities.supports(BesselBasisSpec())


def test_an_lmax_beyond_the_declared_one_is_refused():
    capabilities = BackendCapabilities(ops=EVERY_OP, max_lmax=2)
    assert capabilities.supports(SphericalHarmonicsSpec(lmax=2))
    assert not capabilities.supports(SphericalHarmonicsSpec(lmax=3))


@pytest.mark.parametrize(
    "kernel_spec",
    [
        LinearSpec(irreps_in="4x0e+4x3o", irreps_out="4x3o"),
        ChannelwiseTPConvSpec(irreps_edge="0e+1o+2e+3o", irreps_out="0e"),
        SymmetricContractionSpec(irreps_in="0e+1o+2e+3o", irreps_out="0e"),
        FullyConnectedTPSpec(irreps_in1="2x3o", irreps_out="2x3o"),
    ],
    ids=lambda kernel_spec: kernel_spec.op,
)
def test_max_lmax_is_checked_for_every_op_with_irreps(kernel_spec):
    """It used to be read for spherical harmonics only, so a backend declaring
    lmax 2 was handed an l = 3 tensor product without a word."""
    assert kernel_spec.highest_degree == 3
    assert BackendCapabilities(ops=EVERY_OP, max_lmax=3).supports(kernel_spec)
    assert not BackendCapabilities(ops=EVERY_OP, max_lmax=2).supports(kernel_spec)


def test_a_backend_may_declare_no_limit():
    assert BackendCapabilities(ops=EVERY_OP, max_lmax=0).supports(
        SphericalHarmonicsSpec(lmax=11)
    )


def test_missing_double_backward_is_a_loud_rejection_naming_what_needed_it():
    """Never a warning. A first derivative taken through a backward that is not
    itself differentiable gives wrong forces rather than no forces, and wrong
    forces train a model that looks like it is working."""
    capabilities = BackendCapabilities(supports_double_backward=False)
    with pytest.raises(UnsupportedKernelSpecError) as caught:
        capabilities.require_double_backward("pretend", "training on forces")
    message = str(caught.value)
    assert "training on forces" in message
    assert "pretend" in message
    assert "inference" in message


def test_double_backward_declared_passes_quietly():
    BackendCapabilities(supports_double_backward=True).require_double_backward(
        "pretend", "training on forces"
    )


def test_a_backend_can_override_the_exact_answer():
    """The coarse fields are a filter, not the authority. A backend whose limits
    depend on the shape says so here and nothing guesses for it."""

    @dataclass(frozen=True)
    class Fussy(BackendCapabilities):
        def unsupported_reason(self, kernel_spec):
            reason = super().unsupported_reason(kernel_spec)
            odd = (
                isinstance(kernel_spec, RadialBasisSpec)
                and kernel_spec.num_basis % 2 == 1
            )
            if reason is None and odd:
                return "an odd basis size"
            return reason

    fussy = Fussy(ops=EVERY_OP)
    assert fussy.supports(BesselBasisSpec(num_basis=8))
    assert not fussy.supports(BesselBasisSpec(num_basis=7))
    with pytest.raises(UnsupportedKernelSpecError, match="an odd basis size"):
        fussy.require(BesselBasisSpec(num_basis=7), "fussy")


# ---------------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------------


@dataclass
class PretendBackend:
    name: str = "pretend"

    def capabilities(self):
        return BackendCapabilities(ops=DISPATCHED_OPS, supports_double_backward=True)


class PretendEntryPoint:
    def __init__(self, name, factory=None, failure=None, value=None):
        self.name = name
        self.value = value or f"pretend_package:{name}"
        self._factory = factory
        self._failure = failure

    def load(self):
        if self._failure is not None:
            raise self._failure
        return self._factory


@pytest.fixture
def registered(monkeypatch):
    def install(*entries):
        monkeypatch.setattr(
            entry_points_module, "entry_points", lambda group: list(entries)
        )

    return install


def test_a_backend_registered_through_an_entry_point_is_discovered(registered):
    registered(PretendEntryPoint("pretend", PretendBackend))
    found = available_backends("torch")
    assert [backend.name for backend in found] == ["pretend"]
    assert found[0].loaded
    assert get_backend("pretend", "torch").name == "pretend"


def test_a_backend_that_cannot_import_is_recorded_and_not_raised(registered):
    """A machine without a CUDA runtime is expected to carry entry points it
    cannot load. Listing what is available must work there, because that is
    exactly where somebody is trying to find out what went wrong."""
    registered(
        PretendEntryPoint("broken", failure=ImportError("libcuda.so.1 not found")),
        PretendEntryPoint("pretend", PretendBackend),
    )
    found = {backend.name: backend for backend in available_backends("torch")}
    assert not found["broken"].loaded
    assert "libcuda" in found["broken"].reason
    assert found["pretend"].loaded


def test_asking_for_a_broken_backend_raises_and_quotes_the_reason(registered):
    """Discovery records, resolution raises. Substituting another backend here
    would silently change the numbers a run produces."""
    registered(PretendEntryPoint("broken", failure=ImportError("libcuda missing")))
    with pytest.raises(BackendNotAvailableError) as caught:
        get_backend("broken", "torch")
    message = str(caught.value)
    assert "libcuda missing" in message
    assert "not being substituted" in message


def test_asking_for_a_name_nobody_registered_lists_what_there_is(registered):
    registered(PretendEntryPoint("pretend", PretendBackend))
    with pytest.raises(BackendNotAvailableError) as caught:
        get_backend("absent", "torch")
    message = str(caught.value)
    assert "['pretend']" in message
    assert ENTRY_POINT_GROUPS["torch"] in message


def test_two_backends_under_one_name_are_refused_naming_both(registered):
    """Resolution used to keep whichever entry point came last, so a third
    party could shadow `reference` by being installed after it."""
    registered(
        PretendEntryPoint("reference", PretendBackend, value="mace_torch:Real"),
        PretendEntryPoint("reference", PretendBackend, value="intruder:Shadow"),
    )
    for discover in (
        lambda: available_backends("torch"),
        lambda: get_backend("reference", "torch"),
    ):
        with pytest.raises(DuplicateBackendError) as caught:
            discover()
        assert "mace_torch:Real" in str(caught.value)
        assert "intruder:Shadow" in str(caught.value)


def test_one_registration_seen_twice_is_one_backend(registered):
    """The same declaration found twice, as a distribution on two path entries
    can be, is not a conflict."""
    registered(
        PretendEntryPoint("pretend", PretendBackend, value="pretend:Backend"),
        PretendEntryPoint("pretend", PretendBackend, value="pretend:Backend"),
    )
    assert [backend.name for backend in available_backends("torch")] == ["pretend"]


def test_an_unknown_framework_is_refused_rather_than_searched():
    with pytest.raises(ValueError, match="fortran"):
        available_backends("fortran")


def test_the_two_frameworks_have_separate_groups():
    assert ENTRY_POINT_GROUPS["torch"] != ENTRY_POINT_GROUPS["jax"]


# ---------------------------------------------------------------------------
# The canonical layout's normalization
# ---------------------------------------------------------------------------


def test_the_linear_normalization_is_the_matching_input_multiplicity():
    """``e3nn``'s ``"element"`` path normalization, written out: the fan-in of
    an output irrep is every input multiplicity carrying it, summed over
    repeated terms."""
    assert linear_path_normalization("16x0e+4x1o", Irrep(0, 1)) == 16.0**-0.5
    assert linear_path_normalization("16x0e+4x1o", Irrep(1, -1)) == 4.0**-0.5
    assert linear_path_normalization("4x0e+2x0e", Irrep(0, 1)) == 6.0**-0.5


def test_an_irrep_nothing_feeds_has_no_weights_and_no_normalization():
    """One rather than a division by zero: the map cannot produce that output
    at all, so there is no weight for the factor to apply to."""
    assert linear_path_normalization("16x0e", Irrep(2, 1)) == 1.0


def test_the_skip_normalization_sums_every_path_into_one_output():
    """``e3nn``'s fan-in for the fully connected product is per output, over
    every pair of input terms reaching it. ``4x0e+2x0e`` against ``3x0e``
    is 4*3 + 2*3 = 18 for both paths, not 12 and 6."""
    scalar = Irrep(0, 1)
    assert fully_connected_tp_path_normalization(
        "4x0e+2x0e", "3x0e", scalar
    ) == pytest.approx(18.0**-0.5)
    assert fully_connected_tp_path_normalization(
        "8x0e+2x1o", "3x0e", Irrep(1, -1)
    ) == pytest.approx(6.0**-0.5)
    assert fully_connected_tp_path_normalization("8x1o", "3x0e", scalar) == 1.0


def test_the_silu_scale_is_the_estimate_trained_models_carry():
    """Pinned as the literal, and the gap to the exact value pinned with it, so
    replacing the estimate with the exact number fails here rather than moving
    every trained model by 0.16 per cent."""
    assert SILU_SECOND_MOMENT_SCALE == 1.679176792398942
    exact = exact_silu_second_moment_scale()
    assert exact == pytest.approx(1.6765324703310915, rel=1e-12)
    assert (SILU_SECOND_MOMENT_SCALE - exact) / exact == pytest.approx(
        1.5773e-3, rel=1e-3
    )


def test_only_the_normalized_radial_mlp_scales_its_layers_in_the_forward():
    assert radial_mlp_layer_normalization("normalized_silu", 64) == 0.125
    assert radial_mlp_layer_normalization("layer_norm_silu", 64) == 1.0
    with pytest.raises(ValueError, match="'e3nn'"):
        radial_mlp_layer_normalization("e3nn", 64)


def test_the_layer_norm_radial_mlp_draws_like_a_torch_linear():
    """``torch.nn.Linear`` draws weight and bias on ``1 / sqrt(fan_in)``."""
    assert radial_mlp_initial_bound(16) == 0.25


def test_the_contraction_draw_is_over_the_block_path_count():
    """The frozen tree's ``randn / num_params``, per block."""
    assert symmetric_contraction_initial_scale(4) == 0.25
    assert symmetric_contraction_initial_scale(1) == 1.0
    assert symmetric_contraction_initial_scale(0) == 1.0


# ---------------------------------------------------------------------------
# The contract itself
# ---------------------------------------------------------------------------


def test_the_op_set_is_closed_and_the_two_halves_do_not_overlap():
    assert not DISPATCHED_OPS & REFERENCE_ONLY_OPS
    assert len(DISPATCHED_OPS) == 5
    reference_only = {"spherical_harmonics", "radial_basis", "radial_mlp"}
    assert reference_only == REFERENCE_ONLY_OPS
    assert INTERNAL_WEIGHT_OPS <= DISPATCHED_OPS | REFERENCE_ONLY_OPS
    assert CANONICAL_LAYOUT == "mul_ir"
    assert KERNEL_SPEC_VERSION


@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_the_contract_imports_no_framework(framework):
    """Run in a fresh interpreter: this suite imports numpy and pydantic
    already, and an in-process check would pass on whatever the session left
    behind."""
    probe = (
        "import sys, mace_core.kernels\n"
        f"assert {framework!r} not in sys.modules, "
        f"'importing mace_core.kernels pulled in {framework}'\n"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_the_protocol_is_checkable_without_a_framework():
    """The generic-over-the-tensor-type trick has to work with nothing
    installed, because the same file is read by the jax side."""
    assert importlib.util.find_spec("mace_core.kernels.protocol") is not None
