"""Config sections of the model schema.

The radial embedding, one section each for the radial basis, the distance
transform and the cutoff envelope, and the model section that holds them with
the backbone's architecture. A field of several kinds is a union tagged
by `kind` (`radial_basis: {kind: gaussian, num_basis: 16}`); "no transform" is
the kind `none`, not an absent key. The envelope has one kind, so its section
is a plain section without a tag.

The model section also holds the observables the model reads out and how
(`observables`, `readout`), and, per head, how that head's interaction energy
is scaled and shifted (`scale_shift`). It holds the methods only: the scale and
the shift are computed from the data before the model is built and are saved
with the weights.

The cutoff radius `r_max` is in none of them. The basis, the envelope and the
neighbour list must all use the same radius, so it is one model-level field,
handed to each section's module when the model is built.

Defaults are the legacy command-line defaults (`--num_radial_basis 8`,
`--num_cutoff_basis 5`), which differ from some of the legacy class defaults.

A section with `trainable` set gives the starting value of what it makes
trainable. The trained value is saved with the weights, and is what a loaded
model computes with.
"""

from typing import Annotated, Literal

from pydantic import Field, model_validator

from mace_core.clebsch_gordan.irreps import Irrep, Irreps, IrrepsError
from mace_core.config.base import ConfigSection
from mace_core.heads import DEFAULT_HEAD, HeadName
from mace_core.observables import (
    DEFAULT_CATALOGUE,
    ObservableCatalogue,
    declared_as,
)
from mace_core.outputs import (
    CORE_FIELD_NAMES,
    ENERGY,
    FIELD_BY_OBSERVABLE,
    INTERACTION_ENERGY,
)

__all__ = [
    "AgnesiTransformConfig",
    "BesselBasisConfig",
    "ChebyshevBasisConfig",
    "DistanceTransformConfig",
    "GaussianBasisConfig",
    "InteractionKind",
    "ModelConfig",
    "NoDistanceTransformConfig",
    "PolynomialCutoffConfig",
    "RadialBasisConfig",
    "ReadoutConfig",
    "ScaleShiftConfig",
    "ScalingMethod",
    "ShiftMethod",
    "SoftTransformConfig",
]

# ---------------------------------------------------------------------------
# Radial basis
# ---------------------------------------------------------------------------


class BesselBasisConfig(ConfigSection):
    """Spherical Bessel functions of order zero, the default basis."""

    kind: Literal["bessel"] = "bessel"
    num_basis: int = Field(default=8, ge=1)
    #: Learn the frequencies instead of fixing them at `n * pi / r_max`.
    trainable: bool = False


class GaussianBasisConfig(ConfigSection):
    """Gaussians on evenly spaced centres in `[0, r_max]`."""

    kind: Literal["gaussian"] = "gaussian"
    #: At least two: the width is the spacing `r_max / (num_basis - 1)`.
    num_basis: int = Field(default=8, ge=2)
    #: Learn the centres instead of fixing them.
    trainable: bool = False


class ChebyshevBasisConfig(ConfigSection):
    """Chebyshev polynomials of the raw length; the input is not rescaled by
    `r_max`, so this basis ignores it."""

    kind: Literal["chebyshev"] = "chebyshev"
    num_basis: int = Field(default=8, ge=1)
    include_constant: bool = False  #: Start at `T_0 = 1` instead of `T_1`.


RadialBasisConfig = Annotated[
    BesselBasisConfig | GaussianBasisConfig | ChebyshevBasisConfig,
    Field(discriminator="kind"),
]

# ---------------------------------------------------------------------------
# Distance transform
# ---------------------------------------------------------------------------


class NoDistanceTransformConfig(ConfigSection):
    """The basis sees the raw edge lengths."""

    kind: Literal["none"] = "none"


class AgnesiTransformConfig(ConfigSection):
    """The Agnesi transform of ACEpotentials.jl, `1 / (1 + a y^q / (1 + y^(q-p)))`
    with `y` the length over half the pair's covalent radii sum. Defaults are
    the paper's fitted values."""

    kind: Literal["agnesi"] = "agnesi"
    exponent_q: float = 0.9183
    exponent_p: float = 4.5791
    amplitude: float = 1.0805
    trainable: bool = False


class SoftTransformConfig(ConfigSection):
    """A tanh clamp that flattens lengths below three quarters of the pair's
    covalent radii sum."""

    kind: Literal["soft"] = "soft"
    #: Dimensionless; divided by the width of the switching window.
    steepness: float = 4.0
    trainable: bool = False


DistanceTransformConfig = Annotated[
    NoDistanceTransformConfig | AgnesiTransformConfig | SoftTransformConfig,
    Field(discriminator="kind"),
]

# ---------------------------------------------------------------------------
# Cutoff envelope
# ---------------------------------------------------------------------------


class PolynomialCutoffConfig(ConfigSection):
    """The polynomial envelope: 1 at `r = 0`, zero with two vanishing
    derivatives at `r_max`, exactly zero beyond. The only envelope there is."""

    polynomial_order: int = Field(default=5, ge=1)


# ---------------------------------------------------------------------------
# Scale and shift
# ---------------------------------------------------------------------------

#: What a head's scale is taken from.
#:
#: * `std`: the standard deviation of the per-atom interaction energy.
#: * `rms_forces`: the root mean square of the force components.
#: * `rms_dipoles`: the root mean square of the dipole components.
#: * `none`: a scale of one.
ScalingMethod = Literal["std", "rms_forces", "rms_dipoles", "none"]

#: What its shift is: the mean per-atom interaction energy, or zero.
ShiftMethod = Literal["mean", "none"]


class ScaleShiftConfig(ConfigSection):
    """How one head's interaction energy is scaled and shifted.

    The methods only. The two numbers they give are computed from the head's
    training data by :func:`mace_core.data.resolve_scale_shift` before the model
    is built, and the model saves them with its weights.

    The default is the legacy command line's: `--model MACE` scales by the
    force RMS and does not shift. `--model ScaleShiftMACE` is
    `shift: mean`.
    """

    scale: ScalingMethod = "rms_forces"
    shift: ShiftMethod = "none"

    @model_validator(mode="after")
    def _a_dipole_scale_takes_no_energy_shift(self) -> "ScaleShiftConfig":
        if self.scale == "rms_dipoles" and self.shift != "none":
            raise ValueError(
                "scale 'rms_dipoles' scales a dipole, which a per-atom energy "
                "cannot shift; set shift to 'none'."
            )
        return self


# ---------------------------------------------------------------------------
# Readouts
# ---------------------------------------------------------------------------


class ReadoutConfig(ConfigSection):
    """How each declared observable is read out of the node features.

    Each layer read is mapped to the observable, linearly or through a gated
    middle (a linear map to ``mlp_irreps`` per head, a SiLU, and a linear map
    to the observable), and the values of the layers are summed.
    """

    #: The gated middle's irreps per head, the legacy `--MLP_irreps`. Even
    #: scalars only, in one term.
    mlp_irreps: str = "16x0e"
    #: Which layers are read out, and which of them through the gated middle.
    #: `all` reads every layer, linearly except the last of a model with more
    #: than one, which goes through the gated middle: the frozen tree's
    #: readout. `last` reads the last layer only, the same way, as the legacy
    #: `--use_last_readout_only`. `all_gated` reads every layer through the
    #: gated middle, a one-layer model included.
    layers: Literal["all", "last", "all_gated"] = "all"

    @model_validator(mode="after")
    def _the_middle_holds_even_scalars(self) -> "ReadoutConfig":
        try:
            terms = Irreps.parse(self.mlp_irreps).terms
        except IrrepsError as error:
            raise ValueError(f"mlp_irreps={self.mlp_irreps!r}: {error}") from None
        if any(irrep != Irrep(0, 1) for _, irrep in terms):
            raise ValueError(
                f"mlp_irreps={self.mlp_irreps!r} holds more than even scalars; "
                f"the gated middle applies a SiLU, which only even scalars "
                f"pass through unchanged in parity."
            )
        if len(terms) > 1:
            width = sum(mul for mul, _ in terms)
            raise ValueError(
                f"mlp_irreps={self.mlp_irreps!r} is not one term per irrep; "
                f"each head owns one block of the middle, so write it as "
                f"'{width}x0e'."
            )
        return self


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

#: The interaction blocks. Each is a different function and a trained model
#: depends on which one each layer has. The first layer reads only the element
#: embedding, and published models choose its block separately, so it can be
#: set apart from the rest.
#:
#: * `plain` applies the skip connection to the message, which replaces it.
#: * `residual` takes the skip from the layer's input and adds it after the
#:   product basis.
#: * `density` and `density_residual` are those two, dividing the messages by
#:   a density learned per atom instead of the average neighbour count.
#: * `nonlinear` conditions its radial network on both elements, normalizes
#:   by a learned density with two trained scalars, and ends in a gate. It
#:   carries its skip to the product basis, in the first layer too.
InteractionKind = Literal[
    "plain", "residual", "density", "density_residual", "nonlinear"
]


class ModelConfig(ConfigSection):
    """The model: the backbone's architecture, what it reads out and how,
    and each head's scale and shift.

    Defaults are the legacy command-line defaults. The node features of every
    layer but the last carry `num_channels` copies of each irrep up to `max_L`
    with natural parity, `0e+1o+2e+...`; the last carries only the scalars.
    """

    #: The cutoff radius in Angstrom, shared by the radial basis, the envelope
    #: and the neighbour list.
    r_max: float = Field(default=5.0, gt=0.0)
    num_interactions: int = Field(default=2, ge=1)
    num_channels: int = Field(default=128, ge=1)
    #: The highest degree of the node features.
    max_L: int = Field(default=1, ge=0)
    #: The highest degree of the edge spherical harmonics.
    max_ell: int = Field(default=3, ge=0)
    #: The body order of the product basis.
    correlation: int = Field(default=3, ge=1)
    radial_basis: RadialBasisConfig = BesselBasisConfig()
    distance_transform: DistanceTransformConfig = NoDistanceTransformConfig()
    cutoff: PolynomialCutoffConfig = PolynomialCutoffConfig()
    #: Multiply the envelope into the radial basis. Off, every interaction
    #: multiplies it into what its radial networks produce instead.
    apply_cutoff: bool = True
    #: The hidden widths of every interaction's radial network.
    radial_mlp: tuple[int, ...] = (64, 64, 64)
    #: The interaction block of every layer, the first included unless
    #: `interaction_first` names another.
    interaction: InteractionKind = "residual"
    #: The interaction block of the first layer, when it differs from
    #: `interaction`.
    interaction_first: InteractionKind | None = None
    #: What a `nonlinear` layer convolves, a whole declaration with one
    #: multiplicity for every term, such as `128x0e+128x1o`. Unset, the node
    #: features at their own width.
    edge_irreps: str | None = None
    #: Convolve only the scalars of `edge_irreps` in a `nonlinear` first layer.
    use_edge_irreps_first: bool = False
    #: Share the product basis's weights across elements.
    use_agnostic_product: bool = False
    #: The Clebsch-Gordan basis the symmetric contraction's weights are written
    #: against. Recorded with the model and never inferred from what is
    #: installed; `full` builds only on a backend that declares it.
    clebsch_gordan_basis: Literal["reduced", "full"] = "reduced"
    #: What the model computes: the observables it reads out and the inputs
    #: they are differentiated against.
    observables: ObservableCatalogue = DEFAULT_CATALOGUE
    #: How the observables are read out.
    readout: ReadoutConfig = ReadoutConfig()
    #: How each head's interaction energy is scaled and shifted, by head name.
    scale_shift: dict[HeadName, ScaleShiftConfig] = Field(
        default_factory=lambda: {DEFAULT_HEAD: ScaleShiftConfig()}, min_length=1
    )

    @model_validator(mode="after")
    def _edge_irreps_need_a_nonlinear_layer(self) -> "ModelConfig":
        """`edge_irreps` and `use_edge_irreps_first` are read by `nonlinear`
        layers only, and a setting nothing reads is refused rather than kept."""
        later_nonlinear = self.num_interactions > 1 and self.interaction == "nonlinear"
        first_nonlinear = self.interaction_of(0) == "nonlinear"
        first_reads = first_nonlinear and self.use_edge_irreps_first
        if self.edge_irreps is not None and not (later_nonlinear or first_reads):
            raise ValueError(
                "edge_irreps is set but no layer reads it: a 'nonlinear' layer "
                "after the first does, and a 'nonlinear' first layer does with "
                "use_edge_irreps_first."
            )
        if self.use_edge_irreps_first and (
            self.edge_irreps is None or not first_nonlinear
        ):
            raise ValueError(
                "use_edge_irreps_first needs edge_irreps and a 'nonlinear' first layer."
            )
        if self.edge_irreps is not None:
            try:
                edge_irreps = Irreps.parse(self.edge_irreps)
            except IrrepsError as error:
                raise ValueError(f"edge_irreps={self.edge_irreps!r}: {error}") from None
            multiplicities = sorted({mul for mul, _ in edge_irreps.terms})
            if len(multiplicities) != 1:
                raise ValueError(
                    f"edge_irreps={self.edge_irreps!r} has the multiplicities "
                    f"{multiplicities}; every term needs the same one, such as "
                    f"'128x0e+128x1o', since the convolution has one radial "
                    f"weight per path and channel."
                )
            if self.use_edge_irreps_first and not edge_irreps.multiplicity(Irrep(0, 1)):
                raise ValueError(
                    f"use_edge_irreps_first convolves the scalars of edge_irreps, "
                    f"and edge_irreps={self.edge_irreps!r} has no '0e' term."
                )
        return self

    @model_validator(mode="after")
    def _observables_fit_the_output(self) -> "ModelConfig":
        """Refuse an observable whose value would land where another one does.

        A core field of the output has one shape and one source, and the
        energy also writes `node_energies` and `interaction_energy`. An
        observable written to any of them would overwrite a value or break
        the shape, depending on the order of the declarations.
        """
        names = [spec.name for spec in self.observables.observables]
        if not names:
            raise ValueError(
                "the model declares no observable, so it would compute nothing; "
                "declare at least one, or leave `observables` out for the "
                "default catalogue."
            )
        if self.readout.layers == "last" and self.num_interactions == 1:
            raise ValueError(
                "readout.layers='last' reads the last layer only, and a model "
                "of one layer has nothing else to leave out; use "
                "layers='all'."
            )
        for spec in self.observables.observables:
            field = FIELD_BY_OBSERVABLE.get(spec.name, spec.name)
            if spec.name == ENERGY:
                if not declared_as(spec, "0e", per_atom=False):
                    raise ValueError(
                        f"the observable 'energy' is declared {spec.irreps!r}, "
                        f"{_per(spec.per_atom)}; the energy is one '0e' per "
                        f"structure, which its isolated-atom energies, scale and "
                        f"shift are added to."
                    )
            elif field == "dipole":
                if not declared_as(spec, "1o", per_atom=False):
                    raise ValueError(
                        f"the observable {spec.name!r} fills the output's "
                        f"'dipole' field, which holds one '1o' vector per "
                        f"structure; it is declared {spec.irreps!r}, "
                        f"{_per(spec.per_atom)}. Declare it '1o' per structure, "
                        f"or under another name."
                    )
            elif field in ("forces", "stress", "virials"):
                raise ValueError(
                    f"the observable {spec.name!r} names the output's {field!r} "
                    f"field, which the derivatives of the energy fill; declare "
                    f"it under another name."
                )
            elif field in CORE_FIELD_NAMES:
                raise ValueError(
                    f"the observable {spec.name!r} names the output's {field!r} "
                    f"field, which only the energy fills; declare it under "
                    f"another name."
                )
            elif spec.name == INTERACTION_ENERGY and ENERGY in names:
                raise ValueError(
                    f"the observable {spec.name!r} is an entry the declared "
                    f"energy writes; declare it under another name."
                )
        return self

    def interaction_of(self, layer: int) -> InteractionKind:
        """The interaction block layer `layer` builds, counting from 0."""
        if isinstance(layer, bool) or not isinstance(layer, int):
            raise TypeError(f"layer is an integer, not {layer!r}.")
        if not 0 <= layer < self.num_interactions:
            raise ValueError(
                f"layer {layer} is not one of the {self.num_interactions} layers "
                f"of this model, 0 to {self.num_interactions - 1}."
            )
        if layer == 0 and self.interaction_first is not None:
            return self.interaction_first
        return self.interaction


def _per(per_atom: bool) -> str:
    return "per atom" if per_atom else "per structure"
