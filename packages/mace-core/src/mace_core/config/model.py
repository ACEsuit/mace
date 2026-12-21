"""Config sections of the model schema.

The radial embedding, one section each for the radial basis, the distance
transform and the cutoff envelope, and the model section that holds them with
the backbone's architecture. A field of several kinds is a union tagged
by `kind` (`radial_basis: {kind: gaussian, num_basis: 16}`); "no transform" is
the kind `none`, not an absent key. The envelope has one kind, so its section
is a plain section without a tag.

The model section also holds the observables the model reads out and how
(`observables`, `readout`), what it adds to them and reports besides them
(`outputs`), and, per head, how that head's interaction energy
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

from collections.abc import Sequence
from typing import Annotated, Literal, NamedTuple

from pydantic import Field, field_validator, model_validator

from mace_core.clebsch_gordan.irreps import Irrep, Irreps, IrrepsError
from mace_core.config.base import ConfigSection
from mace_core.graph.layout import input_field
from mace_core.graph.schema import GRAPH_CORE
from mace_core.heads import DEFAULT_HEAD, HeadName
from mace_core.kernels.canonical import gate_irreps_problem
from mace_core.kernels.precision import Precision
from mace_core.kernels.specs import (
    BesselBasisSpec,
    ChebyshevBasisSpec,
    EnvelopePlacement,
    GaussianBasisSpec,
)
from mace_core.observables import (
    DEFAULT_CATALOGUE,
    InputSpec,
    ObservableCatalogue,
    check_observable_name,
    declared_as,
)
from mace_core.observables.grammar import parse_irreps
from mace_core.outputs import (
    CORE_FIELD_NAMES,
    ENERGY,
    FIELD_BY_OBSERVABLE,
    INTERACTION_ENERGY,
)
from mace_core.quantities import Cutoff
from mace_core.units import dipole_unit

__all__ = [
    "AgnesiTransformConfig",
    "AgnosticInteractionConfig",
    "BesselBasisConfig",
    "CategoricalFeatureConfig",
    "ChebyshevBasisConfig",
    "ContinuousFeatureConfig",
    "DistanceTransformConfig",
    "EmbeddingFeatureConfig",
    "GaussianBasisConfig",
    "InteractionConfig",
    "LayerConfig",
    "ModelConfig",
    "NoDistanceTransformConfig",
    "NoPairRepulsionConfig",
    "NonlinearInteractionConfig",
    "OutputsConfig",
    "PairRepulsionConfig",
    "PolynomialCutoffConfig",
    "RadialBasisConfig",
    "ReadoutConfig",
    "ScaleShiftConfig",
    "ScalingMethod",
    "ShiftMethod",
    "SoftTransformConfig",
    "ZBLPairRepulsionConfig",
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

    def kernel_spec(
        self, *, cutoff: float, cutoff_order: int, precision: Precision
    ) -> BesselBasisSpec:
        """The kernel specification of this basis under the polynomial
        envelope of order ``cutoff_order`` that ends at ``cutoff``, in
        Angstrom."""
        return BesselBasisSpec(
            num_basis=self.num_basis,
            cutoff=cutoff,
            cutoff_order=cutoff_order,
            trainable=self.trainable,
            precision=precision,
        )


class GaussianBasisConfig(ConfigSection):
    """Gaussians on evenly spaced centres in `[0, r_max]`."""

    kind: Literal["gaussian"] = "gaussian"
    #: At least two: the width is the spacing `r_max / (num_basis - 1)`.
    num_basis: int = Field(default=8, ge=2)
    #: Learn the centres instead of fixing them.
    trainable: bool = False

    def kernel_spec(
        self, *, cutoff: float, cutoff_order: int, precision: Precision
    ) -> GaussianBasisSpec:
        """The kernel specification of this basis under the polynomial
        envelope of order ``cutoff_order`` that ends at ``cutoff``, in
        Angstrom."""
        return GaussianBasisSpec(
            num_basis=self.num_basis,
            cutoff=cutoff,
            cutoff_order=cutoff_order,
            trainable=self.trainable,
            precision=precision,
        )


class ChebyshevBasisConfig(ConfigSection):
    """Chebyshev polynomials of the raw length; the input is not rescaled by
    `r_max`, so this basis ignores it."""

    kind: Literal["chebyshev"] = "chebyshev"
    num_basis: int = Field(default=8, ge=1)
    include_constant: bool = False  #: Start at `T_0 = 1` instead of `T_1`.

    def kernel_spec(
        self, *, cutoff: float, cutoff_order: int, precision: Precision
    ) -> ChebyshevBasisSpec:
        """The kernel specification of this basis under the polynomial
        envelope of order ``cutoff_order`` that ends at ``cutoff``, in
        Angstrom. The envelope uses ``cutoff``; the basis itself does not."""
        return ChebyshevBasisSpec(
            num_basis=self.num_basis,
            cutoff=cutoff,
            cutoff_order=cutoff_order,
            include_constant=self.include_constant,
            precision=precision,
        )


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
# Pair repulsion
# ---------------------------------------------------------------------------


class NoPairRepulsionConfig(ConfigSection):
    """The energy has no pair repulsion term."""

    kind: Literal["none"] = "none"


class ZBLPairRepulsionConfig(ConfigSection):
    """The Ziegler-Biersack-Littmark screened Coulomb repulsion, added to the
    energy. Its envelope has the polynomial order of `cutoff`.

    * `scaled` multiplies the repulsion by the head's scale before it is
      added. The repulsion is already in eV, so unscaled is the physical
      choice; a model converted from a legacy `ScaleShiftMACE` or
      `PolarMACE` was trained with it scaled.
    """

    kind: Literal["zbl"] = "zbl"
    scaled: bool = False


PairRepulsionConfig = Annotated[
    NoPairRepulsionConfig | ZBLPairRepulsionConfig,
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
# Embedding features
# ---------------------------------------------------------------------------


class _EmbeddingFeature(ConfigSection):
    #: The declared input it embeds, in `observables.inputs`: one '0e' number,
    #: per structure or per atom as the input is declared. Several numbers are
    #: several inputs and several features, so a feature is never a vector
    #: whose components the model would read as unrelated scalars.
    name: str
    #: The width it is embedded to.
    embedding_dim: int = Field(ge=1)


class CategoricalFeatureConfig(_EmbeddingFeature):
    """An integer label embedded by a table of one row per class."""

    kind: Literal["categorical"] = "categorical"
    num_classes: int = Field(ge=1)
    #: Added to the value before it is used as a row, so a label that can be
    #: negative, such as a charge, finds a row.
    offset: int = 0

    def classes(self) -> tuple[int, int]:
        """The whole numbers the input may take, from the first up to but not
        including the second: those that ``offset`` puts in the table."""
        return -self.offset, self.num_classes - self.offset


class ContinuousFeatureConfig(_EmbeddingFeature):
    """A real value embedded by a linear map, a SiLU and a linear map."""

    kind: Literal["continuous"] = "continuous"
    #: Whether the two maps carry biases.
    bias: bool = True
    #: How the value is scaled before the first map. ``standard`` subtracts
    #: the input's mean over the training data and divides by its standard
    #: deviation, both measured by
    #: :func:`~mace_core.data.statistics.measure_input_moments` before the
    #: model is built and saved with its weights, so a temperature of 300 K
    #: reaches the map at the size of a temperature of 0.03 eV. ``none``
    #: reads the value as it is, as the frozen joint embedding does.
    normalization: Literal["none", "standard"] = "standard"

    @property
    def standardized(self) -> bool:
        """Whether the value is standardized by moments measured over the
        training data."""
        return self.normalization == "standard"


EmbeddingFeatureConfig = Annotated[
    CategoricalFeatureConfig | ContinuousFeatureConfig,
    Field(discriminator="kind"),
]


# ---------------------------------------------------------------------------
# Readouts
# ---------------------------------------------------------------------------


def _parse_irreps(value: str, setting: str) -> Irreps:
    """``value`` parsed, an error naming the setting it was given for."""
    try:
        return Irreps.parse(value)
    except IrrepsError as error:
        raise ValueError(f"{setting}={value!r}: {error}") from None


class ReadoutConfig(ConfigSection):
    """How each declared observable is read out of the node features.

    Each layer read is mapped to the observables, linearly or through a gated
    middle: a linear map to the terms of ``mlp_irreps`` whose irrep the
    readout produces, a SiLU on its scalars and each higher copy scaled by the
    SiLU of a scalar of its own, and a linear map to the readout's output. The
    values of the layers are summed. A middle left with none of the output's
    irreps gives that layer no readout.
    """

    #: The gated middle's irreps per head, the legacy `--MLP_irreps`, sorted
    #: by degree, odd before even at one degree. Scalars are even.
    mlp_irreps: str = "16x0e"
    #: Which layers are read out, and which of them through the gated middle.
    #: `all` reads every layer, linearly except the last of a model with more
    #: than one, which goes through the gated middle: the frozen tree's
    #: readout. `last` reads the last layer only, the same way, as the legacy
    #: `--use_last_readout_only`. `all_gated` reads every layer through the
    #: gated middle, a one-layer model included.
    layers: Literal["all", "last", "all_gated"] = "all"

    #: Observables read out together, by one readout producing all of them.
    #: Within each irrep their copies follow the order of the group, so
    #: `[charges, polarizability, dipole]` is the frozen dielectric readout's
    #: `2x0e+1o+2e`: the charge, the polarizability's trace, the dipole and
    #: the polarizability's traceless part. An observable is in one group at
    #: most.
    groups: tuple[tuple[str, ...], ...] = ()
    #: Read an energy out of the node embedding as well, the element
    #: embedding with the feature embedding added, before any interaction; the
    #: legacy `--use_embedding_readout`, with embedding features declared. It is
    #: added unscaled, beside the isolated-atom energies.
    from_embedding: bool = False

    @model_validator(mode="after")
    def _the_middle_is_sorted_with_even_scalars(self) -> "ReadoutConfig":
        problem = gate_irreps_problem(_parse_irreps(self.mlp_irreps, "mlp_irreps"))
        if problem:
            raise ValueError(f"mlp_irreps={self.mlp_irreps!r} {problem}.")
        return self

    @model_validator(mode="after")
    def _each_observable_is_in_one_group_at_most(self) -> "ReadoutConfig":
        for group in self.groups:
            twice = _repeated(group)
            if twice:
                raise ValueError(
                    f"the readout group {list(group)} names {twice} twice."
                )
        repeated = _repeated([name for group in self.groups for name in group])
        if repeated:
            raise ValueError(f"{repeated} are in more than one readout group.")
        short = [list(group) for group in self.groups if len(group) < 2]
        if short:
            raise ValueError(f"a readout group has two members at least, got {short}.")
        return self

    def read_layers(self, num_layers: int) -> tuple[tuple[int, ...], set[int]]:
        """The indices of the layers read out of a model of ``num_layers``,
        first to last, and those of them read through the gated middle."""
        last = num_layers - 1
        read = (last,) if self.layers == "last" else tuple(range(num_layers))
        if self.layers == "all_gated":
            return read, set(read)
        return read, {last} if last > 0 else set()


#: Where the dipole's charge part comes from; see `OutputsConfig.dipole_charges`.
DipoleCharges = Literal["none", "input", "predicted"]


class OutputsConfig(ConfigSection):
    """What the model adds to the observables it reads out, and what it
    reports besides them."""

    #: Where the dipole's charge part, ``sum_i q_i r_i``, comes from. It is
    #: added to the dipole's readout in the unit the dipole is declared in,
    #: one of those :func:`~mace_core.units.dipole_unit` knows.
    #:
    #: * `none`: no charge part.
    #: * `input`: the `charges` input, the structure's own.
    #: * `predicted`: the `charges` observable, every atom of a structure
    #:   shifted by one constant so they sum to the `total_charge` input.
    #:
    #: The frozen dipole models are `input` in Debye, and the dielectric one
    #: `predicted` in e*Angstrom.
    dipole_charges: DipoleCharges = "none"
    #: `0e+2e` observables of a structure reported as the symmetric matrix
    #: they are, under their own name, and as their six components under
    #: `<name>_sh`.
    symmetric_matrices: tuple[str, ...] = ()
    #: Structure observables whose per-atom values are reported as well, by
    #: observable, under the given name. They are each atom's readout: the
    #: dipole's leave out its charge part, so a structure's dipole is their
    #: sum plus its charge part.
    atomic_contributions: dict[str, str] = Field(default_factory=dict)

    @field_validator("atomic_contributions")
    @classmethod
    def _contributions_are_reported_under_usable_names(
        cls, value: dict[str, str]
    ) -> dict[str, str]:
        for name in value.values():
            check_observable_name(name, "outputs.atomic_contributions")
        return value

    @model_validator(mode="after")
    def _no_matrix_is_named_twice(self) -> "OutputsConfig":
        twice = _repeated(self.symmetric_matrices)
        if twice:
            raise ValueError(f"outputs.symmetric_matrices names {twice} twice.")
        return self


#: The positions and the strain: the two inputs that are fields of the graph
#: core, which the derivative engine carries to the edge vectors.
_DEFAULT_INPUTS = {spec.name: spec for spec in DEFAULT_CATALOGUE.inputs}

#: The fields of the output the energy's derivatives fill, each with the
#: input it is taken against, its sign and whether it is per volume, as
#: :mod:`mace_core.units` states the conventions.
_ENERGY_DERIVATIVE_FIELDS: dict[str, tuple[str, int, bool]] = {
    "forces": ("positions", -1, False),
    "stress": ("strain", +1, True),
    "virials": ("strain", -1, False),
}


def _volume(per_volume: bool) -> str:
    return "per volume" if per_volume else "not per volume"


def _repeated(names: Sequence[str]) -> list[str]:
    """The names ``names`` holds more than once, sorted."""
    return sorted({name for name in names if names.count(name) > 1})


def _check_reported_names(
    catalogue: ObservableCatalogue, outputs: OutputsConfig
) -> None:
    """Refuse a reported value that would land where another one does.

    Besides each observable under its own name, the output reports a
    symmetric matrix's components under ``<name>_sh`` and an observable's
    per-atom values under the name ``atomic_contributions`` gives. Neither
    takes a field of the output, nor a name another value is reported under:
    a declared observable, a derivative, the energy's interaction energy or
    another of these. A derivative takes no such name either, nor a field of
    the output other than the energy's own forces, stress and virials. Two
    values with one name would leave the one written last.
    """
    reported = {
        spec.name: f"the observable {spec.name!r}" for spec in catalogue.observables
    }
    if ENERGY in reported:
        reported[INTERACTION_ENERGY] = "the energy"
    for derivative in catalogue.requested_derivatives():
        name, of = derivative.name, derivative.of
        field = FIELD_BY_OBSERVABLE.get(name, name)
        wanted = _ENERGY_DERIVATIVE_FIELDS.get(field)
        declared = (of, derivative.wrt, derivative.sign, derivative.per_volume)
        if wanted is not None and declared != (ENERGY, *wanted):
            wrt, sign, per_volume = wanted
            raise ValueError(
                f"the derivative {name!r} of {of!r} against {derivative.wrt!r} "
                f"with sign {derivative.sign}, {_volume(derivative.per_volume)}, "
                f"fills the output's {field!r} field, which holds the energy's "
                f"against {wrt!r} with sign {sign}, {_volume(per_volume)}; "
                f"declare it so, or under another name."
            )
        if wanted is None and field in CORE_FIELD_NAMES:
            raise ValueError(
                f"the derivative {name!r} of {of!r} would fill the output's "
                f"{field!r} field, which holds a quantity of its own, not a "
                f"derivative; declare it under another name."
            )
        if name in reported:
            raise ValueError(
                f"the derivative {name!r} of {of!r} and {reported[name]} would "
                f"both be reported as {name!r}; declare it under another name."
            )
        reported[name] = f"the derivative {name!r}"
    extra = [
        (f"{name}_sh", f"the components of {name!r}")
        for name in outputs.symmetric_matrices
    ] + [
        (target, f"the atoms' {name!r}")
        for name, target in outputs.atomic_contributions.items()
    ]
    for name, by in extra:
        if FIELD_BY_OBSERVABLE.get(name, name) in CORE_FIELD_NAMES:
            raise ValueError(
                f"{name!r} is a field of the output, and {by} cannot be "
                f"reported under it; choose another name."
            )
        if name in reported:
            raise ValueError(
                f"{by} and {reported[name]} would both be reported as "
                f"{name!r}; declare one of them under another name."
            )
        reported[name] = by


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------


class AgnosticInteractionConfig(ConfigSection):
    """The interaction whose radial network reads the radial basis alone.

    Two choices, each a different function a trained model depends on:

    * `residual` off, the skip connection is applied to the message, which
      replaces it. On, the skip is taken from the layer's input and added
      after the product basis. With it off in the first layer, an atom
      without neighbours has zero node features.
    * `density` on, the messages are divided by a density learned per atom
      instead of the average neighbour count.
    * `envelope` says where the cutoff envelope is multiplied in: `basis`,
      into the radial basis the radial network reads, or `output`, into what
      the network returns. Both are smooth at the cutoff, since the network
      reads the basis alone and maps zero to zero.
    """

    kind: Literal["agnostic"] = "agnostic"
    density: bool = False
    residual: bool = True
    envelope: EnvelopePlacement = "basis"


class NonlinearInteractionConfig(ConfigSection):
    """The interaction that conditions its radial network on both elements,
    normalizes by a learned density with two trained scalars, and ends in a
    gate. It carries its skip to the product basis, in the first layer too.

    The cutoff envelope always multiplies what its radial network returns.
    The network also reads the element embeddings, which do not vanish at the
    cutoff, so with the envelope on its input the energy would jump as an
    edge leaves the cutoff. That combination has no spelling here.
    """

    kind: Literal["nonlinear"] = "nonlinear"
    #: What the layer convolves, a whole declaration with one multiplicity
    #: for every term, such as `128x0e+128x1o`; in the first layer, which
    #: reads scalars, scalars only, such as `128x0e`. Unset, the node
    #: features at their own width.
    edge_irreps: str | None = None

    @model_validator(mode="after")
    def _edge_irreps_are_channels_of_one_declaration(
        self,
    ) -> "NonlinearInteractionConfig":
        if self.edge_irreps is None:
            return self
        edge_irreps = _parse_irreps(self.edge_irreps, "edge_irreps")
        multiplicities = sorted({mul for mul, _ in edge_irreps.terms})
        if len(multiplicities) != 1:
            raise ValueError(
                f"edge_irreps={self.edge_irreps!r} has the multiplicities "
                f"{multiplicities}; every term needs the same one, such as "
                f"'128x0e+128x1o', since the convolution has one radial "
                f"weight per path and channel."
            )
        return self

    def convolved(self, *, irreps_node: str, num_features: int) -> tuple[str, int]:
        """What the layer convolves: one channel's irreps, written with their
        multiplicity of one (`1x0e+1x1o`), and the width. From `edge_irreps`,
        or without it the node features the layer reads, ``irreps_node`` per
        channel at ``num_features``."""
        if self.edge_irreps is None:
            return str(Irreps.parse(irreps_node)), num_features
        one_channel, num_channels = Irreps.parse(self.edge_irreps).split_channels()
        return str(one_channel), num_channels


#: The interaction of one layer. Each kind is a different function, and a
#: trained model depends on which one each layer has.
InteractionConfig = Annotated[
    AgnosticInteractionConfig | NonlinearInteractionConfig,
    Field(discriminator="kind"),
]


class LayerConfig(ConfigSection):
    """One layer: its interaction block and its product basis. What every
    layer shares, such as the width and the radial embedding, is the model
    section's."""

    interaction: InteractionConfig = AgnosticInteractionConfig()
    #: The body order of the product basis.
    correlation: int = Field(default=3, ge=1)


class ModelConfig(ConfigSection):
    """The model: the backbone's architecture, what it reads out and how,
    and each head's scale and shift.

    Defaults are the legacy command-line defaults, except that every default
    layer is residual, the first included. The node features of every
    layer but the last carry `num_channels` copies of each irrep up to `max_L`
    with natural parity, `0e+1o+2e+...`; the last carries `num_channels`
    copies of the irreps its heads read, which the property
    `last_layer_irreps` derives from the declared observables.
    """

    #: The cutoff radius in Angstrom, shared by the radial basis, the envelope
    #: and the neighbour list.
    r_max: Cutoff = 5.0
    #: The layers, first to last. An interaction is built as written at any
    #: position, the first included.
    layers: tuple[LayerConfig, ...] = Field(
        default=(LayerConfig(), LayerConfig()), min_length=1
    )
    num_channels: int = Field(default=128, ge=1)
    #: The highest degree of the node features.
    max_L: int = Field(default=1, ge=0)
    #: The highest degree of the edge spherical harmonics.
    max_ell: int = Field(default=3, ge=0)
    radial_basis: RadialBasisConfig = BesselBasisConfig()
    distance_transform: DistanceTransformConfig = NoDistanceTransformConfig()
    cutoff: PolynomialCutoffConfig = PolynomialCutoffConfig()
    #: A short-range repulsion between each pair of atoms, added to the energy.
    pair_repulsion: PairRepulsionConfig = NoPairRepulsionConfig()
    #: The hidden widths of every interaction's radial network.
    radial_mlp: tuple[int, ...] = (64, 64, 64)
    #: Share the product basis's weights across elements.
    use_agnostic_product: bool = False
    #: The Clebsch-Gordan basis the symmetric contraction's weights are written
    #: against. Recorded with the model and never inferred from what is
    #: installed; `full` builds only on a backend that declares it.
    clebsch_gordan_basis: Literal["reduced", "full"] = "reduced"
    #: Inputs embedded beside the elements, such as the total charge: each
    #: is embedded, the embeddings are joined and projected, and the result
    #: is added to the element embedding before the first layer.
    embedding_features: tuple[EmbeddingFeatureConfig, ...] = ()
    #: What the model computes: the observables it reads out and the inputs
    #: they are differentiated against.
    observables: ObservableCatalogue = DEFAULT_CATALOGUE
    #: How the observables are read out.
    readout: ReadoutConfig = ReadoutConfig()
    #: What is added to the observables read out, and reported besides them.
    outputs: OutputsConfig = OutputsConfig()
    #: How each head's interaction energy is scaled and shifted, by head name.
    scale_shift: dict[HeadName, ScaleShiftConfig] = Field(
        default_factory=lambda: {DEFAULT_HEAD: ScaleShiftConfig()}, min_length=1
    )

    @model_validator(mode="after")
    def _readout_groups_are_declared(self) -> "ModelConfig":
        for group in self.readout.groups:
            for name in group:
                _require(self.observables, "readout.groups", "observable", name)
        return self

    @model_validator(mode="after")
    def _the_dipoles_charge_part_reads_what_is_declared(self) -> "ModelConfig":
        source = self.outputs.dipole_charges
        for read in _DIPOLE_CHARGES_READ[source]:
            _require(
                self.observables,
                "outputs.dipole_charges",
                read.kind,
                read.name,
                irreps=read.irreps,
                per_atom=read.per_atom,
            )
        if source != "none":
            units = self.observables.observable("dipole").units
            try:
                dipole_unit(units)
            except ValueError as error:
                raise ValueError(
                    f"outputs.dipole_charges={source!r} adds the charge part in "
                    f"the dipole's unit, and {error}"
                ) from None
        return self

    @model_validator(mode="after")
    def _symmetric_matrices_are_declared(self) -> "ModelConfig":
        for name in self.outputs.symmetric_matrices:
            _require(
                self.observables,
                "outputs.symmetric_matrices",
                "observable",
                name,
                irreps="0e+2e",
                per_atom=False,
            )
        return self

    @model_validator(mode="after")
    def _atomic_contributions_are_of_structure_observables(self) -> "ModelConfig":
        for name in self.outputs.atomic_contributions:
            if name == ENERGY:
                raise ValueError(
                    "outputs.atomic_contributions names 'energy', whose "
                    "per-atom values are node_energies already."
                )
            _require(
                self.observables,
                "outputs.atomic_contributions",
                "observable",
                name,
                per_atom=False,
            )
        return self

    @model_validator(mode="after")
    def _the_middle_has_only_declared_irreps(self) -> "ModelConfig":
        declared = _declared_irreps(self.observables)
        mlp_irreps = self.readout.mlp_irreps
        unused = [
            f"{multiplicity}x{irrep}"
            for multiplicity, irrep in Irreps.parse(mlp_irreps).terms
            if irrep.degree > 0 and irrep not in declared
        ]
        if unused:
            raise ValueError(
                f"readout.mlp_irreps={mlp_irreps!r} has {unused}, which no "
                f"declared observable has. A gated readout keeps only the irreps "
                f"its output has, so they would be dropped; leave them out."
            )
        return self

    @model_validator(mode="after")
    def _every_value_is_reported_under_its_own_name(self) -> "ModelConfig":
        _check_reported_names(self.observables, self.outputs)
        return self

    @model_validator(mode="after")
    def _declared_inputs_are_fields(self) -> "ModelConfig":
        """Each declared input is the positions or the strain, declared as
        the default catalogue declares them, or one a batch can carry: a name
        of its own, and a default name at the level and shape the data stores
        it with."""
        for spec in self.observables.inputs:
            default = _DEFAULT_INPUTS.get(spec.name)
            if default is None:
                try:
                    input_field(spec)
                except ValueError as error:
                    raise ValueError(f"observables.inputs: {error}") from None
            elif spec.absent_value is not None or not declared_as(
                spec, default.irreps, per_atom=default.per_atom
            ):
                raise ValueError(
                    f"observables.inputs: input {spec.name!r} is the model's "
                    f"own, and is declared {spec!r}. Declare it as the default "
                    f"catalogue does, {default!r}, or give the input a name of "
                    f"its own."
                )
        return self

    @model_validator(mode="after")
    def _features_are_named_once(self) -> "ModelConfig":
        repeated = _repeated([feature.name for feature in self.embedding_features])
        if repeated:
            raise ValueError(
                f"embedding features {repeated} are declared more than once."
            )
        return self

    @model_validator(mode="after")
    def _a_feature_is_a_declared_input(self) -> "ModelConfig":
        """A feature embeds a declared input read from the data, of one '0e'
        number."""
        declared = {spec.name: spec for spec in self.data_inputs()}
        for feature in self.embedding_features:
            spec = declared.get(feature.name)
            if spec is None and feature.name in GRAPH_CORE:
                raise ValueError(
                    f"embedding feature {feature.name!r} is named like a field "
                    f"of the graph, which cannot be embedded. The declared "
                    f"inputs that can be embedded are {sorted(declared)}."
                )
            if spec is None:
                raise ValueError(
                    f"embedding feature {feature.name!r} embeds an input read "
                    f"from the data, and {feature.name!r} is not declared in "
                    f"observables.inputs as one; declare it there with its "
                    f"irreps and per_atom. The declared inputs that can be "
                    f"embedded are {sorted(declared)}."
                )
            if parse_irreps(spec.irreps) != parse_irreps("0e"):
                raise ValueError(
                    f"embedding feature {feature.name!r} embeds one scalar, and "
                    f"the input is declared {spec.irreps!r}; declare one '0e' "
                    f"input, and one feature, for each number. Embedding a "
                    f"vector or another object that transforms is not "
                    f"supported."
                )
            if isinstance(feature, CategoricalFeatureConfig):
                _check_padding_class(feature, spec)
        return self

    @property
    def last_layer_irreps(self) -> str:
        """One channel of the node features the last layer returns: one copy
        of each node irrep a declared observable has, in the order of the
        node features.

        `1x0e` for an energy model, `1x0e+1x1o` with a dipole declared too,
        and every irrep of `max_L = 2` with a dipole and a polarizability.

        Without a declared scalar the last layer has none either, and the
        gated readout of a model of more than one layer has nothing to act
        on: that layer is not read out, and its weights never get a gradient.
        The layer is still built, so the model has the layers its config
        lists and loads a saved state of them.
        """
        declared = _declared_irreps(self.observables)
        return str(
            Irreps(
                tuple(
                    term
                    for term in Irreps.spherical_harmonics(self.max_L).terms
                    if term[1] in declared
                )
            )
        )

    @property
    def layer_irreps(self) -> tuple[str, ...]:
        """One channel of the node features each layer returns, first to
        last: every irrep of `max_L`, and `last_layer_irreps` for the last."""
        hidden = str(Irreps.spherical_harmonics(self.max_L))
        return (*[hidden] * (len(self.layers) - 1), self.last_layer_irreps)

    def input_classes(self) -> dict[str, tuple[int, int]]:
        """For each input embedded as a class, the whole numbers it may take,
        from the first up to but not including the second. A layout built with
        them refuses a structure with another value when it is built."""
        return {
            feature.name: feature.classes()
            for feature in self.embedding_features
            if isinstance(feature, CategoricalFeatureConfig)
        }

    def data_inputs(self) -> tuple[InputSpec, ...]:
        """The declared inputs except for the positions and the strain, which
        the graph core defines a field for. Each is read from the data and
        added to the batch as a field of its own."""
        return tuple(
            spec for spec in self.observables.inputs if spec.name not in _DEFAULT_INPUTS
        )

    def standardized_inputs(self) -> tuple[str, ...]:
        """The inputs embedded as standardized continuous features, whose
        moments over the training data the model is built with."""
        return tuple(
            feature.name
            for feature in self.embedding_features
            if isinstance(feature, ContinuousFeatureConfig) and feature.standardized
        )

    @model_validator(mode="after")
    def _a_derivative_is_against_an_input_the_model_reads(self) -> "ModelConfig":
        """A derivative is taken against the positions, the strain or an input
        embedded as continuous. A label is read as the row of a table, which
        no derivative passes through, and an input that is not embedded is
        not read at all."""
        features = {feature.name: feature for feature in self.embedding_features}
        for derivative in self.observables.requested_derivatives():
            if derivative.wrt in _DEFAULT_INPUTS:
                continue
            feature = features.get(derivative.wrt)
            if feature is None:
                raise ValueError(
                    f"the derivative {derivative.name!r} is taken against the "
                    f"input {derivative.wrt!r}, which the model does not read, "
                    f"so it is zero for every structure; embed "
                    f"{derivative.wrt!r} as a continuous feature, or drop the "
                    f"derivative."
                )
            if isinstance(feature, CategoricalFeatureConfig):
                raise ValueError(
                    f"embedding feature {derivative.wrt!r} is a label, read as "
                    f"the row of a table, and the derivative {derivative.name!r} "
                    f"is taken against it, which no derivative passes through; "
                    f"embed it as continuous, or drop the derivative."
                )
        return self

    @model_validator(mode="after")
    def _a_pair_repulsion_is_added_to_a_declared_energy(self) -> "ModelConfig":
        if not isinstance(self.pair_repulsion, NoPairRepulsionConfig):
            _require(self.observables, "pair_repulsion", "observable", ENERGY)
        return self

    @model_validator(mode="after")
    def _the_embedding_readout_reads_embedding_features(self) -> "ModelConfig":
        """An energy read out of the node embedding varies with the structure
        only through the embedding features."""
        if not self.readout.from_embedding:
            return self
        _require(self.observables, "readout.from_embedding", "observable", ENERGY)
        if not self.embedding_features:
            raise ValueError(
                "readout.from_embedding reads an energy out of the node "
                "embedding, which without an embedding feature is the element "
                "embedding alone: a per-element energy, which the isolated-atom "
                "energies already give. Declare an embedding feature, or drop "
                "from_embedding."
            )
        return self

    @model_validator(mode="after")
    def _the_first_layer_convolves_scalars(self) -> "ModelConfig":
        """The first layer reads the scalar node embedding, so a nonlinear
        first layer convolves scalars only."""
        interaction = self.layers[0].interaction
        if not isinstance(interaction, NonlinearInteractionConfig):
            return self
        if interaction.edge_irreps is None:
            return self
        if any(
            irrep != Irrep(0, 1)
            for _, irrep in Irreps.parse(interaction.edge_irreps).terms
        ):
            raise ValueError(
                f"layers.0.interaction.edge_irreps="
                f"{interaction.edge_irreps!r} is not scalars only; the first "
                f"layer reads the scalar node embedding. Use its scalars, "
                f"such as '128x0e'."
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
        if self.readout.layers == "last" and len(self.layers) == 1:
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
            elif field in _ENERGY_DERIVATIVE_FIELDS:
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

    @model_validator(mode="after")
    def _the_node_features_give_every_declared_irrep(self) -> "ModelConfig":
        """A readout connects an irrep only to the same irrep, so an
        observable with one no layer carries would be exactly zero there."""
        node_irreps = Irreps.spherical_harmonics(self.max_L)
        for spec in self.observables.observables:
            for _, irrep in Irreps.parse(spec.irreps).terms:
                if irrep in node_irreps:
                    continue
                subject = (
                    f"the observable {spec.name!r} declares {spec.irreps!r}, and "
                    f"max_L={self.max_L} gives the node features "
                    f"{str(node_irreps)!r}, without {irrep}"
                )
                if irrep.parity != (-1) ** irrep.degree:
                    raise ValueError(
                        f"{subject}; no max_L gives it, since the node features "
                        f"carry each degree with the parity of its spherical "
                        f"harmonic, here {Irrep(irrep.degree, (-1) ** irrep.degree)}."
                    )
                raise ValueError(f"{subject}; it needs max_L={irrep.degree} or higher.")
        return self

    @model_validator(mode="after")
    def _every_declared_irrep_is_read_out(self) -> "ModelConfig":
        """A readout connects an irrep only to the same irrep, so an irrep no
        layer read gives would be exactly zero, and a loss on it could never
        go down. A layer read linearly gives every declared irrep. A gated one
        gives those `mlp_irreps` has too, and none without scalars for its
        gate, which only the last layer can lack."""
        read, gated = self.readout.read_layers(len(self.layers))
        if not gated.issuperset(read):
            return self
        declared = _declared_irreps(self.observables)
        if Irrep(0, 1) not in declared and tuple(read) == (len(self.layers) - 1,):
            raise ValueError(
                f"readout.layers={self.readout.layers!r} reads only the last layer, "
                f"which has no scalars because no declared observable is a scalar. "
                f"The gated readout needs them, so set readout.layers='all'."
            )
        middle = {irrep for _, irrep in Irreps.parse(self.readout.mlp_irreps).terms}
        if missing := sorted(map(str, declared - middle)):
            raise ValueError(
                f"mlp_irreps={self.readout.mlp_irreps!r} lacks {missing}, which the "
                f"declared observables have and every layer read out goes through. "
                f"Add them, or set readout.layers='all'."
            )
        return self


def _declared_irreps(observables: ObservableCatalogue) -> frozenset[Irrep]:
    """Every irrep some declared observable has."""
    return frozenset().union(
        *(Irreps.parse(spec.irreps).distinct for spec in observables.observables)
    )


def _per(per_atom: bool) -> str:
    return "per atom" if per_atom else "per structure"


class _Read(NamedTuple):
    """A declaration a setting reads: its kind, name, irreps, and whether it
    is per atom."""

    kind: Literal["observable", "input"]
    name: str
    irreps: str
    per_atom: bool


#: What the dipole's charge part reads, by `outputs.dipole_charges`: the
#: dipole it is added to, and the charges it is made of.
_DIPOLE_CHARGES_READ: dict[DipoleCharges, tuple[_Read, ...]] = {
    "none": (),
    "input": (
        _Read("observable", "dipole", "1o", per_atom=False),
        _Read("input", "charges", "0e", per_atom=True),
    ),
    "predicted": (
        _Read("observable", "dipole", "1o", per_atom=False),
        _Read("observable", "charges", "0e", per_atom=True),
        _Read("input", "total_charge", "0e", per_atom=False),
    ),
}


def _require(
    catalogue: ObservableCatalogue,
    setting: str,
    kind: Literal["observable", "input"],
    name: str,
    *,
    irreps: str | None = None,
    per_atom: bool | None = None,
) -> None:
    """Refuse ``setting`` reading ``name`` unless it is a declared ``kind``,
    with ``irreps`` and per atom or not when they are given."""
    try:
        spec = getattr(catalogue, kind)(name)
    except KeyError as error:
        raise ValueError(f"{setting}: {error.args[0]}") from None
    if per_atom is None:
        return
    if irreps is None:
        if spec.per_atom == per_atom:
            return
    elif declared_as(spec, irreps, per_atom=per_atom):
        return
    shape = f"{irreps!r} {_per(per_atom)}" if irreps else _per(per_atom)
    raise ValueError(
        f"{setting} reads the {kind} {name!r}, which is not declared {shape}; "
        f"declare it so in observables."
    )


def _check_padding_class(feature: CategoricalFeatureConfig, spec: InputSpec) -> None:
    """Raises when the classes of ``feature`` do not include what a structure
    without a value carries, or, for an input every structure must carry,
    what padding writes."""
    low, high = feature.classes()
    filled = 0.0 if spec.absent_value is None else spec.absent_value
    if not (filled == round(filled) and low <= filled < high):
        carrier = (
            "padding writes 0"
            if spec.absent_value is None
            else f"a structure without a value, a padding structure included, "
            f"carries the input's absent value {filled:g}"
        )
        raise ValueError(
            f"embedding feature {feature.name!r} holds the classes {low} to "
            f"{high - 1}, and {carrier}, which is not one of them. Choose an "
            f"offset that puts it in the table, adding a class if needed, or "
            f"declare the input's absent_value as one of the classes."
        )
