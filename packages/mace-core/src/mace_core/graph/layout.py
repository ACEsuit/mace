"""What a run batches, declared once: the :class:`GraphLayout`.

The graph is the structural core of :mod:`mace_core.graph.schema` plus what
the layout declares, and nothing else: the inputs the model reads, among them
the ones it embeds, the fields its batch requirements (:mod:`mace_core.batch`)
build, and the embedding features of the data side. The targets beside it are
the observables the trainer declares, each with a label, a presence flag and a
loss weight. A model that reads no magnetic moment gets none in its batch.

An input's or a target's level comes from ``per_atom`` and its trailing shape
from the irreps, so a property declared in config becomes a batched, padded
field with no new code. A default convention name (``forces``, ``stress``)
keeps the shape its row of :class:`~mace_core.data.default_keys.DefaultKeys` gives, and
its irreps must fill that shape: three components for a vector, nine for a 3x3
tensor, or ``0e+2e`` for a symmetric one. An embedding feature is declared with
where it is stored and the shape of one value, and never takes a default
name. No model declares one: a model embeds declared inputs, which are
optional and carry an absent value, so the group has no producer left and is
kept only until the data side reads its file keys by the declared inputs.

The layout is resolved once per run and is plain data. It is not recorded
with the model: its configured parts are in the config, and its element table
is the model's, saved with the weights by the element embedding. Its batch
requirements serialize by kind and parameters and read back through the kind's
registered class, so the layout round-trips through JSON; it holds only
requirements of their kind's registered class for that reason.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Annotated, Any, Literal

from pydantic import BeforeValidator, Field, PlainSerializer, model_validator

from mace_core.config.base import ConfigSection
from mace_core.data.configuration import RESERVED_PROPERTY_NAMES
from mace_core.data.default_keys import STORAGES, DefaultKeys, Storage
from mace_core.graph.requirement import (
    HOST_VIEW_KEYS,
    BatchRequirement,
    collect_requirements,
    requirement_record,
)
from mace_core.graph.requirement_registry import (
    get_requirement_type,
    requirement_from_record,
)
from mace_core.graph.schema import (
    FLOAT,
    GRAPH_CORE,
    GRAPH_LEVEL,
    NODE_LEVEL,
    PRESENCE_SUFFIX,
    WEIGHT_SUFFIX,
    FieldSpec,
    presence_key,
    weight_key,
)
from mace_core.heads import DEFAULT_HEAD, HeadName
from mace_core.observables import DerivativeSpec, InputSpec, ObservableSpec
from mace_core.observables.grammar import irreps_dimension, parse_irreps
from mace_core.quantities import Cutoff, ElementTable

__all__ = [
    "FloatDtype",
    "GraphLayout",
    "check_core_input",
    "check_graph_key",
    "feature_field",
    "graph_layout",
    "input_field",
    "target_field",
]

#: A run's floating dtype, by name.
FloatDtype = Literal["float16", "bfloat16", "float32", "float64"]

#: The structure-level loss weight every target set carries.
STRUCTURE_WEIGHT = "weight"

#: Weights with one entry per component of their label, as develop stores them.
_WEIGHT_SHAPES: dict[str, tuple[int, ...]] = {
    member.convention_name: member.value_shape
    for member in (DefaultKeys.DIPOLE, DefaultKeys.POLARIZABILITY)
}

_CONVENTION_SHAPES: dict[str, tuple[int, ...]] = {
    member.convention_name: member.value_shape for member in DefaultKeys
}

#: The batched shape of each default convention name: its level from where
#: the data stores it, then the shape of one value.
_CONVENTION_FIELDS: dict[str, tuple[int | str, ...]] = {
    member.convention_name: (
        NODE_LEVEL if member.storage == "atom" else GRAPH_LEVEL,
        *member.value_shape,
    )
    for member in DefaultKeys
}


def _is_symmetric_rank_two(irreps: str, observable: str) -> bool:
    terms = parse_irreps(irreps, observable=observable)
    return sorted((t.degree, t.multiplicity, t.parity) for t in terms) == [
        (0, 1, "e"),
        (2, 1, "e"),
    ]


def _fills(irreps: str, name: str, shape: tuple[int, ...]) -> bool:
    """Checks if the shape matches the irrep.

    In general the size of the shape is the number of components of the
    irreps, so e.g. ``(3,)`` for ``1o``.
    One exception, for a symmetric tensor such as the stress: ``0e+2e`` has
    6 components and is stored as its full ``(3, 3)`` matrix.

    ``name`` is only for the error of irreps that do not parse.
    """
    return irreps_dimension(irreps, observable=name) == math.prod(shape) or (
        shape == (3, 3) and _is_symmetric_rank_two(irreps, name)
    )


def _value_shape(name: str, irreps: str) -> tuple[int, ...]:
    dimension = irreps_dimension(irreps, observable=name)
    if name in _CONVENTION_SHAPES:
        shape = _CONVENTION_SHAPES[name]
        if not _fills(irreps, name, shape):
            raise ValueError(
                f"{name!r} is declared with irreps {irreps!r}, which span "
                f"{dimension} components; its stored shape is {shape}. Declare "
                f"irreps that fill it."
            )
        return shape
    terms = parse_irreps(irreps, observable=name)
    scalar = len(terms) == 1 and terms[0].degree == 0 and terms[0].multiplicity == 1
    return () if scalar else (dimension,)


def _declared(
    per_atom: bool,
    value_shape: tuple[int, ...],
    absent: float | None,
    classes: tuple[int, int] | None = None,
) -> FieldSpec:
    """A float field with one row per atom if ``per_atom``, else one per
    structure, each row of shape ``value_shape``."""
    level = NODE_LEVEL if per_atom else GRAPH_LEVEL
    return FieldSpec(
        shape=(level, *value_shape),
        dtype=FLOAT,
        absent_value=absent,
        classes=classes,
    )


def input_field(spec: InputSpec, classes: tuple[int, int] | None = None) -> FieldSpec:
    """Translate a declared input into the description of its batch tensor:
    its level, the shape of one value and what a structure without it
    carries. The model's embedding of the input reads the same field.
    ``classes`` are the whole numbers it may take, for an input the model
    embeds as a class.

    Raises:
        ValueError: if the name is a key of the graph core or a field of a
            structure, or is a default property
            declared with another shape or level than the data stores it with.
    """
    shape = _value_shape(spec.name, spec.irreps)
    field = _declared(spec.per_atom, shape, spec.absent_value, classes)
    _check_input_field(spec.name, field)
    return field


def _value_sizes(field: FieldSpec) -> tuple[int, ...]:
    """The shape of one value of a field of the graph core."""
    return tuple(int(size) for size in field.shape[1:])


def check_core_input(spec: InputSpec) -> None:
    """Check an input declared under the name of a graph field, such as
    ``positions`` or ``cell``. A derivative against it is taken against that
    field, so the declaration has to agree with the field.

    Raises:
        ValueError: if the field is not floating (``batch``), is not at the
            declared level (``positions`` declared per structure, or
            ``shifts``, which is per edge), or does not hold the declared
            irreps (``cell`` declared ``1o``).
    """
    field = GRAPH_CORE[spec.name]
    level = NODE_LEVEL if spec.per_atom else GRAPH_LEVEL
    if (
        field.dtype != FLOAT
        or field.shape[0] != level
        or not _fills(spec.irreps, spec.name, _value_sizes(field))
    ):
        raise ValueError(
            f"input {spec.name!r} is the graph field of that name, a "
            f"{field.dtype} of shape {field.shape}, and is declared "
            f"{'per atom' if spec.per_atom else 'per structure'} with irreps "
            f"{spec.irreps!r}. Declare it as that field is, or give the "
            f"input a name of its own."
        )


def _check_input_field(name: str, field: FieldSpec) -> None:
    """Raises if ``name`` cannot be the batch key of an input, or ``field``
    is not a float per atom or per structure in the shape the data stores a
    default property with."""
    check_graph_key(name, "input")
    if name in RESERVED_PROPERTY_NAMES:
        raise ValueError(
            f"input {name!r} is named like a field of a structure, which holds "
            f"its own value under it. Give the input a name of its own."
        )
    _check_declared(name, field, "input")
    if field.classes is not None and len(field.shape) != 1:
        raise ValueError(
            f"input {name!r} is given classes and has shape {field.shape}; a "
            f"class is one number per atom or per structure."
        )


def target_field(declaration: ObservableSpec | DerivativeSpec) -> FieldSpec:
    """The batched label of a declared observable or of a derivative the
    catalogue resolved.

    Raises:
        ValueError: for irreps that do not fill a default name's shape, or a
            derivative whose irreps the catalogue does not know, which is one
            of a quantity that is not a single scalar.
    """
    if declaration.irreps is None:
        raise ValueError(
            f"{declaration.name!r} is the derivative of a quantity that is not "
            f"a single scalar, so its label has no known shape and cannot be "
            f"batched."
        )
    if isinstance(declaration, DerivativeSpec) and declaration.wrt in GRAPH_CORE:
        # A gradient has the shape of what it is taken against.
        shape = _value_sizes(GRAPH_CORE[declaration.wrt])
    else:
        shape = _value_shape(declaration.name, declaration.irreps)
    return _declared(declaration.per_atom, shape, 0.0)


def feature_field(name: str, storage: Storage, value_shape: Sequence[int]) -> FieldSpec:
    """The batched field of embedding feature ``name``, stored per ``atom`` or
    per ``graph``, with the shape of one value: ``()`` for one number, such as
    a class label, ``(width,)`` for a vector. It is floating. A model embeds
    declared inputs instead, whose field is :func:`input_field`'s.

    Raises:
        ValueError: for a storage other than ``atom`` or ``graph``, or a size
            that is not a positive integer.
    """
    if storage not in STORAGES:
        raise ValueError(
            f"feature {name!r} is declared per {storage!r}; use 'atom' or 'graph'."
        )
    value_shape = tuple(value_shape)
    _check_feature_width(name, value_shape)
    level = NODE_LEVEL if storage == "atom" else GRAPH_LEVEL
    return FieldSpec(shape=(level, *value_shape), dtype=FLOAT)


def _check_feature_width(name: str, value_shape: tuple[object, ...]) -> None:
    if not all(type(size) is int and size > 0 for size in value_shape):
        raise ValueError(
            f"feature {name!r} is declared with value shape {value_shape}; each "
            f"size is a positive integer."
        )


def _check_feature(name: str, spec: FieldSpec) -> None:
    """A feature is named apart from the default properties, floating, per atom
    or per structure, of a positive width, and carried by every structure with
    nothing to stand in for it."""
    if name in _CONVENTION_FIELDS:
        raise ValueError(
            f"feature {name!r} is named like a default property. Give the "
            f"feature a name of its own."
        )
    if spec.dtype != FLOAT or spec.shape[0] not in (NODE_LEVEL, GRAPH_LEVEL):
        raise ValueError(
            f"feature {name!r} is declared as {spec.dtype} of shape "
            f"{spec.shape}; a feature is floating, per atom or per structure."
        )
    _check_feature_width(name, spec.shape[1:])
    if not spec.required or spec.absent_value != 0.0:
        raise ValueError(
            f"feature {name!r} is declared with required={spec.required} and "
            f"absent_value={spec.absent_value}; every structure carries a "
            f"feature, and padding writes zero."
        )


def check_graph_key(name: str, kind: str) -> None:
    """Raises if ``name`` is empty or clashes with a key the graph already
    uses."""
    if not name or not name.strip():
        raise ValueError(f"a declared {kind} has an empty name.")
    if name in GRAPH_CORE:
        raise ValueError(
            f"{kind} {name!r} is named like a key of the graph core. Give it a "
            f"name of its own."
        )
    if name.endswith(PRESENCE_SUFFIX) or name.endswith(WEIGHT_SUFFIX):
        raise ValueError(
            f"{kind} {name!r} ends like a presence flag or a loss weight. Give "
            f"it a name of its own."
        )


def _check_declared(name: str, spec: FieldSpec, kind: str) -> None:
    """A declared input or target is floating, per atom or per structure, and
    a default name keeps the level and shape the data stores it with."""
    if spec.dtype != FLOAT or spec.shape[0] not in (NODE_LEVEL, GRAPH_LEVEL):
        raise ValueError(
            f"{kind} {name!r} is declared as {spec.dtype} of shape "
            f"{spec.shape}; a declared {kind} is floating, per atom or per "
            f"structure."
        )
    stored = _CONVENTION_FIELDS.get(name)
    if stored is not None and spec.shape != stored:
        raise ValueError(
            f"{kind} {name!r} is declared with shape {spec.shape}; the data "
            f"stores it as {stored}. Declare it with per_atom="
            f"{stored[0] == NODE_LEVEL} and irreps that fill it."
        )


def _read_requirements(value: Any) -> tuple[BatchRequirement, ...]:
    """Requirements, or their records, deduplicated in canonical order. One
    requirement is refused rather than iterated: a pydantic model iterates
    over its parameters."""
    if isinstance(value, str | bytes | Mapping | BatchRequirement) or not isinstance(
        value, Iterable
    ):
        raise ValueError(
            f"requirements is {value!r}; it is a list of batch requirements."
        )
    return collect_requirements(
        item if isinstance(item, BatchRequirement) else requirement_from_record(item)
        for item in value
    )


def _write_requirements(
    requirements: tuple[BatchRequirement, ...],
) -> list[dict[str, Any]]:
    return [requirement_record(requirement) for requirement in requirements]


def _class_path(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


#: A layout's batch requirements, as a canonical tuple: equal ones once,
#: sorted, so the record is stable. A tuple rather than a frozenset because a
#: config section's export keeps its order.
Requirements = Annotated[
    tuple[BatchRequirement, ...],
    BeforeValidator(_read_requirements),
    PlainSerializer(_write_requirements, return_type=list),
]


class GraphLayout(ConfigSection):
    """What a run batches, as plain data that round-trips through JSON.

    Frozen: its fields cannot be reassigned, and a change is a new layout. Every
    construction path, :func:`graph_layout` or a record read back, is checked
    the same way.

    Attributes:
        atomic_numbers: The model's element table. A structure's elements
            are checked against it, so its order plays no part here.
        heads: The model's head names, in order; a structure's ``head`` is
            the index of its head here.
        cutoff: The neighbour cutoff, Angstrom. A list searched with another
            cutoff is refused.
        float_dtype: The floating dtype every ``"float"`` field carries.
        inputs: The model's declared inputs, by name. A structure without a
            value for one carries its absent value.
        features: The data side's embedding features, by name. Every
            structure carries a value for each. A model embeds declared
            inputs, never these.
        targets: The trainer's declared labels, by name. Each carries a
            presence flag and a loss weight beside it.
        requirements: The batch requirements of the model and of its kernel
            backend, each built once. Their fields are built on the padded
            batch; a batch carries all of one requirement's fields or none,
            the latter until it is built.
    """

    atomic_numbers: ElementTable
    heads: tuple[HeadName, ...]
    cutoff: Cutoff
    float_dtype: FloatDtype = "float64"
    inputs: dict[str, FieldSpec] = Field(default_factory=dict)
    features: dict[str, FieldSpec] = Field(default_factory=dict)
    targets: dict[str, FieldSpec] = Field(default_factory=dict)
    requirements: Requirements = ()

    @model_validator(mode="after")
    def _validate(self) -> GraphLayout:
        if not self.heads or len(set(self.heads)) != len(self.heads):
            raise ValueError(
                f"the head list {list(self.heads)} is empty or repeats a head; "
                f"each head has one name and one index."
            )
        for kind, fields in (
            ("feature", self.features),
            ("target", self.targets),
        ):
            for name in fields:
                check_graph_key(name, kind)
        for name, spec in self.inputs.items():
            _check_input_field(name, spec)
        for name, spec in self.features.items():
            _check_feature(name, spec)
        for name, spec in self.targets.items():
            _check_declared(name, spec, "target")
        if STRUCTURE_WEIGHT in self.targets:
            raise ValueError(
                f"target {STRUCTURE_WEIGHT!r} is named like the loss weight of a "
                f"whole structure, which the targets already carry. Give it a "
                f"name of its own."
            )
        self._check_requirements()
        groups = (self.inputs, self.features, self.targets, self.requirement_fields())
        for position, first in enumerate(groups):
            for second in groups[position + 1 :]:
                shared = sorted(set(first) & set(second))
                if shared:
                    raise ValueError(
                        f"{shared} are declared twice, as two of an input, a "
                        f"feature, a target and a batch-requirement field. Each "
                        f"name is one field."
                    )
        return self

    def _check_requirements(self) -> None:
        """Each requirement reads only the host view's keys and the declared
        per-structure inputs, its fields are named as declared ones are, and
        it is of its kind's registered class, which is what its record reads
        back as. Resolving a kind imports nothing new: its class is imported
        already."""
        readable = HOST_VIEW_KEYS | {
            name for name, spec in self.inputs.items() if spec.level() == GRAPH_LEVEL
        }
        for requirement in self.requirements:
            unreadable = sorted(set(requirement.reads()) - readable)
            if unreadable:
                raise ValueError(
                    f"{requirement!r} reads {unreadable}. A requirement reads "
                    f"{sorted(readable)}: the batch's host arrays that depend on "
                    f"neither positions nor parameters, and its declared "
                    f"per-structure inputs."
                )
            for name in requirement.batch_fields():
                check_graph_key(name, "batch-requirement field")
            registered = get_requirement_type(requirement.kind)
            if registered is not type(requirement):
                raise ValueError(
                    f"{requirement!r} is a {_class_path(type(requirement))}, and "
                    f"the kind {requirement.kind!r} is registered as "
                    f"{_class_path(registered)}. A layout records a requirement "
                    f"by kind and reads it back as the registered class; use "
                    f"that class, or register this one under a kind of its own."
                )

    def requirement_fields(self) -> dict[str, FieldSpec]:
        """Every field the requirements build, by name."""
        return {
            name: spec
            for requirement in self.requirements
            for name, spec in requirement.batch_fields().items()
        }

    def requirement_groups(self) -> tuple[frozenset[str], ...]:
        """The field names of each requirement: each comes all together."""
        return tuple(frozenset(r.batch_fields()) for r in self.requirements)

    def own_dims(self) -> dict[str, int]:
        """The requirements' own dimensions, with their floors."""
        return {
            name: floor
            for requirement in self.requirements
            for name, floor in requirement.own_dims().items()
        }

    def graph_fields(self) -> dict[str, FieldSpec]:
        """Every key the graph may carry: core, inputs, features and requirement
        fields."""
        return {
            **GRAPH_CORE,
            **self.inputs,
            **self.features,
            **self.requirement_fields(),
        }

    def target_fields(self) -> dict[str, FieldSpec]:
        """Every key of the targets: each label, its presence flag and its
        weight, and the structure weight."""
        fields = {STRUCTURE_WEIGHT: FieldSpec(shape=(GRAPH_LEVEL,), dtype=FLOAT)}
        for name, spec in self.targets.items():
            fields[name] = spec
            fields[presence_key(name)] = FieldSpec(shape=spec.shape[:1], dtype="bool")
            fields[weight_key(name)] = FieldSpec(
                shape=(GRAPH_LEVEL, *_WEIGHT_SHAPES.get(name, ())), dtype=FLOAT
            )
        return fields


def _unique(names: Iterable[str], kind: str) -> None:
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise ValueError(
                f"{kind} {name!r} is declared twice. Declare each name once, "
                f"so no declaration depends on the order it was given in."
            )
        seen.add(name)


def graph_layout(
    atomic_numbers: Iterable[int],
    *,
    cutoff: float,
    heads: Sequence[str] = (DEFAULT_HEAD,),
    float_dtype: FloatDtype = "float64",
    inputs: Iterable[InputSpec] = (),
    features: Mapping[str, tuple[Storage, Sequence[int]]] | None = None,
    targets: Iterable[ObservableSpec | DerivativeSpec] = (),
    requirements: Iterable[BatchRequirement] = (),
    classes: Mapping[str, tuple[int, int]] | None = None,
) -> GraphLayout:
    """The layout of a run, from what the model and the trainer declare.

    Args:
        atomic_numbers: The model's element table, read from the model that
            uses it so that every structure is checked against the table
            the model was built or loaded with. An array or a tensor, such as
            the element embedding's buffer, is read through its ``tolist``.
        cutoff: The neighbour cutoff, Angstrom.
        heads: The model's head names, in order.
        float_dtype: The run's floating dtype.
        inputs: The inputs the model reads.
        features: The data side's embedding features, by name: where each is
            stored, ``atom`` or ``graph``, and the shape of one value, such as
            ``("atom", ())`` for a class label per atom. A model's embedded
            features are among ``inputs``, not here.
        targets: The observables and derivatives the trainer fits.
        requirements: The batch requirements of the model and of its kernel
            backend; equal ones are built once.
        classes: For each input the model embeds as a class, the whole
            numbers it may take, as
            :meth:`~mace_core.config.model.ModelConfig.input_classes` gives
            them. A structure with another value is refused when it is built.

    Raises:
        ValueError: if a name is declared twice, a feature has the name of an
            input, or the layout is invalid.
    """
    inputs, targets = tuple(inputs), tuple(targets)
    features = dict(features or {})
    classes = dict(classes or {})
    undeclared = sorted(set(classes) - {spec.name for spec in inputs})
    if undeclared:
        raise ValueError(
            f"classes are given for {undeclared}, which are not declared "
            f"inputs; a class is read from a declared input."
        )
    _unique([spec.name for spec in inputs], "input")
    _unique([spec.name for spec in targets], "target")
    tolist = getattr(atomic_numbers, "tolist", None)
    return GraphLayout(
        atomic_numbers=tuple(tolist() if callable(tolist) else atomic_numbers),
        heads=tuple(heads),
        cutoff=cutoff,
        float_dtype=float_dtype,
        inputs={
            spec.name: input_field(spec, classes.get(spec.name)) for spec in inputs
        },
        features={
            name: feature_field(name, storage, value_shape)
            for name, (storage, value_shape) in features.items()
        },
        targets={spec.name: target_field(spec) for spec in targets},
        requirements=requirements,
    )
