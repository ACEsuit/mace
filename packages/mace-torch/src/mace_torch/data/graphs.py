"""From a parsed structure to the two things a training step needs.

A :class:`~mace_core.data.configuration.Configuration` is what a file says. A
graph is what the model reads, and a target set is what the loss compares
against. They are built together here, in one pass over the structure, because
they have to agree: a graph whose nodes were reordered against its forces is a
run that trains on noise and reports nothing.

**The two are kept apart.** The graph is exactly what its
:class:`~mace_core.graph.GraphLayout` declares, the model's input and nothing
else; the reference values live beside it. The frozen tree puts both in one
object and then has to remember which keys the model may read, which is how a
label reaches a forward pass.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import prod

import numpy as np
from mace_core.data.configuration import Configuration
from mace_core.elements import AtomicNumberTable
from mace_core.elements.default_keys import DefaultKeys, Storage
from mace_core.graph import GRAPH_CORE, GraphLayout, graph_layout, graph_sample
from mace_core.graph.layout import ENGINE_INPUTS, FloatDtype
from mace_core.neighbors import NeighborListBackend, get_neighborhood
from mace_core.observables import InputSpec, RequestedOutputs, irreps_dimension

from mace_torch.neighbors import resolve_neighbor_backend

__all__ = [
    "FeatureDeclaration",
    "MissingTargetError",
    "TargetSpec",
    "graph_from_configuration",
    "layout_for",
    "target_specs",
    "targets_from_configuration",
]

#: An embedding feature as a caller declares it: where it is stored, alone for
#: one number per atom or structure, or with the shape of one value.
FeatureDeclaration = Storage | tuple[Storage, Sequence[int]]


class MissingTargetError(KeyError):
    """A declared observable no structure in the dataset carries a value for."""


@dataclass(frozen=True)
class TargetSpec:
    """One reference quantity the loss compares a model output against.

    Attributes:
        name: The key, in the convention names the data layer resolved to.
        per_atom: Whether the value has one row per atom. It decides how the
            value is joined into a batch, and getting it wrong is silent: a
            per-graph quantity concatenated per node gives an array of the
            right dtype and the wrong length.
        value_shape: Shape of one atom's or structure's value. Missing labels
            use the same shape with zero weight. A scalar has shape ``()``.
            Labels and model outputs both put the atom or structure rows first.
    """

    name: str
    per_atom: bool
    value_shape: tuple[int, ...]


def target_specs(requested: RequestedOutputs) -> tuple[TargetSpec, ...]:
    """What a run that asked for these outputs trains against.

    Driven by what the configuration requested, not by what the catalogue
    declares. ``energy`` carries a stress derivative whether or not anyone
    asked for one, and reading the declaration instead would demand a stress
    from every dataset.
    """
    conventions = {key.convention_name: key.value_shape for key in DefaultKeys}
    specs = [
        TargetSpec(
            observable.name,
            observable.per_atom,
            conventions.get(
                observable.name,
                () if observable.is_scalar else (observable.dimension,),
            ),
        )
        for observable in requested.observables
    ]
    for observable in requested.observables:
        for request in observable.derivatives:
            name = observable.derivative_name(request.wrt)
            if name in requested.derivatives:
                shape = conventions.get(name)
                if shape is None:
                    shape = _input_shape(requested, request.wrt)
                    if not observable.is_scalar:
                        components = prod(
                            conventions.get(observable.name, (observable.dimension,))
                        )
                        shape = (components, *shape)
                specs.append(
                    TargetSpec(
                        name,
                        requested.per_atom_derivative(request.wrt, observable),
                        shape,
                    )
                )
    return tuple(specs)


def _input_shape(requested: RequestedOutputs, name: str) -> tuple[int, ...]:
    """A gradient's trailing axes, including Cartesian strain and matrix inputs."""
    graph_key = {"pos": "positions", "strain": "displacement"}.get(name, name)
    if graph_key in GRAPH_CORE:
        return tuple(int(size) for size in GRAPH_CORE[graph_key].shape[1:])
    conventions = {key.convention_name: key.value_shape for key in DefaultKeys}
    if name in conventions:
        return conventions[name]
    for spec in requested.inputs:
        if spec.name == name:
            dimension = irreps_dimension(spec.irreps, observable=name)
            return () if dimension == 1 else (dimension,)
    raise ValueError(
        f"derivative input {name!r} has no declared shape; resolve the request "
        "with its ObservableCatalogue before building training targets"
    )


def layout_for(
    z_table: AtomicNumberTable,
    *,
    cutoff: float,
    heads: Sequence[str],
    float_dtype: FloatDtype = "float64",
    inputs: Iterable[InputSpec] = (),
    features: Mapping[str, FeatureDeclaration] | None = None,
) -> GraphLayout:
    """The graph layout of a run: the model's element table, cutoff and heads,
    the inputs it reads and its embedding features. Labels are not in it; the
    targets are built beside the graph by :func:`targets_from_configuration`.

    An input the derivative engine creates (``pos``, ``strain``) is left out,
    and so is an input also declared as a feature, which the feature carries.
    """
    declared = {
        name: (value, ()) if isinstance(value, str) else (value[0], tuple(value[1]))
        for name, value in (features or {}).items()
    }
    return graph_layout(
        z_table.zs,
        cutoff=cutoff,
        heads=tuple(heads),
        float_dtype=float_dtype,
        inputs=[
            spec
            for spec in inputs
            if spec.name not in ENGINE_INPUTS and spec.name not in declared
        ],
        features=declared,
    )


def graph_from_configuration(
    configuration: Configuration,
    *,
    cutoff: float,
    z_table: AtomicNumberTable,
    head: int = 0,
    features: Mapping[str, FeatureDeclaration] | None = None,
    inputs: Iterable[InputSpec] = (),
    neighbor_backend: NeighborListBackend | None = None,
    layout: GraphLayout | None = None,
) -> dict[str, np.ndarray]:
    """One structure's graph, as its layout declares it.

    Args:
        configuration: The parsed structure.
        cutoff: The neighbour radius, in Angstrom.
        z_table: The element table. Present so that an element the model was
            not built for is refused here rather than at the first forward.
        head: Which head this structure belongs to, as a position in the
            model's head list.
        features: The embedding features, by name. A declared feature missing
            from the structure is refused; it has no default.
        inputs: The inputs the model reads. A structure without a value for
            one carries its absent value.
        neighbor_backend: The resolved neighbour-list backend.
        layout: The run's layout, used instead of one built from the
            arguments above.

    Raises:
        SampleError: if the structure cannot become a sample, naming it.
    """
    layout = layout or layout_for(
        z_table,
        cutoff=cutoff,
        heads=(configuration.head,),
        inputs=inputs,
        features=features,
    )
    neighbors = get_neighborhood(
        configuration.positions,
        layout.cutoff,
        pbc=configuration.pbc,
        cell=configuration.cell,
        backend=neighbor_backend or resolve_neighbor_backend(),
    )
    sample, _ = graph_sample(configuration, neighbors, layout)
    sample["head"] = np.int64(head)
    return sample


def targets_from_configuration(
    configuration: Configuration, specs: Sequence[TargetSpec], num_atoms: int
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """The reference values and how much each counts, for one structure.

    A per-graph value gets a leading axis of one, so every target joins along
    axis zero whether it is one number per structure or three per atom. Without
    it the two kinds need two code paths in the collation, and the one that is
    wrong stays quiet.

    **A property this structure does not carry becomes zeros with weight
    zero**, rather than an error. A fitting database that labels energies for
    everything and forces for a tenth of it is ordinary, and refusing it would
    mean splitting it into two runs. The weight is what makes the term
    contribute nothing: not a mask a loss has to remember to apply, and not a
    NaN. A property no structure anywhere carries is a different thing, and the
    stage that reads the dataset refuses that one.

    Returns:
        The values, and the weight each carries for this structure. The weight
        is the configuration's own when it names one, one when it does not, and
        zero when the value is absent.
    """
    values: dict[str, np.ndarray] = {}
    weights: dict[str, float] = {}
    properties: Mapping[str, object] = configuration.properties
    for spec in specs:
        value = properties.get(spec.name)
        shape = (num_atoms if spec.per_atom else 1, *spec.value_shape)
        if value is None:
            values[spec.name] = np.zeros(shape, dtype=float)
            weights[spec.name] = 0.0
            continue
        array = np.asarray(value, dtype=float)
        if array.size != prod(shape) or (
            spec.per_atom and (array.ndim == 0 or array.shape[0] != num_atoms)
        ):
            raise ValueError(
                f"target {spec.name!r} has shape {array.shape}; expected "
                f"{shape} with atom/graph rows first "
                "(trailing axes may be flattened)"
            )
        values[spec.name] = array.reshape(shape)
        weights[spec.name] = float(configuration.property_weights.get(spec.name, 1.0))
    return values, weights
