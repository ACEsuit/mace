"""One readout per declared observable or group of them, one per head.

A readout is built from :class:`~mace_core.observables.ObservableSpec`
declarations: their irreps and nothing else decide what the readout produces.
Observables read out together share every map, the frozen dielectric model's
charge, dipole and polarizability among them; :func:`group_irreps` lays them
out. A readout reads every layer's node features and returns one contribution
per layer, which the caller sums: the frozen tree's site energy is a sum over
layers, and a readout of the last layer alone is a different model.

A gated layer is read out through the terms of the configured middle whose
irrep the output has: the scalars through a SiLU and every higher copy scaled
by the SiLU of a scalar of its own, as the frozen tree's gated readouts do.

**Each head has its own readout.** Heads share the backbone and nothing after
it. Each head's maps are built as a one-head model's, so a head is
parameterized, initialized and trained the same whatever number of heads the
model has, and a head starts from another model's by loading that head's
canonical state. The frozen tree instead stacks the heads in one map and
masks the gated middle, so its second gated map's ``1/sqrt(fan_in)`` counts
every head: a multi-head legacy model starts each head's gated readout
``sqrt(n_heads)`` times smaller, and adding a head changes the effective
scale of the others. Every head reads every node, and each node keeps its own
head's values.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import cast

import torch
from mace_core.clebsch_gordan import symmetric_matrix_basis
from mace_core.clebsch_gordan.irreps import Irrep, Irreps
from mace_core.config.model import ReadoutConfig
from mace_core.kernels.canonical import gate_order
from mace_core.kernels.precision import Precision
from mace_core.kernels.specs import LinearSpec
from mace_core.observables import ObservableSpec
from torch import Tensor, nn

from mace_torch.kernels import segment_sum
from mace_torch.nn.backbone import NodeFeatures
from mace_torch.nn.gate import Gate, gate_input_irreps

__all__ = [
    "ObservableGroup",
    "ObservableModule",
    "ObservableReadout",
    "gated_middle",
    "group_irreps",
]


def group_irreps(
    declarations: Sequence[ObservableSpec],
) -> tuple[str, dict[str, list[int]]]:
    """The declaration a readout of ``declarations`` produces, and where each
    one's components sit in it.

    One term per irrep, sorted by degree, odd before even at one degree; within
    a term, the copies of the observables in the order of ``declarations``. So
    ``charges`` (``0e``), ``polarizability`` (``0e+2e``) and ``dipole``
    (``1o``) read out together are ``2x0e+1x1o+1x2e``.

    Returns:
        The declaration, and per observable the columns of its components,
        in the order of its own declaration.
    """
    copies: dict[Irrep, int] = {}
    for declaration in declarations:
        for multiplicity, irrep in Irreps.parse(declaration.irreps).terms:
            copies[irrep] = copies.get(irrep, 0) + multiplicity
    order = sorted(copies, key=gate_order)
    # Per irrep, the first of its columns no observable has taken yet.
    next_column: dict[Irrep, int] = {}
    offset = 0
    for irrep in order:
        next_column[irrep] = offset
        offset += copies[irrep] * irrep.dimension
    columns: dict[str, list[int]] = {}
    for declaration in declarations:
        own: list[int] = []
        for multiplicity, irrep in Irreps.parse(declaration.irreps).terms:
            width = multiplicity * irrep.dimension
            own.extend(range(next_column[irrep], next_column[irrep] + width))
            next_column[irrep] += width
        columns[declaration.name] = own
    return "+".join(f"{copies[irrep]}x{irrep}" for irrep in order), columns


def gated_middle(mlp_irreps: str, irreps_out: str) -> str:
    """The terms of ``mlp_irreps`` whose irrep ``irreps_out`` has, as the
    frozen tree's gated readouts keep them; ``""`` when none is left."""
    produced = {irrep for _, irrep in Irreps.parse(irreps_out).terms}
    return "+".join(
        f"{multiplicity}x{irrep}"
        for multiplicity, irrep in Irreps.parse(mlp_irreps).terms
        if irrep in produced
    )


class _GatedReadout(nn.Module):
    """A linear map to the gate's input, the gate, and a linear map to the
    output."""

    def __init__(
        self,
        backend,
        irreps_in: str,
        middle: str,
        irreps_out: str,
        precision: Precision,
    ) -> None:
        super().__init__()
        self.linear_in = backend.make_linear(
            LinearSpec(
                irreps_in=irreps_in,
                irreps_out=gate_input_irreps(middle),
                precision=precision,
            )
        )
        self.activation = Gate(middle, gate_activation="silu")
        self.linear_out = backend.make_linear(
            LinearSpec(irreps_in=middle, irreps_out=irreps_out, precision=precision)
        )

    def forward(self, features: Tensor) -> Tensor:
        return self.linear_out(self.activation(self.linear_in(features)))


class _HeadReadout(nn.Module):
    """One head's readout: one map per layer read."""

    def __init__(self, maps: Sequence[nn.Module]):
        super().__init__()
        self.maps = nn.ModuleList(maps)

    def forward(self, read: Sequence[Tensor]) -> list[Tensor]:
        """One contribution per layer read, ``read`` holding those layers'
        node features in order."""
        return [
            readout(features) for readout, features in zip(self.maps, read, strict=True)
        ]


class ObservableReadout(nn.Module):
    """The readout of one observable or of several read out together, one
    contribution per layer read.

    Args:
        backend: The kernel backend. Consulted at construction only.
        declarations: The observables, one for a readout of its own.
        layer_irreps: Each layer's node-feature declaration, whole, as the
            backbone reports it.
        num_heads: How many heads the model has.
        readout: Which layers are read, which of them through the gated
            middle, and the middle.
        precision: The dtype every op is built at.

    ``heads[h].maps`` holds head ``h``'s maps, one per layer read, in the
    order of :attr:`used_layer_indices`, each producing the layout of
    :func:`group_irreps`. A layer whose readout would be identically zero is
    not read out: a gated middle that keeps none of the output's irreps, or a
    gate without scalars in its input.

    Raises:
        ValueError: If a declared irrep is given by none of the layers read. A
            readout connects an irrep only to the same irrep, so it would be
            exactly zero there, and a loss on it could never go down.
    """

    component_order: Tensor

    def __init__(
        self,
        backend,
        declarations: Sequence[ObservableSpec],
        layer_irreps: Sequence[str],
        num_heads: int,
        readout: ReadoutConfig,
        precision: Precision,
    ) -> None:
        super().__init__()
        irreps, components = group_irreps(declarations)
        middle = gated_middle(readout.mlp_irreps, irreps)
        last_layer_index = len(layer_irreps) - 1
        wanted_layers = (
            (last_layer_index,)
            if readout.layers == "last"
            else tuple(range(last_layer_index + 1))
        )
        if readout.layers == "all_gated":
            gated_layers = set(wanted_layers)
        else:
            gated_layers = {last_layer_index} if last_layer_index > 0 else set()
        reachable_irreps = {
            layer: _reachable_irreps(
                layer_irreps[layer], irreps, middle, gated=layer in gated_layers
            )
            for layer in wanted_layers
        }
        #: The layers read out, in order: those whose readout is not zero.
        self.used_layer_indices = tuple(
            layer for layer in wanted_layers if reachable_irreps[layer]
        )
        _check_reachable(
            declarations,
            irreps,
            set().union(*reachable_irreps.values()),
            [layer_irreps[layer] for layer in wanted_layers],
            (
                f"{middle or 'nothing'!r} kept of mlp_irreps={readout.mlp_irreps!r}"
                if gated_layers & set(wanted_layers)
                else None
            ),
        )
        self.dimension = Irreps.parse(irreps).dimension
        #: How many components each observable has, in the order of
        #: ``declarations``: the sizes :meth:`forward`'s output splits into.
        self.component_sizes = tuple(
            len(components[declaration.name]) for declaration in declarations
        )
        order = [
            column
            for declaration in declarations
            for column in components[declaration.name]
        ]
        self.reorders = order != list(range(len(order)))
        self.register_buffer("component_order", torch.tensor(order), persistent=False)

        def head() -> _HeadReadout:
            maps = [
                _GatedReadout(backend, layer_irreps[layer], middle, irreps, precision)
                if layer in gated_layers
                else backend.make_linear(
                    LinearSpec(
                        irreps_in=layer_irreps[layer],
                        irreps_out=irreps,
                        precision=precision,
                    )
                )
                for layer in self.used_layer_indices
            ]
            return _HeadReadout(maps)

        self.heads = nn.ModuleList(head() for _ in range(num_heads))

    def forward(self, layers: Sequence[Tensor], node_head: Tensor) -> list[Tensor]:
        """``[n_nodes, dim]`` per layer read, each node its own head's values,
        the observables side by side in the order of the declarations, each
        in the order of its own.

        Args:
            layers: Every layer's node features, as the backbone returns them.
            node_head: ``[n_nodes]``, each node's head.
        """
        read = [layers[layer] for layer in self.used_layer_indices]
        every_head = [head(read) for head in self.heads]
        if len(every_head) == 1:
            contributions = every_head[0]
        else:
            own_head = node_head.view(1, -1, 1).expand(1, -1, self.dimension)
            contributions = [
                torch.stack(values).gather(0, own_head).squeeze(0)
                for values in zip(*every_head, strict=True)
            ]
        if not self.reorders:
            return contributions
        return [value.index_select(1, self.component_order) for value in contributions]


class ObservableModule(nn.Module):
    """One declared observable: its readout, and what turns the readout into
    the values the output stores.

    This one sums the per-layer contributions, and over each structure unless
    the observable is per atom, and stores the result under the observable's
    name, a single scalar component without its component axis. An observable
    with more to it, such as the energy, overrides :meth:`values` and may
    return several values.

    Args:
        declaration: The observable.
        readout: Its readout, an :class:`ObservableReadout` or a module that
            reads the same way: called with every layer's node features and
            each node's head, it returns one ``[n_nodes, dim]`` tensor per
            layer it reads. ``None`` for a member of an
            :class:`ObservableGroup`, which reads it out with the others.
        dtype: The dtype of the readout's values, which the matrix basis of
            a symmetric matrix is held in.
        symmetric_matrix: Report the observable, ``0e+2e`` per structure, as
            the ``3 x 3`` symmetric matrix it is, and its six components under
            ``<name>_sh``.
        per_atom_name: Report the per-atom values of an observable of a
            structure under this name too, before the sum and before anything
            the output adds to the sum, such as the dipole's charge part.
    """

    matrix_basis: Tensor | None

    def __init__(
        self,
        declaration: ObservableSpec,
        readout: nn.Module | None,
        *,
        dtype: torch.dtype,
        symmetric_matrix: bool = False,
        per_atom_name: str | None = None,
    ):
        super().__init__()
        self.declaration = declaration
        self.readout = readout
        self.per_atom_name = per_atom_name
        if symmetric_matrix:
            basis = torch.tensor(symmetric_matrix_basis(), dtype=dtype)
            self.register_buffer("matrix_basis", basis, persistent=False)
        else:
            self.matrix_basis = None

    def forward(
        self,
        graph: Mapping[str, Tensor],
        features: NodeFeatures,
        node_head: Tensor,
    ) -> dict[str, Tensor]:
        """The values of a batch, by the name the output stores each under.

        Args:
            graph: The flat dict. Reads ``batch`` and ``ptr``.
            features: The backbone's output.
            node_head: ``[n_nodes]``, each node's head.
        """
        if self.readout is None:
            raise RuntimeError(
                f"the observable {self.declaration.name!r} is read out with "
                f"others; its group computes it."
            )
        contributions = self.readout(features.layers, node_head)
        return self.values(graph, features, node_head, contributions)

    def values(
        self,
        graph: Mapping[str, Tensor],
        features: NodeFeatures,
        node_head: Tensor,
        contributions: Sequence[Tensor],
    ) -> dict[str, Tensor]:
        """The values of a batch from its readout's contributions, one
        ``[n_nodes, dim]`` per layer read; see :meth:`forward`."""
        name = self.declaration.name
        value = torch.stack(list(contributions)).sum(0)
        values: dict[str, Tensor] = {}
        if self.per_atom_name is not None:
            values[self.per_atom_name] = _squeezed(value)
        if not self.declaration.per_atom:
            value = segment_sum(
                value, graph["batch"][: node_head.shape[0]], graph["ptr"].shape[0] - 1
            )
        if self.matrix_basis is None:
            values[name] = _squeezed(value)
            return values
        values[f"{name}_sh"] = value
        values[name] = torch.einsum("kij,gk->gij", self.matrix_basis, value)
        return values


class ObservableGroup(nn.Module):
    """Observables read out together: one readout, run once, whose
    contributions each member turns into its values.

    Args:
        readout: The readout of every member, its declarations in the order
            of ``members``.
        members: Each observable's module, built without a readout of its
            own, by observable name.
    """

    def __init__(
        self, readout: ObservableReadout, members: Mapping[str, ObservableModule]
    ):
        super().__init__()
        self.readout = readout
        self.members = nn.ModuleDict(members)

    def forward(
        self,
        graph: Mapping[str, Tensor],
        features: NodeFeatures,
        node_head: Tensor,
    ) -> dict[str, Tensor]:
        """Every member's values of a batch; see :meth:`ObservableModule.forward`."""
        contributions = self.readout(features.layers, node_head)
        pieces = [
            value.split(self.readout.component_sizes, dim=1) for value in contributions
        ]
        values: dict[str, Tensor] = {}
        for index, member in enumerate(self.members.values()):
            own = [layer_pieces[index] for layer_pieces in pieces]
            member = cast(ObservableModule, member)
            values.update(member.values(graph, features, node_head, own))
        return values


def _squeezed(value: Tensor) -> Tensor:
    """A single scalar component without its component axis."""
    return value.squeeze(-1) if value.shape[-1] == 1 else value


def _reachable_irreps(
    irreps_in: str, irreps_out: str, middle: str, gated: bool
) -> set[Irrep]:
    """The irreps of ``irreps_out`` a readout of ``irreps_in`` gives: those it
    has, by a linear map; through the gate, only those ``middle`` keeps too,
    and none without scalars to activate."""
    available = {irrep for _, irrep in Irreps.parse(irreps_in).terms}
    reachable = available & {irrep for _, irrep in Irreps.parse(irreps_out).terms}
    if not gated:
        return reachable
    if not middle or Irrep(0, 1) not in available:
        return set()
    return reachable & {irrep for _, irrep in Irreps.parse(middle).terms}


def _check_reachable(
    declarations: Sequence[ObservableSpec],
    irreps: str,
    reachable_irreps: set[Irrep],
    read_irreps: Sequence[str],
    gated_through: str | None,
) -> None:
    """Refuse observables some irrep of which no layer read out gives.

    ``gated_through`` says, for the error, what the gated layers are read
    through: the middle kept and the ``mlp_irreps`` it was kept of. ``None``
    when no layer read is gated.
    """
    missing = [
        f"{irrep}"
        for _, irrep in Irreps.parse(irreps).terms
        if irrep not in reachable_irreps
    ]
    if not missing:
        return
    if len(declarations) == 1:
        subject = (
            f"the observable {declarations[0].name!r} declares "
            f"{declarations[0].irreps!r},"
        )
    else:
        declared = ", ".join(
            f"{declaration.name!r} {declaration.irreps!r}"
            for declaration in declarations
        )
        subject = f"the observables read out together, {declared},"
    through = (
        f", the gated ones through the middle {gated_through}" if gated_through else ""
    )
    fix = (
        "Widen the node features or the middle, or read more layers linearly "
        "(readout.layers='all')"
        if gated_through
        else "Widen the node features"
    )
    raise ValueError(
        f"{subject} and no layer read out gives {missing}: the layers read "
        f"carry {list(read_irreps)}{through}. A readout cannot create an irrep "
        f"its input lacks, so those components would be zero. {fix}, or change "
        f"the declaration."
    )
