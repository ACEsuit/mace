"""One readout per declared observable, one per head.

A readout is built from an :class:`~mace_core.observables.ObservableSpec`: its
irreps and nothing else decide what the readout produces. It reads every
layer's node features and returns one contribution per layer, which the
caller sums: the frozen tree's site energy is a sum over layers, and a readout
of the last layer alone is a different model.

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

import torch
from mace_core.clebsch_gordan.irreps import Irrep, Irreps
from mace_core.config.model import ReadoutConfig
from mace_core.kernels.precision import Precision
from mace_core.kernels.specs import LinearSpec
from mace_core.observables import ObservableSpec
from torch import Tensor, nn

from mace_torch.kernels import segment_sum
from mace_torch.nn.backbone import NodeFeatures
from mace_torch.nn.gate import Gate

__all__ = ["ObservableModule", "ObservableReadout"]


class _GatedReadout(nn.Module):
    """A linear map to the gated middle, the gate, and a linear map to the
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
            LinearSpec(irreps_in=irreps_in, irreps_out=middle, precision=precision)
        )
        self.activation = Gate(middle)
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
    """The readout of one observable, one contribution per layer read.

    Args:
        backend: The kernel backend. Consulted at construction only.
        declaration: The observable.
        layer_irreps: Each layer's node-feature declaration, whole, as the
            backbone reports it.
        num_heads: How many heads the model has.
        readout: Which layers are read, which of them through the gated
            middle, and the middle.
        precision: The dtype every op is built at.

    ``heads[h].maps`` holds head ``h``'s maps, one per layer read, in the
    order of :attr:`used_layer_indices`. A layer whose readout would be identically
    zero is not read out: a gated middle that keeps none of the output's
    irreps, or a gate without scalars in its input.

    Raises:
        ValueError: If a declared irrep is given by none of the layers read. A
            readout connects an irrep only to the same irrep, so it would be
            exactly zero there, and a loss on it could never go down.
    """

    def __init__(
        self,
        backend,
        declaration: ObservableSpec,
        layer_irreps: Sequence[str],
        num_heads: int,
        readout: ReadoutConfig,
        precision: Precision,
    ) -> None:
        super().__init__()
        mlp_irreps = readout.mlp_irreps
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
                layer_irreps[layer],
                declaration.irreps,
                mlp_irreps,
                gated=layer in gated_layers,
            )
            for layer in wanted_layers
        }
        #: The layers read out, in order: those whose readout is not zero.
        self.used_layer_indices = tuple(
            layer for layer in wanted_layers if reachable_irreps[layer]
        )
        _check_reachable(
            declaration,
            set().union(*reachable_irreps.values()),
            [layer_irreps[layer] for layer in wanted_layers],
            mlp_irreps if gated_layers & set(wanted_layers) else None,
        )
        self.dimension = Irreps.parse(declaration.irreps).dimension

        def head() -> _HeadReadout:
            maps = [
                _GatedReadout(
                    backend,
                    layer_irreps[layer],
                    mlp_irreps,
                    declaration.irreps,
                    precision,
                )
                if layer in gated_layers
                else backend.make_linear(
                    LinearSpec(
                        irreps_in=layer_irreps[layer],
                        irreps_out=declaration.irreps,
                        precision=precision,
                    )
                )
                for layer in self.used_layer_indices
            ]
            return _HeadReadout(maps)

        self.heads = nn.ModuleList(head() for _ in range(num_heads))

    def forward(self, layers: Sequence[Tensor], node_head: Tensor) -> list[Tensor]:
        """``[n_nodes, dim]`` per layer read, each node its own head's values.

        Args:
            layers: Every layer's node features, as the backbone returns them.
            node_head: ``[n_nodes]``, each node's head.
        """
        read = [layers[layer] for layer in self.used_layer_indices]
        every_head = [head(read) for head in self.heads]
        if len(every_head) == 1:
            return every_head[0]
        own_head = node_head.view(1, -1, 1).expand(1, -1, self.dimension)
        return [
            torch.stack(values).gather(0, own_head).squeeze(0)
            for values in zip(*every_head, strict=True)
        ]


class ObservableModule(nn.Module):
    """One declared observable: its readout, and what turns the readout into
    the values the output stores.

    This one sums the per-layer contributions, and over each structure unless
    the observable is per atom, and stores the result under the observable's
    name. An observable with more to it, such as the energy, overrides
    :meth:`forward` and may return several values.

    Args:
        declaration: The observable.
        readout: Its readout, an :class:`ObservableReadout` or a module that
            reads the same way: called with every layer's node features and
            each node's head, it returns one ``[n_nodes, dim]`` tensor per
            layer it reads.
    """

    def __init__(self, declaration: ObservableSpec, readout: nn.Module):
        super().__init__()
        self.declaration = declaration
        self.readout = readout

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
        value = torch.stack(self.readout(features.layers, node_head)).sum(0)
        if not self.declaration.per_atom:
            value = segment_sum(
                value, graph["batch"][: node_head.shape[0]], graph["ptr"].shape[0] - 1
            )
        return {self.declaration.name: value}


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
    if Irrep(0, 1) not in available:
        return set()
    return reachable & {irrep for _, irrep in Irreps.parse(middle).terms}


def _check_reachable(
    declaration: ObservableSpec,
    reachable_irreps: set[Irrep],
    read_irreps: Sequence[str],
    middle: str | None,
) -> None:
    """Refuse an observable some irrep of which no layer read out gives.

    ``middle`` is the gated middle, ``None`` when no layer read is gated.
    """
    missing = [
        f"{irrep}"
        for _, irrep in Irreps.parse(declaration.irreps).terms
        if irrep not in reachable_irreps
    ]
    if not missing:
        return
    through = f", the gated ones through the middle {middle!r}" if middle else ""
    gated = (
        " The gated middle holds even scalars only, so a gated layer gives"
        " nothing else."
        if middle
        else ""
    )
    fix = (
        "Widen the node features, read more layers linearly (readout.layers='all')"
        if middle
        else "Widen the node features"
    )
    raise ValueError(
        f"the observable {declaration.name!r} declares {declaration.irreps!r}, "
        f"and no layer read out gives {missing}: the layers read carry "
        f"{list(read_irreps)}{through}. A readout cannot create an irrep its "
        f"input lacks, so those components would be zero.{gated} {fix}, or "
        f"change the declaration."
    )
