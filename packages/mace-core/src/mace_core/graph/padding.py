"""Padding a batch to fixed sizes: the policy, the budget and the padding structure.

**A padded batch is a valid batch, because padding is a structure.** Padding is
expressed inside the graph as physically inert structures, never as a mask the
forward has to read, so the model, its kernels and a compiler all stay unaware
of it. :func:`padding_sample` builds one: an aperiodic structure whose atoms
have Z = 0 and sit at the origin, whose cell is ``eye(3) * max(2 * cutoff, 1)``
with the layout's cutoff, whose edges are self loops on its last atom with unit
shift ``(1, 0, 0)``, so every padding edge is ``max(2 * cutoff, 1)`` long and
the polynomial cutoff is exactly zero on it, and whose declared inputs carry
their absent value (``total_spin`` 1). Padding is then ``collate([*real, *padding])``:

* real graphs, nodes and edges come first and keep their order and indices;
  padding only appends;
* ``batch`` and ``ptr`` cover the padded sizes by construction, so
  ``num_nodes`` and ``num_graphs`` are the padded counts a compiler sees;
* when more than one padding structure is needed, the extra ones are empty
  and the last holds every padding atom.

So under :class:`FixedPadding` the padding structure holds every padding atom,
all at the origin. A consumer that works per structure reads the
:class:`~mace_core.graph.info.PaddingInfo` in the batch's ``GraphInfo`` and
skips padding structures; whatever rows it must write for one are self-pairs on
one padding atom. Classifying it from ``pbc`` alone would see a large open
structure with every pair at ``r = 0``.

**The policy** is a config section, a union discriminated on ``kind``, and it
follows the regime. ``none`` is eager training's, with dynamic shapes.
``fixed`` is compiled training's, with budgets computed once before the first
step and identical on every DDP rank, and ``on_overflow: error``. ``auto``
sizes each budget from its own batch, by the frozen calculator's rule; keeping
one budget across calls and growing it, with one recompile per growth, is the
calculator's to do, since it suits one system that changes little and over a
training stream it would recompile again and again.

:func:`unpad_outputs` keeps the leading real slots of a model's outputs. It
only slices, so it serves every framework.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, overload

import numpy as np

from mace_core.graph.info import GraphInfo, PaddingInfo
from mace_core.graph.layout import GraphLayout
from mace_core.graph.policy import AutoPadding, FixedPadding, NoPadding, PaddingPolicy
from mace_core.observables import DEFAULT_CATALOGUE, ObservableCatalogue
from mace_core.outputs import CORE_FIELD_NAMES, MACEOutput

__all__ = [
    "PADDING_UNIT_SHIFT",
    "AutoPadding",
    "FixedPadding",
    "NoPadding",
    "PaddingBudget",
    "PaddingInfo",
    "PaddingOverflowError",
    "PaddingPolicy",
    "padded_edge_count",
    "padding_budget",
    "padding_cell",
    "padding_length",
    "padding_sample",
    "padding_samples",
    "unpad_outputs",
]


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PaddingBudget:
    """The padded sizes of a batch: nodes, edges and structures."""

    nodes: int
    edges: int
    graphs: int


class PaddingOverflowError(ValueError):
    """A batch does not fit its fixed budget, and the policy says not to grow."""


def _auto_edges(n_edges: int, policy: AutoPadding) -> int:
    """``int(n_edges * headroom)`` rounded up to a multiple of
    ``edge_multiple``."""
    wanted = int(n_edges * policy.headroom)
    multiple = policy.edge_multiple
    return (wanted + multiple - 1) // multiple * multiple


#: The unit shift of a padding edge: one padding cell along x, so the edge is
#: ``padding_length`` long and the cutoff envelope is zero on it.
PADDING_UNIT_SHIFT = (1, 0, 0)


def padding_length(r_max: float) -> float:
    """``max(2 * r_max, 1)``: the length of a padding edge and the side of the
    padding cell, in Angstrom. Longer than the cutoff, so the cutoff
    envelope is exactly zero on a padding edge."""
    return max(2.0 * float(r_max), 1.0)


def padding_cell(r_max: float) -> np.ndarray:
    """``[3, 3]`` float64: the cell of a padding structure, a cube of side
    :func:`padding_length`."""
    return np.eye(3) * padding_length(r_max)


def padding_budget(
    policy: NoPadding | FixedPadding | AutoPadding,
    *,
    n_nodes: int,
    n_edges: int,
    n_graphs: int,
    edges_joined_later: bool = False,
) -> PaddingBudget | None:
    """The padded sizes for a batch of these real sizes, or ``None`` for none.

    A budget always fits: it is at least the real sizes, it has a padding
    structure whenever it has a padding atom or edge, and a padding atom
    whenever it has a padding edge, since a padding edge is a self loop on one.

    A batch without edges is held to the fixed edge budget all the same. A
    device search joins its real edges and then its padding edges after the
    batch is padded, and it can add neither an atom nor a structure, so the
    padding atom and structure those edges loop on are reserved here.

    ``edges_joined_later`` says the batch was built without edges, for a device
    search to join: ``AutoPadding``, which sizes the edges once they are found,
    then reserves the padding atom and structure whatever ``n_edges`` is.

    Raises:
        PaddingOverflowError: for a fixed policy with ``on_overflow="error"``
            that the batch does not fit. The message names each size.
    """
    if isinstance(policy, NoPadding):
        return None
    if isinstance(policy, AutoPadding):
        edges = _auto_edges(n_edges, policy)
        if edges == n_edges and not edges_joined_later:
            return PaddingBudget(nodes=n_nodes, edges=n_edges, graphs=n_graphs)
        return PaddingBudget(nodes=n_nodes + 1, edges=edges, graphs=n_graphs + 1)

    nodes = max(policy.nodes_budget, n_nodes)
    edges = max(policy.edges_budget, n_edges)
    graphs = max(policy.graphs_budget, n_graphs)
    if (nodes > n_nodes or edges > n_edges) and graphs == n_graphs:
        graphs += 1
    if edges > n_edges and nodes == n_nodes:
        nodes += 1
    grown = PaddingBudget(nodes=nodes, edges=edges, graphs=graphs)
    asked = PaddingBudget(
        nodes=policy.nodes_budget,
        edges=policy.edges_budget,
        graphs=policy.graphs_budget,
    )
    if grown != asked and policy.on_overflow == "error":
        over = [
            f"{name} ({needed} needed, budget {budget})"
            for name, needed, budget in (
                ("nodes", grown.nodes, asked.nodes),
                ("edges", grown.edges, asked.edges),
                ("structures", grown.graphs, asked.graphs),
            )
            if needed > budget
        ]
        raise PaddingOverflowError(
            f"a batch of {n_nodes} nodes, {n_edges} edges and {n_graphs} "
            f"structures is over its fixed budget in {', '.join(over)}, counting "
            f"one padding structure and one padding atom whenever anything is "
            f"padded. Raise the budget, or set on_overflow to 'grow'."
        )
    return grown


def padded_edge_count(padding: PaddingInfo, n_edges: int) -> int:
    """The padded edge count of a batch whose nodes and structures are padded
    already, as a device search finds its ``n_edges`` real edges, under the
    policy the batch was padded under.

    Raises:
        PaddingOverflowError: for more edges than a fixed budget holds under
            ``on_overflow="error"``.
    """
    policy = padding.policy
    if isinstance(policy, NoPadding):
        return n_edges
    if isinstance(policy, AutoPadding):
        return _auto_edges(n_edges, policy)
    if n_edges <= policy.edges_budget:
        return policy.edges_budget
    over = f"edges ({n_edges} needed, budget {policy.edges_budget})"
    if policy.on_overflow == "error":
        raise PaddingOverflowError(
            f"the batch is over its fixed budget in {over}. Raise the budget, or "
            f"set on_overflow to 'grow'."
        )
    logger.warning(
        "the batch is over its fixed budget in %s; batching it at the edges it "
        "has instead, which recompiles a compiled model once",
        over,
    )
    return n_edges


def padding_sample(
    n_atoms: int,
    n_edges: int | None,
    layout: GraphLayout,
) -> dict[str, Any]:
    """One padding structure, as a graph sample :func:`collate` batches.

    Args:
        n_atoms: Its atoms, at the origin with Z = 0.
        n_edges: Its edges, self loops on its last atom, or ``None`` for a
            sample without edge keys, as a batch a device search completes.
        layout: What the run batches; every declared input takes its absent
            value, every embedding feature zero.

    Raises:
        ValueError: for edges without an atom to loop on.
    """
    if n_atoms < 0 or (n_edges is not None and n_edges < 0):
        raise ValueError(
            f"a padding structure of {n_atoms} atoms and {n_edges} edges; both "
            f"are counts."
        )
    if n_edges and not n_atoms:
        raise ValueError(
            f"a padding structure with {n_edges} edges and no atom: a padding "
            f"edge is a self loop on one."
        )
    length = padding_length(layout.cutoff)
    sample: dict[str, Any] = {
        "positions": np.zeros((n_atoms, 3)),
        "node_atomic_numbers": np.zeros(n_atoms, dtype=np.int64),
        "cell": padding_cell(layout.cutoff),
        "pbc": np.zeros(3, dtype=bool),
        "head": np.int64(0),
    }
    if n_edges is not None:
        unit_shifts = np.tile(np.asarray(PADDING_UNIT_SHIFT, dtype=float), (n_edges, 1))
        sample["edge_index"] = np.full((2, n_edges), n_atoms - 1, dtype=np.int64)
        sample["unit_shifts"] = unit_shifts
        sample["shifts"] = unit_shifts * length
    for name, spec in {**layout.inputs, **layout.features}.items():
        sample[name] = np.full(spec.sample_shape(n_atoms), spec.padding_value())
    return sample


def padding_samples(
    budget: PaddingBudget,
    real: PaddingInfo,
    layout: GraphLayout,
    *,
    with_edges: bool = True,
) -> list[dict[str, Any]]:
    """The padding structures that take a batch of ``real`` sizes to
    ``budget``: empty ones first, then the one holding every padding atom."""
    graphs = budget.graphs - real.n_real_graphs
    nodes = budget.nodes - real.n_real_nodes
    edges = budget.edges - real.n_real_edges if with_edges else None
    if graphs < 0 or nodes < 0 or (edges is not None and edges < 0):
        raise ValueError(
            f"the budget {budget} is below the real sizes {real}; a budget is "
            f"at least the batch it pads."
        )
    if graphs == 0:
        if nodes or edges:
            raise ValueError(
                f"the budget {budget} pads atoms or edges but no structure to "
                f"hold them; a padding atom needs a padding structure."
            )
        return []
    empty = padding_sample(0, 0 if with_edges else None, layout)
    last = padding_sample(nodes, edges, layout)
    return [*(dict(empty) for _ in range(graphs - 1)), last]


#: Whether each core field of a model output is per atom.
_CORE_FIELD_PER_ATOM = {
    "total_energy": False,
    "node_energies": True,
    "forces": True,
    "stress": False,
    "virials": False,
    "dipole": False,
}


@overload
def unpad_outputs(
    outputs: MACEOutput,
    info: GraphInfo,
    *,
    catalogue: ObservableCatalogue = ...,
) -> MACEOutput: ...


@overload
def unpad_outputs(
    outputs: Mapping[str, Any],
    info: GraphInfo,
    *,
    catalogue: ObservableCatalogue = ...,
) -> dict[str, Any]: ...


def unpad_outputs(
    outputs: MACEOutput | Mapping[str, Any],
    info: GraphInfo,
    *,
    catalogue: ObservableCatalogue = DEFAULT_CATALOGUE,
) -> MACEOutput | dict[str, Any]:
    """The real slots of a padded model's outputs.

    Per-graph values keep their first ``n_real_graphs`` rows and per-atom
    values their first ``n_real_nodes``. Whether a value is per atom comes
    from the core fields of :class:`~mace_core.outputs.MACEOutput` and, for
    anything else, from ``catalogue``; it is never inferred from a shape.

    Args:
        outputs: A :class:`~mace_core.outputs.MACEOutput`, or a mapping from
            observable name to array, of any framework. ``None`` values are
            kept.
        info: What ``pad_batch`` returned. An unpadded batch's info keeps
            every slot.
        catalogue: The declared observables of the model.

    Returns:
        A new object of the same kind.

    Raises:
        KeyError: for a value the catalogue does not declare.
    """
    real = info.padding or PaddingInfo(
        n_real_nodes=info.num_nodes,
        n_real_edges=info.num_edges,
        n_real_graphs=info.num_graphs,
        policy=NoPadding(),
    )
    if isinstance(outputs, MACEOutput):
        unpadded: MACEOutput = MACEOutput()
        for name in CORE_FIELD_NAMES:
            value = getattr(outputs, name)
            setattr(unpadded, name, _keep_real(value, _CORE_FIELD_PER_ATOM[name], real))
        unpadded.extras = {
            name: _keep_real(value, _per_atom(name, catalogue), real)
            for name, value in outputs.extras.items()
        }
        return unpadded
    return {
        name: _keep_real(value, _per_atom(name, catalogue), real)
        for name, value in outputs.items()
    }


def _per_atom(name: str, catalogue: ObservableCatalogue) -> bool:
    if name in _CORE_FIELD_PER_ATOM:
        return _CORE_FIELD_PER_ATOM[name]
    for spec in catalogue.observables:
        if spec.name == name:
            return spec.per_atom
    for derivative in catalogue.requested_derivatives():
        if derivative.name == name:
            return derivative.per_atom
    raise KeyError(
        f"{name!r} is not an observable the catalogue declares, so whether it is "
        f"per atom is unknown. Declare it, or pass the model's catalogue."
    )


def _keep_real(value: Any, per_atom: bool, real: PaddingInfo) -> Any:
    if value is None:
        return None
    return value[: real.n_real_nodes] if per_atom else value[: real.n_real_graphs]
