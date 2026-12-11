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
    "auto_padded_size",
    "check_padding_policy",
    "fixed_padded_size",
    "padded_edge_count",
    "padding_atom",
    "padding_budget",
    "padding_cell",
    "padding_length",
    "padding_sample",
    "padding_samples",
    "reserves_padding_atom",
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


def auto_padded_size(size: int, policy: AutoPadding) -> int:
    """``int(size * headroom)`` rounded up to a multiple of ``edge_multiple``:
    the padded size :class:`AutoPadding` gives edges and own dimensions."""
    wanted = int(size * policy.headroom)
    multiple = policy.edge_multiple
    return (wanted + multiple - 1) // multiple * multiple


def reserves_padding_atom(
    layout: GraphLayout,
    policy: NoPadding | FixedPadding | AutoPadding,
    *,
    with_edges: bool,
) -> bool:
    """Whether a batch of ``layout`` padded under ``policy`` keeps one padding
    atom whatever its sizes. It does when the layout's requirements have own
    dimensions, whose padding rows are self-pairs on it. It does too when a
    device search will join the edges, whose padding edges loop on it and are
    only counted after the search, unless the policy adds no padding edge: a
    fixed edge budget of zero. :func:`padding_budget` takes the answer; under
    ``NoPadding`` nothing is padded."""
    if isinstance(policy, NoPadding):
        return False
    if layout.own_dims():
        return True
    if with_edges:
        return False
    return isinstance(policy, AutoPadding) or policy.edges_budget > 0


def check_padding_policy(
    policy: NoPadding | FixedPadding | AutoPadding, layout: GraphLayout
) -> None:
    """Before pad_batch pads the first batch: check that a fixed policy
    budgets exactly the own dimensions of the layout's requirements, each at
    least its floor.
    ``mace_torch.graph.pad_batch`` calls it before it
    pads, so a misspelt or missing budget is refused on the first batch,
    before any requirement is built; a caller padding by other means calls
    it itself.

    Raises:
        ValueError: naming each extra budget no requirement declares, each
            own dimension without a budget and each budget below its floor.
    """
    if not isinstance(policy, FixedPadding):
        return
    floors = layout.own_dims()
    declared, budgeted = set(floors), set(policy.extra_budgets)
    problems = []
    if budgeted - declared:
        problems.append(
            f"budgets {sorted(budgeted - declared)}, which no batch requirement "
            f"of the layout declares"
        )
    if declared - budgeted:
        problems.append(f"leaves out {sorted(declared - budgeted)}")
    below = {
        name: (policy.extra_budgets[name], floor)
        for name, floor in sorted(floors.items())
        if name in budgeted and policy.extra_budgets[name] < floor
    }
    if below:
        problems.append(
            "budgets "
            + ", ".join(
                f"{name!r} at {budget}, below its floor of {floor}"
                for name, (budget, floor) in below.items()
            )
        )
    if problems:
        raise ValueError(
            f"FixedPadding.extra_budgets {' and '.join(problems)}. Budget exactly "
            f"the own dimensions {sorted(declared)}, each at least its floor "
            f"({dict(sorted(floors.items()))})."
        )


def padding_atom(info: GraphInfo) -> int | None:
    """The padding atom of a padded batch that padding rows are self-pairs on:
    its last node, which the padding structure holding every padding atom
    owns; ``None`` when the batch has no padding atom."""
    padding = info.padding
    if padding is None or padding.n_real_nodes == info.num_nodes:
        return None
    return info.num_nodes - 1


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
    reserve_padding_atom: bool = False,
) -> PaddingBudget | None:
    """The padded sizes for a batch of these real sizes, or ``None`` for none.

    A budget always fits: it is at least the real sizes, it has a padding
    structure whenever it has a padding atom or edge, and a padding atom
    whenever it has a padding edge, since a padding edge is a self loop on one.

    A batch without edges is held to the fixed edge budget all the same. A
    device search joins its real edges and then its padding edges after the
    batch is padded, and it can add neither an atom nor a structure, so the
    padding atom and structure those edges loop on are reserved here.

    ``reserve_padding_atom`` reserves one padding atom on one padding
    structure whatever the other sizes: for a layout whose batch requirements
    have own dimensions, whose padding rows are self-pairs on a padding atom,
    and for a batch whose edges a device search joins under a policy that pads
    edges.
    Under a fixed policy a batch whose real nodes reach ``nodes_budget`` is
    then over budget.

    Raises:
        PaddingOverflowError: for a fixed policy with ``on_overflow="error"``
            that the batch does not fit. The message names each size.
    """
    if isinstance(policy, NoPadding):
        return None
    if isinstance(policy, AutoPadding):
        edges = auto_padded_size(n_edges, policy)
        if edges == n_edges and not reserve_padding_atom:
            return PaddingBudget(nodes=n_nodes, edges=n_edges, graphs=n_graphs)
        return PaddingBudget(nodes=n_nodes + 1, edges=edges, graphs=n_graphs + 1)

    nodes = max(policy.nodes_budget, n_nodes)
    edges = max(policy.edges_budget, n_edges)
    graphs = max(policy.graphs_budget, n_graphs)
    if (edges > n_edges or reserve_padding_atom) and nodes == n_nodes:
        nodes += 1
    if nodes > n_nodes and graphs == n_graphs:
        graphs += 1
    grown = PaddingBudget(nodes=nodes, edges=edges, graphs=graphs)
    asked = PaddingBudget(
        nodes=policy.nodes_budget,
        edges=policy.edges_budget,
        graphs=policy.graphs_budget,
    )
    _check_budget(
        [
            ("nodes", grown.nodes, asked.nodes),
            ("edges", grown.edges, asked.edges),
            ("structures", grown.graphs, asked.graphs),
        ],
        policy,
        counted=(
            f"A batch of {n_nodes} nodes, {n_edges} edges and {n_graphs} "
            f"structures counts one padding structure and one padding atom "
            f"whenever anything is padded or the layout reserves one."
        ),
    )
    return grown


def fixed_padded_size(what: str, size: int, budget: int, policy: FixedPadding) -> int:
    """The padded size of one dimension under a fixed budget: the budget, or
    under ``grow`` the size of a batch it does not fit, at the cost of one
    recompile.

    Args:
        what: The dimension, as the messages name it ("edges").
        size: The batch's real size.
        budget: The fixed budget.
        policy: The fixed policy the budget belongs to, whose
            ``on_overflow`` decides.

    Raises:
        PaddingOverflowError: naming ``what``, for a batch over the budget
            under ``error``.
    """
    _check_budget([(what, size, budget)], policy)
    return max(size, budget)


def _check_budget(
    sizes: list[tuple[str, int, int]], policy: FixedPadding, counted: str = ""
) -> None:
    """Refuse, or warn of the recompile, for each ``(what, needed, budget)``
    over its fixed budget: the one overflow rule every padded dimension
    follows."""
    over = ", ".join(
        f"{what} ({needed} needed, budget {budget})"
        for what, needed, budget in sizes
        if needed > budget
    )
    if not over:
        return
    if policy.on_overflow == "error":
        raise PaddingOverflowError(
            " ".join(
                filter(
                    None,
                    [
                        f"the batch is over its fixed budget in {over}.",
                        counted,
                        "Raise the budget, or set on_overflow to 'grow'.",
                    ],
                )
            )
        )
    logger.warning(
        "the batch is over its fixed budget in %s; batching it at the sizes it "
        "needs instead, which recompiles a compiled model once",
        over,
    )


def padded_edge_count(padding: PaddingInfo, n_edges: int) -> int:
    """The padded edge count of a batch whose nodes and structures are padded
    already, as a device search finds its ``n_edges`` real edges, under the
    policy the batch was padded under.

    Raises:
        PaddingOverflowError: naming the edges, for a fixed budget the batch
            does not fit under ``on_overflow="error"``.
    """
    policy = padding.policy
    if isinstance(policy, NoPadding):
        return n_edges
    if isinstance(policy, AutoPadding):
        return auto_padded_size(n_edges, policy)
    return fixed_padded_size("edges", n_edges, policy.edges_budget, policy)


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
        sample[name] = np.full(spec.sample_shape(n_atoms), spec.absent_value)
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
