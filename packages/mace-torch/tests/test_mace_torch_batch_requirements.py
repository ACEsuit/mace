"""Batch requirements on torch batches: loader workers, budgets, floors, dedup.

The kind built here, ``test_structure_pairs``, is declared by a dummy model
config and registered through an entry point naming its class in this module,
the way a third-party kind is. A loader worker reaches its code through the
class the pickled requirement names. It lists every ordered pair of atoms of
each real structure: an own dimension with a floor, padding rows on the
padding atom, and a structure it refuses.
"""

from __future__ import annotations

import dataclasses
import io
import multiprocessing
import pickle
import types

import numpy as np
import pytest
import torch
from mace_core.batch import (
    BatchHostView,
    BatchRequirement,
    BatchRequirementError,
    build_requirements,
)
from mace_core.data import Configuration
from mace_core.graph import (
    AutoPadding,
    FixedPadding,
    NoPadding,
    PaddingOverflowError,
    check_batch_invariants,
    check_layout,
    graph_layout,
    graph_sample,
    padding_atom,
)
from mace_core.graph.schema import GRAPH_CORE, FieldSpec
from mace_core.neighbors import AllPairsBackend, get_neighborhood
from mace_torch.graph import apply_batch_requirements, collate, pad_batch
from mace_torch.graph.collate import as_tensor
from torch.utils._python_dispatch import TorchDispatchMode

CUTOFF = 2.0


class StructurePairs(BatchRequirement):
    """Every ordered pair of atoms of each real structure."""

    kind = "test_structure_pairs"
    field_prefix = "structure_pairs"

    max_atoms: int = 6

    def batch_fields(self):
        return {
            "structure_pairs_index": FieldSpec(
                shape=(2, "structure_pairs:count"), dtype="int64"
            ),
            "structure_pairs_mask": FieldSpec(
                shape=("structure_pairs:count",), dtype="float"
            ),
        }

    def own_dims(self):
        return {"structure_pairs:count": 4}

    def reads(self):
        return frozenset({"ptr"})

    def measure(self, view):
        return {"structure_pairs:count": _real(view).shape[1]}

    def build(self, view, budgets):
        real = _real(view)
        rows = real.shape[1] if budgets is None else budgets["structure_pairs:count"]
        padding = rows - real.shape[1]
        atom = padding_atom(view.info) if padding else 0
        return {
            "structure_pairs_index": np.concatenate(
                (real, np.full((2, padding), atom, dtype=np.int64)), axis=1
            ),
            "structure_pairs_mask": np.concatenate(
                (np.ones(real.shape[1]), np.zeros(padding))
            ),
        }

    def check_fields(self, graph, info):
        del graph, info

    def validate_structure(self, structure):
        if structure.n_atoms > self.max_atoms:
            raise BatchRequirementError(
                f"{structure.n_atoms} atoms, over max_atoms={self.max_atoms}."
            )


def _real(view: BatchHostView) -> np.ndarray:
    ptr, blocks, padding = view["ptr"], [], view.info.padding
    assert padding is not None
    for graph in range(padding.n_real_graphs):
        nodes = np.arange(ptr[graph], ptr[graph + 1])
        pairs = np.array([(i, j) for i in nodes for j in nodes if i != j]).reshape(
            -1, 2
        )
        blocks.append(pairs.T)
    return np.concatenate(blocks or [np.zeros((2, 0))], axis=1).astype(np.int64)


class EdgePairs(StructurePairs):
    """Structure pairs that also read the edges."""

    kind = "test_edge_pairs"
    field_prefix = "structure_pairs"

    def reads(self):
        return frozenset({"ptr", "edge_index"})


class DummyModelConfig:
    """What a model config declares, as ``batch_requirements`` will."""

    def batch_requirements(self):
        return (StructurePairs(max_atoms=6),)


@pytest.fixture(autouse=True)
def _registered(register_requirement_kinds):
    register_requirement_kinds(StructurePairs, EdgePairs, CellTrace)


def _structure(n_atoms, seed):
    rng = np.random.default_rng(seed)
    return Configuration(
        atomic_numbers=np.ones(n_atoms, dtype=np.int64),
        positions=rng.uniform(0.0, 1.5, size=(n_atoms, 3)),
    )


STRUCTURES = [_structure(n, seed) for seed, n in enumerate((3, 2, 1, 4, 2, 3))]


def _pairs_layout():
    """The layout of the dummy model. Built in a test, once its kind is
    registered, as a layout holding a requirement needs."""
    return graph_layout(
        [1], cutoff=CUTOFF, requirements=DummyModelConfig().batch_requirements()
    )


BUDGET = FixedPadding(
    nodes_budget=12,
    edges_budget=64,
    graphs_budget=5,
    extra_budgets={"structure_pairs:count": 24},
)


class BatchBuilder:
    """What a loader worker runs: samples, collation, padding, requirements.

    It holds the layout and the policy, plain data, so only they and the
    requirements in the layout cross into a worker.
    """

    def __init__(self, layout, policy):
        self.layout, self.policy = layout, policy

    def __call__(self, configurations):
        samples = [
            graph_sample(
                c,
                get_neighborhood(
                    c.positions, CUTOFF, c.pbc, c.cell, backend=AllPairsBackend()
                ),
                self.layout,
            )[0]
            for c in configurations
        ]
        graph, info = pad_batch(
            *collate(samples, self.layout, check=False), self.policy, self.layout
        )
        built = apply_batch_requirements(
            graph,
            info,
            self.layout.requirements,
        )
        return built, info


class Structures(torch.utils.data.Dataset):
    def __init__(self, structures):
        self.structures = structures

    def __len__(self):
        return len(self.structures)

    def __getitem__(self, index):
        return self.structures[index]


class _GlobalsRecorder(pickle._Pickler):
    """The pure-Python pickler, recording every object it pickles by name."""

    def __init__(self, file):
        super().__init__(file)
        self.named = []

    def save_global(self, obj, name=None):
        self.named.append(obj)
        pickle._Pickler.save_global(self, obj, name)  # ty: ignore[unresolved-attribute]


def _pickled_by_name(*objects) -> list:
    """What a pickle of ``objects`` references by name: classes and functions."""
    recorder = _GlobalsRecorder(io.BytesIO())
    recorder.dump(objects)
    return recorder.named


#: The batches here take their dtype from the layout, never from the process
#: default the conftest varies, so a spawned loader runs once.
ONE_DTYPE = pytest.mark.parametrize(
    "dtype", [torch.float64], ids=["float64"], indirect=True
)


@ONE_DTYPE
def test_what_crosses_to_a_worker_names_the_class_and_no_function():
    """The dataset and the batch builder are pickled into spawned workers; no
    function is among what crosses, so each worker reaches the requirement's
    code by importing the class its pickle names."""
    named = _pickled_by_name(
        Structures(STRUCTURES), BatchBuilder(_pairs_layout(), BUDGET)
    )
    ours = [
        obj
        for obj in named
        if isinstance(obj, types.FunctionType | types.BuiltinFunctionType)
        and obj.__module__.split(".")[0] in {"mace_core", "mace_torch", __name__}
    ]
    assert ours == []
    assert StructurePairs in named


@ONE_DTYPE
@pytest.mark.parametrize("start_method", multiprocessing.get_all_start_methods())
def test_a_dummy_kind_is_built_in_loader_workers_from_its_pickle_alone(start_method):
    """Under every start method a worker builds what the main process does:
    a forked worker inherits the class, a spawned or forkserver one imports
    it again to unpickle the requirement."""
    builder = BatchBuilder(_pairs_layout(), BUDGET)
    loader = torch.utils.data.DataLoader(
        Structures(STRUCTURES),
        batch_size=3,
        num_workers=2,
        collate_fn=builder,
        multiprocessing_context=start_method,
    )
    batches = list(loader)
    assert len(batches) == 2
    for (graph, info), first in zip(batches, (0, 3), strict=True):
        check_layout(graph, _pairs_layout(), info)
        assert graph["structure_pairs_index"].shape == (2, 24)
        expected, expected_info = builder(STRUCTURES[first : first + 3])
        assert info == expected_info
        for key in expected:
            assert torch.equal(graph[key], expected[key]), key


@pytest.mark.parametrize("float_dtype", ["float32", "float64"])
def test_the_torch_build_matches_the_numpy_reference(float_dtype):
    """The build writes its mask as float64 whatever the layout: both
    frameworks hold it in the batch's floating dtype."""
    layout = graph_layout(
        [1],
        cutoff=CUTOFF,
        float_dtype=float_dtype,
        requirements=DummyModelConfig().batch_requirements(),
    )
    graph, info = BatchBuilder(layout, NoPadding())(STRUCTURES[:3])
    host = {key: value.numpy() for key, value in graph.items()}
    reference = build_requirements(host, info, layout.requirements)
    for key, value in reference.items():
        assert graph[key].numpy().dtype == value.dtype, key
        assert np.array_equal(graph[key].numpy(), value), key
    assert graph["structure_pairs_mask"].dtype == getattr(torch, float_dtype)
    check_layout(reference, layout, info)


class _DeviceCrossings(TorchDispatchMode):
    """Records the dtype of every tensor a copy moves to another device. A copy
    from ``meta``, which holds no values, gives zeros."""

    def __init__(self):
        super().__init__()
        self.dtypes = []

    def __torch_dispatch__(self, func, types, args: tuple = (), kwargs=None):
        kwargs = kwargs or {}
        if func in (torch.ops.aten._to_copy.default, torch.ops.aten.copy_.default):
            source = args[1] if func is torch.ops.aten.copy_.default else args[0]
            target = (
                args[0].device
                if func is torch.ops.aten.copy_.default
                else kwargs.get("device", source.device)
            )
            if target != source.device:
                self.dtypes.append(source.dtype)
                if source.device.type == "meta":
                    return torch.zeros(source.shape, dtype=source.dtype, device=target)
        return func(*args, **kwargs)


def test_a_tensor_crosses_between_devices_at_the_devices_width():
    """A device without float64 (MPS) can neither take a float64 array nor cast
    to one: a float64 field built for a float32 batch is cast before it moves
    there, and a float32 sample of a float64 batch after it comes from there."""
    spec, meta = FieldSpec(shape=(3,), dtype="float"), torch.device("meta")
    sample = torch.ones(3, dtype=torch.float32, device=meta)
    with _DeviceCrossings() as crossings:
        placed = as_tensor(np.ones(3), spec, torch.float32, meta)
        collated = as_tensor(sample, spec, torch.float64)
    assert (placed.dtype, placed.device.type) == (torch.float32, "meta")
    assert (collated.dtype, collated.device.type) == (torch.float64, "cpu")
    assert crossings.dtypes == [torch.float32, torch.float32]


@pytest.mark.parametrize(
    "index_dtype", [torch.complex64, torch.float32, torch.bool], ids=str
)
def test_a_torch_build_in_another_dtype_class_is_refused(monkeypatch, index_dtype):
    """A build may return tensors; an index of another dtype class is refused
    as the numpy reference refuses it, never cast."""
    build = StructurePairs.build

    def other_class(self, view, budgets):
        built = build(self, view, budgets)
        index = torch.as_tensor(built["structure_pairs_index"]).to(index_dtype)
        return {**built, "structure_pairs_index": index}

    monkeypatch.setattr(StructurePairs, "build", other_class)
    with pytest.raises(BatchRequirementError, match="declared int64"):
        BatchBuilder(_pairs_layout(), NoPadding())(STRUCTURES[:3])


@pytest.mark.parametrize(
    ("structures", "policy", "rows"),
    [
        (STRUCTURES[2:3], NoPadding(), 0),
        (STRUCTURES[2:3], AutoPadding(edge_multiple=1), 4),
        (STRUCTURES[:2], AutoPadding(edge_multiple=1, headroom=1.0), 8),
        (STRUCTURES[:2], AutoPadding(edge_multiple=16), 16),
        (
            STRUCTURES[2:3],
            BUDGET.model_copy(update={"extra_budgets": {"structure_pairs:count": 4}}),
            4,
        ),
    ],
)
def test_an_own_dimension_is_padded_by_its_policy_and_never_below_its_floor(
    structures, policy, rows
):
    graph, info = BatchBuilder(_pairs_layout(), policy)(structures)
    assert graph["structure_pairs_index"].shape == (2, rows)
    check_layout(graph, _pairs_layout(), info)


def test_a_batch_without_requirements_carries_no_requirement_field():
    plain = graph_layout([1], cutoff=CUTOFF)
    graph, info = BatchBuilder(plain, NoPadding())(STRUCTURES[:2])
    assert set(graph) <= set(GRAPH_CORE)
    check_layout(graph, plain, info)


def test_a_requirement_reading_edges_that_are_not_there_yet_waits_for_them():
    pairs = EdgePairs(max_atoms=6)
    layout = graph_layout([1], cutoff=CUTOFF, requirements=[pairs])
    samples = [graph_sample(c, None, layout)[0] for c in STRUCTURES[:2]]
    graph, info = pad_batch(*collate(samples, layout, check=False), NoPadding(), layout)
    with pytest.raises(BatchRequirementError, match=r"reads \['edge_index'\]"):
        apply_batch_requirements(graph, info, [pairs])


@pytest.mark.parametrize(
    ("pairs", "extra_budgets", "message"),
    [
        (False, {"typo:count": 5}, "typo:count"),
        (True, {}, "leaves out"),
    ],
    ids=["undeclared", "missing"],
)
def test_pad_batch_refuses_extra_budgets_that_are_not_the_own_dimensions(
    pairs, extra_budgets, message
):
    layout = _pairs_layout() if pairs else graph_layout([1], cutoff=CUTOFF)
    policy = BUDGET.model_copy(update={"extra_budgets": extra_budgets})
    samples = [graph_sample(c, None, layout)[0] for c in STRUCTURES[:2]]
    with pytest.raises(ValueError, match=message):
        pad_batch(*collate(samples, layout, check=False), policy, layout)


class CellTrace(BatchRequirement):
    """The trace of each structure's cell: a floating field read off ``cell``."""

    kind = "test_cell_trace"
    field_prefix = "cell_trace"

    def batch_fields(self):
        return {"cell_trace_value": FieldSpec(shape=("n_graphs",), dtype="float")}

    def reads(self):
        return frozenset({"cell"})

    def build(self, view, budgets):
        del budgets
        return {"cell_trace_value": np.trace(view["cell"], axis1=1, axis2=2)}

    def check_fields(self, graph, info):
        del info
        trace = np.trace(graph["cell"], axis1=1, axis2=2)
        if not np.allclose(np.asarray(graph["cell_trace_value"]), trace, rtol=1e-2):
            raise BatchRequirementError("'cell_trace_value' is not the trace")


@pytest.mark.parametrize("float_dtype", ["float16", "bfloat16", "float32"])
def test_a_half_precision_batch_is_read_on_the_host_and_checked(
    float_dtype, monkeypatch
):
    """numpy has no bfloat16: the host view and the batch checks read a
    two-byte float as float32, and the field lands in the batch's dtype."""
    periodic = dataclasses.replace(
        STRUCTURES[0], cell=np.eye(3) * 3.0, pbc=(True, True, True)
    )
    layout = graph_layout(
        [1], cutoff=CUTOFF, float_dtype=float_dtype, requirements=[CellTrace()]
    )
    graph, info = BatchBuilder(layout, NoPadding())([periodic, STRUCTURES[1]])
    check_batch_invariants(graph, info)
    trace = graph["cell_trace_value"]
    assert trace.dtype == getattr(torch, float_dtype)
    expected = torch.diagonal(graph["cell"].float(), dim1=1, dim2=2).sum(-1)
    assert torch.equal(trace.float(), expected.to(trace.dtype).float())
    del graph["cell_trace_value"]
    apply_batch_requirements(graph, info, layout.requirements, validate=True)
    monkeypatch.setattr(CellTrace, "build", lambda *_: {"cell_trace_value": np.ones(2)})
    with pytest.raises(BatchRequirementError, match="not the trace"):
        apply_batch_requirements(graph, info, layout.requirements, validate=True)


@pytest.mark.parametrize("edges_budget", [0, 4])
def test_a_batch_built_without_edges_keeps_an_atom_only_for_padding_edges(
    edges_budget,
):
    """A device search pads the edges it joins to the edge budget, on a padding
    atom. A budget of zero adds no padding edge, so real nodes may fill the
    node budget."""
    plain = graph_layout([1], cutoff=CUTOFF)
    samples = [graph_sample(c, None, plain)[0] for c in STRUCTURES[:2]]
    n_real = sum(len(c.positions) for c in STRUCTURES[:2])
    policy = FixedPadding(
        nodes_budget=n_real,
        edges_budget=edges_budget,
        graphs_budget=3,
        on_overflow="error",
    )
    batch = collate(samples, plain, check=False)
    if edges_budget:
        with pytest.raises(PaddingOverflowError, match="nodes"):
            pad_batch(*batch, policy, plain)
        return
    _, info = pad_batch(*batch, policy, plain)
    assert (info.num_nodes, info.num_graphs) == (n_real, 3)
