"""Batch requirements on torch batches: loader workers, devices and dtypes.

The kind built here, ``test_atom_shares``, is declared by a dummy model config
and registered through an entry point naming its class in this module, the way
a third-party kind is. A loader worker reaches its code through the class the
pickled requirement names. It builds an index and a floating field per node,
and refuses a structure of too many atoms.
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
    BatchRequirement,
    BatchRequirementError,
    build_requirements,
)
from mace_core.data import Configuration
from mace_core.graph import (
    FixedPadding,
    NoPadding,
    check_batch_invariants,
    check_layout,
    graph_layout,
    graph_sample,
)
from mace_core.graph.schema import GRAPH_CORE, FieldSpec
from mace_core.neighbors import AllPairsBackend, get_neighborhood
from mace_torch.graph import apply_batch_requirements, collate, pad_batch
from mace_torch.graph.collate import as_tensor
from torch.utils._python_dispatch import TorchDispatchMode

CUTOFF = 2.0


class AtomShares(BatchRequirement):
    """The first atom of each node's structure and the share of the structure
    each real atom is, 0 on padding."""

    kind = "test_atom_shares"
    field_prefix = "atom_shares"

    max_atoms: int = 6

    def batch_fields(self):
        return {
            "atom_shares_first": FieldSpec(shape=("n_nodes",), dtype="int64"),
            "atom_shares_value": FieldSpec(shape=("n_nodes",), dtype="float"),
        }

    def reads(self):
        return frozenset({"ptr"})

    def build(self, view):
        ptr = view["ptr"]
        sizes = np.diff(ptr)
        shares = np.repeat(1.0 / np.maximum(sizes, 1), sizes)
        shares[view.info.padding.n_real_nodes :] = 0.0
        return {
            "atom_shares_first": np.repeat(ptr[:-1], sizes),
            "atom_shares_value": shares,
        }

    def check_fields(self, graph, info):
        del graph, info

    def validate_structure(self, structure):
        if structure.n_atoms > self.max_atoms:
            raise BatchRequirementError(
                f"{structure.n_atoms} atoms, over max_atoms={self.max_atoms}."
            )


class EdgeShares(AtomShares):
    """Atom shares that also read the edges."""

    kind = "test_edge_shares"
    field_prefix = "atom_shares"

    def reads(self):
        return frozenset({"ptr", "edge_index"})


class DummyModelConfig:
    """What a model config declares, as ``batch_requirements`` will."""

    def batch_requirements(self):
        return (AtomShares(max_atoms=6),)


@pytest.fixture(autouse=True)
def _registered(register_requirement_kinds):
    register_requirement_kinds(AtomShares, EdgeShares, CellTrace)


def _structure(n_atoms, seed):
    rng = np.random.default_rng(seed)
    return Configuration(
        atomic_numbers=np.ones(n_atoms, dtype=np.int64),
        positions=rng.uniform(0.0, 1.5, size=(n_atoms, 3)),
    )


STRUCTURES = [_structure(n, seed) for seed, n in enumerate((3, 2, 1, 4, 2, 3))]


def _shares_layout():
    """The layout of the dummy model. Built in a test, once its kind is
    registered, as a layout holding a requirement needs."""
    return graph_layout(
        [1], cutoff=CUTOFF, requirements=DummyModelConfig().batch_requirements()
    )


BUDGET = FixedPadding(nodes_budget=12, edges_budget=64, graphs_budget=5)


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
        Structures(STRUCTURES), BatchBuilder(_shares_layout(), BUDGET)
    )
    ours = [
        obj
        for obj in named
        if isinstance(obj, types.FunctionType | types.BuiltinFunctionType)
        and obj.__module__.split(".")[0] in {"mace_core", "mace_torch", __name__}
    ]
    assert ours == []
    assert AtomShares in named


@ONE_DTYPE
@pytest.mark.parametrize("start_method", multiprocessing.get_all_start_methods())
def test_a_dummy_kind_is_built_in_loader_workers_from_its_pickle_alone(start_method):
    """Under every start method a worker builds what the main process does:
    a forked worker inherits the class, a spawned or forkserver one imports
    it again to unpickle the requirement."""
    builder = BatchBuilder(_shares_layout(), BUDGET)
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
        check_layout(graph, _shares_layout(), info)
        assert graph["atom_shares_first"].shape == (12,)
        expected, expected_info = builder(STRUCTURES[first : first + 3])
        assert info == expected_info
        for key in expected:
            assert torch.equal(graph[key], expected[key]), key


@pytest.mark.parametrize("float_dtype", ["float32", "float64"])
def test_the_torch_build_matches_the_numpy_reference(float_dtype):
    """The build writes its shares as float64 whatever the layout: both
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
    assert graph["atom_shares_value"].dtype == getattr(torch, float_dtype)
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
    build = AtomShares.build

    def other_class(self, view):
        built = build(self, view)
        index = torch.as_tensor(built["atom_shares_first"]).to(index_dtype)
        return {**built, "atom_shares_first": index}

    monkeypatch.setattr(AtomShares, "build", other_class)
    with pytest.raises(BatchRequirementError, match="declared int64"):
        BatchBuilder(_shares_layout(), NoPadding())(STRUCTURES[:3])


def test_a_batch_without_requirements_carries_no_requirement_field():
    plain = graph_layout([1], cutoff=CUTOFF)
    graph, info = BatchBuilder(plain, NoPadding())(STRUCTURES[:2])
    assert set(graph) <= set(GRAPH_CORE)
    check_layout(graph, plain, info)


def test_a_requirement_reading_edges_that_are_not_there_yet_waits_for_them():
    shares = EdgeShares(max_atoms=6)
    layout = graph_layout([1], cutoff=CUTOFF, requirements=[shares])
    samples = [graph_sample(c, None, layout)[0] for c in STRUCTURES[:2]]
    graph, info = pad_batch(*collate(samples, layout, check=False), NoPadding(), layout)
    with pytest.raises(BatchRequirementError, match=r"reads \['edge_index'\]"):
        apply_batch_requirements(graph, info, [shares])


class CellTrace(BatchRequirement):
    """The trace of each structure's cell: a floating field read off ``cell``."""

    kind = "test_cell_trace"
    field_prefix = "cell_trace"

    def batch_fields(self):
        return {"cell_trace_value": FieldSpec(shape=("n_graphs",), dtype="float")}

    def reads(self):
        return frozenset({"cell"})

    def build(self, view):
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
