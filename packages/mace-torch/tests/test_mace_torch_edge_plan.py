"""Ordering changes only an edge permutation; runs are built on the padded batch."""

import itertools

import numpy as np
import pytest
import torch
from conftest import TOLERANCES, fp64_only
from mace_core.data import Configuration
from mace_core.edges import EDGE_FEATURES, plan_edges
from mace_core.graph import (
    FixedPadding,
    check_batch_invariants,
    graph_layout,
    graph_sample,
)
from mace_core.neighbors import AllPairsBackend, get_neighborhood
from mace_torch.graph import (
    EdgeRuns,
    apply_edge_plan,
    build_batch,
    check_edge_runs,
    collate,
    edge_run_fields,
    pad_batch,
)
from mace_torch_compile_fixtures import deployed
from mace_torch_neighbor_fixtures import require_cuda


def layout(cutoff=1.3):
    return graph_layout([1], cutoff=cutoff, requirement_fields=edge_run_fields())


FEATURE_SETS = [
    frozenset(combination)
    for size in range(4)
    for combination in itertools.combinations(sorted(EDGE_FEATURES), size)
]


def graph(device="cpu", empty=False):
    config = Configuration(
        atomic_numbers=np.ones(4, dtype=np.int64),
        positions=np.array(
            [[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [0.0, 0.8, 0.0], [10.0, 0.0, 0.0]]
        ),
    )
    result, _, info = build_batch(
        [config],
        layout(0.01 if empty else 1.3),
        neighbor_backend=AllPairsBackend(),
        device=device,
    )
    # Start from an arbitrary order, with one disconnected atom.
    order = torch.arange(result["edge_index"].shape[1] - 1, -1, -1, device=device)
    result["edge_index"] = result["edge_index"][:, order]
    for key in ("shifts", "unit_shifts"):
        result[key] = result[key][order]
    return result, info


def assert_features(data, info, features):
    check_batch_invariants(data, info)
    check_edge_runs(data)
    if "sorted_by_sender" in features:
        assert torch.all(data["edge_index"][0, 1:] >= data["edge_index"][0, :-1])
    for side, row in (("sender", 0), ("receiver", 1)):
        if f"{side}_runs" in features:
            runs = EdgeRuns.from_graph(data, side)
            assert torch.equal(
                runs.order, torch.argsort(data["edge_index"][row], stable=True)
            )
            expected = torch.bincount(
                data["edge_index"][row], minlength=len(data["positions"])
            )
            assert torch.equal(runs.offsets[1:] - runs.offsets[:-1], expected)


@pytest.mark.parametrize("required", FEATURE_SETS)
@pytest.mark.parametrize("guaranteed", FEATURE_SETS)
def test_every_plan_preserves_edges_and_existing_features(required, guaranteed):
    original, info = graph()
    prepared = apply_edge_plan(original, plan_edges(guaranteed, set()))
    snapshot = {
        key: value.clone() if isinstance(value, torch.Tensor) else value
        for key, value in prepared.items()
    }
    actual = apply_edge_plan(prepared, plan_edges(required, guaranteed))
    assert_features(actual, info, required | guaranteed)
    before = sorted(
        zip(
            original["edge_index"].T.tolist(),
            original["shifts"].tolist(),
            original["unit_shifts"].tolist(),
            strict=True,
        )
    )
    after = sorted(
        zip(
            actual["edge_index"].T.tolist(),
            actual["shifts"].tolist(),
            actual["unit_shifts"].tolist(),
            strict=True,
        )
    )
    assert before == after
    for key, value in snapshot.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(prepared[key], value)


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("features", FEATURE_SETS)
def test_runs_built_on_the_padded_batch_hold_its_padding_edges(empty, features):
    original, info = graph(empty=empty)
    padded, padded_info = pad_batch(
        original,
        info,
        FixedPadding(nodes_budget=7, edges_budget=32, graphs_budget=3),
        layout(0.01 if empty else 1.3),
    )
    planned = apply_edge_plan(padded, plan_edges(features, set()))
    assert_features(planned, padded_info, features)


def test_a_batch_carrying_runs_is_not_padded():
    original, info = graph()
    planned = apply_edge_plan(original, plan_edges({"receiver_runs"}, set()))
    with pytest.raises(ValueError, match="receiver_"):
        pad_batch(
            planned,
            info,
            FixedPadding(nodes_budget=7, edges_budget=32, graphs_budget=3),
            layout(),
        )


@pytest.mark.parametrize(
    "key", ["sender_order", "receiver_order", "sender_counts", "receiver_counts"]
)
def test_a_sample_cannot_carry_collated_runs(key):
    config = Configuration(atomic_numbers=np.array([1]), positions=np.zeros((1, 3)))
    neighbors = get_neighborhood(config.positions, 1.0, backend=AllPairsBackend())
    sample, _ = graph_sample(config, neighbors, layout(1.0))
    sample[key] = np.zeros(0, dtype=np.int64)
    with pytest.raises(ValueError, match=key):
        collate([sample], layout(1.0))


@pytest.mark.parametrize(
    "corruption", ["missing", "duplicate", "counts", "unstable", "negative"]
)
def test_validation_refuses_inconsistent_runs(corruption):
    prepared = apply_edge_plan(graph()[0], plan_edges(EDGE_FEATURES, set()))
    if corruption == "missing":
        del prepared["receiver_counts"]
    elif corruption == "duplicate":
        prepared["receiver_order"][0] = prepared["receiver_order"][1]
    elif corruption == "counts":
        prepared["receiver_counts"][0] += 1
    elif corruption == "negative":
        prepared["receiver_order"][0] = -1
    else:
        prepared["receiver_order"] = prepared["receiver_order"].flip(0)
    with pytest.raises(ValueError, match="receiver_"):
        check_edge_runs(prepared)


@pytest.mark.gpu
def test_edge_adaptation_and_padding_remain_on_cuda(monkeypatch):
    require_cuda()
    prepared, info = graph(device="cuda")
    with monkeypatch.context() as patch:
        patch.setattr(
            torch.Tensor, "cpu", lambda *a, **k: pytest.fail("copied edges to CPU")
        )
        padded, padded_info = pad_batch(
            prepared,
            info,
            FixedPadding(nodes_budget=7, edges_budget=32, graphs_budget=3),
            layout(),
        )
        padded = apply_edge_plan(padded, plan_edges(EDGE_FEATURES, set()))
    assert_features(padded, padded_info, EDGE_FEATURES)
    assert padded["receiver_order"].device.type == "cuda"


@fp64_only
def test_ordering_and_padding_preserve_model_outputs_and_force_training_gradients():
    deployment = deployed()
    config = Configuration(
        atomic_numbers=np.array([8, 1, 1]),
        positions=np.array([[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [-0.2, 0.9, 0.0]]),
        cell=np.eye(3) * 6.0,
        pbc=(True, True, True),
        head=deployment.heads[0],
    )
    model_layout = deployment.graph_layout().model_copy(
        update={"cutoff": 4.0, "requirement_fields": edge_run_fields()}
    )
    original, _, info = build_batch(
        [config], model_layout, neighbor_backend=AllPairsBackend()
    )
    for key in ("edge_index", "unit_shifts", "shifts"):
        original[key] = original[key].flip(1 if key == "edge_index" else 0)
    padded, padded_info = pad_batch(
        original,
        info,
        FixedPadding(nodes_budget=6, edges_budget=32, graphs_budget=2),
        model_layout,
    )
    padded = apply_edge_plan(padded, plan_edges(EDGE_FEATURES, set()))
    info = padded_info.padding
    assert info is not None
    parameters = [p for p in deployment.engine.parameters() if p.requires_grad]
    outputs, gradients = [], []
    for batch in (original, padded):
        output = deployment.engine(batch, compute=("forces", "stress"), training=True)
        values = {
            "total_energy": output.total_energy[: info.n_real_graphs],
            "forces": output.forces[: info.n_real_nodes],
            "stress": output.stress[: info.n_real_graphs],
        }
        loss = values["forces"].square().sum() + values["stress"].square().sum()
        gradients.append(torch.autograd.grad(loss, parameters, allow_unused=True))
        outputs.append(values)
    atol, rtol = TOLERANCES[torch.float64]
    for key in ("total_energy", "forces", "stress"):
        torch.testing.assert_close(
            outputs[0][key], outputs[1][key], atol=atol, rtol=rtol
        )
    for expected, actual in zip(*gradients, strict=True):
        assert (expected is None) == (actual is None)
        if expected is not None:
            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
