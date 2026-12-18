"""The v1 energy observable against the frozen tree's energy assembly, in one
process.

The legacy models are run as they are, and each layer's readout is captured
with a forward hook. The v1 observable is given the same per-layer site
energies through a readout that returns them, the legacy model's isolated-atom
energies, scale and shift, and computes the pair repulsion itself from the
same graph. It must give the energies back.

Both agree to rounding only. `ScaleShiftMACE` puts the pair repulsion inside
the sum it scales, where the v1 observable scales it as a term of its own, and
the plain `MACE` sums every contribution separately and adds the sums, where
the v1 observable takes two sums. The float32 case is compared at the fp32
row.
"""

import numpy as np
import pytest
import torch
from mace import modules
from mace_torch.models import EnergyObservable
from mace_torch.nn.backbone import NodeFeatures
from torch import nn

from tests.golden import anchors, harness
from tests.parity.legacy_models import ELEMENTS, energy_observable_from, live_model

CLOSED_FORM = harness.tolerance("closed_form_fp64")
#: The row each dtype is compared at.
ROWS = {torch.float64: CLOSED_FORM, torch.float32: harness.tolerance("fp32")}

FIXTURES = ("water_cluster", "triclinic_bulk", "dimer_short", "isolated_atom")

#: Large and distinct isolated-atom energies, two heads' worth.
E0_ROWS = ((-13.6, -1029.8, -2041.3), (-13.2, -1030.4, -2040.1))


@pytest.fixture(name="fixtures", scope="module")
def fixture_fixtures():
    return harness.load_fixtures(names=FIXTURES, elements=ELEMENTS)


def _run_legacy(legacy, graph):
    """The legacy outputs, and what reached its energy assembly."""
    captured: dict[str, list] = {"layers": [], "pair": []}
    handles = [
        readout.register_forward_hook(
            lambda _module, _inputs, output: captured["layers"].append(output)
        )
        for readout in legacy.readouts
    ]
    if hasattr(legacy, "pair_repulsion_fn"):
        handles.append(
            legacy.pair_repulsion_fn.register_forward_hook(
                lambda _module, _inputs, output: captured["pair"].append(output)
            )
        )
    try:
        output = legacy(dict(graph), compute_force=False)
    finally:
        for handle in handles:
            handle.remove()
    node_head = graph["head"][graph["batch"]]
    rows = torch.arange(node_head.shape[0])
    layers = [layer[rows, node_head] for layer in captured["layers"]]
    pair = captured["pair"][0] if captured["pair"] else None
    return output, layers, pair


class SiteEnergies(nn.Module):
    """A readout that gives the legacy model's captured site energies."""

    def __init__(self):
        super().__init__()
        self.values: list[torch.Tensor] = []

    def forward(self, layers, node_head):
        return [value[:, None] for value in self.values]


def _observable(legacy, precision="float64") -> EnergyObservable:
    return energy_observable_from(legacy, SiteEnergies(), precision)


def _v1(observable: EnergyObservable, graph, layers):
    observable.readout.values = layers
    element_index = graph["node_attrs"].argmax(dim=-1)
    v1_graph = dict(graph)
    v1_graph["node_atomic_numbers"] = torch.tensor(ELEMENTS)[element_index]
    features = NodeFeatures(
        layers=(),
        node_attrs=graph["node_attrs"],
        element_index=element_index,
        embedding=torch.empty(0),
    )
    return observable(v1_graph, features, graph["head"][graph["batch"]])


def _graph(legacy, fixtures, dtype, head=0):
    graph = dict(
        anchors.anchor_batch(
            legacy, [fixtures[name] for name in FIXTURES], dtype
        ).to_dict()
    )
    graph["head"] = torch.full_like(graph["head"], head)
    return graph


@pytest.fixture(name="dtype", params=[torch.float64, torch.float32], ids=str)
def fixture_dtype(request):
    """The dtype under test, set as the process default as well: the legacy
    model reads the default while it runs, and a float32 model under a
    float64 default returns float64 energies."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(request.param)
    try:
        yield request.param
    finally:
        torch.set_default_dtype(previous)


def test_the_scaleshift_anchor_is_reproduced(fixtures, dtype):
    legacy = anchors.load_anchor("tiny_scaleshift", dtype)
    graph = _graph(legacy, fixtures, dtype)
    expected, layers, _ = _run_legacy(legacy, graph)
    precision = {torch.float64: "float64", torch.float32: "float32"}[dtype]
    ours = _v1(_observable(legacy, precision), graph, layers)

    assert ours["energy"].dtype == dtype
    assert ours["node_energies"].dtype == torch.float64
    for name, value in (
        ("energy", ours["energy"]),
        ("interaction_energy", ours["interaction_energy"]),
        ("node_energy", ours["node_energies"]),
    ):
        harness.assert_within(
            ROWS[dtype], value.detach(), expected[name].detach(), name
        )


def test_the_plain_anchor_is_reproduced_to_rounding(fp64, fixtures):
    legacy = anchors.load_anchor("tiny_mace")
    graph = _graph(legacy, fixtures, torch.float64)
    expected, layers, _ = _run_legacy(legacy, graph)
    ours = _v1(_observable(legacy), graph, layers)

    for name, value in (
        ("energy", ours["energy"]),
        ("node_energy", ours["node_energies"]),
    ):
        assert value.dtype == expected[name].dtype, name
        torch.testing.assert_close(
            value, expected[name], atol=CLOSED_FORM.atol, rtol=CLOSED_FORM.rtol
        )


def _pair_repulsion_model(model_class, seed, heads=("Default",), **extra):
    return live_model(
        model_class,
        seed=seed,
        atomic_energies=np.squeeze(E0_ROWS[: len(heads)]),
        pair_repulsion=True,
        heads=list(heads),
        **extra,
    )


@pytest.mark.parametrize(
    "model_class,extra",
    [
        (modules.MACE, {}),
        (
            modules.ScaleShiftMACE,
            {"atomic_inter_scale": 1.7, "atomic_inter_shift": 0.3},
        ),
    ],
    ids=["MACE", "ScaleShiftMACE"],
)
def test_each_class_places_the_pair_repulsion_where_its_flag_says(
    fp64, fixtures, model_class, extra
):
    """`ScaleShiftMACE` scales the pair repulsion by the head's scale, and
    with a scale that is not one the unscaled repulsion is more than an eV
    away. `MACE` adds it unscaled; with no scale or shift of
    its own the two placements give it the same energy. The short dimer makes
    the pair term large."""
    legacy = _pair_repulsion_model(model_class, seed=3, **extra)
    graph = _graph(legacy, fixtures, torch.float64)
    expected, layers, pair = _run_legacy(legacy, graph)
    assert pair is not None and pair.abs().max() > 1.0

    ours = _observable(legacy)
    terms = _v1(ours, graph, layers)
    torch.testing.assert_close(
        terms["energy"],
        expected["energy"],
        atol=CLOSED_FORM.atol,
        rtol=CLOSED_FORM.rtol,
    )

    ours.zbl_in_scale_shift = not ours.zbl_in_scale_shift
    swapped = _v1(ours, graph, layers)
    if model_class is modules.ScaleShiftMACE:
        assert (swapped["energy"] - expected["energy"]).abs().max() > 1.0
    else:
        torch.testing.assert_close(
            swapped["energy"],
            terms["energy"],
            atol=CLOSED_FORM.atol,
            rtol=CLOSED_FORM.rtol,
        )


def test_each_head_reads_its_own_row(fp64, fixtures):
    """A two-head `ScaleShiftMACE`, each head with its own isolated-atom
    energies, scale and shift, reproduced for a structure on either head."""
    legacy = _pair_repulsion_model(
        modules.ScaleShiftMACE,
        seed=5,
        heads=("first", "second"),
        atomic_inter_scale=[1.7, 0.6],
        atomic_inter_shift=[0.3, -0.4],
    )
    ours = _observable(legacy)
    for head in (0, 1):
        graph = _graph(legacy, fixtures, torch.float64, head=head)
        expected, layers, _ = _run_legacy(legacy, graph)
        terms = _v1(ours, graph, layers)
        for name, value in (
            ("energy", terms["energy"]),
            ("node_energy", terms["node_energies"]),
        ):
            harness.assert_within(
                CLOSED_FORM,
                value.detach(),
                expected[name].detach(),
                f"head {head}: {name}",
            )
