"""The energy observable: the E0 table, the two sums, the dtypes it is handed,
the pair repulsion's placement, and what it saves. Its numbers against the
frozen tree are in tests/parity/test_energy_observable_parity.py."""

import inspect

import pytest
import torch
from conftest import PRECISIONS, assert_close, fp32_only, precision
from mace_core.data import ResolvedE0s, ResolvedScaleShift
from mace_core.observables import DEFAULT_CATALOGUE
from mace_torch.kernels import canonical_state, load_canonical_state, segment_sum
from mace_torch.kernels.dtypes import ModelDtypes, model_dtypes
from mace_torch.models import EnergyObservable, energy
from mace_torch.nn.backbone import NodeFeatures
from mace_torch.nn.embedding import ElementEmbedding
from mace_torch.nn.radial import ZBLBasis
from torch import nn

ENERGY_DECLARATION = DEFAULT_CATALOGUE.observables[0]
HEADS = ("pbe", "mp2")
ATOMIC_NUMBERS = (1, 8)
ELEMENT_TABLE = torch.tensor(ATOMIC_NUMBERS)
#: Neither is a float32 number, so a table held at float32 would show it.
E0S = {"pbe": {1: -13.6, 8: -2041.3}, "mp2": {1: -13.2, 8: -2040.1}}
RESOLVED = ResolvedE0s(values=E0S, provenance={"pbe": "average", "mp2": "table"})
SCALE, SHIFT = (1.7, 0.6), (0.3, -0.4)
SCALE_SHIFT = ResolvedScaleShift(heads=HEADS, scale=SCALE, shift=SHIFT)


class SiteEnergies(nn.Module):
    """A readout that gives the site energies it is set to, whatever the node
    features; ``values`` is one ``[n_nodes]`` tensor per layer."""

    def __init__(self):
        super().__init__()
        self.values: list[torch.Tensor] = []

    def forward(self, layers, node_head):
        return [value[:, None] for value in self.values]


def _head(
    dtype,
    *,
    zbl_in_scale_shift=True,
    node_energy_dtype="float64",
    dtypes=None,
    pair_repulsion=None,
    atomic_numbers=ELEMENT_TABLE,
    embedding_readout=None,
):
    return EnergyObservable(
        ENERGY_DECLARATION,
        SiteEnergies(),
        RESOLVED,
        SCALE_SHIFT,
        atomic_numbers,
        zbl_in_scale_shift=zbl_in_scale_shift,
        dtypes=dtypes or model_dtypes(PRECISIONS[dtype], node_energy_dtype, "cpu"),
        pair_repulsion=pair_repulsion,
        embedding_readout=embedding_readout,
    )


def _energies(head, layers, element_index, node_head, batch, num_graphs, graph=None):
    """The observable's values for site energies ``layers``."""
    head.readout.values = list(layers)
    ptr = torch.zeros(num_graphs + 1, dtype=torch.int64)
    ptr[1:] = torch.bincount(batch, minlength=num_graphs).cumsum(0)
    graph = {"batch": batch, "ptr": ptr} | (graph or {})
    features = NodeFeatures(
        layers=(),
        node_attrs=torch.empty(0),
        element_index=element_index,
        embedding=torch.empty(0),
    )
    return head(graph, features, node_head)


def _batch(dtype, num_nodes=7, num_layers=2, seed=0):
    generator = torch.Generator().manual_seed(seed)
    layers = [
        torch.randn(num_nodes, generator=generator, dtype=dtype)
        for _ in range(num_layers)
    ]
    element_index = torch.randint(
        0, len(ATOMIC_NUMBERS), (num_nodes,), generator=generator
    )
    batch = torch.tensor([0, 0, 0, 1, 1, 2, 2])[:num_nodes]
    node_head = torch.tensor([0, 1, 1])[batch]
    return layers, element_index, node_head, batch


def test_the_energy_holds_each_value_in_the_dtype_it_is_handed(dtype):
    head = _head(dtype)
    assert head.e0_table.dtype == torch.float64
    assert not list(head.parameters())
    assert head.e0_table.tolist() == RESOLVED.to_array(HEADS, ATOMIC_NUMBERS)
    assert head.scale.dtype == head.shift.dtype == dtype
    assert head.scale.tolist() == pytest.approx(SCALE)


def test_each_structure_reads_its_heads_row(dtype):
    """Each atom's energy is its head's E0 for its element plus its head's
    scale times its site energies plus its head's shift."""
    head = _head(dtype)
    layers, element_index, node_head, batch = _batch(dtype)
    terms = _energies(head, layers, element_index, node_head, batch, 3)
    e0 = torch.tensor(RESOLVED.to_array(HEADS, ATOMIC_NUMBERS))[
        node_head, element_index
    ]
    scale = torch.tensor(SCALE)[node_head]
    shift = torch.tensor(SHIFT)[node_head]
    expected = e0 + scale * (layers[0] + layers[1]).double() + shift
    assert_close(terms["node_energies"], expected, "node energies")


def test_the_table_columns_are_the_element_embeddings():
    """The observable takes the embedding's own table, buffer included, and
    its columns are the embedding's."""
    embedding = ElementEmbedding((8, 1, 8), 4, "float64")
    head = _head(torch.get_default_dtype(), atomic_numbers=embedding.atomic_numbers)
    columns = embedding.atomic_numbers.tolist()
    assert head.e0_table.tolist() == RESOLVED.to_array(HEADS, columns)


@pytest.mark.parametrize(
    "atomic_numbers",
    [torch.tensor([8, 1]), torch.tensor([1, 1, 8]), torch.tensor([1.0, 8.0])],
    ids=["out of order", "a repeat", "not int64"],
)
def test_a_table_that_is_not_the_embeddings_fails_the_assertion(atomic_numbers):
    """Any other order would put each E0 in another element's column."""
    with pytest.raises(AssertionError, match="is not the element embedding's"):
        _head(torch.get_default_dtype(), atomic_numbers=atomic_numbers)


def test_the_total_is_two_sums_and_one_add(dtype):
    """Summed together, the isolated-atom energies swallow the digits of the
    interaction energies. The guard is on the reduction the head really uses:
    the total is the sum of the E0s plus the sum of the interaction energies,
    each at the per-atom energies' dtype, bit for bit, and at ten thousand
    atoms in float32 the fused sum differs from it by more than an eV."""
    num_nodes = 10_000
    head = _head(dtype)
    generator = torch.Generator().manual_seed(1)
    layers = [1e-3 * torch.randn(num_nodes, generator=generator, dtype=dtype)]
    element_index = torch.ones(num_nodes, dtype=torch.int64)
    batch = torch.zeros(num_nodes, dtype=torch.int64)
    node_head = torch.zeros(num_nodes, dtype=torch.int64)
    terms = _energies(head, layers, element_index, node_head, batch, 1)

    node_e0 = head.e0_table[0, element_index].to(dtype)
    node_interaction = head.scale[0] * layers[0] + head.shift[0]
    wide = head.node_energy_dtype
    e0_sum = segment_sum(node_e0.to(wide), batch, 1)
    wide_interaction_sum = segment_sum(node_interaction.to(wide), batch, 1)
    assert torch.equal(terms["interaction_energy"], wide_interaction_sum.to(dtype))
    assert torch.equal(terms["energy"], (e0_sum + wide_interaction_sum).to(dtype))
    if dtype == torch.float32:
        fused = segment_sum(node_e0 + node_interaction, batch, 1)
        assert (fused - terms["energy"]).abs().item() > 1.0


@pytest.mark.parametrize("accumulate", ["model", "float64"])
def test_the_total_is_in_the_model_dtype_and_the_atoms_in_the_accumulation_dtype(
    dtype, accumulate
):
    """`ScaleShiftMACE` accumulates the per-atom energies and the sums of the
    total in float64, `MACE` in its own dtype; both return the totals in the
    model's dtype."""
    accumulate = precision() if accumulate == "model" else accumulate
    head = _head(dtype, node_energy_dtype=accumulate)
    layers, element_index, node_head, batch = _batch(dtype)
    terms = _energies(head, layers, element_index, node_head, batch, 3)
    assert terms["energy"].dtype == terms["interaction_energy"].dtype == dtype
    assert terms["node_energies"].dtype == getattr(torch, accumulate)


@fp32_only
def test_an_energy_handed_no_float64_runs_without_it(dtype):
    """What a device without float64 is handed: every value in the model's
    dtype, on that device when there is one."""
    head = _head(
        dtype, dtypes=ModelDtypes(dtype, dtype, dtype, device=torch.device("cpu"))
    )
    assert head.e0_table.dtype == dtype
    assert head.node_energy_dtype == dtype
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    head = head.to(device)
    layers, element_index, node_head, batch = _batch(dtype)
    terms = _energies(
        head,
        [layer.to(device) for layer in layers],
        element_index.to(device),
        node_head.to(device),
        batch.to(device),
        3,
    )
    assert terms["node_energies"].dtype == terms["energy"].dtype == dtype


def _pair_graph(dtype, seed=2):
    """Seven atoms of the batch close together, every ordered pair an edge,
    so the pair repulsion is large."""
    generator = torch.Generator().manual_seed(seed)
    positions = 0.6 * torch.randn(7, 3, generator=generator, dtype=dtype)
    batch = torch.tensor([0, 0, 0, 1, 1, 2, 2])
    sender, receiver = torch.meshgrid(torch.arange(7), torch.arange(7), indexing="ij")
    same = (batch[sender] == batch[receiver]) & (sender != receiver)
    edge_index = torch.stack([sender[same], receiver[same]])
    return {
        "positions": positions,
        "shifts": torch.zeros(edge_index.shape[1], 3, dtype=dtype),
        "edge_index": edge_index,
    }


@pytest.mark.parametrize("zbl_in_scale_shift", [True, False])
def test_the_pair_repulsion_is_scaled_only_when_the_flag_says(
    dtype, zbl_in_scale_shift
):
    """Scaled, the pair term is multiplied by its head's scale; unscaled, it is
    added as it is. The two differ by ``(scale - 1) P`` per atom. The pair
    repulsion is computed from the graph's positions."""
    zbl = ZBLBasis(precision=precision()).to(dtype)
    layers, element_index, node_head, batch = _batch(dtype)
    graph = _pair_graph(dtype)
    graph["node_atomic_numbers"] = torch.tensor(ATOMIC_NUMBERS)[element_index]
    sender, receiver = graph["edge_index"]
    lengths = (graph["positions"][receiver] - graph["positions"][sender]).norm(
        dim=-1, keepdim=True
    )
    pair = zbl(lengths, graph["node_atomic_numbers"], graph["edge_index"])
    assert pair.abs().max() > 0
    without = _energies(
        _head(dtype, zbl_in_scale_shift=zbl_in_scale_shift),
        layers,
        element_index,
        node_head,
        batch,
        3,
    )
    head = _head(dtype, zbl_in_scale_shift=zbl_in_scale_shift, pair_repulsion=zbl)
    with_pair = _energies(head, layers, element_index, node_head, batch, 3, graph)
    added = head.scale[node_head] * pair if zbl_in_scale_shift else pair
    assert_close(
        with_pair["node_energies"] - without["node_energies"], added, "pair term"
    )


def test_the_total_and_the_interaction_energy_have_one_gradient(dtype):
    """The isolated-atom energies do not depend on the positions, so a
    derivative engine may differentiate the total."""
    head = _head(dtype, pair_repulsion=ZBLBasis(precision=precision()).to(dtype))
    _, element_index, node_head, batch = _batch(dtype)
    graph = _pair_graph(dtype)
    graph["node_atomic_numbers"] = torch.tensor(ATOMIC_NUMBERS)[element_index]
    positions = graph["positions"].requires_grad_(True)
    layers = [positions.pow(2).sum(-1), positions.sin().sum(-1)]
    terms = _energies(head, layers, element_index, node_head, batch, 3, graph)
    (from_total,) = torch.autograd.grad(
        terms["energy"].sum(), positions, retain_graph=True
    )
    (from_interaction,) = torch.autograd.grad(
        terms["interaction_energy"].sum(), positions
    )
    assert torch.equal(from_total, from_interaction)


def test_the_saved_state_is_the_table_and_the_scale_and_shift(dtype):
    head = _head(dtype)
    state = canonical_state(head)[""]
    assert set(state) == {"e0_table", "scale", "shift"}
    assert state["e0_table"].dtype == torch.float64

    other = EnergyObservable(
        ENERGY_DECLARATION,
        SiteEnergies(),
        ResolvedE0s(
            values={name: dict.fromkeys(ATOMIC_NUMBERS, 0.0) for name in HEADS},
            provenance=dict.fromkeys(HEADS, "table"),
        ),
        ResolvedScaleShift(heads=HEADS, scale=(1.0, 1.0), shift=(0.0, 0.0)),
        ELEMENT_TABLE,
        zbl_in_scale_shift=True,
        dtypes=model_dtypes(precision(), "float64", "cpu"),
    )
    load_canonical_state(other, canonical_state(head))
    for name in ("e0_table", "scale", "shift"):
        assert torch.equal(getattr(other, name), getattr(head, name)), name


@fp32_only
def test_a_table_saved_without_float64_loads_into_an_energy_with_it(dtype):
    """A model built where there is no float64 saves its table in float32, and
    a head that holds float64 loads it converted, as every module does."""
    narrow = _head(
        dtype, dtypes=ModelDtypes(dtype, dtype, dtype, device=torch.device("cpu"))
    )
    wide = _head(dtype)
    load_canonical_state(wide, canonical_state(narrow))
    assert wide.e0_table.dtype == torch.float64
    assert torch.equal(wide.e0_table, narrow.e0_table.double())


def test_a_head_without_energies_is_an_error_at_build(dtype):
    with pytest.raises(KeyError, match="head 'ccsd'"):
        EnergyObservable(
            ENERGY_DECLARATION,
            SiteEnergies(),
            RESOLVED,
            ResolvedScaleShift(heads=("pbe", "ccsd"), scale=SCALE, shift=SHIFT),
            ELEMENT_TABLE,
            zbl_in_scale_shift=True,
            dtypes=model_dtypes(precision(), "float64", "cpu"),
        )


def test_the_pair_repulsion_is_held_in_the_models_dtype(dtype):
    """Built in another dtype, it is moved to the model's, so the energy does
    not come out in two dtypes."""
    other = torch.float32 if dtype == torch.float64 else torch.float64
    head = _head(dtype, pair_repulsion=ZBLBasis(precision=precision()).to(other))
    assert all(tensor.dtype == dtype for tensor in head.pair_repulsion.buffers())
    layers, element_index, node_head, batch = _batch(dtype)
    graph = _pair_graph(dtype)
    graph["node_atomic_numbers"] = torch.tensor(ATOMIC_NUMBERS)[element_index]
    terms = _energies(head, layers, element_index, node_head, batch, 3, graph)
    assert terms["energy"].dtype == terms["interaction_energy"].dtype == dtype


def test_ghost_nodes_past_the_local_ones_are_not_counted(dtype):
    """Under a locality split the graph holds ghost nodes after the local
    ones, and the features only the local ones. A ghost sends a pair
    repulsion to a local atom but has no energy of its own."""
    zbl = ZBLBasis(precision=precision())
    layers, element_index, node_head, batch = _batch(dtype)
    graph = _pair_graph(dtype)
    graph["node_atomic_numbers"] = torch.tensor(ATOMIC_NUMBERS)[element_index]
    local = _energies(
        _head(dtype, pair_repulsion=zbl),
        layers,
        element_index,
        node_head,
        batch,
        3,
        dict(graph),
    )
    ghost_position = graph["positions"][:1] + 0.3
    with_ghost = dict(graph)
    with_ghost["positions"] = torch.cat([graph["positions"], ghost_position])
    with_ghost["node_atomic_numbers"] = torch.cat(
        [graph["node_atomic_numbers"], graph["node_atomic_numbers"][:1]]
    )
    with_ghost["edge_index"] = torch.cat(
        [graph["edge_index"], torch.tensor([[7], [0]])], dim=1
    )
    with_ghost["shifts"] = torch.zeros(
        with_ghost["edge_index"].shape[1], 3, dtype=dtype
    )
    ghost_batch = torch.cat([batch, batch[:1]])
    head = _head(dtype, pair_repulsion=zbl)
    head.readout.values = list(layers)
    ptr = torch.tensor([0, 3, 5, 7])
    features = NodeFeatures(
        layers=(),
        node_attrs=torch.empty(0),
        element_index=element_index,
        embedding=torch.empty(0),
    )
    terms = head({"batch": ghost_batch, "ptr": ptr} | with_ghost, features, node_head)
    assert terms["node_energies"].shape == (7,)
    difference = terms["node_energies"] - local["node_energies"]
    assert difference[0] > 0
    assert torch.equal(difference[1:], torch.zeros_like(difference[1:]))


def test_the_energy_writes_no_double_cast():
    """The per-atom energies take ``node_energies`` and the sums the model's
    dtype. A literal ``.double()`` would fix one of them whatever the
    observable is handed, and on a device without float64 it would fail."""
    assert ".double()" not in inspect.getsource(energy)


@fp32_only
def test_an_embedding_energy_keeps_its_digits_beside_a_large_e0(dtype):
    """Each per-atom term is widened before it is added: summed in float32
    first, a 0.0123 eV term beside a 2041 eV one loses about 3e-5 eV."""
    embedding = torch.full((7,), 0.0123, dtype=dtype)
    embedding_readout = SiteEnergies()
    embedding_readout.values = [embedding]
    head = _head(dtype, embedding_readout=embedding_readout)
    layers, element_index, node_head, batch = _batch(dtype)
    terms = _energies(head, layers, element_index, node_head, batch, 3)
    e0 = head.e0_table[node_head, element_index].to(dtype).double()
    interaction = (
        head.scale[node_head] * torch.stack(layers).sum(0) + head.shift[node_head]
    ).double()
    expected = e0 + embedding.double() + interaction
    torch.testing.assert_close(terms["node_energies"], expected, atol=1e-12, rtol=0.0)
    totals = torch.stack([expected[batch == g].sum() for g in range(3)])
    torch.testing.assert_close(terms["energy"].double(), totals, atol=2e-3, rtol=0.0)
