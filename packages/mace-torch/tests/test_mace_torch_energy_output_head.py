"""The energy head: the E0 table, the two sums, the dtypes it is handed, the
pair repulsion's placement, and what it saves. Its numbers against the frozen
tree are in tests/parity/test_energy_head_parity.py."""

import inspect

import pytest
import torch
from conftest import PRECISIONS, assert_close, fp32_only, precision
from mace_core.heads import ResolvedE0s, ResolvedScaleShift
from mace_torch.kernels import canonical_state, load_canonical_state, segment_sum
from mace_torch.kernels.dtypes import ModelDtypes, model_dtypes
from mace_torch.models import EnergyOutputHead, energy
from mace_torch.nn.embedding import ElementEmbedding

HEADS = ("pbe", "mp2")
ATOMIC_NUMBERS = (1, 8)
#: Neither is a float32 number, so a table held at float32 would show it.
E0S = {"pbe": {1: -13.6, 8: -2041.3}, "mp2": {1: -13.2, 8: -2040.1}}
RESOLVED = ResolvedE0s(values=E0S, provenance={"pbe": "average", "mp2": "table"})
SCALE, SHIFT = (1.7, 0.6), (0.3, -0.4)
SCALE_SHIFT = ResolvedScaleShift(heads=HEADS, scale=SCALE, shift=SHIFT)


def _head(dtype, *, zbl_in_scale_shift=True, node_energy_dtype="float64", dtypes=None):
    return EnergyOutputHead(
        RESOLVED,
        SCALE_SHIFT,
        ATOMIC_NUMBERS,
        zbl_in_scale_shift=zbl_in_scale_shift,
        dtypes=dtypes or model_dtypes(PRECISIONS[dtype], node_energy_dtype, "cpu"),
    )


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


def test_the_head_holds_each_value_in_the_dtype_it_is_handed(dtype):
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
    terms = head(layers, None, element_index, node_head, batch, 3)
    e0 = torch.tensor(RESOLVED.to_array(HEADS, ATOMIC_NUMBERS))[
        node_head, element_index
    ]
    scale = torch.tensor(SCALE)[node_head]
    shift = torch.tensor(SHIFT)[node_head]
    expected = e0 + scale * (layers[0] + layers[1]).double() + shift
    assert_close(terms.node_energies, expected, "node energies")


def test_the_table_columns_are_the_element_embeddings(dtype):
    """The head takes the embedding's own table, buffer included, and its
    columns are the embedding's."""
    embedding = ElementEmbedding((8, 1, 8), 4)
    head = EnergyOutputHead(
        RESOLVED,
        SCALE_SHIFT,
        embedding.atomic_numbers,
        zbl_in_scale_shift=True,
        dtypes=model_dtypes(precision(), "float64", "cpu"),
    )
    columns = embedding.atomic_numbers.tolist()
    assert head.e0_table.tolist() == RESOLVED.to_array(HEADS, columns)


@pytest.mark.parametrize(
    ("atomic_numbers", "message"),
    [
        ((8, 1), "is not ascending with each element once"),
        ((1, 1, 8), "is not ascending with each element once"),
        ((0, 1), r"^atomic_numbers: .*holds \[0\]"),
    ],
)
def test_a_table_that_is_not_an_element_embeddings_is_refused(atomic_numbers, message):
    """A table in another order would put each E0 in another element's
    column, so it is refused rather than sorted."""
    with pytest.raises(ValueError, match=message):
        EnergyOutputHead(
            RESOLVED,
            SCALE_SHIFT,
            atomic_numbers,
            zbl_in_scale_shift=True,
            dtypes=model_dtypes(precision(), "float64", "cpu"),
        )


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
    terms = head(layers, None, element_index, node_head, batch, 1)

    node_e0 = head.e0_table[0, element_index].to(dtype)
    node_interaction = head.scale[0] * layers[0] + head.shift[0]
    wide = head.node_energy_dtype
    e0_sum = segment_sum(node_e0.to(wide), batch, 1)
    wide_interaction_sum = segment_sum(node_interaction.to(wide), batch, 1)
    assert torch.equal(
        terms.interaction_energy, segment_sum(node_interaction, batch, 1)
    )
    assert torch.equal(terms.total_energy, (e0_sum + wide_interaction_sum).to(dtype))
    if dtype == torch.float32:
        fused = segment_sum(node_e0 + node_interaction, batch, 1)
        assert (fused - terms.total_energy).abs().item() > 1.0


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
    terms = head(layers, None, element_index, node_head, batch, 3)
    assert terms.total_energy.dtype == terms.interaction_energy.dtype == dtype
    assert terms.node_energies.dtype == getattr(torch, accumulate)


@fp32_only
def test_a_head_handed_no_float64_runs_without_it(dtype):
    """What a device without float64 is handed: every value in the model's
    dtype, on that device when there is one."""
    head = _head(dtype, dtypes=ModelDtypes(dtype, dtype, dtype))
    assert head.e0_table.dtype == dtype
    assert head.node_energy_dtype == dtype
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    head = head.to(device)
    layers, element_index, node_head, batch = _batch(dtype)
    terms = head(
        [layer.to(device) for layer in layers],
        None,
        element_index.to(device),
        node_head.to(device),
        batch.to(device),
        3,
    )
    assert terms.node_energies.dtype == terms.total_energy.dtype == dtype


@pytest.mark.parametrize("zbl_in_scale_shift", [True, False])
def test_the_pair_repulsion_is_scaled_only_when_the_flag_says(
    dtype, zbl_in_scale_shift
):
    """Scaled, the pair term is multiplied by its head's scale; unscaled, it is
    added as it is. The two differ by ``(scale - 1) P`` per atom."""
    head = _head(dtype, zbl_in_scale_shift=zbl_in_scale_shift)
    layers, element_index, node_head, batch = _batch(dtype)
    pair = torch.linspace(0.5, 3.0, 7, dtype=dtype)
    without = head(layers, None, element_index, node_head, batch, 3)
    with_pair = head(layers, pair, element_index, node_head, batch, 3)
    added = head.scale[node_head] * pair if zbl_in_scale_shift else pair
    assert_close(with_pair.node_energies - without.node_energies, added, "pair term")


def test_the_total_and_the_interaction_energy_have_one_gradient(dtype):
    """The isolated-atom energies do not depend on the positions, so a
    derivative engine may differentiate the total."""
    head = _head(dtype)
    _, element_index, node_head, batch = _batch(dtype)
    positions = torch.randn(7, 3, dtype=dtype, requires_grad=True)
    layers = [positions.pow(2).sum(-1), positions.sin().sum(-1)]
    terms = head(layers, positions[:, 0].exp(), element_index, node_head, batch, 3)
    (from_total,) = torch.autograd.grad(
        terms.total_energy.sum(), positions, retain_graph=True
    )
    (from_interaction,) = torch.autograd.grad(terms.interaction_energy.sum(), positions)
    assert torch.equal(from_total, from_interaction)


def test_the_saved_state_is_the_table_and_the_scale_and_shift(dtype):
    head = _head(dtype)
    state = canonical_state(head)[""]
    assert set(state) == {"e0_table", "scale", "shift"}
    assert state["e0_table"].dtype == torch.float64

    other = EnergyOutputHead(
        ResolvedE0s(
            values={name: dict.fromkeys(ATOMIC_NUMBERS, 0.0) for name in HEADS},
            provenance=dict.fromkeys(HEADS, "table"),
        ),
        ResolvedScaleShift(heads=HEADS, scale=(1.0, 1.0), shift=(0.0, 0.0)),
        ATOMIC_NUMBERS,
        zbl_in_scale_shift=True,
        dtypes=model_dtypes(precision(), "float64", "cpu"),
    )
    load_canonical_state(other, canonical_state(head))
    for name in ("e0_table", "scale", "shift"):
        assert torch.equal(getattr(other, name), getattr(head, name)), name


@fp32_only
def test_a_table_saved_without_float64_loads_into_a_head_with_it(dtype):
    """A model built where there is no float64 saves its table in float32, and
    a head that holds float64 loads it converted, as every module does."""
    narrow = _head(dtype, dtypes=ModelDtypes(dtype, dtype, dtype))
    wide = _head(dtype)
    load_canonical_state(wide, canonical_state(narrow))
    assert wide.e0_table.dtype == torch.float64
    assert torch.equal(wide.e0_table, narrow.e0_table.double())


def test_a_head_without_energies_is_an_error_at_build(dtype):
    with pytest.raises(KeyError, match="head 'ccsd'"):
        EnergyOutputHead(
            RESOLVED,
            ResolvedScaleShift(heads=("pbe", "ccsd"), scale=SCALE, shift=SHIFT),
            ATOMIC_NUMBERS,
            zbl_in_scale_shift=True,
            dtypes=model_dtypes(precision(), "float64", "cpu"),
        )


def test_a_batch_without_layers_is_an_error(dtype):
    _, element_index, node_head, batch = _batch(dtype)
    with pytest.raises(ValueError, match="node_energy_layers is empty"):
        _head(dtype)([], None, element_index, node_head, batch, 3)


def test_the_head_writes_no_double_cast():
    """The per-atom energies take ``node_energies`` and the sums the model's
    dtype. A literal ``.double()`` would fix one of them whatever the head is
    handed, and on a device without float64 it would fail."""
    assert ".double()" not in inspect.getsource(energy)
