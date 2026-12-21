"""The product basis block: the contraction, the linear, the residual add."""

from typing import Any

import pytest
import torch
from conftest import assert_close, precision
from mace_core.clebsch_gordan.irreps import Irreps
from mace_torch.backends.reference import ReferenceBackend
from mace_torch.kernels import initialize_model_weights
from mace_torch.nn.product_basis import EquivariantProductBasisBlock

BACKEND = ReferenceBackend()


pytestmark = pytest.mark.usefixtures("no_gradients")


def _block(**options: Any) -> EquivariantProductBasisBlock:
    common: dict[str, Any] = {
        "irreps_in": "0e+1o+2e",
        "irreps_out": "0e+1o",
        "correlation": 3,
        "num_elements": 2,
        "share_weights": False,
        "num_features": 4,
        "basis": "reduced",
        "precision": precision(),
    }
    common.update(options)
    block = EquivariantProductBasisBlock(BACKEND, **common)
    initialize_model_weights(block, 2)
    return block


def _message() -> torch.Tensor:
    return torch.randn(5, 4 * 9, generator=torch.Generator().manual_seed(3))


def test_the_skip_is_added_after_the_linear():
    block = _block()
    message = _message()
    element = torch.tensor([0, 1, 1, 0, 1])
    skip = torch.randn(5, 4 * 4, generator=torch.Generator().manual_seed(4))
    without = block(message, element)
    assert_close(block(message, element, skip), without + skip, "residual add")
    assert_close(without, block.linear(block.contraction(message, element)), "order")


def test_each_element_reads_its_own_weights():
    block = _block()
    message = _message()
    assert not torch.allclose(
        block(message, torch.zeros(5, dtype=torch.long)),
        block(message, torch.ones(5, dtype=torch.long)),
    )


def test_a_block_that_shares_its_weights_holds_one_row_of_them():
    block = _block(share_weights=True)
    assert block.contraction.kernel_spec.num_elements == 1
    assert block.contraction.weights[0].shape[0] == 1
    assert block(_message(), torch.zeros(5, dtype=torch.long)).shape == (
        5,
        4 * Irreps.parse("0e+1o").dimension,
    )


def test_a_block_holds_one_row_of_weights_per_element_unless_it_shares_them():
    block = _block(num_elements=3)
    assert block.contraction.weights[0].shape[0] == 3


@pytest.mark.parametrize("basis", ["reduced", "full"])
def test_the_basis_is_handed_to_the_contraction_unchanged(basis):
    assert _block(basis=basis).contraction.kernel_spec.basis == basis


def test_a_block_that_shares_its_weights_reads_no_element():
    """One row of contraction weights serves every element, so the element
    index it is handed changes nothing."""
    block = _block(num_elements=3, share_weights=True)
    message = torch.randn(3, 4 * 9, generator=torch.Generator().manual_seed(0))
    first = block(message, torch.tensor([0, 0, 0]))
    assert torch.equal(block(message, torch.tensor([0, 1, 2])), first)
