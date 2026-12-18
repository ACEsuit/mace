"""A model's dtypes, resolved once for the device it is built for."""

import warnings
from typing import get_args

import pytest
import torch
from conftest import PRECISIONS, fp32_only, fp64_only
from mace_core.kernels.precision import ModelPrecision
from mace_torch.kernels.dtypes import TORCH_DTYPES, ModelDtypes, model_dtypes


@pytest.mark.parametrize("node_energy_dtype", ["model", "float64"])
def test_the_e0_table_is_float64_on_a_device_that_holds_it(dtype, node_energy_dtype):
    if node_energy_dtype == "model":
        node_energy_dtype = PRECISIONS[dtype]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dtypes = model_dtypes(PRECISIONS[dtype], node_energy_dtype, "cpu")
    assert dtypes == ModelDtypes(
        compute=dtype,
        node_energies=getattr(torch, node_energy_dtype),
        isolated_atom_energies=torch.float64,
        device=torch.device("cpu"),
    )


@fp64_only
def test_per_atom_energies_narrower_than_the_model_are_refused(dtype):
    with pytest.raises(ValueError, match=r"node_energies=torch\.float32 is narrower"):
        model_dtypes("float64", "float32", "cpu")


@pytest.mark.parametrize(
    ("dtypes", "message"),
    [
        (
            (torch.float64, torch.float64, torch.float32),
            "isolated_atom_energies=torch.float32 is narrower",
        ),
        (
            (torch.float32, torch.float32, torch.float16),
            "isolated_atom_energies=torch.float16 is not one of",
        ),
    ],
)
def test_dtypes_built_directly_are_held_to_the_same_rules(dtypes, message):
    with pytest.raises(ValueError, match=message):
        ModelDtypes(*dtypes, device=torch.device("cpu"))


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"precision": "bfloat16"}, "precision='bfloat16' is not one of"),
        ({"node_energy_dtype": "float16"}, "node_energy_dtype='float16' is not one of"),
    ],
)
def test_a_dtype_a_model_does_not_compute_in_is_refused(options, message):
    names = {"precision": "float32", "node_energy_dtype": "float64", **options}
    with pytest.raises(ValueError, match=message):
        model_dtypes(**names, device="cpu")


@fp32_only
def test_a_device_without_float64_holds_everything_in_the_model_dtype_and_says_so(
    dtype,
):
    with pytest.warns(UserWarning, match="mps has no float64"):
        dtypes = model_dtypes("float32", "float64", "mps")
    assert dtypes == ModelDtypes(dtype, dtype, dtype, device=torch.device("mps"))


@fp32_only
def test_a_float32_model_on_a_device_without_float64_warns_about_the_table(dtype):
    with pytest.warns(UserWarning, match="isolated-atom energies are held in"):
        assert model_dtypes("float32", "float32", "mps") == ModelDtypes(
            dtype, dtype, dtype, device=torch.device("mps")
        )


def test_a_float64_model_on_a_device_without_float64_is_refused():
    with pytest.raises(ValueError, match=r"compute=torch\.float64 on mps"):
        model_dtypes("float64", "float64", "mps")


@pytest.mark.parametrize(
    "dtypes",
    [
        (torch.float64, torch.float64, torch.float64),
        (torch.float32, torch.float32, torch.float64),
    ],
    ids=["compute", "table"],
)
def test_dtypes_built_directly_are_refused_float64_on_a_device_without_it(dtypes):
    with pytest.raises(ValueError, match=r"on mps, which has no float64"):
        ModelDtypes(*dtypes, device=torch.device("mps"))


@pytest.mark.parametrize("name", ["float64", "float32"])
def test_the_dtypes_name_the_precision_they_compute_in(name):
    assert model_dtypes(name, "float64", "cpu").precision == name


def test_every_model_precision_has_a_torch_dtype_and_nothing_else_does():
    assert set(TORCH_DTYPES) == set(get_args(ModelPrecision))


def test_the_dtypes_carry_the_device_they_were_resolved_for():
    assert model_dtypes("float32", "float64", "cpu").device == torch.device("cpu")
