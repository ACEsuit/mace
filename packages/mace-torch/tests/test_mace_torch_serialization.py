"""The checkpoint format: what it holds, and what it refuses.

Two properties are the point and both are about what is *not* in the file. It
holds no pickle, so reading one does not execute anything. And it holds no
backend module tree, so a model trained with one set of kernels is not tied to
them.

The refusals get as much attention as the round trip, because every one of them
replaces a way a checkpoint can load and quietly give a different model.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
import torch
from conftest import fp64_only
from mace_core.config.model import ModelConfig
from mace_core.config.precision import PrecisionConfig
from mace_core.elements import AtomicNumberTable, ResolvedE0s
from mace_core.kernels.precision import Precision
from mace_torch.backends.reference import ReferenceBackend
from mace_torch.models import EnergyReadout, ScaleShiftSpec
from mace_torch.neighbors import resolve_neighbor_backend
from mace_torch.nn.backbone import MACEBackbone
from mace_torch.serialization import (
    FORMAT,
    VERSION,
    CheckpointError,
    canonical_state,
    load_checkpoint,
    save_checkpoint,
)
from safetensors.torch import load_file, save_file

SETTINGS: dict[str, Any] = dict(
    atomic_numbers=[1, 8],
    num_layers=2,
    num_features=4,
    lmax=2,
    hidden_irreps="0e+1o",
    correlation=2,
    avg_num_neighbors=6.0,
)


def build(config: dict[str, Any]) -> MACEBackbone:
    settings = dict(config)
    architecture = ModelConfig(
        num_interactions=settings.pop("num_layers"),
        num_channels=settings.pop("num_features"),
        max_ell=settings.pop("lmax"),
        hidden_irreps=settings.pop("hidden_irreps"),
        correlation=settings.pop("correlation"),
    )
    return MACEBackbone(ReferenceBackend(), config=architecture, **settings)


def trained(seed: int = 0):
    torch.manual_seed(seed)
    model = build(dict(SETTINGS))
    generator = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(
                torch.rand(parameter.shape, generator=generator, dtype=parameter.dtype)
                - 0.5
            )
    return model


@fp64_only
def test_a_model_survives_the_round_trip(tmp_path):
    """Compared on what it computes, not on its weights."""
    import numpy as np
    from mace_core.neighbors import get_neighborhood

    model = trained()
    save_checkpoint(tmp_path / "anchor", model, dict(SETTINGS))
    restored = load_checkpoint(tmp_path / "anchor", build(dict(SETTINGS)))

    positions = np.array([[0.0, 0.0, 0.0], [0.95, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    neighborhood = get_neighborhood(
        positions, 5.0, (False, False, False), None, backend=resolve_neighbor_backend()
    )
    graph = {
        "positions": torch.tensor(positions),
        "node_atomic_numbers": torch.tensor([8, 1, 1]),
        "node_attrs": torch.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 0.0]]),
        "edge_index": torch.tensor(neighborhood.edge_index),
        "shifts": torch.tensor(neighborhood.shifts),
    }
    before = model(graph).layers
    after = restored(graph).layers
    for index, (first, second) in enumerate(zip(before, after, strict=True)):
        assert torch.equal(first, second), f"layer {index} changed"
    assert float(before[0].abs().max()) > 1e-6, "the model computes nothing"


@fp64_only
def test_the_neighbour_normalization_travels_with_the_weights(tmp_path):
    """Rebuilt with a different value, the model loads the recorded one.

    The messages are divided by it, so a checkpoint that dropped it would load
    into whatever the builder happened to pass and compute a different
    function without a word. The round trip above cannot see that, because it
    rebuilds with the very same settings.
    """
    import numpy as np
    from mace_core.neighbors import get_neighborhood

    model = trained()
    save_checkpoint(tmp_path / "anchor", model, dict(SETTINGS))
    restored = load_checkpoint(
        tmp_path / "anchor", build({**SETTINGS, "avg_num_neighbors": 1.0})
    )
    positions = np.array([[0.0, 0.0, 0.0], [0.95, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    neighborhood = get_neighborhood(
        positions, 5.0, (False, False, False), None, backend=resolve_neighbor_backend()
    )
    graph = {
        "positions": torch.tensor(positions),
        "node_atomic_numbers": torch.tensor([8, 1, 1]),
        "node_attrs": torch.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 0.0]]),
        "edge_index": torch.tensor(neighborhood.edge_index),
        "shifts": torch.tensor(neighborhood.shifts),
    }
    for index, (first, second) in enumerate(
        zip(model(graph).layers, restored(graph).layers, strict=True)
    ):
        assert torch.equal(first, second), f"layer {index} changed"


@fp64_only
def test_the_file_holds_no_pickle_and_no_module_tree(tmp_path):
    """What is written is each operator's canonical form, keyed by position.

    Not a `state_dict`: those name a backend's own submodules, so renaming one
    stops a checkpoint loading and swapping the backend means it never did.
    """
    model = trained()
    sidecar = save_checkpoint(tmp_path / "anchor", model, dict(SETTINGS))
    document = json.loads(sidecar.read_text())

    assert document["format"] == FORMAT
    assert document["version"] == VERSION
    assert document["config"] == SETTINGS

    written = {entry["module"] for entry in document["tensors"]}
    assert written == set(canonical_state(model))

    raw = (tmp_path / "anchor.safetensors").read_bytes()
    for marker in (b"__reduce__", b"torch.storage", b"pickle"):
        assert marker not in raw, f"the tensor file contains {marker!r}"


@fp64_only
def test_a_pickled_checkpoint_is_refused_by_name(tmp_path):
    """Reading one executes whatever it holds, so it is not read at all."""
    (tmp_path / "old.pt").write_bytes(b"not really a pickle")
    with pytest.raises(CheckpointError, match="executes whatever"):
        load_checkpoint(tmp_path / "old.pt", build(dict(SETTINGS)))


@fp64_only
def test_a_missing_sidecar_is_refused(tmp_path):
    model = trained()
    save_checkpoint(tmp_path / "anchor", model, dict(SETTINGS))
    (tmp_path / "anchor.json").unlink()
    with pytest.raises(CheckpointError, match="two files"):
        load_checkpoint(tmp_path / "anchor", build(dict(SETTINGS)))


@fp64_only
@pytest.mark.parametrize(
    "field,value,message",
    [("format", "someone-elses", "format")]
    + [("version", version, "version") for version in (1, 2, 3, "1.1", "1.2", 99)],
)
def test_a_file_from_elsewhere_is_refused(tmp_path, field, value, message):
    model = trained()
    sidecar = save_checkpoint(tmp_path / "anchor", model, dict(SETTINGS))
    document = json.loads(sidecar.read_text())
    document[field] = value
    sidecar.write_text(json.dumps(document))

    with pytest.raises(CheckpointError, match=message):
        load_checkpoint(tmp_path / "anchor", build(dict(SETTINGS)))


@fp64_only
def test_tensors_the_sidecar_did_not_declare_are_refused(tmp_path):
    """The sidecar is the manifest, so an extra tensor is a disagreement."""
    model = trained()
    sidecar = save_checkpoint(tmp_path / "anchor", model, dict(SETTINGS))
    document = json.loads(sidecar.read_text())
    document["tensors"] = document["tensors"][:-1]
    sidecar.write_text(json.dumps(document))

    with pytest.raises(CheckpointError, match="Undeclared"):
        load_checkpoint(tmp_path / "anchor", build(dict(SETTINGS)))


@fp64_only
@pytest.mark.parametrize(
    "fault", ["shape", "dtype", "duplicate", "layout", "operator", "extra_field"]
)
def test_manifest_corruption_is_refused_before_weights_are_loaded(tmp_path, fault):
    sidecar = save_checkpoint(tmp_path / "anchor", trained(), dict(SETTINGS))
    document = json.loads(sidecar.read_text())
    if fault == "shape":
        document["tensors"][0]["shape"] = [999]
    elif fault == "dtype":
        # The element table is int64 already, so a floating tensor is changed.
        entry = next(e for e in document["tensors"] if e["dtype"] != "int64")
        entry["dtype"] = "int64"
    elif fault == "duplicate":
        document["tensors"].append(document["tensors"][0])
    elif fault == "layout":
        del document["layout"]
    elif fault == "operator":
        document["layout"].pop(next(iter(document["layout"])))
    else:
        next(iter(document["layout"].values()))["unknown"] = True
    sidecar.write_text(json.dumps(document))
    with pytest.raises(CheckpointError):
        load_checkpoint(sidecar, build(dict(SETTINGS)))


@fp64_only
def test_a_model_of_a_different_shape_is_refused(tmp_path):
    """A partial load leaves weights at their initial values and still runs.

    A third layer changes more than the operator count. It also moves which
    layer is last, and the last one carries only scalars, so the middle layer's
    contraction changes shape too. The layout record catches that first and
    names the operator, which is the more useful of the two refusals: an
    operator count says something is different, a path count on a named
    operator says what.
    """
    model = trained()
    save_checkpoint(tmp_path / "anchor", model, dict(SETTINGS))

    def build_deeper(config: dict[str, Any]) -> MACEBackbone:
        deeper: dict[str, Any] = {**config, "num_layers": 3}
        return build(deeper)

    with pytest.raises(CheckpointError, match="layout"):
        load_checkpoint(tmp_path / "anchor", build_deeper(dict(SETTINGS)))


@fp64_only
def test_a_file_missing_an_operator_entirely_is_refused(tmp_path):
    """Removing both layout and tensors must not permit a partial load."""
    model = trained()
    save_checkpoint(tmp_path / "anchor", model, dict(SETTINGS))
    sidecar = tmp_path / "anchor.json"
    document = json.loads(sidecar.read_text())
    dropped = "products.1.contraction"
    document["layout"].pop(dropped)
    document["tensors"] = [
        entry for entry in document["tensors"] if entry["module"] != dropped
    ]
    sidecar.write_text(json.dumps(document))

    tensors = load_file(str(tmp_path / "anchor.safetensors"))
    for key in [key for key in tensors if key.startswith(f"{dropped}::")]:
        tensors.pop(key)
    save_file(tensors, str(tmp_path / "anchor.safetensors"))

    with pytest.raises(CheckpointError, match=r"products\.1\.contraction"):
        load_checkpoint(tmp_path / "anchor", build(dict(SETTINGS)))


def energy_readout(precision: Precision) -> EnergyReadout:
    return EnergyReadout(
        ResolvedE0s({"default": {1: -13.6, 8: -2040.0}}),
        ["default"],
        AtomicNumberTable([1, 8]),
        ScaleShiftSpec("std", (0.5,), (0.25,)),
        PrecisionConfig(model=precision, accumulate="float64"),
    )


@fp64_only
def test_the_isolated_atom_table_stays_float64_through_the_file(tmp_path):
    """Even when the model computes in float32.

    The table holds energies of thousands of eV. Writing it at the model's own
    precision would round them on the way out and no later cast recovers them.
    """
    head = energy_readout("float32")
    save_checkpoint(tmp_path / "head", head, {})
    restored = load_checkpoint(tmp_path / "head", energy_readout("float32"))

    assert restored.e0_table.dtype == torch.float64
    assert torch.equal(restored.e0_table, head.e0_table)
    assert restored.scale.dtype == torch.float32


@fp64_only
def test_a_narrowed_isolated_atom_table_is_refused(tmp_path):
    head = energy_readout("float64")
    with pytest.raises(ValueError, match="float64"):
        head.load_canonical(
            {
                "e0_table": head.e0_table.float(),
                "scale": head.scale,
                "shift": head.shift,
            }
        )
