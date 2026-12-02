import logging
import tempfile

import numpy as np
import torch
import torch.nn.functional
from torch import nn, optim

from mace.tools import (
    AtomicNumberTable,
    CheckpointHandler,
    CheckpointState,
    atomic_numbers_to_indices,
)


def test_atomic_number_table():
    table = AtomicNumberTable(zs=[1, 8])
    array = np.array([8, 8, 1])
    indices = atomic_numbers_to_indices(array, z_table=table)
    expected = np.array([1, 1, 0], dtype=int)
    assert np.allclose(expected, indices)


class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 4)

    def forward(self, x):
        return torch.nn.functional.relu(self.linear(x))


def test_save_load():
    model = MyModel()
    initial_lr = 0.001
    optimizer = optim.SGD(model.parameters(), lr=initial_lr, momentum=0.9)
    scheduler = optim.lr_scheduler.ExponentialLR(optimizer=optimizer, gamma=0.99)

    with tempfile.TemporaryDirectory() as directory:
        handler = CheckpointHandler(directory=directory, tag="test", keep=True)
        handler.save(state=CheckpointState(model, optimizer, scheduler), epochs=50)

        optimizer.step()
        scheduler.step()
        assert not np.isclose(optimizer.param_groups[0]["lr"], initial_lr)

        handler.load_latest(state=CheckpointState(model, optimizer, scheduler))
        assert np.isclose(optimizer.param_groups[0]["lr"], initial_lr)


def test_load_warns_and_resumes_on_optimizer_group_mismatch(caplog):
    """A checkpoint whose optimizer has a different number of parameter groups
    (e.g. get_params_options changed between runs) doesnt abort the restart:
    the model weights load, a warning is logged, and the epoch is preserved so
    training resumes with a freshly initialized optimizer."""
    model = MyModel()
    saved_optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    saved_scheduler = optim.lr_scheduler.ExponentialLR(
        optimizer=saved_optimizer, gamma=0.99
    )

    with tempfile.TemporaryDirectory() as directory:
        handler = CheckpointHandler(directory=directory, tag="test", keep=True)
        handler.save(
            state=CheckpointState(model, saved_optimizer, saved_scheduler), epochs=50
        )

        # Rebuild the optimizer with two parameter groups instead of one.
        parameters = list(model.parameters())
        new_optimizer = optim.SGD(
            [{"params": parameters[:1]}, {"params": parameters[1:]}],
            lr=0.001,
            momentum=0.9,
        )
        new_scheduler = optim.lr_scheduler.ExponentialLR(
            optimizer=new_optimizer, gamma=0.99
        )

        with caplog.at_level(logging.WARNING):
            epoch = handler.load_latest(
                state=CheckpointState(model, new_optimizer, new_scheduler)
            )

    assert epoch == 50
    assert "could not restore optimizer" in caplog.text.lower()


def _build_scaleshift_with_radial(
    radial_type: str, num_bessel: int = 11, heads=("Default",)
):
    from e3nn import o3

    from mace import modules

    torch.manual_seed(0)
    interaction = modules.interaction_classes["RealAgnosticResidualInteractionBlock"]
    return modules.ScaleShiftMACE(
        r_max=4.0,
        num_bessel=num_bessel,
        num_polynomial_cutoff=5,
        max_ell=2,
        interaction_cls=interaction,
        interaction_cls_first=interaction,
        num_interactions=2,
        num_elements=2,
        hidden_irreps=o3.Irreps("8x0e + 8x1o"),
        MLP_irreps=o3.Irreps("8x0e"),
        atomic_energies=np.zeros((len(heads), 2)),
        avg_num_neighbors=3.0,
        atomic_numbers=[1, 8],
        correlation=2,
        gate=torch.nn.functional.silu,
        radial_type=radial_type,
        atomic_inter_scale=[1.0] * len(heads),
        atomic_inter_shift=[0.0] * len(heads),
        heads=list(heads),
    )


def test_extract_config_and_rebuild_round_trip_all_radial_types():
    """`extract_config_mace_model`, `extract_model`, and `remove_pt_head` must
    work for gaussian and chebyshev bases too, not only BesselBasis."""
    import pytest

    from mace import data
    from mace.tools import torch_geometric, torch_tools
    from mace.tools.scripts_utils import (
        extract_config_mace_model,
        extract_model,
        remove_pt_head,
    )

    table = AtomicNumberTable([1, 8])
    cfg = data.Configuration(
        atomic_numbers=np.array([8, 1, 1]),
        positions=np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]),
        properties={},
        property_weights={},
    )

    with torch_tools.default_dtype("float64"):
        graph = data.AtomicData.from_config(cfg, z_table=table, cutoff=4.0)
        batch = torch_geometric.Batch.from_data_list([graph]).to_dict()

        for radial_type in ("bessel", "gaussian", "chebyshev"):
            model = _build_scaleshift_with_radial(radial_type, num_bessel=11)
            extracted = extract_config_mace_model(model)
            assert extracted["radial_type"] == radial_type
            assert extracted["num_bessel"] == 11

            rebuilt = extract_model(model, map_location="cpu")
            ref_out = model(dict(batch), training=False)
            new_out = rebuilt(dict(batch), training=False)
            assert new_out["energy"].item() == pytest.approx(
                ref_out["energy"].item(), abs=1e-12
            )
            torch.testing.assert_close(
                new_out["forces"], ref_out["forces"], atol=1e-12, rtol=0
            )

            # Fallback path for checkpoints saved before RadialEmbeddingBlock.out_dim.
            del model.radial_embedding.out_dim
            assert extract_config_mace_model(model)["num_bessel"] == 11

            multi = _build_scaleshift_with_radial(
                radial_type, num_bessel=11, heads=("pt_head", "ft")
            )
            single = remove_pt_head(multi, "ft")
            assert extract_config_mace_model(single)["num_bessel"] == 11
