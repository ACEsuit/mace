"""Real tier: evaluate a MACE v1 model with Symmetrix.

`symmetrix.extract_mace_v1` writes a Symmetrix model from a v1 backbone. It does
not serialize v1's readouts yet, so the file carries zeroed ones and the test
compares the backbone's output with Symmetrix's (`H2`). The imports are inside
the test so that jobs which collect this directory without Symmetrix can.
"""

import json

import numpy as np
import pytest
import torch
from ase.build import molecule
from ase.neighborlist import neighbor_list


@pytest.mark.bin_symmetrix
def test_backbone_matches_v1(tmp_path):
    import symmetrix
    from mace_core.config import ModelConfig
    from mace_torch.backends.reference import ReferenceBackend
    from mace_torch.kernels import initialize_model_weights
    from mace_torch.nn.backbone import MACEBackbone
    from symmetrix.extract_mace_v1 import extract_mace_v1_data

    species = [1, 6, 8]
    config = ModelConfig(num_channels=8, interaction_first="plain")
    model = MACEBackbone(ReferenceBackend(), config, species)
    initialize_model_weights(model, 0)

    C = config.num_channels
    data = extract_mace_v1_data(model, species)
    data.update(  # zeroed readouts until the extractor serializes them
        atomic_energies=[0.0] * len(species),
        has_zbl=False,
        readout_1_weights_for_M0=[0.0] * C,
        readout_2_weights_1=[0.0] * 16 * C,
        readout_2_weights_2=[0.0] * 16,
        readout_2_scale_factor=1.0,
    )
    model_file = tmp_path / "model.json"
    model_file.write_text(json.dumps(data))

    atoms = molecule("CH3OH")
    n = len(atoms)
    i, j, d, D = neighbor_list("ijdD", atoms, config.r_max)
    types = [species.index(z) for z in atoms.numbers]
    evaluator = symmetrix.MACE(str(model_file))
    evaluator.compute_node_energies_forces(
        n, types, np.bincount(i, minlength=n), j, [types[k] for k in j], D.flatten(), d
    )
    computed = np.asarray(evaluator.H2)[: n * C].reshape(n, C)

    graph = {
        "positions": torch.tensor(atoms.positions),
        "node_atomic_numbers": torch.tensor(atoms.numbers),
        "edge_index": torch.tensor(np.stack([i, j])),
        "shifts": torch.zeros(len(i), 3, dtype=torch.float64),
    }
    with torch.no_grad():
        expected = model(graph).layers[-1].numpy()

    np.testing.assert_allclose(computed, expected, rtol=0, atol=1e-8)
