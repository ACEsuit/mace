import numpy as np
import pytest
import torch
import torch.nn.functional
from ase import build
from e3nn import o3
from e3nn.util import jit
from scipy.spatial.transform import Rotation as R

from mace import data, modules, tools
from mace.tools import scripts_utils  # noqa: F401  (tools.scripts_utils)
from mace.tools import torch_geometric

torch.set_default_dtype(torch.float64)
config = data.Configuration(
    atomic_numbers=np.array([8, 1, 1]),
    positions=np.array(
        [
            [0.0, -2.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    ),
    properties={
        "forces": np.array(
            [
                [0.0, -1.3, 0.0],
                [1.0, 0.2, 0.0],
                [0.0, 1.1, 0.3],
            ]
        ),
        "energy": -1.5,
        "charges": np.array([-2.0, 1.0, 1.0]),
        "dipole": np.array([-1.5, 1.5, 2.0]),
        "polarizability": np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        ),
    },
    property_weights={
        "forces": 1.0,
        "energy": 1.0,
        "charges": 1.0,
        "dipole": 1.0,
        "polarizability": 1.0,
    },
)
# Created the rotated environment
rot = R.from_euler("z", 60, degrees=True).as_matrix()
positions_rotated = np.array(rot @ config.positions.T).T
config_rotated = data.Configuration(
    atomic_numbers=np.array([8, 1, 1]),
    positions=positions_rotated,
    properties={
        "forces": np.array(
            [
                [0.0, -1.3, 0.0],
                [1.0, 0.2, 0.0],
                [0.0, 1.1, 0.3],
            ]
        ),
        "energy": -1.5,
        "charges": np.array([-2.0, 1.0, 1.0]),
        "dipole": np.array([-1.5, 1.5, 2.0]),
        "polarizability": np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        ),
    },
    property_weights={
        "forces": 1.0,
        "energy": 1.0,
        "charges": 1.0,
        "dipole": 1.0,
        "polarizability": 1.0,
    },
)
table = tools.AtomicNumberTable([1, 8])
atomic_energies = np.array([1.0, 3.0], dtype=float)


def test_mace():
    # Create MACE model
    model_config = dict(
        r_max=5,
        num_bessel=8,
        num_polynomial_cutoff=6,
        max_ell=2,
        interaction_cls=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        interaction_cls_first=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        num_interactions=5,
        num_elements=2,
        hidden_irreps=o3.Irreps("32x0e + 32x1o"),
        MLP_irreps=o3.Irreps("16x0e"),
        gate=torch.nn.functional.silu,
        atomic_energies=atomic_energies,
        avg_num_neighbors=8,
        atomic_numbers=table.zs,
        correlation=3,
        radial_type="bessel",
    )
    model = modules.MACE(**model_config)
    model_compiled = jit.compile(model)

    atomic_data = data.AtomicData.from_config(config, z_table=table, cutoff=3.0)
    atomic_data2 = data.AtomicData.from_config(
        config_rotated, z_table=table, cutoff=3.0
    )

    data_loader = torch_geometric.dataloader.DataLoader(
        dataset=[atomic_data, atomic_data2],
        batch_size=2,
        shuffle=True,
        drop_last=False,
    )
    batch = next(iter(data_loader))
    output1 = model(batch.to_dict(), training=True)
    output2 = model_compiled(batch.to_dict(), training=True)
    assert torch.allclose(output1["energy"][0], output2["energy"][0])
    assert torch.allclose(output2["energy"][0], output2["energy"][1])


def test_dipole_mace():
    # create dipole MACE model
    model_config = dict(
        r_max=5,
        num_bessel=8,
        num_polynomial_cutoff=5,
        max_ell=2,
        interaction_cls=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        interaction_cls_first=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        num_interactions=2,
        num_elements=2,
        hidden_irreps=o3.Irreps("16x0e + 16x1o + 16x2e"),
        MLP_irreps=o3.Irreps("16x0e"),
        gate=torch.nn.functional.silu,
        atomic_energies=None,
        avg_num_neighbors=3,
        atomic_numbers=table.zs,
        correlation=3,
        radial_type="gaussian",
    )
    model = modules.AtomicDipolesMACE(**model_config)

    atomic_data = data.AtomicData.from_config(config, z_table=table, cutoff=3.0)
    atomic_data2 = data.AtomicData.from_config(
        config_rotated, z_table=table, cutoff=3.0
    )

    data_loader = torch_geometric.dataloader.DataLoader(
        dataset=[atomic_data, atomic_data2],
        batch_size=2,
        shuffle=False,
        drop_last=False,
    )
    batch = next(iter(data_loader))
    output = model(
        batch,
        training=True,
    )
    # sanity check of dipoles being the right shape
    assert output["dipole"][0].unsqueeze(0).shape == atomic_data.dipole.shape
    # test equivariance of output dipoles
    assert np.allclose(
        np.array(rot @ output["dipole"][0].detach().numpy()),
        output["dipole"][1].detach().numpy(),
    )


@pytest.mark.parametrize(
    "use_polarizability,legacy_readout",
    [(True, False), (False, False), (False, True)],
    ids=["polar", "dipole-only", "legacy-dipole-only"],
)
def test_dipole_polar_mace(use_polarizability, legacy_readout):
    """Dipoles must come from the l=1 channels with or without polarizability
    (#1844), and from old 4-channel [charge, dipole] readouts."""
    model_config = dict(
        r_max=5,
        num_bessel=8,
        num_polynomial_cutoff=5,
        max_ell=2,
        interaction_cls=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        interaction_cls_first=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        num_interactions=2,
        num_elements=2,
        hidden_irreps=o3.Irreps("16x0e + 16x1o + 16x2e"),
        MLP_irreps=o3.Irreps("16x0e + 16x1o + 16x2e"),
        gate=torch.nn.functional.silu,
        atomic_energies=None,
        avg_num_neighbors=3,
        atomic_numbers=table.zs,
        correlation=3,
        radial_type="gaussian",
        use_polarizability=use_polarizability,
    )
    model = modules.AtomicDielectricMACE(**model_config)
    if legacy_readout:
        model.readouts = torch.nn.ModuleList(
            o3.Linear(model_config["hidden_irreps"], o3.Irreps("1x0e + 1x1o"))
            for _ in model.readouts
        )

    atomic_data = data.AtomicData.from_config(config, z_table=table, cutoff=3.0)
    atomic_data2 = data.AtomicData.from_config(
        config_rotated, z_table=table, cutoff=3.0
    )
    data_loader = torch_geometric.dataloader.DataLoader(
        dataset=[atomic_data, atomic_data2],
        batch_size=2,
        shuffle=False,
        drop_last=False,
    )
    batch = next(iter(data_loader))
    output = model(
        batch,
        training=True,
    )
    # sanity check of dipoles being the right shape
    assert output["dipole"][0].unsqueeze(0).shape == atomic_data.dipole.shape
    # test equivariance of output dipoles
    assert np.allclose(
        np.array(rot @ output["dipole"][0].detach().numpy()),
        output["dipole"][1].detach().numpy(),
    )
    if use_polarizability:
        # sanity check of polarizability being the right shape
        assert (
            output["polarizability"][0].unsqueeze(0).shape
            == atomic_data.polarizability.shape
        )
        # test equivariance of output polarizability
        assert np.allclose(
            np.array(rot @ output["polarizability"][0].detach().numpy() @ rot.T),
            output["polarizability"][1].detach().numpy(),
            rtol=1e-5,
            atol=1e-6,
        )
    else:
        assert output["polarizability"] is None


def test_energy_dipole_mace():
    # create dipole MACE model
    model_config = dict(
        r_max=5,
        num_bessel=8,
        num_polynomial_cutoff=5,
        max_ell=2,
        interaction_cls=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        interaction_cls_first=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        num_interactions=2,
        num_elements=2,
        hidden_irreps=o3.Irreps("16x0e + 16x1o + 16x2e"),
        MLP_irreps=o3.Irreps("16x0e"),
        gate=torch.nn.functional.silu,
        atomic_energies=atomic_energies,
        avg_num_neighbors=3,
        atomic_numbers=table.zs,
        correlation=3,
    )
    model = modules.EnergyDipolesMACE(**model_config)

    atomic_data = data.AtomicData.from_config(config, z_table=table, cutoff=3.0)
    atomic_data2 = data.AtomicData.from_config(
        config_rotated, z_table=table, cutoff=3.0
    )

    data_loader = torch_geometric.dataloader.DataLoader(
        dataset=[atomic_data, atomic_data2],
        batch_size=2,
        shuffle=False,
        drop_last=False,
    )
    batch = next(iter(data_loader))
    output = model(
        batch,
        training=True,
    )
    # sanity check of dipoles being the right shape
    assert output["dipole"][0].unsqueeze(0).shape == atomic_data.dipole.shape
    # test energy is invariant
    assert torch.allclose(output["energy"][0], output["energy"][1])
    # test node energies sum to the total energy per graph
    node_energy_per_graph = torch.zeros_like(output["energy"])
    node_energy_per_graph.index_add_(0, batch.batch, output["node_energy"])
    assert torch.allclose(node_energy_per_graph, output["energy"])
    # test equivariance of output dipoles
    assert np.allclose(
        np.array(rot @ output["dipole"][0].detach().numpy()),
        output["dipole"][1].detach().numpy(),
    )


def test_mace_multi_reference():
    atomic_energies_multi = np.array([[1.0, 3.0], [0.0, 0.0]], dtype=float)
    model_config = dict(
        r_max=5,
        num_bessel=8,
        num_polynomial_cutoff=6,
        max_ell=3,
        interaction_cls=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        interaction_cls_first=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        num_interactions=2,
        num_elements=2,
        hidden_irreps=o3.Irreps("96x0e + 96x1o"),
        MLP_irreps=o3.Irreps("16x0e"),
        gate=torch.nn.functional.silu,
        atomic_energies=atomic_energies_multi,
        avg_num_neighbors=8,
        atomic_numbers=table.zs,
        distance_transform=True,
        pair_repulsion=True,
        correlation=3,
        heads=["Default", "dft"],
        # radial_type="chebyshev",
        atomic_inter_scale=[1.0, 1.0],
        atomic_inter_shift=[0.0, 0.1],
    )
    model = modules.ScaleShiftMACE(**model_config)
    model_compiled = jit.compile(model)
    config.head = "Default"
    config_rotated.head = "dft"
    atomic_data = data.AtomicData.from_config(
        config, z_table=table, cutoff=3.0, heads=["Default", "dft"]
    )
    atomic_data2 = data.AtomicData.from_config(
        config_rotated, z_table=table, cutoff=3.0, heads=["Default", "dft"]
    )

    data_loader = torch_geometric.dataloader.DataLoader(
        dataset=[atomic_data, atomic_data2],
        batch_size=2,
        shuffle=True,
        drop_last=False,
    )
    batch = next(iter(data_loader))
    output1 = model(batch.to_dict(), training=True)
    output2 = model_compiled(batch.to_dict(), training=True)
    assert torch.allclose(output1["energy"][0], output2["energy"][0])
    assert output2["energy"].shape[0] == 2


def test_atomic_virials_stresses():
    """
    Test that atomic virials and stresses sum to the total virials and stress.
    """
    # Set default dtype for reproducibility
    torch.set_default_dtype(torch.float64)

    # Create a periodic cell with ASE
    atoms = build.bulk("Si", "diamond", a=5.43)
    # Apply strain to ensure non-zero stress
    strain_tensor = np.eye(3) * 1.02  # 2% strain
    atoms.set_cell(np.dot(atoms.get_cell(), strain_tensor), scale_atoms=True)

    # Add forces and energy for completeness
    atoms.arrays["REF_forces"] = np.random.normal(0, 0.1, size=atoms.positions.shape)
    atoms.info["REF_energy"] = np.random.normal(0, 1)
    atoms.info["REF_stress"] = np.random.normal(0, 0.1, size=6)

    # Setup MACE model configuration
    stress_z_table = tools.AtomicNumberTable([14])  # Silicon
    stress_atomic_energies = np.array([0.0])

    model_config = dict(
        r_max=5.0,
        num_bessel=8,
        num_polynomial_cutoff=6,
        max_ell=2,
        interaction_cls=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        interaction_cls_first=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        num_interactions=3,
        num_elements=1,
        hidden_irreps=o3.Irreps("32x0e + 32x1o"),
        MLP_irreps=o3.Irreps("16x0e"),
        gate=torch.nn.functional.silu,
        atomic_energies=stress_atomic_energies,
        avg_num_neighbors=4.0,
        atomic_numbers=table.zs,
        correlation=3,
        atomic_inter_scale=1.0,
        atomic_inter_shift=0.0,
    )

    # Create the model
    model = modules.ScaleShiftMACE(**model_config)

    # Create atomic data
    atomic_data = data.AtomicData.from_config(
        data.config_from_atoms(
            atoms, key_specification=data.KeySpecification.from_defaults()
        ),
        z_table=stress_z_table,
        cutoff=5.0,
    )

    data_loader = torch_geometric.dataloader.DataLoader(
        dataset=[atomic_data],
        batch_size=2,
        shuffle=True,
        drop_last=False,
    )
    batch = next(iter(data_loader))
    batch_dict = batch.to_dict()

    # Run the model with compute_atomic_stresses=True
    output = model(
        batch_dict,
        compute_force=True,
        compute_virials=True,
        compute_stress=True,
        compute_atomic_stresses=True,
    )

    # Get total virials/stress and atomic virials/stresses
    total_virials = output["virials"]
    atomic_virials = output["atomic_virials"]
    total_stress = output["stress"]
    atomic_stresses = output["atomic_stresses"]

    # Test that atomic values are not None
    assert atomic_virials is not None, "Atomic virials were not computed"
    assert atomic_stresses is not None, "Atomic stresses were not computed"

    # Test shape of atomic values
    assert atomic_virials.shape[0] == len(atoms), "Wrong shape for atomic virials"
    assert atomic_virials.shape[1:] == (3, 3), "Atomic virials should be 3x3 matrices"
    assert atomic_stresses.shape[0] == len(atoms), "Wrong shape for atomic stresses"
    assert atomic_stresses.shape[1:] == (3, 3), "Atomic stresses should be 3x3 matrices"

    # Compute sum of atomic values
    summed_atomic_virials = torch.sum(atomic_virials, dim=0)
    summed_atomic_stresses = torch.sum(atomic_stresses, dim=0)

    # Test that sums match total values
    assert torch.allclose(
        summed_atomic_virials, total_virials.squeeze(0), atol=1e-6
    ), f"Sum of atomic virials {summed_atomic_virials} does not match total virials {total_virials.squeeze(0)}"

    assert torch.allclose(
        summed_atomic_stresses, total_stress.squeeze(0), atol=1e-6
    ), f"Sum of atomic stresses (normalized by volume) {summed_atomic_stresses} does not match total stress {total_stress.squeeze(0)}"


def test_mace_atomic_virials_stresses_without_edge_forces_flag():
    """MACE.forward computes atomic virials/stresses without compute_edge_forces=True."""
    from mace.tools.torch_tools import default_dtype
    from tests.golden import harness
    from tests.golden.anchors import anchor_batch, load_anchor

    atoms = harness.load_fixtures(["triclinic_bulk"])["triclinic_bulk"]
    with default_dtype(torch.float64):
        model = load_anchor("tiny_mace", dtype=torch.float64).eval()
        out = model(
            anchor_batch(model, [atoms], dtype=torch.float64).to_dict(),
            compute_force=True,
            compute_virials=True,
            compute_stress=True,
            compute_atomic_stresses=True,
        )
        ref = model(
            anchor_batch(model, [atoms], dtype=torch.float64).to_dict(),
            compute_force=True,
            compute_virials=True,
            compute_stress=True,
            compute_edge_forces=True,
            compute_atomic_stresses=True,
        )

    assert out["atomic_virials"] is not None
    assert out["atomic_stresses"] is not None
    assert out["atomic_virials"].shape == (len(atoms), 3, 3)
    assert out["atomic_stresses"].shape == (len(atoms), 3, 3)
    assert out["atomic_stresses"].abs().max() > 0
    torch.testing.assert_close(
        out["atomic_virials"], ref["atomic_virials"], rtol=0, atol=1e-12
    )
    torch.testing.assert_close(
        out["atomic_stresses"], ref["atomic_stresses"], rtol=0, atol=1e-12
    )
    torch.testing.assert_close(
        out["atomic_virials"].sum(dim=0), out["virials"].squeeze(0), rtol=1e-6, atol=1e-6
    )
    torch.testing.assert_close(
        out["atomic_stresses"].sum(dim=0), out["stress"].squeeze(0), rtol=1e-6, atol=1e-6
    )


def test_stress_partial_pbc():
    """
    Analytic stress must equal the finite-difference strain derivative of the
    energy for partially periodic (slab) systems.
    """
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(7)

    slab_z_table = tools.AtomicNumberTable([14])
    model = modules.MACE(
        r_max=5.0,
        num_bessel=8,
        num_polynomial_cutoff=6,
        max_ell=2,
        interaction_cls=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        interaction_cls_first=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        num_interactions=2,
        num_elements=1,
        hidden_irreps=o3.Irreps("16x0e + 16x1o"),
        MLP_irreps=o3.Irreps("16x0e"),
        gate=torch.nn.functional.silu,
        atomic_energies=np.array([0.0]),
        avg_num_neighbors=8,
        atomic_numbers=slab_z_table.zs,
        correlation=3,
        radial_type="bessel",
    )

    def compute(atoms):
        atomic_data = data.AtomicData.from_config(
            data.config_from_atoms(atoms), z_table=slab_z_table, cutoff=5.0
        )
        loader = torch_geometric.dataloader.DataLoader(
            dataset=[atomic_data], batch_size=1, shuffle=False, drop_last=False
        )
        batch = next(iter(loader)).to_dict()
        output = model(batch, training=False, compute_stress=True)
        return output["energy"].item(), output["stress"].detach().numpy()[0]

    # Si slab: periodic in x/y, vacuum along z
    slab = build.bulk("Si", "diamond", a=5.43).repeat((2, 2, 2))
    slab.set_pbc([True, True, False])
    cell = slab.get_cell().array.copy()
    cell[2] = [0.0, 0.0, slab.positions[:, 2].max() + 20.0]
    slab.set_cell(cell, scale_atoms=False)
    slab.positions[:, 2] += 10.0

    cell0 = slab.get_cell().array.copy()
    volume = abs(np.linalg.det(cell0))
    eps, delta = 0.010, 0.001

    def strained(strain_yy):
        atoms = slab.copy()
        strain = np.eye(3)
        strain[1, 1] += strain_yy
        atoms.set_cell(cell0 @ strain, scale_atoms=True)
        return atoms

    energy_plus, _ = compute(strained(eps + delta))
    energy_minus, _ = compute(strained(eps - delta))
    _, stress = compute(strained(eps))

    finite_diff = (energy_plus - energy_minus) / (2 * delta) / volume
    assert np.isclose(finite_diff, stress[1, 1], rtol=1e-4), (
        f"sigma_yy finite difference {finite_diff} does not match "
        f"analytic stress {stress[1, 1]}"
    )


def test_stress_zero_without_pbc():
    """
    A graph with no periodic direction has no volume to normalize a virial by:
    the cell it carries is the box get_neighborhood pads around the atoms, so
    its stress is exactly zero rather than virials/det(padding box). The energy
    and the virial are identical whatever that box is, so the old behaviour was
    an arbitrary number that merely shrank as the padding grew.
    """
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(7)

    mixed_z_table = tools.AtomicNumberTable([1, 8, 14])
    model = modules.ScaleShiftMACE(
        r_max=5.0,
        num_bessel=8,
        num_polynomial_cutoff=6,
        max_ell=2,
        interaction_cls=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        interaction_cls_first=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        num_interactions=2,
        num_elements=3,
        hidden_irreps=o3.Irreps("16x0e + 16x1o"),
        MLP_irreps=o3.Irreps("16x0e"),
        gate=torch.nn.functional.silu,
        atomic_energies=np.zeros(3),
        avg_num_neighbors=8,
        atomic_numbers=mixed_z_table.zs,
        correlation=3,
        radial_type="bessel",
        atomic_inter_scale=1.0,
        atomic_inter_shift=0.0,
    )

    def compute(atoms_list):
        dataset = [
            data.AtomicData.from_config(
                data.config_from_atoms(atoms), z_table=mixed_z_table, cutoff=5.0
            )
            for atoms in atoms_list
        ]
        loader = torch_geometric.dataloader.DataLoader(
            dataset=dataset, batch_size=len(dataset), shuffle=False, drop_last=False
        )
        batch = next(iter(loader)).to_dict()
        output = model(
            batch,
            training=True,
            compute_stress=True,
            compute_virials=True,
            compute_edge_forces=True,
            compute_atomic_stresses=True,
        )
        return batch, output

    molecule = build.molecule("H2O")
    crystal = build.bulk("Si", "diamond", a=5.43)
    crystal.set_cell(crystal.get_cell() @ (np.eye(3) * 1.02), scale_atoms=True)

    _, molecule_only = compute([molecule])
    assert torch.count_nonzero(molecule_only["stress"]) == 0
    assert torch.count_nonzero(molecule_only["atomic_stresses"]) == 0
    # The virial itself is untouched: it is the volume that is missing, not the
    # strain derivative.
    assert molecule_only["virials"].abs().max() > 0

    # Enlarging the padding box cannot move a masked stress, whereas dividing
    # by det(cell) would scale it by 1/L**3.
    padded = molecule.copy()
    padded.set_cell(np.eye(3) * 50.0)
    padded.set_pbc(False)
    _, padded_only = compute([padded])
    assert torch.count_nonzero(padded_only["stress"]) == 0

    # A periodic graph keeps its stress, and keeps it unchanged when batched
    # next to an aperiodic one.
    _, crystal_only = compute([crystal])
    assert crystal_only["stress"].abs().max() > 0
    _, mixed = compute([molecule, crystal])
    assert torch.count_nonzero(mixed["stress"][0]) == 0
    assert torch.allclose(mixed["stress"][1], crystal_only["stress"][0])

    # The atomic stresses stay a decomposition of the total, per graph.
    batch, mixed = compute([molecule, crystal])
    summed = torch.zeros_like(mixed["stress"])
    summed.index_add_(0, batch["batch"], mixed["atomic_stresses"])
    assert torch.allclose(summed, mixed["stress"], atol=1e-9)


# ===========================================================================
# Two model-construction knobs no published checkpoint stores, and which
# therefore have no golden: --use_edge_irreps_first and a non-linear first
# interaction block. Both are KEEP for the rewrite, so each needs a case that
# says what it does rather than only that it parses.
# ===========================================================================


def _energy_model_config(**overrides):
    config_dict = dict(
        r_max=5,
        num_bessel=8,
        num_polynomial_cutoff=6,
        max_ell=2,
        interaction_cls=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        interaction_cls_first=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        num_interactions=2,
        num_elements=2,
        hidden_irreps=o3.Irreps("16x0e + 16x1o"),
        MLP_irreps=o3.Irreps("16x0e"),
        gate=torch.nn.functional.silu,
        atomic_energies=atomic_energies,
        avg_num_neighbors=8,
        atomic_numbers=table.zs,
        correlation=3,
        atomic_inter_scale=1.0,
        atomic_inter_shift=0.0,
    )
    config_dict.update(overrides)
    return config_dict


def test_use_edge_irreps_first_narrows_the_first_interaction_block():
    """`--use_edge_irreps_first` replaces the first layer's edge irreps with
    the *scalar* part of `--edge_irreps` (`models.py:175-176`). Later layers
    are untouched, and with `--edge_irreps` unset the flag does nothing.

    The multiplicities here differ on purpose: 8 scalars on the edges against
    16 in the hidden irreps. With the usual 128/128 setting the derived
    `128x0e` equals the first layer's node features exactly and the flag is
    unobservable -- a test at those numbers would pass whatever the flag did.
    """
    edge_irreps = o3.Irreps("8x0e + 8x1o")
    off = modules.ScaleShiftMACE(
        **_energy_model_config(edge_irreps=edge_irreps, use_edge_irreps_first=False)
    )
    on = modules.ScaleShiftMACE(
        **_energy_model_config(edge_irreps=edge_irreps, use_edge_irreps_first=True)
    )

    # off: the block falls back to the node features, 16 scalars after the
    # element embedding. on: the 0e count of edge_irreps.
    assert off.interactions[0].edge_irreps == o3.Irreps("16x0e")
    assert on.interactions[0].edge_irreps == o3.Irreps("8x0e")
    # the first layer only -- later layers use edge_irreps in full either way
    assert off.interactions[1].edge_irreps == edge_irreps
    assert on.interactions[1].edge_irreps == edge_irreps
    # and the narrower first layer really is a smaller model
    assert sum(p.numel() for p in on.parameters()) < sum(
        p.numel() for p in off.parameters()
    )

    # without edge_irreps there is nothing to derive from, so it is a no-op
    plain_on = modules.ScaleShiftMACE(
        **_energy_model_config(use_edge_irreps_first=True)
    )
    plain_off = modules.ScaleShiftMACE(
        **_energy_model_config(use_edge_irreps_first=False)
    )
    assert plain_on.interactions[0].edge_irreps == plain_off.interactions[0].edge_irreps


@pytest.mark.parametrize(
    "radial_type, edge_irreps, use_edge_irreps_first, keep_last_layer_irreps, stores_flag",
    [
        ("bessel", "8x0e + 8x1o", True, False, True),
        ("gaussian", "8x0e + 8x1o", True, False, True),
        ("chebyshev", "8x0e + 8x1o", True, False, True),
        ("bessel", "8x0e + 8x1o", True, True, True),
        ("bessel", "8x0e + 8x1o", True, True, False),
        ("bessel", "8x0e + 8x1o", False, False, False),
        # as many edge scalars as channels: the flag changes nothing in the
        # weights, so only the stored attribute knows it
        ("bessel", "16x0e + 16x1o", True, False, True),
    ],
)
def test_model_survives_the_checkpoint_config_round_trip(
    radial_type, edge_irreps, use_edge_irreps_first, keep_last_layer_irreps, stores_flag
):
    """Every conversion CLI rebuilds from `extract_config_mace_model`, so the
    rebuilt model must take the original weights."""
    model = modules.ScaleShiftMACE(
        **_energy_model_config(
            edge_irreps=o3.Irreps(edge_irreps),
            use_edge_irreps_first=use_edge_irreps_first,
            keep_last_layer_irreps=keep_last_layer_irreps,
            radial_type=radial_type,
            num_bessel=11,
        )
    )
    if not stores_flag:  # pickled before models stored it, like the HF mace-mh-1
        del model.use_edge_irreps_first
        del model.keep_last_layer_irreps
    config = tools.scripts_utils.extract_config_mace_model(model)
    assert config["use_edge_irreps_first"] == use_edge_irreps_first
    assert config["keep_last_layer_irreps"] == keep_last_layer_irreps
    # strict loading fails on a dropped use_edge_irreps_first (wider first
    # layer), keep_last_layer_irreps, the wrong radial basis or the wrong number of basis functions
    modules.ScaleShiftMACE(**config).load_state_dict(model.state_dict())


def test_extract_model_rebuilds_in_the_model_dtype():
    """A float64 model rebuilt under a float32 default keeps its weights exact; plain MACE is refused."""
    with tools.torch_tools.default_dtype(torch.float64):
        model = modules.ScaleShiftMACE(**_energy_model_config())
    with tools.torch_tools.default_dtype(torch.float32):
        rebuilt = tools.scripts_utils.extract_model(model)
    rebuilt_state = rebuilt.state_dict()
    for name, tensor in model.state_dict().items():
        assert torch.equal(rebuilt_state[name], tensor), name
    config = _energy_model_config()
    del config["atomic_inter_scale"], config["atomic_inter_shift"]
    with pytest.raises(TypeError, match="Cannot rebuild MACE: Model is not a"):
        tools.scripts_utils.extract_model(modules.MACE(**config))


MULTIHEAD_OVERRIDES = dict(
    heads=["pt_head", "ft"],
    atomic_energies=np.array([[1.0, 3.0], [2.0, 4.0]]),
    atomic_inter_scale=[1.0, 2.0],
    atomic_inter_shift=[0.0, 0.5],
)


@pytest.mark.parametrize(
    "rebuild, overrides",
    [
        (tools.scripts_utils.extract_model, {}),
        (tools.scripts_utils.remove_pt_head, MULTIHEAD_OVERRIDES),
    ],
    ids=["extract_model", "remove_pt_head"],
)
def test_rebuild_loads_every_key_in_the_model_dtype(rebuild, overrides, monkeypatch):
    """Rebuilds load every key, embedding hidden layers and the empty biases of bias-free readouts included, in the model's dtype; one that lost embedding layers raises."""
    site_spec = {"type": "continuous", "per": "atom", "in_dim": 1, "emb_dim": 4, "num_hidden_layers": 3}
    model = modules.ScaleShiftMACE(
        **_energy_model_config(
            embedding_specs={"site": site_spec}, use_embedding_readout=True, **overrides
        )
    )
    state = model.state_dict()
    # a float64 model is not rounded to a float32 default
    with tools.torch_tools.default_dtype(torch.float32):
        rebuilt_state = rebuild(model).state_dict()
    assert list(rebuilt_state) == list(state)
    for name, tensor in rebuilt_state.items():
        assert tensor.dtype == state[name].dtype, name
        if rebuild is tools.scripts_utils.extract_model:
            assert torch.equal(tensor, state[name]), name

    extract_config = tools.scripts_utils.extract_config_mace_model

    def config_without_depth(model):
        config = extract_config(model)
        return {**config, "embedding_specs": {"site": {**site_spec, "num_hidden_layers": 1}}}

    monkeypatch.setattr(tools.scripts_utils, "extract_config_mace_model", config_without_depth)
    with pytest.raises(RuntimeError, match=r"unexpected keys \['joint_embedding"):
        rebuild(model)


@pytest.mark.parametrize(
    ("model_cls", "multihead"),
    [
        (modules.MACE, False),
        (modules.MACE, True),
        (modules.ScaleShiftMACE, False),
        (modules.ScaleShiftMACE, True),
    ],
)
def test_embedding_readout_contributes_to_node_energy_and_ase_energies(
    model_cls, multihead
):
    from mace.calculators import MACECalculator  # noqa: PLC0415

    specs = {
        "total_charge": {
            "type": "categorical",
            "per": "graph",
            "num_classes": 5,
            "emb_dim": 4,
            "offset": 2,
        },
        "total_spin": {
            "type": "categorical",
            "per": "graph",
            "num_classes": 5,
            "emb_dim": 4,
            "offset": 0,
        },
    }
    overrides = dict(MULTIHEAD_OVERRIDES) if multihead else {}
    if model_cls is modules.MACE and not multihead:
        cfg = _energy_model_config(embedding_specs=specs, use_embedding_readout=True)
        del cfg["atomic_inter_scale"], cfg["atomic_inter_shift"]
    elif model_cls is modules.MACE:
        cfg = _energy_model_config(
            embedding_specs=specs,
            use_embedding_readout=True,
            heads=overrides["heads"],
            atomic_energies=overrides["atomic_energies"],
        )
        del cfg["atomic_inter_scale"], cfg["atomic_inter_shift"]
    else:
        cfg = _energy_model_config(
            embedding_specs=specs, use_embedding_readout=True, **overrides
        )

    torch.manual_seed(0)
    with tools.torch_tools.default_dtype(torch.float64):
        model = model_cls(**cfg).eval()
        with torch.no_grad():
            for param in model.embedding_readout.parameters():
                param.fill_(0.25)

        mol = build.molecule("H2O")
        mol.info.update({"total_charge": 1.0, "total_spin": 2.0, "head": "pt_head"})
        single_atom = build.molecule("H")
        single_atom.info.update(
            {
                "total_charge": -1.0,
                "total_spin": 1.0,
                "head": "ft" if multihead else "pt_head",
            }
        )
        keyspec = data.KeySpecification(
            info_keys={
                "total_charge": "total_charge",
                "total_spin": "total_spin",
                "head": "head",
            }
        )
        z_table = tools.AtomicNumberTable([1, 8])
        ads = [
            data.AtomicData.from_config(
                data.config_from_atoms(a, key_specification=keyspec),
                z_table=z_table,
                cutoff=float(cfg["r_max"]),
                heads=overrides["heads"] if multihead else None,
            )
            for a in (mol, single_atom)
        ]
        batch = torch_geometric.Batch.from_data_list(ads).to_dict()
        out = model(batch, training=False, compute_force=False)
        ptr = batch["ptr"]
        for i in range(len(ads)):
            torch.testing.assert_close(
                out["node_energy"][ptr[i] : ptr[i + 1]].sum(),
                out["energy"][i],
                atol=1e-12,
                rtol=1e-12,
            )

        # Helper must stay TorchScript-compatible for scripted models.
        scripted_helper = torch.jit.script(modules.utils.select_and_scatter_node_energy)
        raw = model.embedding_readout(
            model.node_embedding(batch["node_attrs"]),
            batch["head"][batch["batch"]],
        )
        eager_emb = modules.utils.select_and_scatter_node_energy(
            raw,
            torch.arange(batch["positions"].shape[0]),
            batch["head"][batch["batch"]],
            batch["batch"],
            len(ads),
        )
        scripted_emb = scripted_helper(
            raw,
            torch.arange(batch["positions"].shape[0]),
            batch["head"][batch["batch"]],
            batch["batch"],
            len(ads),
        )
        torch.testing.assert_close(scripted_emb[0], eager_emb[0])
        torch.testing.assert_close(scripted_emb[1], eager_emb[1])

        # Zeroing the embedding readout shifts total and summed node energy identically.
        with torch.no_grad():
            for param in model.embedding_readout.parameters():
                param.zero_()
        zero_out = model(
            {k: v.clone() for k, v in batch.items()},
            training=False,
            compute_force=False,
        )
        for i in range(len(ads)):
            delta_e = out["energy"][i] - zero_out["energy"][i]
            delta_node = (
                out["node_energy"][ptr[i] : ptr[i + 1]].sum()
                - zero_out["node_energy"][ptr[i] : ptr[i + 1]].sum()
            )
            assert abs(delta_e.item()) > 1e-3
            torch.testing.assert_close(delta_node, delta_e, atol=1e-12, rtol=1e-12)

        # Re-enable readout weight and verify ASE MACECalculator per-atom sum matches.
        with torch.no_grad():
            for param in model.embedding_readout.parameters():
                param.fill_(0.25)
        calc = MACECalculator(
            models=model,
            device="cpu",
            default_dtype="float64",
            head="ft" if multihead else None,
        )
        mol_copy = mol.copy()
        mol_copy.info["charge"] = 1
        mol_copy.info["spin"] = 2
        mol_copy.calc = calc
        assert np.isclose(
            mol_copy.get_potential_energies().sum(),
            mol_copy.get_potential_energy(),
            atol=1e-12,
            rtol=1e-12,
        )


@pytest.mark.parametrize(
    "dropped, added, match",
    [
        # flags newer models derive from their config, buffers older MACE / e3nn
        # versions stored that current modules no longer have, and the
        # avg_num_neighbors buffers interactions take from pre-#1538 checkpoints
        # through their own load hook
        (
            [
                "products.0.symmetric_contractions.contractions.0.weights_max_zeroed",
                "interactions.0.avg_num_neighbors",
                "interactions.1.avg_num_neighbors",
            ],
            {
                "pair_repulsion_fn.cutoff.p": torch.tensor(6),
                "interactions.0.equivariant_nonlin.mul.output_mask": torch.ones(3),
                "field_dependent_charges_maps.0.readout.equivariant_nonlin.mul.weight": torch.zeros(0),
            },
            None,
        ),
        # the allowlists stop at the legacy keys: real weights next to them raise
        (
            ["readouts.0.linear.weight", "products.0.symmetric_contractions.contractions.0.weights_max"],
            {"pair_repulsion_fn.a_exp": torch.zeros(1), "interactions.0.equivariant_nonlin.linear.weight": torch.zeros(1)},
            r"missing keys \['products.0.symmetric_contractions.contractions.0.weights_max', "
            r"'readouts.0.linear.weight'\], unexpected keys \['pair_repulsion_fn.a_exp', "
            r"'interactions.0.equivariant_nonlin.linear.weight'\]",
        ),
    ],
)
def test_load_model_state_allows_only_legacy_key_mismatches(dropped, added, match):
    """Only keys of older MACE / e3nn versions may be missing or unexpected."""
    state = {
        name: tensor
        for name, tensor in modules.ScaleShiftMACE(**_energy_model_config()).state_dict().items()
        if name not in dropped
    }
    state.update(added)
    target = modules.ScaleShiftMACE(**_energy_model_config())
    if match:
        with pytest.raises(RuntimeError, match=match):
            tools.checkpoint.load_model_state(target, state)
        return
    tools.checkpoint.load_model_state(target, state)
    for name, tensor in target.state_dict().items():
        if name in state:
            assert torch.equal(state[name], tensor), name


@pytest.mark.parametrize("pad_num_atoms", [0, 10])
def test_calculator_reads_embedding_features_of_any_in_dim(pad_num_atoms):
    """The calculator reads every embedding feature from the key it was trained on, padded or not, recomputes when one changes, and names a missing one."""
    from mace.calculators import MACECalculator

    embedding_specs = {
        # a known property, which AtomicData defaults to 0 when not read
        "elec_temp": {"type": "continuous", "per": "graph", "in_dim": 1, "emb_dim": 4},
        # read from the default key "charge", not the feature name
        "total_charge": {"type": "continuous", "per": "graph", "in_dim": 1, "emb_dim": 4},
        "field": {"type": "continuous", "per": "graph", "in_dim": 3, "emb_dim": 4},
        "site": {"type": "continuous", "per": "atom", "in_dim": 2, "emb_dim": 4, "key": "site_values"},
    }
    model = modules.ScaleShiftMACE(**_energy_model_config(embedding_specs=embedding_specs))
    water = build.molecule("H2O")
    water.info["elec_temp"] = 3000.0
    water.info["charge"] = 1.0
    water.info["field"] = np.array([0.5, -1.0, 2.0])
    water.new_array("site_values", np.arange(6.0).reshape(3, 2))

    atomic_data = data.AtomicData.from_config(
        data.config_from_atoms(water), z_table=table, cutoff=5.0
    )
    batch = next(iter(torch_geometric.dataloader.DataLoader([atomic_data]))).to_dict()
    batch["elec_temp"] = torch.tensor([3000.0])
    batch["total_charge"] = torch.tensor([1.0])
    batch["field"] = torch.tensor([[0.5, -1.0, 2.0]])
    batch["site"] = torch.arange(6.0).reshape(3, 2)
    expected = model(batch, training=False)["energy"].item()

    calc = MACECalculator(
        models=model,
        device="cpu",
        default_dtype="float64",
        pad_num_atoms=pad_num_atoms,
        pad_num_edges=128 if pad_num_atoms else 0,
    )
    np.testing.assert_allclose(calc.get_potential_energy(water), expected, rtol=1e-12, atol=0)
    # a changed per-atom feature is a new state, not the cached energy
    water.arrays["site_values"] = water.arrays["site_values"] * 2
    assert calc.get_potential_energy(water) != expected
    # a charge the model reads, left under the other spelling, is not ignored
    water.info["total_charge"] = 5.0
    with pytest.raises(ValueError, match=r"atoms.info\['total_charge'\] = 5.0, but"):
        calc.get_potential_energy(water)
    del water.info["total_charge"]
    # a structure without a custom-named feature fails with its name, not a KeyError
    del water.info["field"]
    with pytest.raises(ValueError, match=r"lacks embedding feature 'field'"):
        calc.get_potential_energy(water)


def test_non_linear_first_interaction_block_runs_and_is_equivariant():
    """`--interaction_first RealAgnosticResidualNonLinearInteractionBlock`:
    a gated non-linearity inside the first layer only."""
    model = modules.ScaleShiftMACE(
        **_energy_model_config(
            interaction_cls_first=modules.interaction_classes[
                "RealAgnosticResidualNonLinearInteractionBlock"
            ]
        )
    )
    assert hasattr(model.interactions[0], "equivariant_nonlin")
    assert not hasattr(model.interactions[1], "equivariant_nonlin")

    atomic_data = data.AtomicData.from_config(config, z_table=table, cutoff=3.0)
    rotated = data.AtomicData.from_config(config_rotated, z_table=table, cutoff=3.0)
    batch = next(
        iter(
            torch_geometric.dataloader.DataLoader(
                dataset=[atomic_data, rotated], batch_size=2, shuffle=False
            )
        )
    )
    output = model(batch.to_dict(), training=True)
    assert output["energy"].shape == (2,)
    assert torch.allclose(output["energy"][0], output["energy"][1])
    assert output["forces"].shape == (6, 3)

    extracted = tools.scripts_utils.extract_config_mace_model(model)
    assert (
        extracted["interaction_cls_first"]
        is modules.interaction_classes["RealAgnosticResidualNonLinearInteractionBlock"]
    )


def test_non_linear_first_interaction_block_scripts_like_eager():
    """The gated block scripts (#1713), so such models export to LAMMPS, and
    the scripted model gives the eager energy bit for bit."""
    model = modules.ScaleShiftMACE(
        **_energy_model_config(
            interaction_cls_first=modules.interaction_classes[
                "RealAgnosticResidualNonLinearInteractionBlock"
            ]
        )
    )
    compiled = jit.compile(model)
    atomic_data = data.AtomicData.from_config(config, z_table=table, cutoff=3.0)
    batch = next(
        iter(torch_geometric.dataloader.DataLoader(dataset=[atomic_data], batch_size=1))
    )

    expected = model(batch.to_dict())
    actual = compiled(batch.to_dict())
    torch.testing.assert_close(actual["energy"], expected["energy"], rtol=0, atol=0)
    # TorchScript's backward orders its sums differently: forces differ by a few
    # float64 eps (1e-17 absolute) with or without the gate, so allow ~1000 eps.
    torch.testing.assert_close(
        actual["forces"], expected["forces"], rtol=2e-13, atol=1e-15
    )


# ===========================================================================
# Translation invariance, end to end
#
# The neighbour list is what the model sees, so a structure that falls outside
# its own search box does not raise: it comes back with edge vectors many times
# the cutoff, which the radial cutoff then zeroes. The symptom is a different
# energy and forces that are exactly zero, and only an energy check catches it.
# ===========================================================================

_TRANSLATION_CUTOFF = 5.0

# Two molecules far enough apart to interact only through the second layer,
# so the test exercises message passing rather than a single shell.
_TRANSLATION_MOLECULES = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.96, 0.0, 0.0],
        [-0.24, 0.93, 0.0],
        [3.1, 0.2, 0.4],
        [4.0, 0.4, 0.2],
        [2.9, 1.1, 0.3],
    ]
)
_TRANSLATION_NUMBERS = np.array([8, 1, 1, 8, 1, 1])

_TRANSLATION_SLAB_CELLS = {
    "tilted_out_of_plane": np.array(
        [[3.2, 0.0, 1.6], [0.0, 3.1, -1.6], [0.0, 0.0, 0.0]]
    ),
    "acute_and_tilted": np.array([[3.0, 0.0, 0.0], [2.82, 1.03, 0.4], [0.0, 0.0, 0.0]]),
}

_TRANSLATIONS = [
    (0.0, 0.0, 0.0),
    (37.0, 0.0, 0.0),
    (0.0, -91.0, 0.0),
    (0.0, 0.0, 55.0),
    (410.0, -260.0, 730.0),
]


@pytest.fixture(scope="module", name="translation_model")
def fixture_translation_model():
    torch.manual_seed(20260914)
    return modules.MACE(
        r_max=_TRANSLATION_CUTOFF,
        num_bessel=8,
        num_polynomial_cutoff=5,
        max_ell=2,
        interaction_cls=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        interaction_cls_first=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        num_interactions=2,
        num_elements=2,
        hidden_irreps=o3.Irreps("16x0e + 16x1o"),
        MLP_irreps=o3.Irreps("16x0e"),
        gate=torch.nn.functional.silu,
        atomic_energies=atomic_energies,
        avg_num_neighbors=8,
        atomic_numbers=table.zs,
        correlation=3,
    )


def _energy_and_forces(model, positions, cell=None, pbc=None):
    configuration = data.Configuration(
        atomic_numbers=_TRANSLATION_NUMBERS,
        positions=positions,
        properties={},
        property_weights={},
        cell=cell,
        pbc=pbc,
    )
    atomic_data = data.AtomicData.from_config(
        configuration, z_table=table, cutoff=_TRANSLATION_CUTOFF
    )
    loader = torch_geometric.dataloader.DataLoader(
        dataset=[atomic_data], batch_size=1, shuffle=False, drop_last=False
    )
    output = model(next(iter(loader)).to_dict(), training=False, compute_force=True)
    return output["energy"].item(), output["forces"].detach().numpy()


@pytest.mark.parametrize("offset", [0.0, -6.0, 100.0, -4321.0])
def test_molecule_energy_is_translation_invariant(translation_model, offset):
    # A molecule in vacuum, rigidly displaced. The offsets are the ones that
    # used to matter: -6 A is barely outside the box for this cutoff, and it
    # cost 10 eV on MACE-OFF small with forces exactly zero.
    reference = _energy_and_forces(translation_model, _TRANSLATION_MOLECULES)
    energy, forces = _energy_and_forces(
        translation_model, _TRANSLATION_MOLECULES + offset
    )
    assert abs(energy - reference[0]) < 1e-9
    assert np.abs(forces - reference[1]).max() < 1e-8


@pytest.mark.parametrize("cell_name", list(_TRANSLATION_SLAB_CELLS))
@pytest.mark.parametrize("translation", _TRANSLATIONS)
def test_skewed_slab_energy_is_translation_invariant(
    translation_model, cell_name, translation
):
    # The same check on a partially periodic cell whose periodic vectors reach
    # out of the plane they span. Here the displacement that matters is along a
    # PERIODIC direction: the periodic image is what carries the atom out of
    # the vacuum box, so the vacuum axis alone being handled is not enough.
    cell = _TRANSLATION_SLAB_CELLS[cell_name]
    pbc = (True, True, False)
    rng = np.random.default_rng(1)
    positions = rng.uniform(0.0, 1.0, size=(6, 2)) @ cell[:2]
    positions[:, 2] += rng.uniform(-0.3, 0.3, size=6)

    reference = _energy_and_forces(translation_model, positions, cell, pbc)
    energy, forces = _energy_and_forces(
        translation_model, positions + np.array(translation, dtype=float), cell, pbc
    )
    assert abs(energy - reference[0]) < 1e-9
    assert np.abs(forces - reference[1]).max() < 1e-8
