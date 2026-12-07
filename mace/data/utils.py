###########################################################################################
# Data parsing utilities
# Authors: Ilyes Batatia, Gregor Simm and David Kovacs
# This program is distributed under the MIT License (see MIT.md)
###########################################################################################

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import ase.data
import ase.io
import h5py
import numpy as np

from mace.tools import AtomicNumberTable, DefaultKeys

from .atomic_data import keys_with_defaults

Positions = np.ndarray  # [..., 3]
Cell = np.ndarray  # [3,3]
Pbc = tuple  # (3,)

DEFAULT_CONFIG_TYPE = "Default"
DEFAULT_CONFIG_TYPE_WEIGHTS = {DEFAULT_CONFIG_TYPE: 1.0}

# Per-structure model inputs with a key flag (--total_charge_key, ...). Every
# entry point reads them from DefaultKeys unless told otherwise, also when an
# embedding feature of the same name consumes them, unless its spec sets a key.
GRAPH_INPUT_KEYS = {
    name: DefaultKeys[name.upper()].value
    for name in ("total_charge", "total_spin", "elec_temp", "external_field")
}

# The spellings structure files use for charge and spin, with the value a
# structure gets without one. Reading one spelling while the other holds a
# different value would silently score e.g. a cation as a neutral molecule.
_GRAPH_INPUT_SPELLINGS = {
    "total_charge": ((DefaultKeys.TOTAL_CHARGE.value, "total_charge"), 0.0),
    "total_spin": ((DefaultKeys.TOTAL_SPIN.value, "total_spin"), 1.0),
}


def _as_float(value: Any) -> Any:
    try:
        return float(np.squeeze(np.asarray(value, dtype=np.float64)))
    except (TypeError, ValueError):
        return value


def _same_input(first: Any, second: Any) -> bool:
    """Equal as numbers, to float32 round-off (6e-8 relative), as written by
    tools that store charge or spin in single precision."""
    first, second = _as_float(first), _as_float(second)
    if isinstance(first, float) and isinstance(second, float):
        return bool(np.isclose(first, second, rtol=1e-6, atol=0.0, equal_nan=True))
    return first == second


@dataclass
class KeySpecification:
    info_keys: Dict[str, str] = field(default_factory=dict)
    arrays_keys: Dict[str, str] = field(default_factory=dict)
    # properties every structure must carry: the embedding features that, unlike
    # total_charge or fermi_level, AtomicData.from_config has no default for
    required_keys: Set[str] = field(default_factory=set)
    # the charge/spin inputs whose other spelling config_from_atoms checks: all
    # of them (None) unless the consumer is a known model that reads only some
    checked_inputs: Optional[Set[str]] = None

    def update(
        self,
        info_keys: Optional[Dict[str, str]] = None,
        arrays_keys: Optional[Dict[str, str]] = None,
    ):
        if info_keys is not None:
            self.info_keys.update(info_keys)
        if arrays_keys is not None:
            self.arrays_keys.update(arrays_keys)
        return self

    @classmethod
    def from_defaults(cls):
        instance = cls()
        return update_keyspec_from_kwargs(instance, DefaultKeys.keydict())


def update_keyspec_from_kwargs(
    keyspec: KeySpecification, keydict: Dict[str, str]
) -> KeySpecification:
    # convert command line style property_key arguments into a keyspec
    infos = [
        "energy_key",
        "stress_key",
        "virials_key",
        "dipole_key",
        "head_key",
        "elec_temp_key",
        "total_charge_key",
        "polarizability_key",
        "total_spin_key",
        "external_field_key",
    ]
    arrays = ["forces_key", "charges_key", "magmom_key", "magforces_key"]
    info_keys = {}
    arrays_keys = {}
    for key in infos:
        if key in keydict:
            info_keys[key[:-4]] = keydict[key]
    for key in arrays:
        if key in keydict:
            arrays_keys[key[:-4]] = keydict[key]

    # automagically add properties for embeddings
    if keydict.get("embedding_specs") is not None:
        for embed_name, embed_spec in keydict["embedding_specs"].items():
            # a built-in input without an explicit spec key keeps the key its
            # flag or the defaults give it, not the feature name
            if embed_name in GRAPH_INPUT_KEYS and "key" not in embed_spec:
                if embed_name not in info_keys and embed_name not in keyspec.info_keys:
                    info_keys[embed_name] = GRAPH_INPUT_KEYS[embed_name]
                continue
            key = embed_spec.get("key", embed_name)
            if embed_spec["per"] == "atom":
                arrays_keys[embed_name] = key
            elif embed_spec["per"] == "graph":
                info_keys[embed_name] = key
            else:
                raise ValueError(
                    f"Unsupported embedding_specs per {embed_spec['per']} for {embed_name}"
                )
            if embed_name not in keys_with_defaults():
                keyspec.required_keys.add(embed_name)

    keyspec.update(info_keys=info_keys, arrays_keys=arrays_keys)
    return keyspec


def model_key_specification(
    model: Any, info_keys: Dict[str, str], arrays_keys: Dict[str, str]
) -> KeySpecification:
    """The keys to read for ``model``: the default keys of the per-structure
    inputs and those of its embedding features, overridden by ``info_keys`` /
    ``arrays_keys`` where both map a feature. Only the inputs the model reads
    are checked against their other spelling."""
    embedding_specs = getattr(model, "embedding_specs", None) or {}
    key_specification = update_keyspec_from_kwargs(
        KeySpecification(info_keys=dict(GRAPH_INPUT_KEYS)),
        {"embedding_specs": embedding_specs},
    )
    key_specification.checked_inputs = {
        *embedding_specs,
        *getattr(model, "graph_inputs", ()),
    }
    return key_specification.update(info_keys=info_keys, arrays_keys=arrays_keys)


@dataclass
class Configuration:
    atomic_numbers: np.ndarray
    positions: Positions  # Angstrom
    properties: Dict[str, Any]
    property_weights: Dict[str, float]
    cell: Optional[Cell] = None
    pbc: Optional[Pbc] = None

    weight: float = 1.0  # weight of config in loss
    config_type: str = DEFAULT_CONFIG_TYPE  # config_type of config
    head: str = "Default"  # head used to compute the config


Configurations = List[Configuration]


def random_train_valid_split(
    items: Sequence,
    valid_fraction: float,
    seed: int,
    work_dir: str,
    prefix: Optional[str] = None,
) -> Tuple[List, List]:
    assert 0.0 < valid_fraction < 1.0

    size = len(items)
    # guarantee at least one validation, mostly for tests with tiny fitting databases
    assert size > 1
    train_size = min(size - int(valid_fraction * size), size - 1)

    indices = list(range(size))
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)
    if len(indices[train_size:]) < 10:
        logging.info(
            f"Using random {100 * valid_fraction:.0f}% of training set for validation with following indices: {indices[train_size:]}"
        )
    else:
        # Save indices to file (optionally prefixed with experiment name)
        filename = f"valid_indices_{seed}.txt"
        if prefix is not None and len(prefix) > 0:
            filename = f"{prefix}_" + filename
        path = os.path.join(work_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            for index in indices[train_size:]:
                f.write(f"{index}\n")

        logging.info(
            f"Using random {100 * valid_fraction:.0f}% of training set for validation with indices saved in: {path}"
        )

    return (
        [items[i] for i in indices[:train_size]],
        [items[i] for i in indices[train_size:]],
    )


def config_from_atoms_list(
    atoms_list: List[ase.Atoms],
    key_specification: KeySpecification,
    config_type_weights: Optional[Dict[str, float]] = None,
    head_name: str = "Default",
) -> Configurations:
    """Convert list of ase.Atoms into Configurations"""
    if config_type_weights is None:
        config_type_weights = DEFAULT_CONFIG_TYPE_WEIGHTS

    all_configs = []
    for atoms in atoms_list:
        all_configs.append(
            config_from_atoms(
                atoms,
                key_specification=key_specification,
                config_type_weights=config_type_weights,
                head_name=head_name,
            )
        )
    return all_configs


def config_from_atoms(
    atoms: ase.Atoms,
    key_specification: KeySpecification = KeySpecification(),
    config_type_weights: Optional[Dict[str, float]] = None,
    head_name: str = "Default",
) -> Configuration:
    """Convert ase.Atoms to Configuration"""
    if config_type_weights is None:
        config_type_weights = DEFAULT_CONFIG_TYPE_WEIGHTS

    atomic_numbers = np.array(
        [ase.data.atomic_numbers[symbol] for symbol in atoms.symbols]
    )
    pbc = tuple(atoms.get_pbc().tolist())
    cell = np.array(atoms.get_cell())
    config_type = atoms.info.get("config_type", "Default")
    weight = atoms.info.get("config_weight", 1.0) * config_type_weights.get(
        config_type, 1.0
    )

    properties = {}
    property_weights = {}
    for name in list(key_specification.arrays_keys) + list(key_specification.info_keys):
        property_weights[name] = atoms.info.get(f"config_{name}_weight", 1.0)

    for name, atoms_key in key_specification.info_keys.items():
        properties[name] = atoms.info.get(atoms_key, None)
        if not atoms_key in atoms.info:
            property_weights[name] = 0.0

    for name, atoms_key in key_specification.arrays_keys.items():
        properties[name] = atoms.arrays.get(atoms_key, None)
        if not atoms_key in atoms.arrays:
            property_weights[name] = 0.0

    checked = key_specification.checked_inputs
    for name, (spellings, default) in _GRAPH_INPUT_SPELLINGS.items():
        atoms_key = key_specification.info_keys.get(name)
        if atoms_key is None or (checked is not None and name not in checked):
            continue
        value = properties[name] if properties[name] is not None else default
        for other_key in spellings:
            other = atoms.info.get(other_key)
            if other_key == atoms_key or other is None or _same_input(other, value):
                continue
            read = "=" if properties[name] is not None else "absent, so"
            raise ValueError(
                f"Structure {atoms.get_chemical_formula()} has "
                f"atoms.info[{other_key!r}] = {_as_float(other)!r}, but {name} is "
                f"read from atoms.info[{atoms_key!r}] ({read} {_as_float(value)!r}). "
                f"Read it with --{name}_key={other_key} (info_keys={{{name!r}: "
                f"{other_key!r}}} for the ASE calculator), or make the two agree."
            )

    for name in sorted(key_specification.required_keys):
        if properties[name] is None:
            source = (
                f"atoms.info[{key_specification.info_keys[name]!r}]"
                if name in key_specification.info_keys
                else f"atoms.arrays[{key_specification.arrays_keys[name]!r}]"
            )
            raise ValueError(
                f"Structure {atoms.get_chemical_formula()} (config_type "
                f"{config_type}) lacks embedding feature {name!r} ({source})"
            )

    return Configuration(
        atomic_numbers=atomic_numbers,
        positions=atoms.get_positions(),
        properties=properties,
        weight=weight,
        property_weights=property_weights,
        head=head_name,
        config_type=config_type,
        pbc=pbc,
        cell=cell,
    )


def test_config_types(
    test_configs: Configurations,
) -> List[Tuple[str, List[Configuration]]]:
    """Split test set based on config_type-s"""
    test_by_ct = []
    all_cts = []
    for conf in test_configs:
        if conf.head is None:
            conf.head = ""
        config_type_name = conf.config_type + "_" + conf.head
        if config_type_name not in all_cts:
            all_cts.append(config_type_name)
            test_by_ct.append((config_type_name, [conf]))
        else:
            ind = all_cts.index(config_type_name)
            test_by_ct[ind][1].append(conf)
    return test_by_ct


def load_from_xyz(
    file_path: str,
    key_specification: KeySpecification,
    head_name: str = "Default",
    config_type_weights: Optional[Dict] = None,
    extract_atomic_energies: bool = False,
    keep_isolated_atoms: bool = False,
    no_data_ok: bool = False,
) -> Tuple[Dict[int, float], Configurations]:
    atoms_list = ase.io.read(file_path, index=":")
    energy_key = key_specification.info_keys["energy"]
    forces_key = key_specification.arrays_keys["forces"]
    stress_key = key_specification.info_keys["stress"]
    head_key = key_specification.info_keys["head"]
    original_energy_key = energy_key
    original_forces_key = forces_key
    original_stress_key = stress_key
    if energy_key == "energy":
        logging.warning(
            "Since ASE version 3.23.0b1, using energy_key 'energy' is no longer safe when communicating between MACE and ASE. We recommend using a different key, rewriting 'energy' to 'REF_energy'. You need to use --energy_key='REF_energy' to specify the chosen key name."
        )
        key_specification.info_keys["energy"] = "REF_energy"
        for atoms in atoms_list:
            try:
                # print("OK")
                atoms.info["REF_energy"] = atoms.get_potential_energy()
                # print("atoms.info['REF_energy']:", atoms.info["REF_energy"])
            except Exception as e:  # pylint: disable=W0703
                logging.error(f"Failed to extract energy: {e}")
                atoms.info["REF_energy"] = None
    if forces_key == "forces":
        logging.warning(
            "Since ASE version 3.23.0b1, using forces_key 'forces' is no longer safe when communicating between MACE and ASE. We recommend using a different key, rewriting 'forces' to 'REF_forces'. You need to use --forces_key='REF_forces' to specify the chosen key name."
        )
        key_specification.arrays_keys["forces"] = "REF_forces"
        for atoms in atoms_list:
            try:
                atoms.arrays["REF_forces"] = atoms.get_forces(apply_constraint=False)
            except Exception as e:  # pylint: disable=W0703
                logging.error(f"Failed to extract forces: {e}")
                atoms.arrays["REF_forces"] = None
    if stress_key == "stress":
        logging.warning(
            "Since ASE version 3.23.0b1, using stress_key 'stress' is no longer safe when communicating between MACE and ASE. We recommend using a different key, rewriting 'stress' to 'REF_stress'. You need to use --stress_key='REF_stress' to specify the chosen key name."
        )
        key_specification.info_keys["stress"] = "REF_stress"
        for atoms in atoms_list:
            try:
                atoms.info["REF_stress"] = atoms.get_stress()
            except Exception as e:  # pylint: disable=W0703
                atoms.info["REF_stress"] = None

    final_energy_key = key_specification.info_keys["energy"]
    final_forces_key = key_specification.arrays_keys["forces"]
    final_dipole_key = key_specification.info_keys.get("dipole", "REF_dipole")
    has_energy = any(final_energy_key in atoms.info for atoms in atoms_list)
    has_forces = any(final_forces_key in atoms.arrays for atoms in atoms_list)
    has_dipole = any(final_dipole_key in atoms.info for atoms in atoms_list)

    if not has_energy and not has_forces and not has_dipole:
        msg = f"None of '{final_energy_key}', '{final_forces_key}', and '{final_dipole_key}' found in '{file_path}'."
        if no_data_ok:
            logging.warning(msg + " Continuing because no_data_ok=True was passed in.")
        else:
            raise ValueError(
                msg
                + " Please change the key names in the command line arguments or ensure that the file contains the required data."
            )
    if not has_energy:
        logging.warning(
            f"No energies found with key '{final_energy_key}' in '{file_path}'. If this is unexpected, please change the key name in the command line arguments or ensure that the file contains the required data."
        )
    if not has_forces:
        logging.warning(
            f"No forces found with key '{final_forces_key}' in '{file_path}'. If this is unexpected, Please change the key name in the command line arguments or ensure that the file contains the required data."
        )

    if not isinstance(atoms_list, list):
        atoms_list = [atoms_list]

    atomic_energies_dict = {}
    if extract_atomic_energies:
        atoms_without_iso_atoms = []

        for idx, atoms in enumerate(atoms_list):
            atoms.info[head_key] = head_name
            isolated_atom_config = (
                len(atoms) == 1 and atoms.info.get("config_type") == "IsolatedAtom"
            )
            if isolated_atom_config:
                atomic_number = int(atoms.get_atomic_numbers()[0])
                if energy_key in atoms.info.keys():
                    atomic_energies_dict[atomic_number] = float(atoms.info[energy_key])
                else:
                    logging.warning(
                        f"Configuration '{idx}' is marked as 'IsolatedAtom' "
                        "but does not contain an energy. Zero energy will be used."
                    )
                    atomic_energies_dict[atomic_number] = 0.0
            else:
                atoms_without_iso_atoms.append(atoms)

        if len(atomic_energies_dict) > 0:
            logging.info("Using isolated atom energies from training file")
        if not keep_isolated_atoms:
            atoms_list = atoms_without_iso_atoms

    for atoms in atoms_list:
        atoms.info[head_key] = head_name

    configs = config_from_atoms_list(
        atoms_list,
        config_type_weights=config_type_weights,
        key_specification=key_specification,
        head_name=head_name,
    )
    key_specification.info_keys["energy"] = original_energy_key
    key_specification.arrays_keys["forces"] = original_forces_key
    key_specification.info_keys["stress"] = original_stress_key
    return atomic_energies_dict, configs


def compute_average_E0s(
    collections_train: Configurations, z_table: AtomicNumberTable
) -> Dict[int, float]:
    """
    Function to compute the average interaction energy of each chemical element
    returns dictionary of E0s
    """
    len_train = len(collections_train)
    len_zs = len(z_table)
    A = np.zeros((len_train, len_zs))
    B = np.zeros(len_train)
    for i in range(len_train):
        B[i] = collections_train[i].properties["energy"]
        for j, z in enumerate(z_table.zs):
            A[i, j] = np.count_nonzero(collections_train[i].atomic_numbers == z)
    try:
        E0s = np.linalg.lstsq(A, B, rcond=None)[0]
        atomic_energies_dict = {}
        for i, z in enumerate(z_table.zs):
            atomic_energies_dict[z] = E0s[i]
    except np.linalg.LinAlgError:
        logging.error(
            "Failed to compute E0s using least squares regression, using the same for all atoms"
        )
        atomic_energies_dict = {}
        for i, z in enumerate(z_table.zs):
            atomic_energies_dict[z] = 0.0
    return atomic_energies_dict


def estimate_e0s_from_foundation(
    foundation_model,
    foundation_e0s: Dict[int, float],
    collections_train: Configurations,
    z_table: AtomicNumberTable,
    device: str = "cpu",
) -> Dict[int, float]:
    """
    Estimate atomic reference energies (E0s) by solving a linear system
    that optimally corrects foundation model predictions on training data.

    This function computes E0 corrections by:
    1. Running the foundation model on all training configurations
    2. Computing prediction errors (reference - predicted)
    3. Solving a least-squares system to find optimal E0 corrections

    Args:
        foundation_model: The foundation MACE model
        foundation_e0s: Dictionary mapping element atomic numbers to original E0 values
        collections_train: List of training configurations
        z_table: Atomic number table for the training dataset
        device: Device to run predictions on (default: "cpu")

    Returns:
        Dictionary with estimated E0 values for each element
    """
    import torch

    # Filter configs with valid energy
    valid_configs = []
    for config in collections_train:
        if "energy" in config.properties and config.properties["energy"] is not None:
            valid_configs.append(config)

    if not valid_configs:
        logging.warning(
            "No configurations with energy found for E0 estimation. Using foundation E0s."
        )
        return foundation_e0s.copy()

    elements = z_table.zs
    n_configs = len(valid_configs)
    n_elements = len(elements)

    # A matrix: each row contains atom counts for each element
    # b vector: each entry is the prediction error for a configuration
    A = np.zeros((n_configs, n_elements))
    b = np.zeros(n_configs)

    logging.info(
        f"Estimating E0s using foundation model on {n_configs} configurations with {n_elements} elements"
    )

    # Set model to eval mode
    foundation_model.eval()
    foundation_model = foundation_model.to(device)

    # Get r_max as a float
    r_max = foundation_model.r_max
    if hasattr(r_max, "item"):
        r_max = r_max.item()
    elif isinstance(r_max, torch.Tensor):
        r_max = float(r_max)

    with torch.no_grad():
        for i, config in enumerate(valid_configs):
            # Convert to AtomicData for model prediction
            # Import here to avoid circular dependency
            from mace.data.atomic_data import AtomicData
            from mace.tools import torch_geometric

            atomic_data = AtomicData.from_config(
                config,
                z_table=AtomicNumberTable(
                    [int(z) for z in foundation_model.atomic_numbers]
                ),
                cutoff=r_max,
            )

            # Create a proper batch using DataLoader
            data_loader = torch_geometric.dataloader.DataLoader(
                dataset=[atomic_data],
                batch_size=1,
                shuffle=False,
                drop_last=False,
            )
            batch = next(iter(data_loader)).to(device)

            # Get model prediction (only energy, no forces/stress to avoid gradient computation)
            output = foundation_model(
                batch.to_dict(),
                training=False,
                compute_force=False,
                compute_virials=False,
                compute_stress=False,
            )
            predicted_energy = output["energy"]

            # Handle different tensor shapes (batched or unbatched)
            if predicted_energy.dim() == 0:
                predicted_energy = predicted_energy.item()
            else:
                predicted_energy = (
                    predicted_energy.item()
                    if predicted_energy.numel() == 1
                    else predicted_energy[0].item()
                )

            # Get reference energy
            ref_energy = config.properties["energy"]

            # Compute error
            error = ref_energy - predicted_energy
            b[i] = error

            # Store atom counts for each element
            for j, element in enumerate(elements):
                A[i, j] = np.sum(config.atomic_numbers == element)

    # Solve least squares system: A @ corrections = b
    try:
        corrections, residuals, rank, _ = np.linalg.lstsq(A, b, rcond=None)

        logging.info("=" * 80)
        logging.info("E0 ESTIMATION FROM FOUNDATION MODEL")
        logging.info("=" * 80)
        logging.info(f"Rank of system: {rank}/{n_elements}")
        logging.info(f"Residuals: {residuals}")

        # Compute new E0s
        new_e0s = {}
        for i, element in enumerate(elements):
            correction = corrections[i]
            foundation_e0 = foundation_e0s.get(element, 0.0)
            new_e0s[element] = foundation_e0 + correction
            logging.info(
                f"Element {element}: foundation E0 = {foundation_e0:.6f} eV, "
                f"correction = {correction:.6f} eV, new E0 = {new_e0s[element]:.6f} eV"
            )

        # Compute statistics
        mse_before = np.mean(b**2)
        b_after = b - A @ corrections
        mse_after = np.mean(b_after**2)
        rmse_before = np.sqrt(mse_before)
        rmse_after = np.sqrt(mse_after)
        mae_before = np.mean(np.abs(b))
        mae_after = np.mean(np.abs(b_after))

        logging.info("=" * 80)
        logging.info("FIT STATISTICS")
        logging.info("=" * 80)
        logging.info(f"RMSE before E0 correction: {rmse_before:.6f} eV")
        logging.info(f"RMSE after E0 correction:  {rmse_after:.6f} eV")
        logging.info(f"MAE before E0 correction:  {mae_before:.6f} eV")
        logging.info(f"MAE after E0 correction:   {mae_after:.6f} eV")

        if rank < n_elements:
            logging.warning(
                f"System is rank deficient (rank {rank}/{n_elements}). "
                "Some elements may not be sufficiently represented in the dataset."
            )

        logging.info("=" * 80)

        return new_e0s

    except np.linalg.LinAlgError as e:
        logging.error(f"Error solving linear system for E0 estimation: {e}")
        logging.warning("Falling back to foundation model E0s")
        return foundation_e0s.copy()


def save_dataset_as_HDF5(dataset: List, out_name: str) -> None:
    with h5py.File(out_name, "w") as f:
        for i, data in enumerate(dataset):
            save_AtomicData_to_HDF5(data, i, f)


def save_AtomicData_to_HDF5(data, i, h5_file) -> None:
    grp = h5_file.create_group(f"config_{i}")
    grp["num_nodes"] = data.num_nodes
    grp["edge_index"] = data.edge_index
    grp["positions"] = data.positions
    grp["shifts"] = data.shifts
    grp["unit_shifts"] = data.unit_shifts
    grp["cell"] = data.cell
    grp["node_attrs"] = data.node_attrs
    grp["weight"] = data.weight
    grp["energy_weight"] = data.energy_weight
    grp["forces_weight"] = data.forces_weight
    grp["stress_weight"] = data.stress_weight
    grp["virials_weight"] = data.virials_weight
    grp["forces"] = data.forces
    grp["energy"] = data.energy
    grp["stress"] = data.stress
    grp["virials"] = data.virials
    grp["dipole"] = data.dipole
    grp["charges"] = data.charges
    grp["polarizability"] = data.polarizability
    grp["head"] = data.head


def save_configurations_as_HDF5(configurations: Configurations, _, h5_file) -> None:
    grp = h5_file.create_group("config_batch_0")
    for j, config in enumerate(configurations):
        subgroup_name = f"config_{j}"
        subgroup = grp.create_group(subgroup_name)
        subgroup["atomic_numbers"] = write_value(config.atomic_numbers)
        subgroup["positions"] = write_value(config.positions)
        properties_subgrp = subgroup.create_group("properties")
        for key, value in config.properties.items():
            properties_subgrp[key] = write_value(value)
        subgroup["cell"] = write_value(config.cell)
        subgroup["pbc"] = write_value(config.pbc)
        subgroup["weight"] = write_value(config.weight)
        weights_subgrp = subgroup.create_group("property_weights")
        for key, value in config.property_weights.items():
            weights_subgrp[key] = write_value(value)
        subgroup["config_type"] = write_value(config.config_type)


def write_value(value):
    return value if value is not None else "None"
