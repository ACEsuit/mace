###########################################################################################
# Training utils
# Authors: David Kovacs, Ilyes Batatia
# This program is distributed under the MIT License (see MIT.md)
###########################################################################################

import argparse
import ast
import dataclasses
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.distributed
from e3nn import o3
from torch.optim.swa_utils import SWALR, AveragedModel

from mace import data, modules, tools
from mace.data import KeySpecification
from mace.tools.checkpoint import load_model_state
from mace.tools.parameter_freezing import freeze_named_modules
from mace.tools.train import SWAContainer


@dataclasses.dataclass
class SubsetCollection:
    train: data.Configurations
    valid: data.Configurations
    tests: List[Tuple[str, data.Configurations]]


def log_dataset_contents(dataset: data.Configurations, dataset_name: str) -> None:
    log_string = f"{dataset_name} ["
    for prop_name in dataset[0].properties.keys():
        count = sum(
            1 for config in dataset if config.properties.get(prop_name) is not None
        )
        if prop_name == "dipole":
            log_string += f"{prop_name} components: {count}, "
        else:
            log_string += f"{prop_name}: {count}, "
    log_string = log_string[:-2] + "]"
    logging.info(log_string)


def get_dataset_from_xyz(
    work_dir: str,
    train_path: Union[str, List[str]],
    valid_path: Optional[Union[str, List[str]]],
    valid_fraction: float,
    key_specification: KeySpecification,
    config_type_weights: Optional[Dict] = None,
    test_path: Optional[Union[str, List[str]]] = None,
    seed: int = 1234,
    keep_isolated_atoms: bool = False,
    head_name: str = "Default",
    no_data_ok: bool = False,
    prefix: Optional[str] = None,
) -> Tuple[SubsetCollection, Optional[Dict[int, float]]]:
    """
    Load training, validation, and test datasets from xyz files.

    Args:
        work_dir: Working directory for saving split information
        train_path: Path or list of paths to training xyz files
        valid_path: Path or list of paths to validation xyz files
        valid_fraction: Fraction of training data to use for validation if valid_path is None
        config_type_weights: Dictionary of weights for each configuration type
        key_specification: KeySpecification object for loading data
        test_path: Path or list of paths to test xyz files
        seed: Random seed for train/validation split
        prefix: Optional filename prefix (e.g., potential name) for saved valid indices
        keep_isolated_atoms: Whether to keep isolated atoms in the dataset
        head_name: Name of the head for multi-head models
        no_data_ok: accept files that have no energy/force/stress data

    Returns:
        Tuple containing:
            - SubsetCollection with train, valid, and test configurations
            - Dictionary of atomic energies (or None if not available)
    """
    # Convert input paths to lists if they're not already
    train_paths = [train_path] if isinstance(train_path, str) else train_path
    valid_paths = (
        [valid_path]
        if isinstance(valid_path, str) and valid_path is not None
        else valid_path
    )
    test_paths = (
        [test_path]
        if isinstance(test_path, str) and test_path is not None
        else test_path
    )

    # Initialize collections and atomic energies tracking
    all_train_configs = []
    all_valid_configs = []
    all_test_configs = []

    # For tracking atomic energies across files
    atomic_energies_values = {}  # Element Z -> list of energy values
    atomic_energies_counts = {}  # Element Z -> count of files with this element

    # Process training files
    for i, path in enumerate(train_paths):
        logging.debug(f"Loading training file: {path}")
        ae_dict, train_configs = data.load_from_xyz(
            file_path=path,
            config_type_weights=config_type_weights,
            key_specification=key_specification,
            extract_atomic_energies=True,  # Extract from all files to average
            keep_isolated_atoms=keep_isolated_atoms,
            head_name=head_name,
            no_data_ok=no_data_ok,
        )
        all_train_configs.extend(train_configs)

        # Track atomic energies from each file for averaging
        if ae_dict:
            for element, energy in ae_dict.items():
                if element not in atomic_energies_values:
                    atomic_energies_values[element] = []
                    atomic_energies_counts[element] = 0

                atomic_energies_values[element].append(energy)
                atomic_energies_counts[element] += 1

        log_dataset_contents(train_configs, f"Training set {i+1}/{len(train_paths)}")

    # Log total training set info
    log_dataset_contents(all_train_configs, "Total Training set")

    # Process validation files if provided
    if valid_paths:
        for i, path in enumerate(valid_paths):
            _, valid_configs = data.load_from_xyz(
                file_path=path,
                config_type_weights=config_type_weights,
                key_specification=key_specification,
                extract_atomic_energies=False,
                head_name=head_name,
            )
            all_valid_configs.extend(valid_configs)
            log_dataset_contents(
                valid_configs, f"Validation set {i+1}/{len(valid_paths)}"
            )

        # Log total validation set info
        log_dataset_contents(all_valid_configs, "Total Validation set")
        train_configs = all_train_configs
        valid_configs = all_valid_configs
    else:
        # Split training data if no validation files are provided
        logging.info("No validation set provided, splitting training data instead.")
        train_configs, valid_configs = data.random_train_valid_split(
            all_train_configs, valid_fraction, seed, work_dir, prefix
        )
        log_dataset_contents(train_configs, "Random Split Training set")
        log_dataset_contents(valid_configs, "Random Split Validation set")

    test_configs_by_type = []
    if test_paths:
        for i, path in enumerate(test_paths):
            _, test_configs = data.load_from_xyz(
                file_path=path,
                config_type_weights=config_type_weights,
                key_specification=key_specification,
                extract_atomic_energies=False,
                head_name=head_name,
            )
            all_test_configs.extend(test_configs)

            log_dataset_contents(test_configs, f"Test set {i+1}/{len(test_paths)}")

        # Create list of tuples (config_type, list(Atoms))
        test_configs_by_type = data.test_config_types(all_test_configs)
        log_dataset_contents(all_test_configs, "Total Test set")

    atomic_energies_dict = {}
    for element, values in atomic_energies_values.items():
        if atomic_energies_counts[element] > 1:
            atomic_energies_dict[element] = sum(values) / len(values)
            logging.debug(
                f"Element {element} found in {atomic_energies_counts[element]} files. Using average E0: {atomic_energies_dict[element]:.6f} eV"
            )
        else:
            atomic_energies_dict[element] = values[0]
            logging.debug(
                f"Element {element} found in 1 file. Using E0: {atomic_energies_dict[element]:.6f} eV"
            )

    return (
        SubsetCollection(
            train=train_configs, valid=valid_configs, tests=test_configs_by_type
        ),
        atomic_energies_dict if atomic_energies_dict else None,
    )


def get_config_type_weights(ct_weights):
    """
    Get config type weights from command line argument
    """
    try:
        config_type_weights = ast.literal_eval(ct_weights)
        assert isinstance(config_type_weights, dict)
    except Exception as e:  # pylint: disable=W0703
        logging.warning(
            f"Config type weights not specified correctly ({e}), using Default"
        )
        config_type_weights = {"Default": 1.0}
    return config_type_weights


def print_git_commit():
    try:
        import git

        repo = git.Repo(search_parent_directories=True)
        commit = repo.head.commit.hexsha
        logging.debug(f"Current Git commit: {commit}")
        return commit
    except Exception as e:  # pylint: disable=W0703
        logging.debug(f"Error accessing Git repository: {e}")
        return "None"


def extract_les_arguments(model: torch.nn.Module) -> Dict[str, Any]:
    """Recover a MACELES model's les_arguments, which its state dict doesn't hold."""
    # Les stores each setting under its argument name
    les_arguments = {
        name: value
        for name, value in vars(model.les).items()
        if not name.startswith("_") and name != "training"
    }
    # Older checkpoints lack some of these attributes
    for name, attribute in (
        ("compute_bec", "compute_bec"),
        ("bec_output_index", "bec_output_index"),
        ("use_dipole", "use_dipoles"),
        ("use_quad", "use_quads"),
        ("use_induced_charge", "use_induced_charges"),
        ("use_induced_dipole", "use_induced_dipoles"),
        ("use_anisotropic_polarizability", "use_anisotropic_polarizability"),
        ("alpha_irreps", "alpha_irreps"),
        ("alpha_1o_nonlinear_readout", "alpha_1o_nonlinear_readout"),
        ("alpha_1o_linear_w_pos", "alpha_1o_linear_w_pos"),
        ("make_alpha_positive", "make_alpha_positive"),
        ("make_kappa_positive", "make_kappa_positive"),
    ):
        if hasattr(model, attribute):
            les_arguments[name] = getattr(model, attribute)
    # MACELES.forward uses 1.0 for models saved without these scales
    for name in ("output_scale", "kappa_scale", "alpha_scale"):
        les_arguments[name] = getattr(model, f"les_{name}", 1.0)
    return les_arguments


def _use_edge_irreps_first(model: torch.nn.Module) -> bool:
    if hasattr(model, "use_edge_irreps_first"):
        return model.use_edge_irreps_first
    # models pickled before the flag was stored (e.g. the HF mace-mh-1) may still
    # have built their first interaction with the scalar part of edge_irreps;
    # interactions without an edge_irreps attribute predate the option
    first_interaction = model.interactions[0]
    return getattr(first_interaction, "edge_irreps", None) not in (
        None,
        first_interaction.node_feats_irreps,
    )


def _keep_last_layer_irreps(model: torch.nn.Module) -> bool:
    if hasattr(model, "keep_last_layer_irreps"):
        return bool(model.keep_last_layer_irreps)
    # models pickled before the flag was stored kept the full hidden irreps in
    # the last product only when it was set
    first_irreps = o3.Irreps(str(model.products[0].linear.irreps_out))
    last_irreps = o3.Irreps(str(model.products[-1].linear.irreps_out))
    return len(first_irreps) > 1 and last_irreps == first_irreps


def extract_config_mace_model(model: torch.nn.Module) -> Dict[str, Any]:
    if model.__class__.__name__ not in [
        "ScaleShiftMACE",
        "MACELES",
        "PolarMACE",
        "MagneticScaleShiftMACE",
        "AtomicDielectricMACE",
    ]:
        return {
            "error": "Model is not a ScaleShiftMACE, MACELES, PolarMACE, MagneticScaleShiftMACE, or AtomicDielectricMACE model"
        }

    def radial_to_name(radial_type):
        if radial_type == "BesselBasis":
            return "bessel"
        if radial_type == "GaussianBasis":
            return "gaussian"
        if radial_type == "ChebychevBasis":
            return "chebyshev"
        return radial_type

    def radial_to_transform(radial):
        if not hasattr(radial, "distance_transform"):
            return None
        if radial.distance_transform.__class__.__name__ == "AgnesiTransform":
            return "Agnesi"
        if radial.distance_transform.__class__.__name__ == "SoftTransform":
            return "Soft"
        return radial.distance_transform.__class__.__name__

    if hasattr(model, "scale_shift"):
        scale = model.scale_shift.scale
        shift = model.scale_shift.shift
    heads = model.heads if hasattr(model, "heads") else ["default"]
    if hasattr(model.readouts[-1], "hidden_irreps"):
        model_mlp_irreps = o3.Irreps(str(model.readouts[-1].hidden_irreps))
    else:
        model_mlp_irreps = o3.Irreps("1x0e")
    mlp_scalars_per_head = max(1, model_mlp_irreps.count((0, 1)) // len(heads))
    gate = None
    if hasattr(model.readouts[-1], "non_linearity"):
        acts = getattr(model.readouts[-1].non_linearity, "acts", None)
        if acts is not None and len(acts) > 0 and hasattr(acts[0], "f"):
            gate = acts[0].f
    try:
        correlation = (
            len(model.products[0].symmetric_contractions.contractions[0].weights) + 1
        )
    except AttributeError:
        correlation = model.products[0].symmetric_contractions.contraction_degree
    config = {
        "r_max": model.r_max.item(),
        "num_bessel": model.radial_embedding.out_dim,
        "num_polynomial_cutoff": model.radial_embedding.cutoff_fn.p.item(),
        "max_ell": model.spherical_harmonics._lmax,  # pylint: disable=protected-access
        "interaction_cls": model.interactions[-1].__class__,
        "interaction_cls_first": model.interactions[0].__class__,
        "num_interactions": model.num_interactions.item(),
        "num_elements": len(model.atomic_numbers),
        "hidden_irreps": o3.Irreps(str(model.products[0].linear.irreps_out)),
        "edge_irreps": model.edge_irreps if hasattr(model, "edge_irreps") else None,
        "MLP_irreps": o3.Irreps(f"{mlp_scalars_per_head}x0e"),
        "gate": gate,
        "use_reduced_cg": (
            model.use_reduced_cg if hasattr(model, "use_reduced_cg") else False
        ),
        "use_so3": model.use_so3 if hasattr(model, "use_so3") else False,
        "use_edge_irreps_first": _use_edge_irreps_first(model),
        "use_agnostic_product": (
            model.use_agnostic_product
            if hasattr(model, "use_agnostic_product")
            else False
        ),
        "use_last_readout_only": (
            model.use_last_readout_only
            if hasattr(model, "use_last_readout_only")
            else False
        ),
        "use_embedding_readout": (hasattr(model, "embedding_readout")),
        "readout_cls": model.readouts[-1].__class__,
        "cueq_config": model.cueq_config if hasattr(model, "cueq_config") else None,
        "avg_num_neighbors": model.interactions[0].avg_num_neighbors,
        "atomic_numbers": model.atomic_numbers,
        "correlation": correlation,
        "radial_type": radial_to_name(
            model.radial_embedding.bessel_fn.__class__.__name__
        ),
        "embedding_specs": (
            model.embedding_specs if hasattr(model, "embedding_specs") else None
        ),
        "apply_cutoff": model.apply_cutoff if hasattr(model, "apply_cutoff") else True,
        "radial_MLP": extract_radial_MLP(model),
        "pair_repulsion": hasattr(model, "pair_repulsion_fn"),
        "distance_transform": radial_to_transform(model.radial_embedding),
        "heads": heads,
    }
    if model.__class__.__name__ == "MagneticScaleShiftMACE":
        config["m_max"] = model.m_max.cpu().tolist()
        config["max_m_ell"] = int(model.mag_solid_harmoics.SH.l_max())
        config["num_mag_radial_basis"] = int(model.mag_radial_embedding.num_basis)
        config["use_magmom_one_body"] = bool(model.use_magmom_one_body)
        if model.use_magmom_one_body and hasattr(model, "onebody_magmombasis_coeffs"):
            config["num_mag_radial_basis_one_body"] = int(
                model.onebody_magmombasis_coeffs.shape[1]
            )
    if hasattr(model, "atomic_energies_fn"):
        config["atomic_energies"] = (
            model.atomic_energies_fn.atomic_energies.cpu().numpy()
        )
    if hasattr(model, "scale_shift"):
        config["atomic_inter_scale"] = scale.cpu().numpy()
        config["atomic_inter_shift"] = shift.cpu().numpy()
    if model.__class__.__name__ in ["ScaleShiftMACE", "MACELES", "PolarMACE"]:
        config["keep_last_layer_irreps"] = _keep_last_layer_irreps(model)
    if model.__class__.__name__ in ["ScaleShiftMACE", "MACELES"]:
        config["MLP_irreps"] = o3.Irreps(f"{mlp_scalars_per_head}x0e")
    if model.__class__.__name__ == "MACELES":
        config["les_arguments"] = extract_les_arguments(model)
    if model.__class__.__name__ == "AtomicDielectricMACE":
        config["use_polarizability"] = model.use_polarizability
        config["only_dipole"] = False  # model.only_dipole
        config["gate"] = torch.nn.functional.silu
        config["MLP_irreps"] = model_mlp_irreps
    if model.__class__.__name__ == "PolarMACE":
        if hasattr(model, "fukui_source_map") and hasattr(
            model.fukui_source_map, "hidden_irreps"
        ):
            config["MLP_irreps"] = o3.Irreps(str(model.fukui_source_map.hidden_irreps))
        if hasattr(model, "fukui_source_map") and hasattr(
            model.fukui_source_map, "non_linearity"
        ):
            acts = getattr(model.fukui_source_map.non_linearity, "acts", None)
            if acts is not None and len(acts) > 0 and hasattr(acts[0], "f"):
                config["gate"] = acts[0].f
        config["kspace_cutoff_factor"] = model.kspace_cutoff_factor
        config["atomic_multipoles_max_l"] = model.atomic_multipoles_max_l
        config["atomic_multipoles_smearing_width"] = (
            model.atomic_multipoles_smearing_width
        )
        config["field_feature_max_l"] = model.field_feature_max_l
        config["field_feature_widths"] = model.field_feature_widths
        config["field_feature_norms"] = getattr(model, "_field_feature_norms")
        config["num_recursion_steps"] = model.num_recursion_steps
        config["include_electrostatic_self_interaction"] = (
            model.include_electrostatic_self_interaction
        )
        config["add_local_electron_energy"] = model.add_local_electron_energy
        config["quadrupole_feature_corrections"] = model.quadrupole_feature_corrections
        config["return_electrostatic_potentials"] = (
            model.return_electrostatic_potentials
        )
        config["field_norm_factor"] = model.field_norm_factor
        config["field_si"] = model.field_si
        config["pbc_handling"] = getattr(model, "pbc_handling", "auto")
        config["fixedpoint_update_config"] = getattr(
            model, "_fixedpoint_update_config"
        ).copy()
        config["field_readout_config"] = getattr(model, "_field_readout_config").copy()
    return config


def extract_load(f: str, map_location: str = "cpu") -> torch.nn.Module:
    return extract_model(
        torch.load(f=f, map_location=map_location, weights_only=False),
        map_location=map_location,
    )


def extract_radial_MLP(model: torch.nn.Module) -> List[int]:
    try:
        return model.interactions[0].conv_tp_weights.hs[1:-1]
    except AttributeError:
        try:
            return [
                int(
                    model.interactions[0]
                    .conv_tp_weights.net[k]
                    .__dict__["normalized_shape"][0]
                )
                for k in range(1, len(model.interactions[0].conv_tp_weights.net), 3)
            ]
        except AttributeError:
            return []


def remove_pt_head(
    model: torch.nn.Module, head_to_keep: Optional[str] = None
) -> torch.nn.Module:
    """Converts a multihead MACE model to a single head model by removing the pretraining head.

    Args:
        model (ScaleShiftMACE): The multihead MACE model to convert
        head_to_keep (Optional[str]): The name of the head to keep. If None, keeps the first non-PT head.

    Returns:
        ScaleShiftMACE: A new MACE model with only the specified head

    Raises:
        ValueError: If the model is not a multihead model or if the specified head is not found
    """
    if not hasattr(model, "heads") or len(model.heads) <= 1:
        raise ValueError("Model must be a multihead model with more than one head")

    # Get index of head to keep
    if head_to_keep is None:
        # Find first non-PT head
        try:
            head_idx = next(i for i, h in enumerate(model.heads) if h != "pt_head")
        except StopIteration as e:
            raise ValueError("No non-PT head found in model") from e
    else:
        try:
            head_idx = model.heads.index(head_to_keep)
        except ValueError as e:
            raise ValueError(f"Head {head_to_keep} not found in model") from e

    # Extract config and modify for single head
    model_config = extract_config_mace_model(model)
    model_config["heads"] = [model.heads[head_idx]]
    model_config["atomic_energies"] = (
        model.atomic_energies_fn.atomic_energies[head_idx]
        .unsqueeze(0)
        .detach()
        .cpu()
        .numpy()
    )
    model_config["atomic_inter_scale"] = model.scale_shift.scale[head_idx].item()
    model_config["atomic_inter_shift"] = model.scale_shift.shift[head_idx].item()
    mlp_count_irreps = model_config["MLP_irreps"].count((0, 1))

    # build in the model's own dtype, or loading its state rounds it to the default
    with tools.torch_tools.default_dtype(next(model.parameters()).dtype):
        new_model = model.__class__(**model_config)
    state_dict = model.state_dict()
    new_state_dict = {}

    for name, param in state_dict.items():
        if param.numel() == 0:
            # bias-free readouts keep empty biases, with no head to slice
            new_state_dict[name] = param
        elif "atomic_energies" in name:
            new_state_dict[name] = param[head_idx : head_idx + 1]
        elif "scale" in name or "shift" in name:
            new_state_dict[name] = param[head_idx : head_idx + 1]
        elif "embedding_readout.linear" in name:
            new_state_dict[name] = param.reshape(-1, len(model.heads))[
                :, head_idx
            ].flatten()

        elif "readouts" in name:
            channels_per_head = param.shape[0] // len(model.heads)
            start_idx = head_idx * channels_per_head
            end_idx = start_idx + channels_per_head
            if "linear_2.weight" in name:
                end_idx = start_idx + channels_per_head // 2
            if "linear.weight" in name:
                new_state_dict[name] = param.reshape(-1, len(model.heads))[
                    :, head_idx
                ].flatten()
            elif "linear_1.weight" in name:
                new_state_dict[name] = param.reshape(
                    -1, len(model.heads), mlp_count_irreps
                )[:, head_idx, :].flatten()
            elif "linear_1.bias" in name:
                new_state_dict[name] = param.reshape(
                    len(model.heads), mlp_count_irreps
                )[head_idx, :].flatten()
            elif "linear_mid.weight" in name:
                new_state_dict[name] = param.reshape(
                    len(model.heads),
                    mlp_count_irreps,
                    len(model.heads),
                    mlp_count_irreps,
                )[head_idx, :, head_idx, :].flatten() / (len(model.heads) ** 0.5)
            elif "linear_mid.bias" in name:
                new_state_dict[name] = param.reshape(
                    len(model.heads),
                    mlp_count_irreps,
                )[head_idx, :].flatten()
            elif "linear_2.weight" in name:
                new_state_dict[name] = param.reshape(
                    len(model.heads), -1, len(model.heads)
                )[head_idx, :, head_idx].flatten() / (len(model.heads) ** 0.5)
            elif "linear_2.bias" in name:
                new_state_dict[name] = param[head_idx].flatten()
            else:
                new_state_dict[name] = param[start_idx:end_idx]

        else:
            new_state_dict[name] = param

    load_model_state(new_model, new_state_dict)

    return new_model


def extract_model(model: torch.nn.Module, map_location: str = "cpu") -> torch.nn.Module:
    config = extract_config_mace_model(model)
    if "error" in config:
        raise TypeError(f"Cannot rebuild {model.__class__.__name__}: {config['error']}")
    # build in the model's own dtype, or loading its state rounds it to the default
    with tools.torch_tools.default_dtype(next(model.parameters()).dtype):
        model_copy = model.__class__(**config)
    load_model_state(model_copy, model.state_dict())
    return model_copy.to(map_location)


def convert_to_json_format(dict_input):
    for key, value in dict_input.items():
        if isinstance(value, (np.ndarray, torch.Tensor)):
            dict_input[key] = value.tolist()
        # # check if the value is a class and convert it to a string
        elif hasattr(value, "__class__"):
            dict_input[key] = str(value)
    return dict_input


def convert_from_json_format(dict_input):
    dict_output = dict_input.copy()
    if (
        dict_input["interaction_cls"]
        == "<class 'mace.modules.blocks.RealAgnosticResidualInteractionBlock'>"
    ):
        dict_output["interaction_cls"] = (
            modules.blocks.RealAgnosticResidualInteractionBlock
        )
    if (
        dict_input["interaction_cls"]
        == "<class 'mace.modules.blocks.RealAgnosticInteractionBlock'>"
    ):
        dict_output["interaction_cls"] = modules.blocks.RealAgnosticInteractionBlock
    if (
        dict_input["interaction_cls_first"]
        == "<class 'mace.modules.blocks.RealAgnosticResidualInteractionBlock'>"
    ):
        dict_output["interaction_cls_first"] = (
            modules.blocks.RealAgnosticResidualInteractionBlock
        )
    if (
        dict_input["interaction_cls_first"]
        == "<class 'mace.modules.blocks.RealAgnosticInteractionBlock'>"
    ):
        dict_output["interaction_cls_first"] = (
            modules.blocks.RealAgnosticInteractionBlock
        )
    dict_output["r_max"] = float(dict_input["r_max"])
    dict_output["num_bessel"] = int(dict_input["num_bessel"])
    dict_output["num_polynomial_cutoff"] = float(dict_input["num_polynomial_cutoff"])
    dict_output["max_ell"] = int(dict_input["max_ell"])
    dict_output["num_interactions"] = int(dict_input["num_interactions"])
    dict_output["num_elements"] = int(dict_input["num_elements"])
    dict_output["hidden_irreps"] = o3.Irreps(dict_input["hidden_irreps"])
    dict_output["MLP_irreps"] = o3.Irreps(dict_input["MLP_irreps"])
    dict_output["avg_num_neighbors"] = float(dict_input["avg_num_neighbors"])
    dict_output["gate"] = torch.nn.functional.silu
    dict_output["atomic_energies"] = np.array(dict_input["atomic_energies"])
    dict_output["atomic_numbers"] = dict_input["atomic_numbers"]
    dict_output["correlation"] = int(dict_input["correlation"])
    dict_output["radial_type"] = dict_input["radial_type"]
    dict_output["radial_MLP"] = ast.literal_eval(dict_input["radial_MLP"])
    dict_output["pair_repulsion"] = ast.literal_eval(dict_input["pair_repulsion"])
    dict_output["distance_transform"] = dict_input["distance_transform"]
    dict_output["atomic_inter_scale"] = float(dict_input["atomic_inter_scale"])
    dict_output["atomic_inter_shift"] = float(dict_input["atomic_inter_shift"])

    return dict_output


def load_from_json(f: str, map_location: str = "cpu") -> torch.nn.Module:
    extra_files_extract = {"commit.txt": None, "config.json": None}
    model_jit_load = torch.jit.load(
        f, _extra_files=extra_files_extract, map_location=map_location
    )
    model_load_yaml = modules.ScaleShiftMACE(
        **convert_from_json_format(json.loads(extra_files_extract["config.json"]))
    )
    model_load_yaml.load_state_dict(model_jit_load.state_dict())
    return model_load_yaml.to(map_location)


def resolve_m_max(
    m_max: Any,
    atomic_numbers: List[int],
    default: float = 1.0,
) -> Optional[List[float]]:
    """Turn --m_max into a per-element list ordered by atomic_numbers.

    Accepts:
      * None  -> returns None (caller decides on a default).
      * A list[float]  -> validated against len(atomic_numbers) and returned as-is.
        This covers the legacy ``nargs="+"`` form and the dict-of-floats already
        populated by ``inherit_magnetic_hyperparameters_from_foundation``.
      * A single-element list with a dict literal string, e.g. ``["{26: 1.8, 28: 1.2}"]``
        as produced by ``argparse(nargs="+", type=str)`` when the user passes
        ``--m_max '{26: 1.8, 28: 1.2}'``. Missing elements use ``default``.
      * A list of float-like strings (legacy ``--m_max 0.51 0.109 …`` form) ->
        parsed as floats, validated against len(atomic_numbers).

    ``atomic_numbers`` is the per-element ordering the model expects, typically
    ``z_table.zs``.
    """
    if m_max is None:
        return None

    # Fast path: already a list of numbers (e.g. inherited from foundation).
    if isinstance(m_max, list) and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) for v in m_max
    ):
        if len(m_max) != len(atomic_numbers):
            raise ValueError(
                f"--m_max float list has length {len(m_max)} but expected "
                f"{len(atomic_numbers)} to match atomic_numbers {atomic_numbers}"
            )
        return [float(v) for v in m_max]

    # argparse with nargs="+", type=str gives us a list of token strings.
    tokens = m_max if isinstance(m_max, list) else [m_max]

    if len(tokens) == 1:
        token = tokens[0]
        try:
            parsed = ast.literal_eval(token)
        except (ValueError, SyntaxError):
            parsed = None
        if isinstance(parsed, dict):
            # Normalize keys to python ints to compare against atomic_numbers
            # (which may be a list of np.int64).
            normalized = {int(k): float(v) for k, v in parsed.items()}
            atomic_numbers_int = [int(z) for z in atomic_numbers]
            extras = sorted(set(normalized) - set(atomic_numbers_int))
            if extras:
                logging.info(
                    f"--m_max dict has entries for atomic numbers {extras} not in the "
                    f"current z_table; they are ignored. (This is normal when the dict "
                    f"is a generic over-spec.)"
                )
            resolved = [normalized.get(z, default) for z in atomic_numbers_int]
            logging.info(
                f"Resolved --m_max dict to per-element list (default={default} for "
                f"unspecified): {dict(zip(atomic_numbers_int, resolved))}"
            )
            return resolved
        # Single non-dict token: assume a single float.
        try:
            return [float(token)] * len(atomic_numbers)
        except ValueError as exc:
            raise ValueError(
                f"--m_max single token {token!r} is neither a dict literal nor a float"
            ) from exc

    # Multi-token: legacy space-separated float list.
    try:
        values = [float(t) for t in tokens]
    except ValueError as exc:
        raise ValueError(
            f"--m_max values {tokens!r} could not be parsed as floats"
        ) from exc
    if len(values) != len(atomic_numbers):
        raise ValueError(
            f"--m_max has {len(values)} floats but expected {len(atomic_numbers)} "
            f"to match atomic_numbers {atomic_numbers}"
        )
    return values


def get_foundation_e0s(model_foundation: torch.nn.Module) -> Dict[int, float]:
    """The foundation model's E0s by atomic number, from its first head."""
    atomic_energies = model_foundation.atomic_energies_fn.atomic_energies
    if atomic_energies.ndim > 1:
        atomic_energies = atomic_energies.squeeze()
        if atomic_energies.ndim == 2:
            atomic_energies = atomic_energies[0]
            logging.info(
                "Foundation model has multiple heads, using the first head's E0s."
            )
    return {
        int(z): atomic_energies[idx].item()
        for idx, z in enumerate(model_foundation.atomic_numbers)
    }


def get_atomic_energies(E0s, train_collection, z_table) -> dict:
    if E0s is not None:
        logging.info(
            "Isolated Atomic Energies (E0s) not in training file, using command line argument"
        )
        if E0s.lower() == "average":
            logging.info(
                "Computing average Atomic Energies using least squares regression"
            )
            # catch if collections.train not defined above
            try:
                assert train_collection is not None
                atomic_energies_dict = data.compute_average_E0s(
                    train_collection, z_table
                )
            except Exception as e:
                raise RuntimeError(
                    f"Could not compute average E0s if no training xyz given, error {e} occurred"
                ) from e
        else:
            if E0s.endswith(".json"):
                logging.info(f"Loading atomic energies from {E0s}")
                with open(E0s, "r", encoding="utf-8") as f:
                    atomic_energies_dict = json.load(f)
                    atomic_energies_dict = {
                        int(key): value for key, value in atomic_energies_dict.items()
                    }
            else:
                try:
                    atomic_energies_eval = ast.literal_eval(E0s)
                    if not all(
                        isinstance(value, dict)
                        for value in atomic_energies_eval.values()
                    ):
                        atomic_energies_dict = atomic_energies_eval
                    else:
                        atomic_energies_dict = atomic_energies_eval
                    assert isinstance(atomic_energies_dict, dict)
                except Exception as e:
                    raise RuntimeError(
                        f"E0s specified invalidly, error {e} occurred"
                    ) from e
    else:
        raise RuntimeError(
            "E0s not found in training file and not specified in command line"
        )
    return atomic_energies_dict


def get_avg_num_neighbors(head_configs, args, train_loader, device):
    if all(head_config.compute_avg_num_neighbors for head_config in head_configs):
        logging.info("Computing average number of neighbors")
        avg_num_neighbors = modules.compute_avg_num_neighbors(train_loader)
        if args.distributed:
            num_graphs = torch.tensor(len(train_loader.dataset)).to(device)
            num_neighbors = num_graphs * torch.tensor(avg_num_neighbors).to(device)
            torch.distributed.all_reduce(num_graphs, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(
                num_neighbors, op=torch.distributed.ReduceOp.SUM
            )
            avg_num_neighbors_out = (num_neighbors / num_graphs).item()
        else:
            avg_num_neighbors_out = avg_num_neighbors
    else:
        assert any(
            head_config.avg_num_neighbors is not None for head_config in head_configs
        ), "Average number of neighbors must be provided in the configuration"
        avg_num_neighbors_out = max(
            head_config.avg_num_neighbors
            for head_config in head_configs
            if head_config.avg_num_neighbors is not None
        )
    if avg_num_neighbors_out < 2 or avg_num_neighbors_out > 100:
        logging.warning(
            f"Unusual average number of neighbors: {avg_num_neighbors_out:.1f}"
        )
    else:
        logging.info(f"Average number of neighbors: {avg_num_neighbors_out}")
    return avg_num_neighbors_out


def get_loss_fn(
    args: argparse.Namespace,
    dipole_only: bool,
    compute_dipole: bool,
) -> torch.nn.Module:
    if args.loss == "weighted":
        loss_fn = modules.WeightedEnergyForcesLoss(
            energy_weight=args.energy_weight, forces_weight=args.forces_weight
        )
    elif args.loss == "forces_only":
        loss_fn = modules.WeightedForcesLoss(forces_weight=args.forces_weight)
    elif args.loss == "virials":
        loss_fn = modules.WeightedEnergyForcesVirialsLoss(
            energy_weight=args.energy_weight,
            forces_weight=args.forces_weight,
            virials_weight=args.virials_weight,
        )
    elif args.loss == "stress":
        loss_fn = modules.WeightedEnergyForcesStressLoss(
            energy_weight=args.energy_weight,
            forces_weight=args.forces_weight,
            stress_weight=args.stress_weight,
        )
    elif args.loss == "huber":
        loss_fn = modules.WeightedHuberEnergyForcesStressLoss(
            energy_weight=args.energy_weight,
            forces_weight=args.forces_weight,
            stress_weight=args.stress_weight,
            huber_delta=args.huber_delta,
        )
    elif args.loss == "universal":
        loss_fn = modules.UniversalLoss(
            energy_weight=args.energy_weight,
            forces_weight=args.forces_weight,
            stress_weight=args.stress_weight,
            magforces_weight=args.magforces_weight,
            huber_delta=args.huber_delta,
        )
    elif args.loss == "l1l2energyforces":
        loss_fn = modules.WeightedEnergyForcesL1L2Loss(
            energy_weight=args.energy_weight,
            forces_weight=args.forces_weight,
        )
    elif args.loss == "dipole":
        assert (
            dipole_only is True
        ), "dipole loss can only be used with AtomicDipolesMACE model"
        loss_fn = modules.DipoleSingleLoss(
            dipole_weight=args.dipole_weight,
        )
    elif args.loss == "dipole_polar":
        loss_fn = modules.DipolePolarLoss(
            dipole_weight=args.dipole_weight,
            polarizability_weight=args.polarizability_weight,
        )
    elif args.loss == "energy_forces_dipole":
        assert dipole_only is False and compute_dipole is True
        loss_fn = modules.WeightedEnergyForcesDipoleLoss(
            energy_weight=args.energy_weight,
            forces_weight=args.forces_weight,
            dipole_weight=args.dipole_weight,
        )
    else:
        loss_fn = modules.WeightedEnergyForcesLoss(energy_weight=1.0, forces_weight=1.0)
    return loss_fn


def get_swa(
    args: argparse.Namespace,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    swas: List[bool],
    dipole_only: bool = False,
):
    assert dipole_only is False, "Stage Two for dipole fitting not implemented"
    swas.append(True)
    if args.start_swa is None:
        args.start_swa = max(1, args.max_num_epochs // 4 * 3)
    else:
        if args.start_swa >= args.max_num_epochs:
            logging.warning(
                f"Start Stage Two must be less than max_num_epochs, got {args.start_swa} > {args.max_num_epochs}"
            )
            swas[-1] = False
    if args.loss == "forces_only":
        raise ValueError("Can not select Stage Two with forces only loss.")
    if args.loss == "virials":
        loss_fn_energy = modules.WeightedEnergyForcesVirialsLoss(
            energy_weight=args.swa_energy_weight,
            forces_weight=args.swa_forces_weight,
            virials_weight=args.swa_virials_weight,
        )
        logging.info(
            f"Stage Two (after {args.start_swa} epochs) with loss function: {loss_fn_energy}, energy weight : {args.swa_energy_weight}, forces weight : {args.swa_forces_weight},  virials_weight: {args.swa_virials_weight} and learning rate : {args.swa_lr}"
        )
    elif args.loss == "stress":
        loss_fn_energy = modules.WeightedEnergyForcesStressLoss(
            energy_weight=args.swa_energy_weight,
            forces_weight=args.swa_forces_weight,
            stress_weight=args.swa_stress_weight,
        )
        logging.info(
            f"Stage Two (after {args.start_swa} epochs) with loss function: {loss_fn_energy}, energy weight : {args.swa_energy_weight}, forces weight : {args.swa_forces_weight}, stress weight : {args.swa_stress_weight} and learning rate : {args.swa_lr}"
        )
    elif args.loss == "dipole_polar":
        loss_fn_energy = modules.DipolePolarLoss(
            dipole_weight=args.swa_dipole_weight,
            polarizability_weight=args.swa_polarizability_weight,
        )
        logging.info(
            f"Stage Two (after {args.start_swa} epochs) with loss function: {loss_fn_energy}, dipole weight : {args.swa_dipole_weight}, polarizability weight : {args.swa_polarizability_weight}, and learning rate : {args.swa_lr}"
        )
    elif args.loss == "energy_forces_dipole":
        loss_fn_energy = modules.WeightedEnergyForcesDipoleLoss(
            args.swa_energy_weight,
            forces_weight=args.swa_forces_weight,
            dipole_weight=args.swa_dipole_weight,
        )
        logging.info(
            f"Stage Two (after {args.start_swa} epochs) with loss function: {loss_fn_energy}, with energy weight : {args.swa_energy_weight}, forces weight : {args.swa_forces_weight}, dipole weight : {args.swa_dipole_weight} and learning rate : {args.swa_lr}"
        )
    elif args.loss == "universal":
        loss_fn_energy = modules.UniversalLoss(
            energy_weight=args.swa_energy_weight,
            forces_weight=args.swa_forces_weight,
            stress_weight=args.swa_stress_weight,
            magforces_weight=args.swa_magforces_weight,
            huber_delta=args.huber_delta,
        )
        logging.info(
            f"Stage Two (after {args.start_swa} epochs) with loss function: {loss_fn_energy}, with energy weight : {args.swa_energy_weight}, forces weight : {args.swa_forces_weight}, stress weight : {args.swa_stress_weight}, magforces weight : {args.swa_magforces_weight} and learning rate : {args.swa_lr}"
        )
    else:
        loss_fn_energy = modules.WeightedEnergyForcesLoss(
            energy_weight=args.swa_energy_weight,
            forces_weight=args.swa_forces_weight,
        )
        logging.info(
            f"Stage Two (after {args.start_swa} epochs) with loss function: {loss_fn_energy}, with energy weight : {args.swa_energy_weight}, forces weight : {args.swa_forces_weight} and learning rate : {args.swa_lr}"
        )
    swa = SWAContainer(
        model=AveragedModel(model),
        scheduler=SWALR(
            optimizer=optimizer,
            swa_lr=args.swa_lr,
            anneal_epochs=1,
            anneal_strategy="linear",
        ),
        start=args.start_swa,
        loss_fn=loss_fn_energy,
    )
    return swa, swas


def freeze_module(module: torch.nn.Module, freeze: bool = True):
    for p in module.parameters():
        p.requires_grad = not freeze


def get_params_options(
    args: argparse.Namespace, model: torch.nn.Module
) -> Dict[str, Any]:
    decay_interactions = {}
    no_decay_interactions = {}
    for name, param in model.interactions.named_parameters():
        if "linear.weight" in name or "skip_tp_full.weight" in name:
            decay_interactions[name] = param
        else:
            no_decay_interactions[name] = param

    lr_params_factors = json.loads(args.lr_params_factors)

    if isinstance(args.freeze, str):
        freeze_named_modules(model, args.freeze)
    elif args.freeze:
        if args.freeze >= 7:
            logging.info("Freezing readout weights")
            lr_params_factors["readouts_lr_factor"] = 0.0
            freeze_module(model.readouts, True)
        if args.freeze >= 6:
            logging.info("Freezing product weights")
            lr_params_factors["products_lr_factor"] = 0.0
            freeze_module(model.products, True)
        if args.freeze >= 5:
            logging.info("Freezing interaction linear weights")
            lr_params_factors["interactions_lr_factor"] = 0.0
            freeze_module(model.interactions, True)
        if args.freeze >= 1:
            logging.info("Freezing embedding weights")
            lr_params_factors["embedding_lr_factor"] = 0.0
            freeze_module(model.node_embedding, True)

    if getattr(args, "l2sp", False):
        from .l2sp import get_param_options

        return get_param_options(args, model, lr_params_factors)

    param_options = dict(
        params=[
            {
                "name": "embedding",
                "params": model.node_embedding.parameters(),
                "weight_decay": 0.0,
                "lr": lr_params_factors.get("embedding_lr_factor", 1.0) * args.lr,
            },
            {
                "name": "interactions_decay",
                "params": list(decay_interactions.values()),
                "weight_decay": args.weight_decay,
                "lr": lr_params_factors.get("interactions_lr_factor", 1.0) * args.lr,
            },
            {
                "name": "interactions_no_decay",
                "params": list(no_decay_interactions.values()),
                "weight_decay": 0.0,
                "lr": lr_params_factors.get("interactions_lr_factor", 1.0) * args.lr,
            },
            {
                "name": "products",
                "params": model.products.parameters(),
                "weight_decay": args.weight_decay,
                "lr": lr_params_factors.get("products_lr_factor", 1.0) * args.lr,
            },
            {
                "name": "readouts",
                "params": model.readouts.parameters(),
                "weight_decay": 0.0,
                "lr": lr_params_factors.get("readouts_lr_factor", 1.0) * args.lr,
            },
        ],
        lr=args.lr,
        amsgrad=args.amsgrad,
        betas=(args.beta, 0.999),
    )
    # Optional submodules that only exist on some model classes (joint
    # embeddings, MACELES, PolarMACE). Each gets its own named group so that
    # every trainable parameter is registered explicitly; weight decay stays
    # off because these blocks mix biases, gates, and physically meaningful
    # scalars that must not be regularized toward zero.
    optional_submodule_names = [
        "radial_embedding",
        "pair_repulsion_fn",
        "joint_embedding",
        "embedding_readout",
        "les_readouts",
        "les_u_readouts",
        "les_quad_1o_readouts",
        "les_quad_2e_readouts",
        "les_alpha_readouts",
        "les_alpha_1o_readouts",
        "les_alpha_2e_readouts",
        "les_kappa_readouts",
        "les",
        "lr_source_maps",
        "fukui_source_map",
        "field_dependent_charges_maps",
        "local_electron_energy",
        "layer_feature_mixer",
    ]
    group_names = ["embedding", "interactions", "products", "readouts"]
    known_factors = {
        f"{name}_lr_factor" for name in group_names + optional_submodule_names
    }
    if unknown := sorted(set(lr_params_factors) - known_factors):
        raise ValueError(f"unknown --lr_params_factors keys {unknown}")
    for submodule_name in optional_submodule_names:
        submodule = getattr(model, submodule_name, None)
        if submodule is None:
            continue
        submodule_parameters = list(submodule.parameters())
        if not submodule_parameters:
            continue
        param_options["params"].append(
            {
                "name": submodule_name,
                "params": submodule_parameters,
                "weight_decay": 0.0,
                "lr": lr_params_factors.get(f"{submodule_name}_lr_factor", 1.0)
                * args.lr,
            }
        )

    if (
        hasattr(model, "onebody_magmombasis_coeffs")
        and args.train_one_body_contribution
    ):
        param_options["params"].append(
            {
                "name": "onebody_magmombasis_coeffs",
                "params": [model.onebody_magmombasis_coeffs],
                "weight_decay": 0.0,
            }
        )

    # Guard against silently untrained submodules: any trainable parameter
    # that no group claims would never receive optimizer updates.Submodules
    # that build their parameters lazily inside the first forward() (e.g. the
    # external LES Atomwise MLP (created only when les_arguments
    # ["use_atomwise"] is True) do not exist yet here, so they slip past both
    # the parameter groups and this check. MACELES with the default
    # use_atomwise=False has no such parameters.
    claimed_parameter_ids = set()
    for group in param_options["params"]:
        group["params"] = list(group["params"])
        claimed_parameter_ids.update(id(p) for p in group["params"])
    unregistered_parameter_names = [
        parameter_name
        for parameter_name, parameter in model.named_parameters()
        if parameter.requires_grad and id(parameter) not in claimed_parameter_ids
    ]
    if unregistered_parameter_names:
        raise ValueError(
            f"{len(unregistered_parameter_names)} trainable parameters of "
            f"{type(model).__name__} are not registered in any optimizer "
            "parameter group and would never be updated during training. Add "
            "their submodules to the parameter groups in get_params_options:\n"
            + "\n".join(unregistered_parameter_names)
        )
    return param_options


def get_optimizer(
    args: argparse.Namespace, param_options: Dict[str, Any]
) -> torch.optim.Optimizer:
    if getattr(args, "l2sp", False) and args.lbfgs:
        # L-BFGS has one parameter group. Match MACE's existing step settings,
        # but create it before scheduler/checkpoint setup for L2-SP reference restore.
        params = [p for group in param_options["params"] for p in group["params"]]
        names = [n for group in param_options["params"] for n in group["param_names"]]
        optimizer = torch.optim.LBFGS(
            [{"params": params, "param_names": names}],
            history_size=200,
            max_iter=20,
            line_search_fn="strong_wolfe",
        )
    elif args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(**param_options)
    elif args.optimizer == "schedulefree":
        try:
            from schedulefree import adamw_schedulefree
        except ImportError as exc:
            raise ImportError(
                "`schedulefree` is not installed. Please install it via `pip install schedulefree` or `pip install mace-torch[schedulefree]`"
            ) from exc
        _param_options = {k: v for k, v in param_options.items() if k != "amsgrad"}
        _param_options.pop("betas", None)
        optimizer = adamw_schedulefree.AdamWScheduleFree(
            **_param_options,
            betas=(args.beta1_schedulefree, args.beta2_schedulefree),
            warmup_steps=args.warmup_steps_schedulefree,
        )
    else:
        optimizer = torch.optim.Adam(**param_options)
    if getattr(args, "l2sp", False):
        from .l2sp import L2SPRegularization

        optimizer.l2sp = L2SPRegularization(optimizer, args.weight_decay)
    return optimizer


def setup_wandb(args: argparse.Namespace):
    logging.info("Using Weights and Biases for logging")
    import wandb

    class CustomEncoder(json.JSONEncoder):
        def default(self, o):
            if isinstance(o, KeySpecification):
                return o.__dict__
            if isinstance(o, set):  # KeySpecification.required_keys
                return sorted(o)
            if isinstance(o, (np.ndarray, np.generic, torch.Tensor)):
                return o.tolist()
            # e.g. functions: record what they are rather than fail the run
            return repr(o)

    args_dict_json = json.dumps(vars(args), cls=CustomEncoder)
    args_dict = json.loads(args_dict_json)
    tools.init_wandb(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_name,
        config={key: args_dict[key] for key in args.wandb_log_hypers},
        directory=args.wandb_dir,
    )
    wandb.run.summary["params"] = args_dict_json


def get_files_with_suffix(dir_path: str, suffix: str) -> List[str]:
    return [
        os.path.join(dir_path, f) for f in os.listdir(dir_path) if f.endswith(suffix)
    ]


def dict_to_array(input_data, heads):
    if all(isinstance(value, np.ndarray) for value in input_data.values()):
        return np.array([input_data[head] for head in heads])
    if not all(isinstance(value, dict) for value in input_data.values()):
        return np.array([[input_data[head]] for head in heads])
    unique_keys = set()
    for inner_dict in input_data.values():
        unique_keys.update(inner_dict.keys())
    unique_keys = list(unique_keys)
    sorted_keys = sorted([int(key) for key in unique_keys])
    result_array = np.zeros((len(input_data), len(sorted_keys)))
    for _, (head_name, inner_dict) in enumerate(input_data.items()):
        for key, value in inner_dict.items():
            key_index = sorted_keys.index(int(key))
            head_index = heads.index(head_name)
            result_array[head_index][key_index] = value
    return result_array


class LRScheduler:
    def __init__(self, optimizer, args) -> None:
        self.scheduler = args.scheduler
        self._optimizer_type = (
            args.optimizer
        )  # Schedulefree does not need an optimizer but checkpoint handler does.
        if args.scheduler == "ExponentialLR":
            self.lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(
                optimizer=optimizer, gamma=args.lr_scheduler_gamma
            )
        elif args.scheduler == "ReduceLROnPlateau":
            self.lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer=optimizer,
                factor=args.lr_factor,
                patience=args.scheduler_patience,
            )
        else:
            raise RuntimeError(f"Unknown scheduler: '{args.scheduler}'")

    def step(self, metrics=None, epoch=None):  # pylint: disable=E1123
        if self._optimizer_type == "schedulefree":
            return  # In principle, schedulefree optimizer can be used with a scheduler but the paper suggests it's not necessary
        if self.scheduler == "ExponentialLR":
            self.lr_scheduler.step(epoch=epoch)
        elif self.scheduler == "ReduceLROnPlateau":
            self.lr_scheduler.step(  # pylint: disable=E1123
                metrics=metrics, epoch=epoch
            )

    def __getattr__(self, name):
        if name == "step":
            return self.step
        return getattr(self.lr_scheduler, name)


def check_folder_subfolder(folder_path):
    entries = os.listdir(folder_path)
    for entry in entries:
        full_path = os.path.join(folder_path, entry)
        if os.path.isdir(full_path):
            return True
    return False


def check_path_ase_read(filename: Optional[str]) -> bool:
    if filename is None:
        return False
    filepath = Path(filename)
    if filepath.is_dir():
        num_h5_files = len(list(filepath.glob("*.h5")))
        num_hdf5_files = len(list(filepath.glob("*.hdf5")))
        num_ldb_files = len(list(filepath.glob("*.lmdb")))
        num_aselmbd_files = len(list(filepath.glob("*.aselmdb")))
        num_mdb_files = len(list(filepath.glob("*.mdb")))
        if (
            num_h5_files
            + num_hdf5_files
            + num_ldb_files
            + num_aselmbd_files
            + num_mdb_files
            == 0
        ):
            # print all the files in the directory extension in the directory for debugging
            for file in os.listdir(filepath):
                print(file)
            raise RuntimeError(f"No supported files found in directory '{filename}'")
        return False
    if filepath.suffix in (".h5", ".hdf5", ".lmdb", ".aselmdb", ".mdb"):
        return False
    return True


def dict_to_namespace(dictionary):
    # Convert the dictionary into an argparse.Namespace
    namespace = argparse.Namespace()
    for key, value in dictionary.items():
        setattr(namespace, key, value)
    return namespace
