import argparse
import ast
import dataclasses
import logging
import os
from copy import deepcopy
from typing import Any, Dict, List, Optional, Union

import torch

from mace.calculators.foundations_models import _urlretrieve_with_timeout
from mace.cli.fine_tuning_select import (
    FilteringType,
    SelectionSettings,
    SubselectType,
    select_samples,
)
from mace.data import AtomicData, KeySpecification
from mace.data.utils import Configuration
from mace.tools import torch_geometric
from mace.tools.scripts_utils import (
    SubsetCollection,
    extract_config_mace_model,
    get_dataset_from_xyz,
)
from mace.tools.utils import AtomicNumberTable, get_cache_dir, run_on_root_rank


@dataclasses.dataclass
class HeadConfig:
    head_name: str
    key_specification: KeySpecification
    train_file: Optional[Union[str, List[str]]] = None
    valid_file: Optional[Union[str, List[str]]] = None
    test_file: Optional[str] = None
    test_dir: Optional[str] = None
    E0s: Optional[Any] = None
    statistics_file: Optional[str] = None
    valid_fraction: Optional[float] = None
    config_type_weights: Optional[Dict[str, float]] = None
    keep_isolated_atoms: Optional[bool] = None
    atomic_numbers: Optional[Union[List[int], List[str]]] = None
    mean: Optional[float] = None
    std: Optional[float] = None
    avg_num_neighbors: Optional[float] = None
    compute_avg_num_neighbors: Optional[bool] = None
    collections: Optional[SubsetCollection] = None
    train_loader: Optional[torch.utils.data.DataLoader] = None
    z_table: Optional[Any] = None
    atomic_energies_dict: Optional[Dict[str, float]] = None


def dict_head_to_dataclass(
    head: Dict[str, Any], head_name: str, args: argparse.Namespace
) -> HeadConfig:
    """Convert head dictionary to HeadConfig dataclass."""
    # parser+head args that have no defaults but are required
    if (args.train_file is None) and (head.get("train_file", None) is None):
        raise ValueError(
            "train file is not set in the head config yaml or via command line args"
        )

    return HeadConfig(
        head_name=head_name,
        train_file=head.get("train_file", args.train_file),
        valid_file=head.get("valid_file", args.valid_file),
        test_file=head.get("test_file", None),
        test_dir=head.get("test_dir", None),
        E0s=head.get("E0s", args.E0s),
        statistics_file=head.get("statistics_file", args.statistics_file),
        valid_fraction=head.get("valid_fraction", args.valid_fraction),
        config_type_weights=head.get("config_type_weights", args.config_type_weights),
        compute_avg_num_neighbors=head.get(
            "compute_avg_num_neighbors", args.compute_avg_num_neighbors
        ),
        atomic_numbers=head.get("atomic_numbers", args.atomic_numbers),
        mean=head.get("mean", args.mean),
        std=head.get("std", args.std),
        avg_num_neighbors=head.get("avg_num_neighbors", args.avg_num_neighbors),
        key_specification=head["key_specification"],
        keep_isolated_atoms=head.get("keep_isolated_atoms", args.keep_isolated_atoms),
    )


def prepare_default_head(args: argparse.Namespace) -> Dict[str, Any]:
    """Prepare a default head from args."""
    return {
        "Default": {
            "train_file": args.train_file,
            "valid_file": args.valid_file,
            "test_file": args.test_file,
            "test_dir": args.test_dir,
            "E0s": args.E0s,
            "statistics_file": args.statistics_file,
            "key_specification": args.key_specification,
            "valid_fraction": args.valid_fraction,
            "config_type_weights": args.config_type_weights,
            "keep_isolated_atoms": args.keep_isolated_atoms,
        }
    }


def prepare_pt_head(
    args: argparse.Namespace,
    pt_keyspec: KeySpecification,
    foundation_model_num_neighbours: float,
) -> Dict[str, Any]:
    """Prepare a pretraining head from args."""
    if args.foundation_model in ["small", "medium", "large"] or args.pt_train_file in [
        "mp",
        "omat",
        "matpes_pbe",
        "matpes_r2scan",
    ]:
        logging.info(
            "Using foundation model for multiheads finetuning with Materials Project data"
        )
        pt_keyspec.update(
            info_keys={"energy": "energy", "stress": "stress"},
            arrays_keys={"forces": "forces"},
        )
        pt_head = {
            "train_file": "mp",
            "E0s": "foundation",
            "statistics_file": None,
            "key_specification": pt_keyspec,
            "avg_num_neighbors": foundation_model_num_neighbours,
            "compute_avg_num_neighbors": False,
        }
    else:
        pt_head = {
            "train_file": args.pt_train_file,
            "valid_file": args.pt_valid_file,
            "E0s": "foundation",
            "statistics_file": args.statistics_file,
            "valid_fraction": args.valid_fraction,
            "key_specification": pt_keyspec,
            "avg_num_neighbors": foundation_model_num_neighbours,
            "keep_isolated_atoms": args.keep_isolated_atoms,
            "compute_avg_num_neighbors": False,
        }

    return pt_head


def _download_and_select(url: str, settings: SelectionSettings) -> None:
    if not os.path.isfile(settings.configs_pt):
        os.makedirs(os.path.dirname(settings.configs_pt), exist_ok=True)
        logging.info("Downloading MP structures for finetuning")
        _urlretrieve_with_timeout(url, settings.configs_pt)
        logging.info(f"Materials Project dataset to {settings.configs_pt}")
    select_samples(settings)


DEFAULT_NUM_SAMPLES_PT = 10000


def _build_replay_selection_settings(
    args: argparse.Namespace,
    configs_pt: Union[str, List[str]],
    output: str,
    *,
    num_samples: Optional[int],
    weight_pt: Optional[float],
    head_pt: Optional[str] = None,
    configs_ft: Optional[List[str]] = None,
    model_foundation: Optional[torch.nn.Module] = None,
) -> SelectionSettings:
    """Build shared SelectionSettings for named and local replay datasets."""
    atomic_numbers = (
        ast.literal_eval(args.atomic_numbers)
        if args.atomic_numbers is not None
        else None
    )
    foundation_model = getattr(args, "foundation_model", None) or "small"
    return SelectionSettings(
        configs_pt=configs_pt,
        output=output,
        configs_ft=configs_ft if atomic_numbers is None else None,
        filter_atomic_numbers_pt=atomic_numbers,
        num_samples=num_samples,
        seed=args.seed,
        head_pt=head_pt,
        weight_pt=weight_pt,
        filtering_type=FilteringType(args.filter_type_pt),
        subselect=SubselectType(args.subselect_pt),
        model=foundation_model if isinstance(foundation_model, str) else "small",
        loaded_model=model_foundation,
        device=str(getattr(args, "device", "cpu")),
        default_dtype=args.default_dtype,
        allow_random_padding=args.allow_random_padding_pt,
    )


def select_local_replay_data(
    train_files: List[str],
    args: argparse.Namespace,
    head_config_pt: HeadConfig,
    tag: str,
    *,
    configs_ft: Optional[List[str]] = None,
    model_foundation: Optional[torch.nn.Module] = None,
) -> List[str]:
    """Filter and subsample local replay files on rank 0 when requested."""
    filtering_type = FilteringType(args.filter_type_pt)
    if args.num_samples_pt is None and filtering_type == FilteringType.NONE:
        return train_files

    logging.info(
        f"Selecting local replay data ({args.num_samples_pt}, {args.filter_type_pt}, {args.subselect_pt}). "
        "You can also construct a different subset using `fine_tuning_select.py` script."
    )
    output = os.path.join(args.work_dir, f"pt_finetuning-{tag}.xyz")
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    settings = _build_replay_selection_settings(
        args,
        configs_pt=train_files[0] if len(train_files) == 1 else train_files,
        output=output,
        num_samples=args.num_samples_pt,
        # A local file keeps the config_weight its configurations carry, as it
        # does when no selection is requested
        weight_pt=None,
        head_pt=None,
        configs_ft=configs_ft,
        model_foundation=model_foundation,
    )
    # Rank 0 alone runs selection, the other ranks then read its output
    run_on_root_rank(select_samples, settings)
    head_config_pt.train_file = [output]
    return [output]


def assemble_replay_data(
    name: str,
    args: argparse.Namespace,
    head_config_pt: HeadConfig,
    tag: str,
    model_foundation: Optional[torch.nn.Module] = None,
) -> SubsetCollection:
    """Assemble data for replay fine-tuning."""
    try:
        if name == "mp":
            checkpoint_url = "https://github.com/ACEsuit/mace-foundations/releases/download/mace_mp_0b/mp_traj_combined.xyz"
        elif name == "matpes_pbe":
            checkpoint_url = "https://github.com/ACEsuit/mace-foundations/releases/download/mace_matpes_0/matpes-pbe-replay-data.xyz"
        elif name == "matpes_r2scan":
            checkpoint_url = "https://github.com/ACEsuit/mace-foundations/releases/download/mace_matpes_0/matpes-r2scan-replay-data.extxyz"
        elif name == "omat":
            checkpoint_url = "https://github.com/ACEsuit/mace-foundations/releases/download/mace_omat_0/mp_traj_combined_omat.xyz"
        else:
            raise ValueError(f"Unknown replay dataset name {name}")

        cache_dir = get_cache_dir()
        checkpoint_url_name = "".join(
            c for c in os.path.basename(checkpoint_url) if c.isalnum() or c in "_"
        )
        cached_dataset_path = f"{cache_dir}/{checkpoint_url_name}"
        output = f"mp_finetuning-{tag}.xyz"
        num_samples = (
            DEFAULT_NUM_SAMPLES_PT
            if args.num_samples_pt is None
            else args.num_samples_pt
        )
        settings = _build_replay_selection_settings(
            args,
            configs_pt=cached_dataset_path,
            output=output,
            num_samples=num_samples,
            weight_pt=args.weight_pt_head,
            head_pt="pbe_mp",
            model_foundation=model_foundation,
        )
        # Rank 0 alone downloads and selects, the other ranks then read its output
        run_on_root_rank(_download_and_select, checkpoint_url, settings)
        head_config_pt.train_file = [output]
        collections_mp, _ = get_dataset_from_xyz(
            work_dir=args.work_dir,
            train_path=output,
            valid_path=None,
            valid_fraction=args.valid_fraction,
            config_type_weights=None,
            test_path=None,
            seed=args.seed,
            key_specification=head_config_pt.key_specification,
            head_name="pt_head",
            keep_isolated_atoms=args.keep_isolated_atoms,
            no_data_ok=(
                args.pseudolabel_replay
                and args.multiheads_finetuning
                and head_config_pt.head_name == "pt_head"
            ),
            prefix=args.name,
        )
        return collections_mp
    except Exception as exc:
        raise RuntimeError(
            "Foundation model replay data or descriptors cached data not found and "
            f"download failed: {exc}"
        ) from exc


def pseudolabel_weight(config: Configuration, name: str) -> float:
    """The loss weight a freshly generated label should carry.

    A pseudolabel is a label, so leaving the weight at whatever the file had
    makes the work pointless exactly when it is most needed: an unlabelled
    replay set arrives with every property weight at zero, and a head whose
    weights are all zero contributes nothing to the gradient while reporting a
    loss of precisely zero and no error metrics at all. That reads as a replay
    head doing its job perfectly.

    A weight the user set deliberately is kept, which is why this is a floor
    rather than an assignment. `stress` was already handled this way; the other
    properties were not.
    """
    existing = config.property_weights.get(name, 0.0)
    return existing if existing > 0.0 else 1.0


def generate_pseudolabels_for_configs(
    model: torch.nn.Module,
    configs: List[Configuration],
    z_table: AtomicNumberTable,
    r_max: float,
    device: torch.device,
    batch_size: int,
    force_stress: bool = False,
) -> List[Configuration]:
    """
    Generate pseudolabels for a list of Configuration objects.

    Args:
        model: The foundation model
        configs: List of Configuration objects
        z_table: Atomic number table
        r_max: Cutoff radius
        device: Device to run model on
        batch_size: Batch size for inference

    Returns:
        List of Configuration objects with updated properties
    """

    model.eval()
    updated_configs = []

    # Disable gradient tracking for model parameters
    original_requires_grad = {}
    for param in model.parameters():
        original_requires_grad[param] = param.requires_grad
        param.requires_grad = False

    # Process configs in batches
    try:
        for i in range(0, len(configs), batch_size):
            batch_configs = configs[i : i + batch_size]

            try:
                # Create temporary AtomicData objects for this batch
                batch_data = [
                    AtomicData.from_config(config, z_table=z_table, cutoff=r_max)
                    for config in batch_configs
                ]

                # Create a batch for model inference
                batch = torch_geometric.Batch.from_data_list(batch_data).to(device)
                batch_dict = batch.to_dict()

                # Run model inference with computation of all properties
                out = model(
                    batch_dict,
                    training=False,
                    compute_force=True,
                    compute_virials=True,
                    compute_stress=True,
                )

                # Process each configuration in the batch
                for j, config in enumerate(batch_configs):
                    # Create a deepcopy to avoid modifying the original
                    config_copy = deepcopy(config)

                    # Ensure properties dict exists
                    if not hasattr(config_copy, "properties"):
                        config_copy.properties = {}

                    if not hasattr(config_copy, "property_weights"):
                        config_copy.property_weights = {}

                    original_stress_weight = config.property_weights.get("stress", 0.0)
                    had_stress = (
                        config.properties.get("stress") is not None
                        and original_stress_weight > 0.0
                    )

                    # Update config properties with pseudolabels
                    if "energy" in out and out["energy"] is not None:
                        config_copy.properties["energy"] = (
                            out["energy"][j].detach().cpu().item()
                        )
                        config_copy.property_weights["energy"] = pseudolabel_weight(
                            config, "energy"
                        )
                    if "forces" in out and out["forces"] is not None:
                        # Forces are per atom
                        node_start = batch.ptr[j].item()
                        node_end = batch.ptr[j + 1].item()

                        config_copy.properties["forces"] = (
                            out["forces"][node_start:node_end].detach().cpu().numpy()
                        )
                        config_copy.property_weights["forces"] = pseudolabel_weight(
                            config, "forces"
                        )
                    if (
                        "stress" in out
                        and out["stress"] is not None
                        and (had_stress or force_stress)
                    ):
                        config_copy.properties["stress"] = (
                            out["stress"][j].detach().cpu().numpy()
                        )
                        config_copy.property_weights["stress"] = pseudolabel_weight(
                            config, "stress"
                        )
                    if "virials" in out and out["virials"] is not None:
                        config_copy.properties["virials"] = (
                            out["virials"][j].detach().cpu().numpy()
                        )
                        config_copy.property_weights["virials"] = pseudolabel_weight(
                            config, "virials"
                        )
                    if "dipole" in out and out["dipole"] is not None:
                        config_copy.properties["dipole"] = (
                            out["dipole"][j].detach().cpu().numpy()
                        )
                        config_copy.property_weights["dipole"] = pseudolabel_weight(
                            config, "dipole"
                        )
                    if "charges" in out and out["charges"] is not None:
                        # Charges are per atom
                        node_start = batch.ptr[j].item()
                        node_end = batch.ptr[j + 1].item()

                        config_copy.properties["charges"] = (
                            out["charges"][node_start:node_end].detach().cpu().numpy()
                        )
                        config_copy.property_weights["charges"] = pseudolabel_weight(
                            config, "charges"
                        )

                    updated_configs.append(config_copy)

            except Exception as exc:
                # Substituting the file's own labels for a failed batch mixed two
                # levels of theory inside one replay set and said so only in a log
                # line, while the count below went on reporting every configuration
                # as relabelled. A partly relabelled set is not a usable one -- the
                # point of replay is to control which labels the head sees -- and
                # the caller had no way to find out, so this raises instead.
                raise RuntimeError(
                    f"Pseudolabelling failed on batch {i // batch_size + 1} of "
                    f"{(len(configs) + batch_size - 1) // batch_size} "
                    f"(configurations {i}-{i + len(batch_configs) - 1}). Returning "
                    f"the file's labels for that batch would mix them with the "
                    f"generated ones, so the set is not relabelled at all."
                ) from exc
    finally:
        # Restored in a `finally` because the loop can now leave early: the
        # raise below is a non-local exit past this point, and the model
        # belongs to the caller. Skipping it handed back a model with every
        # parameter's `requires_grad` still cleared.
        for param, requires_grad in original_requires_grad.items():
            param.requires_grad = requires_grad

    logging.info(
        f"Generated pseudolabels for all {len(updated_configs)} configurations"
    )
    return updated_configs


def apply_pseudolabels_to_pt_head_configs(
    foundation_model: torch.nn.Module,
    pt_head_config: HeadConfig,
    r_max: float,
    device: torch.device,
    batch_size: int,
    force_stress: bool = False,
) -> bool:
    """
    Apply pseudolabels to pt_head configurations using the foundation model.

    Args:
        foundation_model: The pre-loaded foundation model
        pt_head_config: The HeadConfig object for pt_head
        r_max: Cutoff radius
        device: Device to run model on
        batch_size: Batch size for inference

    Returns:
        bool: True if pseudolabeling was successful, False otherwise
    """

    try:
        logging.info(
            "Applying pseudolabels to pt_head configurations using foundation model"
        )

        foundation_model.to(device)

        # Use foundation model's z_table if available
        if hasattr(foundation_model, "atomic_numbers"):
            z_table = AtomicNumberTable(
                sorted(foundation_model.atomic_numbers.tolist())
            )
            logging.info(
                f"Using foundation model's atomic numbers for pseudolabeling: {z_table.zs}"
            )
        elif hasattr(pt_head_config, "z_table") and pt_head_config.z_table is not None:
            z_table = pt_head_config.z_table
            logging.info(f"Using pt_head's z_table for pseudolabeling: {z_table.zs}")
        else:
            logging.warning("No atomic number table available for pseudolabeling")
            return False

        updated_train_configs = None
        updated_valid_configs = None

        # Process training configurations
        if (
            hasattr(pt_head_config.collections, "train")
            and pt_head_config.collections.train
        ):
            logging.info(
                f"Generating pseudolabels for {len(pt_head_config.collections.train)} pt_head training configurations"
            )
            updated_train_configs = generate_pseudolabels_for_configs(
                model=foundation_model,
                configs=pt_head_config.collections.train,
                z_table=z_table,
                r_max=r_max,
                device=device,
                batch_size=batch_size,
                force_stress=force_stress,
            )

        # Process validation configurations if they exist
        if (
            hasattr(pt_head_config.collections, "valid")
            and pt_head_config.collections.valid
        ):
            logging.info(
                f"Generating pseudolabels for {len(pt_head_config.collections.valid)} pt_head validation configurations"
            )
            updated_valid_configs = generate_pseudolabels_for_configs(
                model=foundation_model,
                configs=pt_head_config.collections.valid,
                z_table=z_table,
                r_max=r_max,
                device=device,
                batch_size=batch_size,
                force_stress=force_stress,
            )

        # Committed only once both splits are relabelled. Assigning train as soon
        # as it succeeded meant a failure on valid left train on foundation labels
        # and valid on the file's, while the caller was told nothing had changed --
        # the same mixing of label sources this refuses inside a single split,
        # moved up one level.
        if updated_train_configs is not None:
            pt_head_config.collections.train = updated_train_configs
            logging.info(
                f"Successfully applied pseudolabels to {len(updated_train_configs)} training configurations"
            )
        if updated_valid_configs is not None:
            pt_head_config.collections.valid = updated_valid_configs
            logging.info(
                f"Successfully applied pseudolabels to {len(updated_valid_configs)} validation configurations"
            )

        return True

    except Exception as e:  # pylint: disable=broad-except
        logging.error(f"Error applying pseudolabels: {str(e)}")
        return False


def inherit_magnetic_hyperparameters_from_foundation(
    args: argparse.Namespace, model_foundation: torch.nn.Module
) -> Dict[str, Any]:
    r"""Copy magnetic basis hyperparameters from the foundation checkpoint onto args."""
    foundation_config = extract_config_mace_model(model_foundation)
    inherited_magnetic_args: Dict[str, Any] = {}

    foundation_m_max = foundation_config.get("m_max")
    if foundation_m_max is not None:
        if torch.is_tensor(foundation_m_max):
            foundation_m_max = foundation_m_max.detach().cpu().tolist()
        elif hasattr(foundation_m_max, "tolist"):
            foundation_m_max = foundation_m_max.tolist()
        args.m_max = foundation_m_max
        inherited_magnetic_args["m_max_len"] = len(foundation_m_max)

    foundation_max_m_ell = foundation_config.get("max_m_ell")
    if foundation_max_m_ell is not None:
        args.max_m_ell = int(foundation_max_m_ell)
        inherited_magnetic_args["max_m_ell"] = args.max_m_ell

    foundation_num_mag_radial_basis = foundation_config.get("num_mag_radial_basis")
    if foundation_num_mag_radial_basis is not None:
        args.num_mag_radial_basis = int(foundation_num_mag_radial_basis)
        inherited_magnetic_args["num_mag_radial_basis"] = args.num_mag_radial_basis

    foundation_num_mag_radial_basis_one_body = foundation_config.get(
        "num_mag_radial_basis_one_body"
    )
    if foundation_num_mag_radial_basis_one_body is not None:
        args.num_mag_radial_basis_one_body = int(
            foundation_num_mag_radial_basis_one_body
        )
        inherited_magnetic_args["num_mag_radial_basis_one_body"] = (
            args.num_mag_radial_basis_one_body
        )

    return inherited_magnetic_args
