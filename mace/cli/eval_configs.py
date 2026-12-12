###########################################################################################
# Script for evaluating configurations contained in an xyz file with a trained model
# Authors: Ilyes Batatia, Gregor Simm
# This program is distributed under the MIT License (see MIT.md)
###########################################################################################

import argparse
import logging
from typing import Dict, Optional

import ase.data
import ase.io
import numpy as np
import torch

# isort: off
# run as a file, this must import mace (which allowlists slice) before e3nn
import mace  # noqa: F401  # pylint: disable=unused-import
from e3nn import o3  # pylint: disable=wrong-import-order

# isort: on

from mace import data
from mace.calculators.mace import get_model_dtype
from mace.cli.convert_e3nn_cueq import run as run_e3nn_to_cueq
from mace.modules.utils import extract_invariant
from mace.tools import deprecation, torch_geometric, torch_tools, utils
from mace.tools.arg_parser import str2bool
from mace.tools.default_keys import DefaultKeys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--configs", help="path to XYZ configurations", required=True)
    parser.add_argument("--model", help="path to model", required=True)
    parser.add_argument("--output", help="output path", required=True)
    parser.add_argument(
        "--device",
        help="select device",
        type=str,
        choices=["cpu", "cuda"],
        default="cpu",
    )
    parser.add_argument(
        "--enable_cueq",
        help="enable cuequivariance acceleration",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--default_dtype",
        help="set default dtype",
        type=str,
        choices=["float32", "float64"],
        default="float64",
    )
    parser.add_argument("--batch_size", help="batch size", type=int, default=64)
    parser.add_argument(
        "--compute_stress",
        help="compute stress",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--compute_bec",
        help="compute BEC",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--return_contributions",
        help="model outputs energy contributions for each body order, only supported for MACE, not ScaleShiftMACE",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--return_descriptors",
        help="model outputs MACE descriptors",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--descriptor_num_layers",
        help="number of layers to take descriptors from",
        type=int,
        default=-1,
    )
    parser.add_argument(
        "--descriptor_aggregation_method",
        help="method for aggregating node features. None saves descriptors for each atom.",
        choices=["mean", "per_element_mean", None],
        default=None,
    )
    parser.add_argument(
        "--descriptor_invariants_only",
        help="save invariant (l=0) descriptors only",
        type=str2bool,
        default=True,
    )
    parser.add_argument(
        "--return_node_energies",
        help="model outputs MACE node energies",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--info_prefix",
        help="prefix for energy, forces and stress keys",
        type=str,
        default="MACE_",
    )
    parser.add_argument(
        "--head",
        help="Model head used for evaluation",
        type=str,
        required=False,
        default=None,
    )
    parser.add_argument(
        "--magmom_key",
        help="atoms.arrays key for the magnetic moments fed into magnetic MACE models",
        type=str,
        required=False,
        default=DefaultKeys.MAGMOM.value,
    )
    parser.add_argument(
        "--elec_temp_key",
        help="atoms.info key of the electronic temperature",
        type=str,
        default=DefaultKeys.ELEC_TEMP.value,
    )
    parser.add_argument(
        "--total_spin_key",
        help="atoms.info key of the total spin multiplicity",
        type=str,
        default=DefaultKeys.TOTAL_SPIN.value,
    )
    parser.add_argument(
        "--total_charge_key",
        help="atoms.info key of the total charge",
        type=str,
        default=DefaultKeys.TOTAL_CHARGE.value,
    )
    parser.add_argument(
        "--external_field_key",
        help="atoms.info key of the external electric field",
        type=str,
        default=DefaultKeys.EXTERNAL_FIELD.value,
    )
    parser.add_argument(
        "--return_magforces",
        help="compute magnetic forces (dE/dm) from a magnetic MACE model and write them to atoms.arrays",
        action="store_true",
        default=False,
    )
    args = parser.parse_args()
    deprecation.warn_args("cli.eval_configs", parser)
    return args


def get_model_output(
    model: torch.nn.Module,
    batch: Dict[str, torch.Tensor],
    compute_stress: bool,
    compute_bec: bool,
    compute_magforces: bool = False,
) -> Dict[str, torch.Tensor]:
    forward_args = {
        "compute_stress": compute_stress,
    }
    if compute_bec:
        # Only add `compute_bec` if it is requested
        # We check if the model is MACELES at the start of the run function
        forward_args["compute_bec"] = compute_bec
    if compute_magforces:
        forward_args["compute_magforces"] = compute_magforces
    return model(batch, **forward_args)


def _resolve_head_name(
    model: torch.nn.Module, requested_head: Optional[str]
) -> str:
    available_heads = list(getattr(model, "heads", ["Default"]))
    if requested_head is not None:
        if requested_head not in available_heads:
            raise ValueError(
                f"Head {requested_head!r} not found in available heads {available_heads}"
            )
        return requested_head
    if len(available_heads) == 1:
        return available_heads[0]
    default_head = next((h for h in available_heads if h.lower() == "default"), None)
    if default_head is not None:
        return default_head
    raise ValueError(
        f"Multiple heads available {available_heads}, please specify --head"
    )


def main() -> None:
    args = parse_args()
    run(args)


def run(args: argparse.Namespace) -> None:
    if not hasattr(args, "return_magforces"):
        args.return_magforces = False
    torch_tools.set_default_dtype(args.default_dtype)
    device = torch_tools.init_device(args.device)

    # Load model
    model = torch.load(f=args.model, map_location=args.device, weights_only=False)

    # Reconcile the requested dtype with the checkpoint's, as the ase
    # calculator already does. Without this, `--default_dtype float32` against a
    # float64 checkpoint reached the forward pass unchanged and died inside a
    # scripted tensor product on "both inputs should have same dtype", naming
    # neither the flag nor the checkpoint -- while the calculator, given the
    # same two things, warned and converted. One request, two shipped inference
    # routes, opposite outcomes.
    model_dtype = get_model_dtype(model)
    if model_dtype != args.default_dtype:
        logging.warning(
            f"Default dtype {args.default_dtype} does not match model dtype "
            f"{model_dtype}, converting models to {args.default_dtype}."
        )
        if args.default_dtype == "float64":
            model = model.double()
        elif args.default_dtype == "float32":
            model = model.float()

    if model.__class__.__name__ != "MACELES" and args.compute_bec:
        raise ValueError("BEC can only be computed with MACELES model. ")
    if args.enable_cueq:
        print("Converting models to CuEq for acceleration")
        model = run_e3nn_to_cueq(model, device=device)
    model = model.to(
        args.device
    )  # shouldn't be necessary but seems to help with CUDA problems

    for param in model.parameters():
        param.requires_grad = False

    # Model metadata needs no unwrapping: MagneticSCFMACE delegates attribute
    # lookup to the model it wraps. Its forward signature is its own, though,
    # and takes no compute_magforces.
    if args.return_magforces and hasattr(model, "magmom_mace"):
        raise ValueError(
            "--return_magforces is not supported for SCF-wrapped magnetic models: "
            f"{model.__class__.__name__}.forward does not accept compute_magforces. "
            "Evaluate the underlying model instead."
        )

    # Load data and prepare input
    atoms_list = ase.io.read(args.configs, index=":")
    head_name = _resolve_head_name(model, args.head)
    key_specification = data.model_key_specification(model, vars(args))
    configs = [
        data.config_from_atoms(
            atoms, key_specification=key_specification, head_name=head_name
        )
        for atoms in atoms_list
    ]

    z_table = utils.AtomicNumberTable([int(z) for z in model.atomic_numbers])

    try:
        heads = model.heads
    except AttributeError:
        heads = None

    data_loader = torch_geometric.dataloader.DataLoader(
        dataset=[
            data.AtomicData.from_config(
                config, z_table=z_table, cutoff=float(model.r_max), heads=heads
            )
            for config in configs
        ],
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
    )

    # Collect data
    energies_list = []
    contributions_list = []
    descriptors_list = []
    node_energies_list = []
    stresses_list = []
    bec_list = []
    qs_list = []
    us_list = []
    kappas_list = []
    alphas_list = []
    quads_list = []
    forces_collection = []
    magforces_collection = []

    for batch in data_loader:
        batch = batch.to(device)
        output = get_model_output(
            model,
            batch.to_dict(),
            args.compute_stress,
            args.compute_bec,
            compute_magforces=args.return_magforces,
        )
        split_indices = torch_tools.to_numpy(batch.ptr[1:])
        energies_list.append(torch_tools.to_numpy(output["energy"]))
        if args.compute_stress:
            stresses_list.append(torch_tools.to_numpy(output["stress"]))
        if args.compute_bec:
            becs = np.split(
                torch_tools.to_numpy(output["BEC"]),
                indices_or_sections=split_indices,
                axis=0,
            )
            bec_list.append(becs[:-1])  # drop last as its empty

        if "latent_charges" in output and output["latent_charges"] is not None:
            qs = np.split(
                torch_tools.to_numpy(output["latent_charges"]),
                indices_or_sections=split_indices,
                axis=0,
            )
            qs_list.append(qs[:-1])  # drop last as its empty

        if "latent_dipoles" in output and output["latent_dipoles"] is not None:
            us = np.split(
                torch_tools.to_numpy(output["latent_dipoles"]),
                indices_or_sections=split_indices,
                axis=0,
            )
            us_list.append(us[:-1])

        if "latent_kappas" in output and output["latent_kappas"] is not None:
            kappas = np.split(
                torch_tools.to_numpy(output["latent_kappas"]),
                indices_or_sections=split_indices,
                axis=0,
            )
            kappas_list.append(kappas[:-1])

        if "latent_alphas" in output and output["latent_alphas"] is not None:
            alphas = np.split(
                torch_tools.to_numpy(output["latent_alphas"]),
                indices_or_sections=split_indices,
                axis=0,
            )
            alphas_list.append(alphas[:-1])

        if "latent_quads" in output and output["latent_quads"] is not None:
            quads = np.split(
                torch_tools.to_numpy(output["latent_quads"]),
                indices_or_sections=split_indices,
                axis=0,
            )
            quads_list.append(quads[:-1])

        if args.return_contributions:
            contributions_list.append(torch_tools.to_numpy(output["contributions"]))

        if args.return_descriptors:
            num_layers = args.descriptor_num_layers
            if num_layers == -1:
                num_layers = int(model.num_interactions)
            irreps_out = o3.Irreps(str(model.products[0].linear.irreps_out))
            l_max = irreps_out.lmax
            num_invariant_features = irreps_out.dim // (l_max + 1) ** 2
            per_layer_features = [
                irreps_out.dim for _ in range(int(model.num_interactions))
            ]
            per_layer_features[-1] = (
                num_invariant_features  # Equivariant features not created for the last layer
            )

            descriptors = output["node_feats"]

            if args.descriptor_invariants_only:
                descriptors = extract_invariant(
                    descriptors,
                    num_layers=num_layers,
                    num_features=num_invariant_features,
                    l_max=l_max,
                )

            to_keep = np.sum(per_layer_features[:num_layers])
            descriptors = descriptors[:, :to_keep].detach().cpu().numpy()

            descriptors = np.split(
                descriptors,
                indices_or_sections=split_indices,
                axis=0,
            )
            descriptors_list.extend(descriptors[:-1])  # drop last as its empty

        if args.return_node_energies:
            # extend, not append: one entry per structure, as the descriptors
            # above do. Appending the per-batch list of splits made the outer
            # list per-batch, and the concatenation below then had to build a
            # rectangular array out of it -- which only works while every
            # structure has the same number of atoms.
            node_energies_list.extend(
                np.split(
                    torch_tools.to_numpy(output["node_energy"]),
                    indices_or_sections=split_indices,
                    axis=0,
                )[
                    :-1
                ]  # drop last as its empty
            )

        forces = np.split(
            torch_tools.to_numpy(output["forces"]),
            indices_or_sections=split_indices,
            axis=0,
        )
        forces_collection.append(forces[:-1])  # drop last as its empty

        if args.return_magforces and output.get("magforces") is not None:
            magforces = np.split(
                torch_tools.to_numpy(output["magforces"]),
                indices_or_sections=split_indices,
                axis=0,
            )
            magforces_collection.append(magforces[:-1])

    energies = np.concatenate(energies_list, axis=0)
    forces_list = [
        forces for forces_list in forces_collection for forces in forces_list
    ]
    magforces_list = [
        magforces for sublist in magforces_collection for magforces in sublist
    ]
    assert len(atoms_list) == len(energies) == len(forces_list)
    if args.return_magforces and magforces_list:
        assert len(atoms_list) == len(magforces_list)
    if args.compute_stress:
        stresses = np.concatenate(stresses_list, axis=0)
        assert len(atoms_list) == stresses.shape[0]

    if args.compute_bec:
        bec_list = [becs for sublist in bec_list for becs in sublist]
    if len(qs_list) > 0:
        qs_list = [qs for sublist in qs_list for qs in sublist]
    if len(us_list) > 0:
        us_list = [us for sublist in us_list for us in sublist]
    if len(kappas_list) > 0:
        kappas_list = [kappas for sublist in kappas_list for kappas in sublist]
    if len(alphas_list) > 0:
        alphas_list = [alphas for sublist in alphas_list for alphas in sublist]
    if len(quads_list) > 0:
        quads_list = [quads for sublist in quads_list for quads in sublist]

    if args.return_contributions:
        contributions = np.concatenate(contributions_list, axis=0)
        assert len(atoms_list) == contributions.shape[0]

    if args.return_descriptors:
        # no concatenation  - elements of descriptors_list have non-uniform shapes
        assert len(atoms_list) == len(descriptors_list)

    if args.return_node_energies:
        # no concatenation - one array per structure, of that structure's length
        assert len(atoms_list) == len(node_energies_list)

    # Store data in atoms objects
    for i, (atoms, energy, forces) in enumerate(zip(atoms_list, energies, forces_list)):
        atoms.calc = None  # crucial
        atoms.info[args.info_prefix + "energy"] = energy
        atoms.arrays[args.info_prefix + "forces"] = forces

        if args.return_magforces and magforces_list:
            atoms.arrays[args.info_prefix + "magforces"] = magforces_list[i]

        if args.compute_stress:
            atoms.info[args.info_prefix + "stress"] = stresses[i]

        if args.compute_bec:
            atoms.arrays[args.info_prefix + "BEC"] = bec_list[i].reshape(
                bec_list[i].shape[0], -1
            )
        if len(qs_list) > 0:
            atoms.arrays[args.info_prefix + "latent_charges"] = qs_list[i]
        if len(us_list) > 0:
            atoms.arrays[args.info_prefix + "latent_dipoles"] = us_list[i]
        if len(kappas_list) > 0:
            atoms.arrays[args.info_prefix + "latent_kappas"] = kappas_list[i]
        if len(alphas_list) > 0:
            atoms.arrays[args.info_prefix + "latent_alphas"] = alphas_list[i].reshape(
                alphas_list[i].shape[0], -1
            )
        if len(quads_list) > 0:
            atoms.arrays[args.info_prefix + "latent_quads"] = quads_list[i].reshape(
                quads_list[i].shape[0], -1
            )

        if args.return_contributions:
            atoms.info[args.info_prefix + "BO_contributions"] = contributions[i]

        if args.return_descriptors:
            descriptors = descriptors_list[i]
            if args.descriptor_aggregation_method:
                if args.descriptor_aggregation_method == "mean":
                    descriptors = np.mean(descriptors, axis=0)
                elif args.descriptor_aggregation_method == "per_element_mean":
                    descriptors = {
                        element: np.mean(
                            descriptors[atoms.symbols == element], axis=0
                        ).tolist()
                        for element in np.unique(atoms.symbols)
                    }
                atoms.info[args.info_prefix + "descriptors"] = descriptors
            else:  # args.descriptor_aggregation_method is None
                # Save descriptors for each atom (default behavior)
                atoms.arrays[args.info_prefix + "descriptors"] = np.array(descriptors)

        if args.return_node_energies:
            atoms.arrays[args.info_prefix + "node_energies"] = node_energies_list[i]

    # Write atoms to output path
    ase.io.write(args.output, images=atoms_list, format="extxyz")


if __name__ == "__main__":
    main()
