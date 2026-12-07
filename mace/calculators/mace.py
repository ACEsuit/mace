###########################################################################################
# pylint: disable=too-many-lines
# The ASE Calculator for MACE
# Authors: Ilyes Batatia, David Kovacs
# This program is distributed under the MIT License (see MIT.md)
###########################################################################################

import logging

# pylint: disable=wrong-import-position
import os
from glob import glob
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes
from ase.stress import full_3x3_to_voigt_6_stress
from e3nn import o3
from scipy.sparse.linalg import LinearOperator

from mace import data as mace_data
from mace.modules.models import ScaleShiftMACE
from mace.modules.utils import extract_invariant
from mace.tools import torch_geometric, torch_tools, utils
from mace.tools.compile import (
    compile_kwargs,
    configure_autograd_for_compile,
    disable_e3nn_codegen,
    prepare,
    simplify,
)
from mace.tools.default_keys import DefaultKeys
from mace.tools.deprecation import warn
from mace.tools.polar_conversion import validate_pbc_handling
from mace.tools.scripts_utils import extract_model

try:
    from mace.cli.convert_e3nn_cueq import run as run_e3nn_to_cueq

    CUEQQ_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    CUEQQ_AVAILABLE = False
    run_e3nn_to_cueq = None

from mace.cli.convert_e3nn_oeq import run as run_e3nn_to_oeq
from mace.modules.wrapper_ops import OEQ_AVAILABLE

try:
    from mace.cli.convert_e3nn_hybrid import run as run_e3nn_to_hybrid

    HYBRID_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    HYBRID_AVAILABLE = False
    run_e3nn_to_hybrid = None

_EDGE_PAD_MULTIPLE = 64
_EDGE_PAD_HEADROOM = 1.25


def _round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def get_model_dtype(model: torch.nn.Module) -> torch.dtype:
    """Get the dtype of the model"""
    mode_dtype = next(model.parameters()).dtype
    if mode_dtype == torch.float64:
        return "float64"
    if mode_dtype == torch.float32:
        return "float32"
    raise ValueError(f"Unknown dtype {mode_dtype}")


def _uses_scale_shift_forward(model: torch.nn.Module) -> bool:
    """Whether the model runs ScaleShiftMACE.forward rather than an override.

    A scripted module keeps its source class only by name.
    """
    if isinstance(model, torch.jit.ScriptModule):
        return model.original_name == "ScaleShiftMACE"
    return type(model).forward is ScaleShiftMACE.forward


def _info_equal(a: Any, b: Any) -> bool:
    """Equality of `Atoms.info` values, numpy arrays included at any depth.

    `a != b` on two arrays, or on dicts and lists holding them, returns an array
    whose truth value raises, so containers are compared item by item and arrays
    and floats by shape and value, with NaN equal to NaN (an unchanged NaN entry
    is no change).
    """
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_info_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(map(_info_equal, a, b))
    numeric = (np.ndarray, np.generic, float)
    if isinstance(a, numeric) or isinstance(b, numeric):
        a, b = np.asarray(a), np.asarray(b)
        nan_able = a.dtype.kind in "fc" and b.dtype.kind in "fc"
        return a.shape == b.shape and bool(np.array_equal(a, b, equal_nan=nan_able))
    return bool(a == b)


class MACECalculator(Calculator):
    """MACE ASE Calculator
    args:
        model_paths: str, path to model or models if a committee is produced
                to make a committee use a wild card notation like mace_*.model
        device: str, device to run on (cuda or cpu or xpu)
        energy_units_to_eV: float, conversion factor from model energy units to eV
                Applies to node energies and their subtracted atomic references too.
        length_units_to_A: float, conversion factor from model length units to Angstroms
        default_dtype: str, default dtype of model
        energy_accumulation_dtype: "float64" (default) accumulates
            ScaleShiftMACE total energies in float64 and returns the original
            output dtype; None keeps the reductions in the working dtype. On
            MPS, and for models that override ScaleShiftMACE.forward, the
            reductions stay in the working dtype either way.
        charges_key: str, Array field of atoms object where atomic charges are stored
        model_type: str, type of model to load
                    Options: [MACE, PolarMACE, DipoleMACE, DipolePolarizabilityMACE,
                    EnergyDipoleMACE]
        For PolarMACE models, per-atom Fukui functions are returned in
        results["fukui_functions"] with shape (num_atoms, 2)
        pbc_handling: Polar electrostatic mode. "auto" delegates boundary-condition
            dispatch to the model and graph_longrange. Explicit modes
            are realspace, pbc, slab, molecule_in_box, and mixed_periodic.
        compute_stress: bool, whether to compute stress for energy models (default
            True). Set False for fixed-cell MD; stress is then unavailable through
            ASE and cannot be combined with compute_atomic_stresses=True.

    Dipoles are returned in units of Debye
    """

    def __init__(
        self,
        model_paths: Union[list, str, None] = None,
        models: Union[List[torch.nn.Module], torch.nn.Module, None] = None,
        device: str = "cpu",
        energy_units_to_eV: float = 1.0,
        length_units_to_A: float = 1.0,
        default_dtype="",
        charges_key="Qs",
        info_keys=None,
        arrays_keys=None,
        model_type="MACE",
        compile_mode=None,
        fullgraph=True,
        enable_cueq=False,
        enable_oeq=False,
        pad_num_atoms: int = 0,
        pad_num_edges: int = 0,
        compute_bec: bool = False,
        external_field: Union[list, None] = None,
        eps_infty: float = None,
        electric_field_unit: float = 1.0,
        keep_neutral: bool = True,
        pbc_handling: str = "auto",
        compute_stress: bool = True,
        energy_accumulation_dtype: Optional[str] = "float64",
        **kwargs,
    ):
        Calculator.__init__(self, **kwargs)
        if energy_accumulation_dtype not in (None, "float64"):
            raise ValueError("energy_accumulation_dtype must be None or 'float64'")
        self.energy_accumulation_dtype = energy_accumulation_dtype
        self.compute_bec = compute_bec
        self.compute_stress = compute_stress
        if not compute_stress and kwargs.get("compute_atomic_stresses", False):
            raise ValueError("compute_atomic_stresses requires compute_stress=True")
        if external_field is not None:
            external_field = np.asarray(external_field, dtype=np.float64).reshape(
                -1
            )  # (3,) vector
            if external_field.size != 3:
                raise ValueError(
                    "external_field must be a 3-vector [Ex, Ey, Ez]; "
                    f"got {external_field.size} component(s)"
                )
        self.external_field = external_field
        self.eps_infty = eps_infty
        self.electric_field_unit = electric_field_unit
        self.keep_neutral = keep_neutral

        self._enable_cueq = enable_cueq
        self._enable_oeq = enable_oeq
        self._uses_accelerated_backend = enable_cueq or enable_oeq

        if self._uses_accelerated_backend:
            assert model_type in [
                "MACE",
                "PolarMACE",
                "DipolePolarizabilityMACE",
            ], "CuEq/OEq only supports MACE, PolarMACE, and DipolePolarizabilityMACE models"
        if enable_cueq and enable_oeq:
            if not HYBRID_AVAILABLE:
                raise ImportError(
                    "Hybrid cueq+oeq mode requires both cuequivariance and "
                    "openequivariance to be installed"
                )
        elif enable_cueq and not CUEQQ_AVAILABLE:
            raise ImportError(
                "cuequivariance is not installed so CuEq acceleration cannot be used"
            )
        elif enable_oeq and not OEQ_AVAILABLE:
            raise ImportError(
                "openequivariance is not installed so OEq acceleration cannot be used"
            )
        if "model_path" in kwargs:
            deprecation_message = (
                "'model_path' argument is deprecated, please use 'model_paths'"
            )
            if model_paths is None:
                warn("calc.param.model_path")
                model_paths = kwargs["model_path"]
            else:
                raise ValueError(
                    f"both 'model_path' and 'model_paths' given, {deprecation_message} only."
                )

        if (model_paths is None) == (models is None):
            raise ValueError(
                "Exactly one of 'model_paths' or 'models' must be provided"
            )

        self.results = {}
        if info_keys is None:
            info_keys = {
                "total_spin": "spin",
                "total_charge": "charge",
                "external_field": "external_field",
            }
        if arrays_keys is None:
            arrays_keys = {}
        self.info_keys = info_keys
        self.arrays_keys = arrays_keys

        self.model_type = model_type
        self.compute_atomic_stresses = False

        if model_type not in [
            "MACE",
            "DipoleMACE",
            "EnergyDipoleMACE",
            "DipolePolarizabilityMACE",
            "PolarMACE",
        ]:
            raise ValueError(
                f"Give a valid model_type: [MACE, PolarMACE, DipoleMACE, DipolePolarizabilityMACE, EnergyDipoleMACE], {model_type} not supported"
            )

        # A list of this instance's own. `Calculator.implemented_properties` is a
        # class attribute (`[]` on the ASE base), so extending it in place grew
        # the list every calculator ever built shared: the second committee in a
        # process advertised twenty properties, the third thirty, and a
        # DipoleMACE built after a MACE claimed energy and stress it cannot
        # produce. `MagneticMACECalculator` assigns its own list, which is what
        # this now does too.
        self.implemented_properties = []

        if model_type in ["MACE", "EnergyDipoleMACE", "PolarMACE"]:
            self.implemented_properties.extend(
                [
                    "energy",
                    "energies",
                    "free_energy",
                    "node_energy",
                    "forces",
                    "stress",
                ]
            )
            if kwargs.get("compute_atomic_stresses", False):
                self.implemented_properties.extend(["stresses", "virials"])
                self.compute_atomic_stresses = True
        if model_type == "PolarMACE":
            self.implemented_properties.extend(["fukui_functions"])
        if model_type in [
            "EnergyDipoleMACE",
            "DipoleMACE",
            "DipolePolarizabilityMACE",
            "PolarMACE",
        ]:
            self.implemented_properties.extend(["dipole"])
        if model_type == "DipolePolarizabilityMACE":
            self.implemented_properties.extend(
                [
                    "charges",
                    "polarizability",
                    "polarizability_sh",
                ]
            )
        if getattr(self, "compute_bec", False):
            self.implemented_properties.append("bec")

        if model_paths is not None:
            if isinstance(model_paths, str):
                model_paths_glob = glob(model_paths)
                if len(model_paths_glob) == 0:
                    raise ValueError(f"Couldn't find MACE model files: {model_paths}")
                model_paths = model_paths_glob
            elif isinstance(model_paths, Path):
                model_paths = [model_paths]

            if len(model_paths) == 0:
                raise ValueError("No mace file names supplied")
            self.num_models = len(model_paths)
            self.models = [
                torch.load(f=model_path, map_location=device, weights_only=False)
                for model_path in model_paths
            ]
        elif models is not None:
            if not isinstance(models, list):
                models = [models]
            if len(models) == 0:
                raise ValueError("No models supplied")
            self.models = models
            self.num_models = len(models)

        if self.num_models > 1:
            logging.info(f"Running committee mace with {self.num_models} models")

            if model_type in ["MACE", "EnergyDipoleMACE", "PolarMACE"]:
                # All six, because all six are written: `forces_var` and
                # `stress_comm` were produced and never advertised, so a caller
                # consulting `implemented_properties` was told they do not exist.
                self.implemented_properties.extend(
                    [
                        "energy_comm",
                        "energy_var",
                        "forces_comm",
                        "forces_var",
                        "stress_comm",
                        "stress_var",
                    ]
                )
            if model_type in [
                "DipoleMACE",
                "EnergyDipoleMACE",
                "DipolePolarizabilityMACE",
            ]:
                self.implemented_properties.extend(["dipole_var"])

        for model in self.models:
            model.to(device)

        r_maxs = [model.r_max.cpu() for model in self.models]
        r_maxs = np.array(r_maxs)
        if not np.all(r_maxs == r_maxs[0]):
            raise ValueError(f"committee r_max are not all the same {r_maxs.tolist()}")
        self.r_max = float(r_maxs[0])

        self.device = torch_tools.init_device(device)
        self.energy_units_to_eV = energy_units_to_eV
        self.length_units_to_A = length_units_to_A
        self.z_table = utils.AtomicNumberTable(
            [int(z) for z in self.models[0].atomic_numbers]
        )
        self.charges_key = charges_key
        # Only ScaleShiftMACE.forward takes the option. Overridden forwards
        # define their own energy terms and keep their own reductions.
        self.forwards_energy_accumulation = all(
            _uses_scale_shift_forward(model) for model in self.models
        )

        if self.model_type == "PolarMACE":
            self.density_dim = (
                getattr(self.models[0], "atomic_multipoles_max_l", 0) + 1
            ) ** 2

        try:
            self.available_heads: List[str] = self.models[0].heads  # type: ignore
        except AttributeError:
            self.available_heads = ["Default"]
        kwarg_head = kwargs.get("head", None)
        if kwarg_head is not None:
            self.head = kwarg_head
            if isinstance(self.head, str):
                if self.head not in self.available_heads:
                    last_head = self.available_heads[-1]
                    logging.warning(
                        f"Head {self.head} not found in available heads {self.available_heads}, defaulting to the last head: {last_head}"
                    )
                    self.head = last_head
        elif len(self.available_heads) == 1:
            self.head = self.available_heads[0]
        else:
            self.head = [
                head for head in self.available_heads if head.lower() == "default"
            ]
            if len(self.head) == 0:
                raise ValueError(
                    "Head keyword was not provided, and no head in the model is 'default'. "
                    "Please provide a head keyword to specify the head you want to use. "
                    f"Available heads are: {self.available_heads}"
                )
            self.head = self.head[0]

        logging.info(f"Using head {self.head} out of  {self.available_heads}")

        model_dtype = get_model_dtype(self.models[0])
        if default_dtype == "":
            logging.warning(
                f"No dtype selected, switching to {model_dtype} to match model dtype."
            )
            default_dtype = model_dtype
        if model_dtype != default_dtype:
            logging.warning(
                f"Default dtype {default_dtype} does not match model dtype {model_dtype}, converting models to {default_dtype}."
            )
            if default_dtype == "float64":
                self.models = [model.double() for model in self.models]
            elif default_dtype == "float32":
                self.models = [model.float() for model in self.models]
        self.default_dtype = default_dtype

        if enable_cueq and enable_oeq:
            logging.info(
                "Converting models to hybrid cueq+oeq: "
                "cueq for symmetric contractions/linear, oeq for conv TP"
            )
            self.models = [
                run_e3nn_to_hybrid(model, device=device).to(device)
                for model in self.models
            ]
        elif enable_cueq:
            logging.info("Converting models to CuEq for acceleration")
            self.models = [
                run_e3nn_to_cueq(model, device=device).to(device)
                for model in self.models
            ]
        elif enable_oeq:
            logging.info("Converting models to OEq for acceleration")
            self.models = [
                run_e3nn_to_oeq(model, device=device).to(device)
                for model in self.models
            ]

        if self.model_type == "PolarMACE":
            self.set_electrostatic_pbcs(pbc_handling)

        self.use_compile = False
        if compile_mode is not None:
            logging.info(f"Torch compile is enabled with mode: {compile_mode}")
            try:
                dynamo = torch._dynamo
            except AttributeError:
                dynamo = None
            if self._enable_oeq:
                if dynamo is not None:
                    try:
                        configure_autograd_for_compile(allow_autograd=False)
                    except (TypeError, AttributeError):
                        pass
            else:
                if dynamo is not None:
                    configure_autograd_for_compile(allow_autograd=True)
            if self._uses_accelerated_backend:
                with disable_e3nn_codegen():
                    self.models = [simplify(m) for m in self.models]
                self.models = [
                    torch.compile(
                        m, **compile_kwargs(device, compile_mode), fullgraph=False
                    )
                    for m in self.models
                ]
            else:
                self.models = [
                    torch.compile(
                        prepare(extract_model)(model=model, map_location=device),
                        **compile_kwargs(device, compile_mode),
                        fullgraph=fullgraph,
                    )
                    for model in self.models
                ]
            self.use_compile = True

        for model in self.models:
            for param in model.parameters():
                param.requires_grad = False

        if pad_num_atoms <= 0:
            pad_num_atoms = int(os.environ.get("MACE_ASE_PAD_NUM_ATOMS", "0"))
        if pad_num_edges <= 0:
            pad_num_edges = int(os.environ.get("MACE_ASE_PAD_NUM_EDGES", "0"))
        self.pad_num_atoms = max(int(pad_num_atoms), 0)
        self.pad_num_edges = max(int(pad_num_edges), 0)
        self._padding_initialized = self.pad_num_atoms > 0 and self.pad_num_edges > 0
        if not self.compute_stress:
            self.implemented_properties = [
                prop
                for prop in self.implemented_properties
                if prop not in ("stress", "stress_comm", "stress_var")
            ]

    def check_state(self, atoms, tol: float = 1e-15) -> list:
        """
        Check for any system changes since the last calculation.

        Args:
            atoms (ase.Atoms): The atomic structure to check.
            tol (float): Tolerance for detecting changes.

        Returns:
            list: A list of changes detected in the system.
        """

        state = super().check_state(atoms, tol=tol)
        if (not state) and (not _info_equal(self.atoms.info, atoms.info)):
            state.append("info")
        return state

    @staticmethod
    def _slice_real_outputs(
        out: Dict[str, Union[torch.Tensor, None]], num_real_atoms: int
    ) -> Dict[str, Union[torch.Tensor, None]]:
        """Strip padding from model outputs, keeping only real-atom results."""
        graph_level_keys = {
            "energy",
            "stress",
            "virials",
            "dipole",
            "polarizability",
            "polarizability_sh",
            "displacement",
            "contributions",
            # PolarMACE energy terms
            "interaction_energy",
            "electrostatic_energy",
            "electron_energy",
        }
        atom_level_keys = {
            "node_energy",
            "forces",
            "charges",
            "atomic_stresses",
            "atomic_virials",
            "atomic_dipoles",
            "node_feats",
            "fukui_functions",
            "spins",
            "density_coefficients",
            "spin_charge_density",
            # LES outputs are per-atom too. BEC, latent_alphas and
            # latent_kappas are the three that reach self.results; the rest
            # are listed so a future consumer does not inherit padded rows.
            "BEC",
            "latent_alphas",
            "latent_kappas",
            "latent_charges",
            "latent_dipoles",
            "latent_quads",
        }
        sliced: Dict[str, Union[torch.Tensor, None]] = {}
        for key, value in out.items():
            if value is None or not torch.is_tensor(value):
                sliced[key] = value
            elif key in graph_level_keys and value.ndim > 0:
                sliced[key] = value[0]
            elif key in atom_level_keys:
                sliced[key] = value[:num_real_atoms]
            else:
                sliced[key] = value
        return sliced

    def _create_result_tensors(
        self, num_models: int, num_atoms: int, batch, out: dict
    ) -> dict:
        tensor_shapes = {
            "energy": [],
            "node_energy": [num_atoms],
            "forces": [num_atoms, 3],
            "stress": [3, 3],
            "atomic_stresses": [num_atoms, 3, 3],
            "atomic_virials": [num_atoms, 3, 3],
            "dipole": [3],
            "charges": [num_atoms],
            "polarizability": [3, 3],
            "polarizability_sh": [6],
        }
        if self.model_type == "PolarMACE":
            tensor_shapes.update(
                {
                    "interaction_energy": [],
                    "electrostatic_energy": [],
                    "electron_energy": [],
                    "spins": [num_atoms],
                    "density_coefficients": [num_atoms, self.density_dim],
                    "spin_charge_density": [num_atoms, 2, self.density_dim],
                    "fukui_functions": [num_atoms, 2],
                }
            )
        dict_of_tensors = {}
        for key in out:
            if key not in tensor_shapes or out.get(key) is None:
                continue
            shape = [num_models] + tensor_shapes[key]
            dict_of_tensors[key] = torch.zeros(
                *shape,
                device=self.device,
                dtype=out[key].dtype,
            )

        for key in ("latent_alphas", "latent_kappas", "BEC"):
            if out.get(key) is not None:
                dict_of_tensors[key] = torch.zeros(
                    num_models,
                    *out[key].shape,
                    device=self.device,
                    dtype=out[key].dtype,
                )

        node_e0 = None
        if "node_energy" in out:
            node_heads = batch["head"][batch["batch"]][:num_atoms]
            num_atoms_arange = torch.arange(num_atoms)
            node_e0 = (
                self.models[0]
                .atomic_energies_fn(batch["node_attrs"][:num_atoms])[
                    num_atoms_arange, node_heads
                ]
                .detach()
                .cpu()
                .numpy()
            )

        return dict_of_tensors, node_e0

    def _auto_estimate_padding(self, real_num_atoms: int, real_num_edges: int):
        """Set padding targets on first call based on actual graph size."""
        if self._padding_initialized:
            return
        self.pad_num_atoms = real_num_atoms
        self.pad_num_edges = _round_up(
            int(real_num_edges * _EDGE_PAD_HEADROOM), _EDGE_PAD_MULTIPLE
        )
        self._padding_initialized = True
        logging.info(
            "Auto-estimated padding: %d atoms, %d edges (real: %d atoms, %d edges)",
            self.pad_num_atoms,
            self.pad_num_edges,
            real_num_atoms,
            real_num_edges,
        )

    def _atoms_to_batch(self, atoms):
        # arrays_keys maps property name -> atoms.arrays key, not the reverse:
        # config_from_atoms reads atoms.arrays[value] into properties[key].
        self.arrays_keys.update({"charges": self.charges_key})
        keyspec = mace_data.KeySpecification(
            info_keys=self.info_keys, arrays_keys=self.arrays_keys
        )
        with torch_tools.default_dtype(self.default_dtype):
            config = mace_data.config_from_atoms(
                atoms, key_specification=keyspec, head_name=self.head
            )
            real_graph = mace_data.AtomicData.from_config(
                config,
                z_table=self.z_table,
                cutoff=self.r_max,
                heads=self.available_heads,
            )

        real_num_atoms = int(real_graph["node_attrs"].shape[0])
        real_num_edges = int(real_graph["edge_index"].shape[1])

        if self.use_compile and not self._padding_initialized:
            self._auto_estimate_padding(real_num_atoms, real_num_edges)

        if real_num_edges > self.pad_num_edges and self._padding_initialized:
            old = self.pad_num_edges
            self.pad_num_edges = _round_up(
                int(real_num_edges * _EDGE_PAD_HEADROOM), _EDGE_PAD_MULTIPLE
            )
            logging.warning(
                "Edge count %d exceeded pad budget %d -- bumping to %d "
                "(will trigger one recompile)",
                real_num_edges,
                old,
                self.pad_num_edges,
            )

        target_num_atoms = max(real_num_atoms, self.pad_num_atoms)
        target_num_edges = max(real_num_edges, self.pad_num_edges)
        pad_atoms = target_num_atoms - real_num_atoms
        pad_edges = target_num_edges - real_num_edges

        data_list = [real_graph]
        if pad_atoms > 0 or pad_edges > 0:
            from mace.data.padding_tools import build_fake_padding_graph

            if pad_edges > 0 >= pad_atoms:
                pad_atoms = 1
            data_list.append(
                build_fake_padding_graph(
                    real_graph,
                    num_atoms=pad_atoms,
                    num_edges=pad_edges,
                    r_max=self.r_max,
                )
            )

        batch = torch_geometric.Batch.from_data_list(data_list).to(self.device)
        return batch

    def _model_inputs(self, model, batch) -> Dict[str, Any]:
        """``batch`` as every entry point hands it to ``model``: a clone with its
        floating tensors in the model's dtype, so a committee can mix precisions,
        and the calculator's external_field, if set, in place of atoms.info's,
        one row per graph as atoms.info's arrives."""
        batch = batch.clone()
        if self.use_compile:
            batch["node_attrs"].requires_grad_(True)
            batch["positions"].requires_grad_(True)
        model_dtype = next(model.parameters()).dtype
        data = {
            key: (
                value.to(model_dtype)
                if torch.is_tensor(value) and torch.is_floating_point(value)
                else value
            )
            for key, value in batch.to_dict().items()
        }
        if self.external_field is not None:
            field = data["external_field"]
            data["external_field"] = field.new_tensor(self.external_field).expand_as(
                field
            )
        return data

    def set_electrostatic_pbcs(self, pbc_handling: str) -> None:
        """Set every Polar model's evaluator and invalidate cached ASE results.

        ``auto`` delegates dispatch to the model and graph_longrange.
        ``pbc`` also permits deliberately uncorrected periodic approximations.
        """
        validate_pbc_handling(pbc_handling)
        for model in self.models:
            model.set_electrostatic_pbcs(pbc_handling)
        self.pbc_handling = pbc_handling
        self.reset()

    def _validate_electrostatic_pbcs(self, atoms) -> None:
        """Check compatibility of geometry and pbc_handling. For pbc_handling in
        [realspace, slab, molecule_in_box], checks that atoms.pbc is as expected."""
        flags = tuple(bool(flag) for flag in atoms.pbc)
        supported_flags = (
            (False, False, False),
            (True, True, True),
            (True, True, False),
        )
        mode = self.pbc_handling
        expected = {
            "realspace": (False, False, False),
            "molecule_in_box": (False, False, False),
            "slab": (True, True, False),
        }
        if mode in expected and flags != expected[mode]:
            raise ValueError(f"pbc_handling={mode!r} is incompatible with PBC {flags}")
        if mode in ("auto", "mixed_periodic") and flags not in supported_flags:
            raise ValueError(
                f"Unsupported Polar periodicity {flags}, you can force a"
                + " periodic electrostatics calculation using pbc_handling=pbc"
            )

    # pylint: disable=dangerous-default-value
    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        """
        Calculate properties.
        :param atoms: ase.Atoms object
        :param properties: [str], properties to be computed, used by ASE internally
        :param system_changes: [str], system changes since last calculation, used by ASE internally
        :return:
        """
        Calculator.calculate(self, atoms)

        if self.model_type == "PolarMACE":
            self._validate_electrostatic_pbcs(self.atoms)

        batch_base = self._atoms_to_batch(atoms)
        num_real_atoms = len(atoms)
        is_padded = self.pad_num_atoms > 0 or self.pad_num_edges > 0

        compute_stress = self.compute_stress and self.model_type in [
            "MACE",
            "EnergyDipoleMACE",
            "PolarMACE",
        ]
        # For oeq/hybrid + compile: create displacement outside the compiled
        # graph so autograd.grad (which runs as a graph break) can
        # differentiate energy w.r.t. displacement for stress.
        oeq_compile = self.use_compile and self._enable_oeq

        ret_tensors = None
        node_e0 = None
        for i, model in enumerate(self.models):
            batch_dict = self._model_inputs(model, batch_base)

            if oeq_compile and compute_stress:
                positions = batch_dict["positions"]
                num_graphs = int(batch_dict["ptr"].numel() - 1)
                displacement = torch.zeros(
                    (num_graphs, 3, 3),
                    dtype=positions.dtype,
                    device=positions.device,
                )
                displacement = displacement + positions.sum() * 0.0
                batch_dict["displacement"] = displacement

            model_kwargs: Dict[str, Any] = {
                "compute_stress": compute_stress,
                "training": self.use_compile and not oeq_compile,
                "compute_edge_forces": self.compute_atomic_stresses,
                "compute_atomic_stresses": self.compute_atomic_stresses,
            }
            if getattr(self, "compute_bec", False):
                model_kwargs["compute_bec"] = True
            if self.forwards_energy_accumulation:
                model_kwargs["energy_accumulation_dtype"] = (
                    self.energy_accumulation_dtype
                )

            # Scoped here too, not only around batch construction: extensions
            # create tensors mid-forward without a dtype (les does, for its
            # 3x3 identities) and would follow the process-wide default. The
            # mismatch then only surfaces in the backward, from a linalg op.
            with torch_tools.default_dtype(self.default_dtype):
                out = model(batch_dict, **model_kwargs)
            if is_padded:
                out = self._slice_real_outputs(out, num_real_atoms)
            if i == 0:
                ret_tensors, node_e0 = self._create_result_tensors(
                    self.num_models, num_real_atoms, batch_dict, out
                )
            for key, val in ret_tensors.items():
                if out.get(key) is not None:
                    val[i] = out[key].detach()

        # covert from ret_tensors to calculator results dict
        self.results = {}
        scalar_tensors = set(["energy"])
        results_store_ensemble = set(["energy", "forces", "stress", "dipole"])
        results_map = [
            ("energy", "energy", self.energy_units_to_eV),
            ("node_energy", "node_energy", self.energy_units_to_eV),
            ("forces", "forces", self.energy_units_to_eV / self.length_units_to_A),
            ("stress", "stress", self.energy_units_to_eV / self.length_units_to_A**3),
            (
                "stresses",
                "atomic_stresses",
                self.energy_units_to_eV / self.length_units_to_A**3,
            ),
            ("virials", "atomic_virials", self.energy_units_to_eV),
            ("dipole", "dipole", 1.0),
            ("charges", "charges", 1.0),
            ("polarizability", "polarizability", 1.0),
            ("polarizability_sh", "polarizability_sh", 1.0),
        ]
        if self.model_type == "PolarMACE":
            results_map.extend(
                [
                    (
                        "interaction_energy",
                        "interaction_energy",
                        self.energy_units_to_eV,
                    ),
                    (
                        "electrostatic_energy",
                        "electrostatic_energy",
                        self.energy_units_to_eV,
                    ),
                    ("electron_energy", "electron_energy", self.energy_units_to_eV),
                    ("spins", "spins", 1.0),
                    ("density_coefficients", "density_coefficients", 1.0),
                    ("spin_charge_density", "spin_charge_density", 1.0),
                    ("fukui_functions", "fukui_functions", 1.0),
                ]
            )
        for results_key, ret_key, unit_conv in results_map:
            if ret_tensors.get(ret_key) is not None:
                data = torch.mean(ret_tensors[ret_key], dim=0).cpu()
                if ret_key in scalar_tensors:
                    data = data.item()
                else:
                    data = data.numpy()
                self.results[results_key] = data * unit_conv

                if self.num_models > 1 and results_key in results_store_ensemble:
                    ensemble = ret_tensors[results_key]
                    # Scale a copy. `.numpy()` shares storage with a cpu tensor,
                    # so multiplying in place rescaled `ensemble` itself, and the
                    # variance below was then taken over already-converted values.
                    self.results[results_key + "_comm"] = (
                        ensemble.cpu().numpy() * unit_conv
                    )

                    spread = torch.var(ensemble, dim=0, unbiased=False).cpu()
                    if ret_key in scalar_tensors:
                        spread = spread.item()
                    else:
                        spread = spread.numpy()
                    # A variance carries the square of whatever scales the values.
                    # With the aliasing above it came out at unit_conv**3, so an
                    # ensemble spread was wrong by that factor for any caller who
                    # set a unit conversion -- silently, since the default is 1.
                    self.results[results_key + "_var"] = spread * unit_conv**2

        # special cases
        if self.results.get("energy") is not None:
            self.results["free_energy"] = self.results["energy"]
        if self.results.get("node_energy") is not None:
            self.results["energies"] = self.results["node_energy"].copy()
            self.results["node_energy"] -= node_e0 * self.energy_units_to_eV
        if self.results.get("stress") is not None:
            self.results["stress"] = full_3x3_to_voigt_6_stress(self.results["stress"])
        # The committee's stresses go with it. Leaving them 3x3 while `stress` is
        # Voigt-6 meant a caller could not index a mean and its own spread the
        # same way, and `MagneticMACECalculator` already converts its
        # `stress_var`, so one key name carried two shapes depending on which
        # calculator produced it. The helper broadcasts, so the committee axis of
        # `stress_comm` survives: (n_models, 3, 3) becomes (n_models, 6).
        # Written out rather than looped, because the golden surface scan follows
        # literal keys: `self.results[key]` with a loop variable is a write it
        # cannot attribute, and it refuses to let one pass unexplained.
        if self.results.get("stress_comm") is not None:
            self.results["stress_comm"] = full_3x3_to_voigt_6_stress(
                self.results["stress_comm"]
            )
        if self.results.get("stress_var") is not None:
            self.results["stress_var"] = full_3x3_to_voigt_6_stress(
                self.results["stress_var"]
            )
        if self.results.get("stresses") is not None:
            self.results["stresses"] = np.asarray(
                [
                    full_3x3_to_voigt_6_stress(stress)
                    for stress in self.results["stresses"]
                ]
            )
        if "latent_alphas" in ret_tensors:
            self.results["LES_alphas"] = (
                torch.mean(ret_tensors["latent_alphas"], dim=0).cpu().numpy()
            )
        if "latent_kappas" in ret_tensors:
            self.results["LES_kappas"] = (
                torch.mean(ret_tensors["latent_kappas"], dim=0).cpu().numpy()
            )
        if getattr(self, "compute_bec", False) and "BEC" in ret_tensors:
            self.results["bec"] = torch.mean(ret_tensors["BEC"], dim=0).cpu().numpy()
        if (
            self.external_field is not None
            and getattr(self, "compute_bec", False)
            and "bec" in self.results
        ):
            bec_output = self.results["bec"]  # [N_atoms, 2, 3, 3] or [N_atoms, 3, 3]
            if bec_output.ndim == 4:
                bec_output = np.sum(bec_output, axis=1)
            if getattr(self, "keep_neutral", False):
                # Not in place: on the 3-D path bec_output still aliases
                # self.results["bec"], so -= would neutralise the stored BEC
                # as a side effect. The 4-D path escapes only because np.sum
                # copies, which made the same flag behave differently per
                # BEC layout.
                bec_output = bec_output - np.mean(bec_output, axis=0)
            alphas = self.results.get("LES_alphas", None)
            if getattr(self, "eps_infty", None) is not None and alphas is not None:
                epsilon_0 = 5.52635e-3
                volume = atoms.get_volume()
                alpha_squeezed = np.squeeze(alphas)
                if alpha_squeezed.ndim == 1:
                    chi = alpha_squeezed.sum() / volume / epsilon_0
                elif alpha_squeezed.ndim == 3 and alpha_squeezed.shape[1:] == (3, 3):
                    chi = np.einsum("icc->", alpha_squeezed) / 3.0 / volume / epsilon_0
                elif alpha_squeezed.ndim == 2 and alpha_squeezed.shape[-1] == 9:
                    chi = (
                        np.einsum("icc->", alpha_squeezed.reshape(-1, 3, 3))
                        / 3.0
                        / volume
                        / epsilon_0
                    )
                else:
                    chi = 0.0
                epsilon_r = self.eps_infty / (1.0 + chi)
            else:
                epsilon_r = (
                    getattr(self, "eps_infty", 1.0)
                    if getattr(self, "eps_infty", None) is not None
                    else 1.0
                )
            e_ext_arr = np.array(self.external_field, dtype=np.float64)
            scaled_e_field = e_ext_arr * (epsilon_r**0.5)
            electric_field_unit = getattr(self, "electric_field_unit", 1.0)
            forces_bec = (  # bec_output: [N, i, j] = dP_i/dr_j
                np.einsum(
                    "nij,i->nj", bec_output, scaled_e_field
                )  # F_nj = sum_i Z*_nij E_i
                * electric_field_unit
            )
            self.results["forces"] += forces_bec

    def get_dielectric_derivatives(self, atoms=None):
        if atoms is None and self.atoms is None:
            raise ValueError("atoms not set")
        if atoms is None:
            atoms = self.atoms
        if self.model_type not in ["DipoleMACE", "DipolePolarizabilityMACE"]:
            raise NotImplementedError(
                "Only implemented for DipoleMACE or DipolePolarizabilityMACE models"
            )
        batch = self._atoms_to_batch(atoms)
        num_atoms = len(atoms)
        with torch_tools.default_dtype(self.default_dtype):
            outputs = [
                model(
                    self._model_inputs(model, batch),
                    compute_dielectric_derivatives=True,
                    training=self.use_compile,
                )
                for model in self.models
            ]
        # [component, atom, direction], without the atoms of a padding graph
        dipole_derivatives = [
            output["dmu_dr"][:, :num_atoms].detach().cpu().numpy() for output in outputs
        ]
        if self.models[0].use_polarizability:
            polarizability_derivatives = [
                output["dalpha_dr"][:, :num_atoms].detach().cpu().numpy()
                for output in outputs
            ]
            if self.num_models == 1:
                dipole_derivatives = dipole_derivatives[0]
                polarizability_derivatives = polarizability_derivatives[0]
            return dipole_derivatives, polarizability_derivatives
        if self.num_models == 1:
            return dipole_derivatives[0]
        return dipole_derivatives

    def get_hessian(self, atoms=None):
        if atoms is None and self.atoms is None:
            raise ValueError("atoms not set")
        if atoms is None:
            atoms = self.atoms
        if self.model_type not in ["MACE", "PolarMACE"]:
            raise NotImplementedError("Only implemented for MACE/PolarMACE models")
        if self.compute_bec and self.external_field is not None:
            raise NotImplementedError(
                "The Born effective charge force correction under an external "
                "field is not an energy gradient, so it has no Hessian"
            )
        batch = self._atoms_to_batch(atoms)
        num_atoms = len(atoms)
        num_nodes = batch["positions"].shape[0]
        with torch_tools.default_dtype(self.default_dtype):
            hessians = [
                model(
                    self._model_inputs(model, batch),
                    compute_hessian=True,
                    compute_stress=False,
                    training=self.use_compile,
                )["hessian"]
                for model in self.models
            ]
        unit_conv = self.energy_units_to_eV / self.length_units_to_A**2
        # (3 N, N, 3) over the real atoms, without the rows and columns of a
        # padding graph
        hessians = [
            hessian.reshape(num_nodes, 3, num_nodes, 3)[:num_atoms, :, :num_atoms]
            .reshape(3 * num_atoms, num_atoms, 3)
            .detach()
            .cpu()
            .numpy()
            * unit_conv
            for hessian in hessians
        ]
        if self.num_models == 1:
            return hessians[0]
        return hessians

    def get_hessian_operator(self, atoms=None) -> LinearOperator:
        """The energy Hessian H of ``atoms`` as a matrix-free scipy LinearOperator.

        Same units and conventions as ``get_hessian`` (eV/A^2, constraints
        ignored), averaged over a committee, without forming the 3N x 3N matrix:
        each product is a single backward pass. For the lowest curvatures, use
        ``scipy.sparse.linalg.eigsh(operator, k=6, which="SA")``. Displacing the
        atoms by ``dx`` changes the forces by ``-(H @ dx)`` to first order.

        The operator holds the force graph of the geometry ``atoms`` had at this
        call until it is garbage collected, and ignores later changes to ``atoms``.
        """
        if atoms is None and self.atoms is None:
            raise ValueError("atoms not set")
        if atoms is None:
            atoms = self.atoms
        if self.model_type != "MACE" or self.use_compile:
            raise NotImplementedError("Only implemented for uncompiled MACE models")
        if self.compute_bec and self.external_field is not None:
            raise NotImplementedError(
                "The Born effective charge force correction under an external "
                "field is not an energy gradient, so it has no Hessian"
            )
        num_atoms = len(atoms)
        # Also enables grad, so callers in inference or no_grad mode get a graph
        with torch.inference_mode(False):
            batch = self._atoms_to_batch(atoms)
            positions = batch["positions"].requires_grad_(True)
            forces = 0
            for model in self.models:
                data = self._model_inputs(model, batch)
                with torch_tools.default_dtype(self.default_dtype):
                    out = model(data, training=True, compute_stress=False)
                forces = forces + out["forces"][:num_atoms]
        unit_conv = (
            self.energy_units_to_eV / self.length_units_to_A**2 / self.num_models
        )
        dtype = np.dtype(self.default_dtype)

        def matvec(vector):
            if np.iscomplexobj(vector):  # torch.as_tensor drops imaginary parts
                return matvec(vector.real) + 1j * matvec(vector.imag)
            direction = torch.as_tensor(
                np.ascontiguousarray(vector),
                dtype=positions.dtype,
                device=positions.device,
            ).reshape(num_atoms, 3)
            (gradient,) = torch.autograd.grad(
                forces, positions, direction, retain_graph=True
            )
            return -unit_conv * gradient[:num_atoms].cpu().numpy().ravel()

        return LinearOperator(
            (3 * num_atoms, 3 * num_atoms), matvec=matvec, rmatvec=matvec, dtype=dtype
        )

    def get_polarizability(self, atoms=None, method: str = "dipole"):
        """Polarizability tensor alpha_ij = d(dipole_i)/d(field_j), shape (3, 3),
        evaluated at the field calculate() uses: the calculator's external_field
        if set, else atoms.info["external_field"] (zero if unset).

        :param method: "dipole" (default) differentiates the model's dipole
            readout once with respect to the field. "energy" differentiates the
            energy twice (the model forward also returns the intermediate
            d(energy)/d(field) as "dipole_from_energy"). PolarMACE is not
            variational, so the two methods do not agree in general.

        Only defined for non-periodic structures: the total dipole is not well
        defined under periodic boundary conditions, so any periodic direction
        raises a ValueError.
        """
        if atoms is None and self.atoms is None:
            raise ValueError("atoms not set")
        if atoms is None:
            atoms = self.atoms
        if self.model_type != "PolarMACE":
            raise NotImplementedError("Only implemented for PolarMACE models")
        self._validate_electrostatic_pbcs(atoms)
        if any(atoms.pbc):
            raise ValueError(
                "get_polarizability requires a non-periodic structure: the total "
                "dipole is not well defined under periodic boundary conditions "
                f"(got pbc={tuple(bool(flag) for flag in atoms.pbc)})"
            )
        batch = self._atoms_to_batch(atoms)
        with torch_tools.default_dtype(self.default_dtype):
            outputs = [
                model(
                    self._model_inputs(model, batch),
                    compute_polarizability=True,
                    polarizability_method=method,
                    compute_force=False,
                    compute_stress=False,
                    training=self.use_compile,
                )
                for model in self.models
            ]
        # [0]: the real graph; a padding graph, if any, comes after it.
        polarizabilities = [
            out["polarizability"].detach().cpu().numpy()[0] for out in outputs
        ]
        if self.num_models == 1:
            return polarizabilities[0]
        return polarizabilities

    def get_descriptors(self, atoms=None, invariants_only=True, num_layers=-1):
        """Extracts the descriptors from MACE model.
        :param atoms: ase.Atoms object
        :param invariants_only: bool, if True only the invariant descriptors are returned
        :param num_layers: int, number of layers to extract descriptors from, if -1 all layers are used
        :return: np.ndarray (num_atoms, num_interactions, invariant_features) of invariant descriptors if num_models is 1 or list[np.ndarray] otherwise
        """
        if atoms is None and self.atoms is None:
            raise ValueError("atoms not set")
        if atoms is None:
            atoms = self.atoms
        if self.model_type != "MACE":
            raise NotImplementedError("Only implemented for MACE models")
        num_interactions = int(self.models[0].num_interactions)
        if num_layers == -1:
            num_layers = num_interactions
        batch = self._atoms_to_batch(atoms)
        with torch_tools.default_dtype(self.default_dtype):
            descriptors = [
                model(self._model_inputs(model, batch))["node_feats"][: len(atoms)]
                for model in self.models
            ]

        irreps_out = o3.Irreps(str(self.models[0].products[0].linear.irreps_out))
        l_max = irreps_out.lmax
        num_invariant_features = irreps_out.dim // (l_max + 1) ** 2
        per_layer_features = [irreps_out.dim for _ in range(num_interactions)]
        per_layer_features[-1] = (
            num_invariant_features  # Equivariant features not created for the last layer
        )

        if invariants_only:
            descriptors = [
                extract_invariant(
                    descriptor,
                    num_layers=num_layers,
                    num_features=num_invariant_features,
                    l_max=l_max,
                )
                for descriptor in descriptors
            ]
        to_keep = np.sum(per_layer_features[:num_layers])
        descriptors = [
            descriptor[:, :to_keep].detach().cpu().numpy() for descriptor in descriptors
        ]

        if self.num_models == 1:
            return descriptors[0]
        return descriptors


class MagneticMACECalculator(Calculator):
    """MACE ASE Calculator
    args:
        model_paths: str, path to model or models if a committee is produced
                to make a committee use a wild card notation like mace_*.model
        device: str, device to run on (cuda or cpu)
        energy_units_to_eV: float, conversion factor from model energy units to eV
        length_units_to_A: float, conversion factor from model length units to Angstroms
        default_dtype: str, default dtype of model
        charges_key: str, Array field of atoms object where atomic charges are stored
        model_type: str, type of model to load
                    Options: [MACE, DipoleMACE, EnergyDipoleMACE]

    Dipoles are returned in units of Debye
    """

    def __init__(
        self,
        model_paths: Union[list, str, None] = None,
        models: Union[List[torch.nn.Module], torch.nn.Module, None] = None,
        device: str = "cpu",
        energy_units_to_eV: float = 1.0,
        length_units_to_A: float = 1.0,
        default_dtype="",
        charges_key="Qs",
        magmom_key=DefaultKeys.MAGMOM.value,
        info_keys=None,
        arrays_keys=None,
        model_type="MACE",
        compile_mode=None,
        fullgraph=True,
        enable_cueq=False,
        enable_oeq=False,
        **kwargs,
    ):
        Calculator.__init__(self, **kwargs)
        if enable_cueq:
            assert model_type == "MACE", "CuEq only supports MACE models"
            compile_mode = None
        if enable_cueq and enable_oeq:
            raise ValueError(
                "MagneticMACECalculator has no hybrid cueq+oeq path, "
                "enable only one of them"
            )
        # Without this the converter is None and the call below is a
        # TypeError on a NoneType instead of naming what is missing.
        for requested, available, lib in (
            (enable_cueq, CUEQQ_AVAILABLE, "cuequivariance"),
            (enable_oeq, OEQ_AVAILABLE, "openequivariance"),
        ):
            if requested and not available:
                raise ImportError(f"{lib} is not installed, cannot accelerate")
        if "model_path" in kwargs:
            deprecation_message = (
                "'model_path' argument is deprecated, please use 'model_paths'"
            )
            if model_paths is None:
                warn("calc.param.model_path")
                model_paths = kwargs["model_path"]
            else:
                raise ValueError(
                    f"both 'model_path' and 'model_paths' given, {deprecation_message} only."
                )

        if (model_paths is None) == (models is None):
            raise ValueError(
                "Exactly one of 'model_paths' or 'models' must be provided"
            )

        self.results = {}
        if info_keys is None:
            info_keys = {"total_spin": "spin", "total_charge": "charge"}
        if arrays_keys is None:
            arrays_keys = {}
        self.info_keys = info_keys
        self.arrays_keys = arrays_keys

        self.model_type = model_type

        if model_type == "MACE":
            self.implemented_properties = [
                "energy",
                "free_energy",
                "node_energy",
                "forces",
                "stress",
            ]
        elif model_type == "DipoleMACE":
            self.implemented_properties = ["dipole"]
        elif model_type == "EnergyDipoleMACE":
            self.implemented_properties = [
                "energy",
                "free_energy",
                "node_energy",
                "forces",
                "stress",
                "dipole",
            ]
        else:
            raise ValueError(
                f"Give a valid model_type: [MACE, DipoleMACE, EnergyDipoleMACE], {model_type} not supported"
            )

        if model_paths is not None:
            if isinstance(model_paths, str):
                # Find all models that satisfy the wildcard (e.g. mace_model_*.pt)
                model_paths_glob = glob(model_paths)

                if len(model_paths_glob) == 0:
                    raise ValueError(f"Couldn't find MACE model files: {model_paths}")

                model_paths = model_paths_glob
            elif isinstance(model_paths, Path):
                model_paths = [model_paths]

            if len(model_paths) == 0:
                raise ValueError("No mace file names supplied")
            self.num_models = len(model_paths)

            # No conversion here: it happens once further down, after the
            # dtype change and for the `models=` branch too. Doing it twice
            # fed a converted model to a converter expecting e3nn layout.
            self.models = [
                torch.load(f=model_path, map_location=device, weights_only=False)
                for model_path in model_paths
            ]

        elif models is not None:
            if not isinstance(models, list):
                models = [models]

            if len(models) == 0:
                raise ValueError("No models supplied")

            self.models = models
            self.num_models = len(models)

        if self.num_models > 1:
            logging.info(f"Running committee mace with {self.num_models} models")

            if model_type in ["MACE", "EnergyDipoleMACE"]:
                self.implemented_properties.extend(
                    ["energies", "energy_var", "forces_comm", "stress_var"]
                )
            elif model_type == "DipoleMACE":
                self.implemented_properties.extend(["dipole_var"])

        if compile_mode is not None:
            logging.info(f"Torch compile is enabled with mode: {compile_mode}")
            self.models = [
                torch.compile(
                    prepare(extract_model)(model=model, map_location=device),
                    **compile_kwargs(device, compile_mode),
                    fullgraph=fullgraph,
                )
                for model in self.models
            ]
            self.use_compile = True
        else:
            self.use_compile = False

        # Ensure all models are on the same device
        for model in self.models:
            model.to(device)

        r_maxs = [
            getattr(model, "magmom_mace", model).r_max.cpu() for model in self.models
        ]
        r_maxs = np.array(r_maxs)
        if not np.all(r_maxs == r_maxs[0]):
            raise ValueError(f"committee r_max are not all the same {r_maxs.tolist()}")
        self.r_max = float(r_maxs[0])

        self.device = torch_tools.init_device(device)
        self.energy_units_to_eV = energy_units_to_eV
        self.length_units_to_A = length_units_to_A
        self.z_table = utils.AtomicNumberTable(
            [
                int(z)
                for z in getattr(
                    self.models[0], "magmom_mace", self.models[0]
                ).atomic_numbers
            ]
        )
        self.charges_key = charges_key
        self.magmom_key = magmom_key

        try:
            self.available_heads = getattr(
                self.models[0], "magmom_mace", self.models[0]
            ).heads
        except AttributeError:
            self.available_heads = ["Default"]

        kwarg_head = kwargs.get("head", None)
        if kwarg_head is not None:
            self.head = kwarg_head
            if isinstance(self.head, str):
                if self.head not in self.available_heads:
                    last_head = self.available_heads[-1]
                    logging.warning(
                        f"Head {self.head} not found in available heads {self.available_heads}, defaulting to the last head: {last_head}"
                    )
                    self.head = last_head
        elif len(self.available_heads) == 1:
            self.head = self.available_heads[0]
        else:
            self.head = [
                head for head in self.available_heads if head.lower() == "default"
            ]
            if len(self.head) == 0:
                raise ValueError(
                    "Head keyword was not provided, and no head in the model is 'default'. "
                    "Please provide a head keyword to specify the head you want to use. "
                    f"Available heads are: {self.available_heads}"
                )
            self.head = self.head[0]

        logging.info(f"Using head {self.head} out of  {self.available_heads}")

        model_dtype = get_model_dtype(self.models[0])
        if default_dtype == "":
            logging.warning(
                f"No dtype selected, switching to {model_dtype} to match model dtype."
            )
            default_dtype = model_dtype
        if model_dtype != default_dtype:
            logging.warning(
                f"Default dtype {default_dtype} does not match model dtype {model_dtype}, converting models to {default_dtype}."
            )
            if default_dtype == "float64":
                self.models = [model.double() for model in self.models]
            elif default_dtype == "float32":
                self.models = [model.float() for model in self.models]
        # Recorded, not applied process-wide. Setting the global dtype here
        # would reach every other calculator in the session, and would still
        # leave this one running at whatever dtype happened to be current by
        # the time it is called. It is scoped around batch construction and
        # the forward instead, as MACECalculator does.
        self.default_dtype = default_dtype
        if enable_cueq:
            logging.info("Converting models to CuEq for acceleration")
            self.models = [
                run_e3nn_to_cueq(model, device=device).to(device)
                for model in self.models
            ]
        elif enable_oeq:
            logging.info("Converting models to OEq for acceleration")
            self.models = [
                run_e3nn_to_oeq(model, device=device).to(device)
                for model in self.models
            ]
        for model in self.models:
            for param in model.parameters():
                param.requires_grad = False

    def check_state(self, atoms, tol: float = 1e-15) -> list:
        """
        Check for any system changes since the last calculation.

        Args:
            atoms (ase.Atoms): The atomic structure to check.
            tol (float): Tolerance for detecting changes.

        Returns:
            list: A list of changes detected in the system.
        """

        def _magmoms_equal(a, b) -> bool:
            if a is None or b is None:
                return a is None and b is None
            a, b = np.asarray(a), np.asarray(b)
            return a.shape == b.shape and bool(np.allclose(a, b, atol=tol, rtol=0.0))

        state = super().check_state(atoms, tol=tol)
        if (not state) and (not _info_equal(self.atoms.info, atoms.info)):
            state.append("info")
        # Magmoms are a primary input here, but they live under magmom_key
        # (REF_magmom by default), which is not one of ASE's all_changes. Left
        # unchecked, editing them in place returns the cached energy.
        if (not state) and (
            not _magmoms_equal(
                self.atoms.arrays.get(self.magmom_key),
                atoms.arrays.get(self.magmom_key),
            )
        ):
            state.append(self.magmom_key)
        return state

    def _create_result_tensors(
        self, model_type: str, num_models: int, num_atoms: int
    ) -> dict:
        """
        Create tensors to store the results of the committee
        :param model_type: str, type of model to load
            Options: [MACE, DipoleMACE, EnergyDipoleMACE]
        :param num_models: int, number of models in the committee
        :return: tuple of torch tensors
        """
        dict_of_tensors = {}
        if model_type in ["MACE", "EnergyDipoleMACE"]:
            energies = torch.zeros(num_models, device=self.device)
            node_energy = torch.zeros(num_models, num_atoms, device=self.device)
            forces = torch.zeros(num_models, num_atoms, 3, device=self.device)
            stress = torch.zeros(num_models, 3, 3, device=self.device)
            dict_of_tensors.update(
                {
                    "energies": energies,
                    "node_energy": node_energy,
                    "forces": forces,
                    "stress": stress,
                }
            )
        if model_type in ["EnergyDipoleMACE", "DipoleMACE"]:
            dipole = torch.zeros(num_models, 3, device=self.device)
            dict_of_tensors.update({"dipole": dipole})
        return dict_of_tensors

    def _atoms_to_batch(self, atoms):
        self.arrays_keys.update(
            {
                "charges": self.charges_key,
                "magmom": self.magmom_key,
            }
        )
        keyspec = mace_data.KeySpecification(
            info_keys=self.info_keys, arrays_keys=self.arrays_keys
        )
        # The scope has to cover AtomicData.from_config too, not just the
        # config: that is where the tensors are built, and it reads the
        # process-wide default dtype for every one of them.
        with torch_tools.default_dtype(self.default_dtype):
            config = mace_data.config_from_atoms(
                atoms, key_specification=keyspec, head_name=self.head
            )
            data_loader = torch_geometric.dataloader.DataLoader(
                dataset=[
                    mace_data.AtomicData.from_config(
                        config,
                        z_table=self.z_table,
                        cutoff=self.r_max,
                        heads=self.available_heads,
                    )
                ],
                batch_size=1,
                shuffle=False,
                drop_last=False,
            )
            batch = next(iter(data_loader)).to(self.device)
        return batch

    def _clone_batch(self, batch):
        batch_clone = batch.clone()
        if self.use_compile:
            batch_clone["node_attrs"].requires_grad_(True)
            batch_clone["positions"].requires_grad_(True)
        return batch_clone

    # pylint: disable=dangerous-default-value
    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        """
        Calculate properties.
        :param atoms: ase.Atoms object
        :param properties: [str], properties to be computed, used by ASE internally
        :param system_changes: [str], system changes since last calculation, used by ASE internally
        :return:
        """
        # call to base-class to set atoms attribute
        Calculator.calculate(self, atoms)

        batch_base = self._atoms_to_batch(atoms)
        if self.model_type in ["MACE", "EnergyDipoleMACE"]:
            batch = self._clone_batch(batch_base)
            node_heads = batch["head"][batch["batch"]]
            num_atoms_arange = torch.arange(batch["positions"].shape[0])
            node_e0 = getattr(
                self.models[0], "magmom_mace", self.models[0]
            ).atomic_energies_fn(batch["node_attrs"])[num_atoms_arange, node_heads]
            compute_stress = not self.use_compile
        else:
            compute_stress = False

        ret_tensors = self._create_result_tensors(
            self.model_type, self.num_models, len(atoms)
        )
        stress_available = False
        for i, model in enumerate(self.models):
            batch = self._clone_batch(batch_base)
            # Scoped for the same reason as MACECalculator: extensions build
            # tensors mid-forward without an explicit dtype, and would follow
            # the process-wide default instead of the model's.
            with torch_tools.default_dtype(self.default_dtype):
                out = model(
                    batch.to_dict(),
                    compute_stress=compute_stress,
                    training=self.use_compile,
                )
            if self.model_type in ["MACE", "EnergyDipoleMACE"]:
                ret_tensors["energies"][i] = out["energy"].detach()
                ret_tensors["node_energy"][i] = (out["node_energy"] - node_e0).detach()
                ret_tensors["forces"][i] = out["forces"].detach()
                if out["stress"] is not None:
                    ret_tensors["stress"][i] = out["stress"].detach()
                if i == 0:
                    stress_available = out["stress"] is not None
            if self.model_type in ["DipoleMACE", "EnergyDipoleMACE"]:
                ret_tensors["dipole"][i] = out["dipole"].detach()
            if "equilibrated_magmom" in out.keys():
                assert len(self.models) == 1, "magnetic mace committee not supported"
                ret_tensors["MACE_magmoms"] = out["equilibrated_magmom"].detach()

        self.results = {}
        if self.model_type in ["MACE", "EnergyDipoleMACE"]:
            self.results["energy"] = (
                torch.mean(ret_tensors["energies"], dim=0).cpu().item()
                * self.energy_units_to_eV
            )
            self.results["free_energy"] = self.results["energy"]
            self.results["node_energy"] = (
                torch.mean(ret_tensors["node_energy"], dim=0).cpu().numpy()
                * self.energy_units_to_eV
            )
            self.results["forces"] = (
                torch.mean(ret_tensors["forces"], dim=0).cpu().numpy()
                * self.energy_units_to_eV
                / self.length_units_to_A
            )

            if "MACE_magmoms" in ret_tensors:
                self.results["MACE_magmoms"] = ret_tensors["MACE_magmoms"].cpu().numpy()

            if self.num_models > 1:
                self.results["energies"] = (
                    ret_tensors["energies"].cpu().numpy() * self.energy_units_to_eV
                )
                self.results["energy_var"] = (
                    torch.var(ret_tensors["energies"], dim=0, unbiased=False)
                    .cpu()
                    .item()
                    # squared: a variance carries the square of the conversion
                    * self.energy_units_to_eV**2
                )
                self.results["forces_comm"] = (
                    ret_tensors["forces"].cpu().numpy()
                    * self.energy_units_to_eV
                    / self.length_units_to_A
                )
            # The first member decides, as in MACECalculator, where
            # _create_result_tensors only allocates a key when the first
            # model's output has it. Reading `out` here instead took the last
            # member, since it outlives the loop.
            if stress_available:
                self.results["stress"] = full_3x3_to_voigt_6_stress(
                    torch.mean(ret_tensors["stress"], dim=0).cpu().numpy()
                    * self.energy_units_to_eV
                    / self.length_units_to_A**3
                )
                if self.num_models > 1:
                    self.results["stress_var"] = full_3x3_to_voigt_6_stress(
                        torch.var(ret_tensors["stress"], dim=0, unbiased=False)
                        .cpu()
                        .numpy()
                        * (self.energy_units_to_eV / self.length_units_to_A**3) ** 2
                    )
        if self.model_type in ["DipoleMACE", "EnergyDipoleMACE"]:
            self.results["dipole"] = (
                torch.mean(ret_tensors["dipole"], dim=0).cpu().numpy()
            )
            if self.num_models > 1:
                self.results["dipole_var"] = (
                    torch.var(ret_tensors["dipole"], dim=0, unbiased=False)
                    .cpu()
                    .numpy()
                )
        if "MACE_magmoms" in self.results:
            atoms.arrays["MACE_magmoms"] = self.results["MACE_magmoms"]

    def get_hessian(self, atoms=None):
        if atoms is None and self.atoms is None:
            raise ValueError("atoms not set")
        if atoms is None:
            atoms = self.atoms
        if self.model_type != "MACE":
            raise NotImplementedError("Only implemented for MACE models")
        # Refuse rather than fall through to magmom_mace. The wrapper's forward
        # takes no compute_hessian, but the inner model's hessian is also a
        # different quantity: it holds the moments fixed, so it drops the term
        # coming from their relaxation, dm*/dr. Returning that under the name
        # "hessian" would be silently wrong instead of loudly unsupported.
        if any(hasattr(model, "magmom_mace") for model in self.models):
            raise NotImplementedError(
                "Hessians are not available for SCF-wrapped magnetic models "
                "(MagneticSCFMACE). Its forward does not accept compute_hessian, "
                "and the inner model's hessian holds the magnetic moments fixed, "
                "so it is not the hessian of the self-consistent energy. Call the "
                "inner magmom_mace directly if the fixed-moment hessian is what "
                "you want."
            )
        batch = self._atoms_to_batch(atoms)
        with torch_tools.default_dtype(self.default_dtype):
            hessians = [
                model(
                    self._clone_batch(batch).to_dict(),
                    compute_hessian=True,
                    compute_stress=False,
                    training=self.use_compile,
                )["hessian"]
                for model in self.models
            ]
        unit_conv = self.energy_units_to_eV / self.length_units_to_A**2
        hessians = [hessian.detach().cpu().numpy() * unit_conv for hessian in hessians]
        if self.num_models == 1:
            return hessians[0]
        return hessians

    def get_descriptors(self, atoms=None, invariants_only=True, num_layers=-1):
        """Extracts the descriptors from MACE model.
        :param atoms: ase.Atoms object
        :param invariants_only: bool, if True only the invariant descriptors are returned
        :param num_layers: int, number of layers to extract descriptors from, if -1 all layers are used
        :return: np.ndarray (num_atoms, num_interactions, invariant_features) of invariant descriptors if num_models is 1 or list[np.ndarray] otherwise
        """
        if atoms is None and self.atoms is None:
            raise ValueError("atoms not set")
        if atoms is None:
            atoms = self.atoms
        if self.model_type != "MACE":
            raise NotImplementedError("Only implemented for MACE models")
        num_interactions = int(
            getattr(self.models[0], "magmom_mace", self.models[0]).num_interactions
        )
        if num_layers == -1:
            num_layers = num_interactions
        batch = self._atoms_to_batch(atoms)
        with torch_tools.default_dtype(self.default_dtype):
            descriptors = [
                model(self._clone_batch(batch).to_dict())["node_feats"]
                for model in self.models
            ]

        irreps_out = o3.Irreps(
            str(
                getattr(self.models[0], "magmom_mace", self.models[0])
                .products[0]
                .linear.irreps_out
            )
        )
        l_max = irreps_out.lmax
        num_invariant_features = irreps_out.dim // (l_max + 1) ** 2
        per_layer_features = [irreps_out.dim for _ in range(num_interactions)]
        per_layer_features[-1] = (
            num_invariant_features  # Equivariant features not created for the last layer
        )

        if invariants_only:
            descriptors = [
                extract_invariant(
                    descriptor,
                    num_layers=num_layers,
                    num_features=num_invariant_features,
                    l_max=l_max,
                )
                for descriptor in descriptors
            ]
        to_keep = np.sum(per_layer_features[:num_layers])
        descriptors = [
            descriptor[:, :to_keep].detach().cpu().numpy() for descriptor in descriptors
        ]

        if self.num_models == 1:
            return descriptors[0]
        return descriptors

    def clean_cache_magmom(
        self,
    ):
        for model in self.models:
            if hasattr(model, "cache_magmom"):
                model.cache_magmom = None
