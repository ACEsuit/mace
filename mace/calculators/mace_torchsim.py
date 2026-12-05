"""MACE TorchSim model interface."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Union

import torch

from mace.modules.extensions import PolarMACE
from mace.tools import atomic_numbers_to_indices, utils

log = logging.getLogger(__name__)

_PAD_MULTIPLE = 64
_PAD_HEADROOM = 1.25


def _round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


try:
    import torch_sim as ts
    from torch_sim.models.interface import ModelInterface
    from torch_sim.neighbors import torchsim_nl

    _TORCHSIM_IMPORT_ERROR: Optional[ImportError] = None
except ImportError as exc:
    ts = None  # type: ignore[assignment]
    torchsim_nl = None  # type: ignore[assignment]
    _TORCHSIM_IMPORT_ERROR = exc

    class ModelInterface(torch.nn.Module):  # type: ignore[no-redef]
        """Fallback base class when torch-sim is not installed."""

        def forward(self, state):
            raise NotImplementedError


def to_one_hot(
    indices: torch.Tensor, num_classes: int, dtype: torch.dtype
) -> torch.Tensor:
    """Generate one-hot vectors from class indices."""
    shape = indices.shape[:-1] + (num_classes,)
    out = torch.zeros(shape, device=indices.device, dtype=dtype).view(shape)
    out.scatter_(dim=-1, index=indices, value=1)
    return out.view(*shape)


class MaceTorchSimModel(ModelInterface):
    """TorchSim wrapper around a MACE model."""

    def __init__(
        self,
        model: Union[str, Path, torch.nn.Module],
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float64,
        neighbor_list_fn: Optional[Callable] = None,
        compute_forces: bool = True,
        compute_stress: bool = True,
        enable_cueq: bool = False,
        enable_oeq: bool = False,
        compile_mode: Optional[str] = None,
        head: Optional[Union[str, int]] = None,
        atomic_numbers: Optional[torch.Tensor] = None,
        system_idx: Optional[torch.Tensor] = None,
    ) -> None:
        if _TORCHSIM_IMPORT_ERROR is not None:
            raise ImportError(
                "MaceTorchSimModel requires torch-sim-atomistic. "
                "Install with `pip install torch-sim-atomistic` "
                "or `pip install -e '.[torchsim]'`."
            ) from _TORCHSIM_IMPORT_ERROR

        super().__init__()
        self._device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self._dtype = dtype
        self._compute_forces = compute_forces
        self._compute_stress = compute_stress
        self._enable_cueq = enable_cueq
        self._enable_oeq = enable_oeq
        self._uses_accelerated = enable_cueq or enable_oeq
        self._use_compile = compile_mode is not None
        self._use_cudagraphs = compile_mode in ("reduce-overhead", "max-autotune")
        self._memory_scales_with = "n_atoms_x_density"
        self.neighbor_list_fn = neighbor_list_fn or torchsim_nl

        self._atom_budget = 0
        self._edge_budget = 0
        self._system_budget = 0
        self._budgets_ready = False
        self._buf_positions = None
        self._buf_node_attrs = None
        self._buf_batch = None
        self._buf_edge_index = None
        self._buf_shifts = None
        self._buf_unit_shifts = None
        self._buf_ptr = None
        self._buf_cell = None
        self._buf_pbc = None
        self._buf_head = None

        if isinstance(model, (str, Path)):
            self.model = torch.load(
                str(model), map_location=self._device, weights_only=False
            )
        elif isinstance(model, torch.nn.Module):
            self.model = model.to(self._device)
        else:
            raise TypeError("model must be a path or torch.nn.Module")

        self.model = self.model.eval().to(device=self._device)
        if self._dtype is not None:
            self.model = self.model.to(dtype=self._dtype)

        if enable_cueq and enable_oeq:
            from mace.cli.convert_e3nn_hybrid import run as run_hybrid

            self.model = run_hybrid(self.model, device=self._device.type)
        elif enable_cueq:
            from mace.cli.convert_e3nn_cueq import run as run_cueq

            try:
                self.model = run_cueq(
                    self.model,
                    device=self._device.type,
                    conv_fusion=True,
                )
            except (RuntimeError, ValueError):
                from mace.cli.convert_e3nn_hybrid import run as run_hybrid

                log.warning(
                    "cueq conv_fusion failed (non-uniform irreps), "
                    "falling back to hybrid (cueq + oeq)"
                )
                self.model = run_hybrid(self.model, device=self._device.type)
                self._enable_oeq = True
                self._uses_accelerated = True
        elif enable_oeq:
            from mace.cli.convert_e3nn_oeq import run as run_oeq

            self.model = run_oeq(self.model, device=self._device.type)

        self.model = self.model.to(device=self._device).eval()

        available_heads = list(getattr(self.model, "heads", ["Default"]))
        self._head_index = self._resolve_head(head, available_heads)

        # before compiling: torch.compile wraps the model, so isinstance fails after
        self._is_polar = isinstance(self.model, PolarMACE)
        if self._is_polar:
            self._density_dim = (
                getattr(self.model, "atomic_multipoles_max_l", 0) + 1
            ) ** 2

        if compile_mode is not None:
            self._setup_compile(compile_mode)

        for p in self.model.parameters():
            p.requires_grad = False

        self.r_max = float(self.model.r_max)
        self.z_table = utils.AtomicNumberTable(
            [int(z) for z in self.model.atomic_numbers]
        )
        self.model.atomic_numbers = (
            self.model.atomic_numbers.detach().clone().to(device=self._device)
        )
        self._n_elements = len(self.z_table)

        self.atomic_numbers_in_init = atomic_numbers is not None
        if atomic_numbers is not None:
            if system_idx is None:
                system_idx = torch.zeros(
                    len(atomic_numbers), dtype=torch.long, device=self._device
                )
            self.setup_from_system_idx(atomic_numbers, system_idx)

    @staticmethod
    def _resolve_head(head: Optional[Union[str, int]], available_heads: list) -> int:
        if isinstance(head, int):
            if head < 0 or head >= len(available_heads):
                raise ValueError(
                    f"Head index {head} out of range for {available_heads}"
                )
            return head
        if isinstance(head, str):
            if head not in available_heads:
                raise ValueError(
                    f"Head {head!r} not in available heads {available_heads}"
                )
            return available_heads.index(head)
        if len(available_heads) == 1:
            return 0
        default = [h for h in available_heads if h.lower() == "default"]
        if default:
            return available_heads.index(default[0])
        log.warning(
            "No head specified for multi-head model, defaulting to '%s'. "
            "Available heads: %s",
            available_heads[0],
            available_heads,
        )
        return 0

    def _setup_compile(self, compile_mode: str) -> None:
        # Side effect: ensure Dynamo is initialized before torch.compile.
        import torch._dynamo as dynamo  # pylint: disable=unused-import  # noqa: F401

        from mace.tools.compile import (
            check_inductor_cpu_scatter,
            configure_autograd_for_compile,
            disable_e3nn_codegen,
            prepare,
            simplify,
        )
        from mace.tools.scripts_utils import extract_config_mace_model, extract_model

        check_inductor_cpu_scatter(self._device)

        if self._enable_oeq:
            # oeq ops are opaque to AOTAutograd; autograd.grad must run in eager
            try:
                configure_autograd_for_compile(allow_autograd=True)
                configure_autograd_for_compile(allow_autograd=False)
            except (TypeError, AttributeError):
                pass
        else:
            configure_autograd_for_compile(allow_autograd=True)

        # Rebuild e3nn models as MACECalculator does: the TorchScript submodules
        # that e3nn generates by default break Dynamo. Accelerated models and
        # classes extract_model cannot rebuild are simplified in place instead.
        if self._uses_accelerated or "error" in extract_config_mace_model(self.model):
            with disable_e3nn_codegen():
                self.model = simplify(self.model)
        else:
            self.model = prepare(extract_model)(
                model=self.model, map_location=self._device
            ).eval()

        self.model = torch.compile(
            self.model,
            mode=compile_mode,
            fullgraph=False,
        )

    def setup_from_system_idx(
        self, atomic_numbers: torch.Tensor, system_idx: torch.Tensor
    ) -> None:
        if atomic_numbers.shape[0] != system_idx.shape[0]:
            raise ValueError("atomic_numbers and system_idx must have same shape[0]")

        self.atomic_numbers = atomic_numbers.to(device=self._device, dtype=torch.long)
        self.system_idx = system_idx.to(device=self._device, dtype=torch.long)

        if self.system_idx.numel() == 0:
            raise ValueError("at least one atom is required")

        self.n_systems = int(self.system_idx.max().item()) + 1
        self.n_atoms_per_system = []
        ptr = [0]
        for idx in range(self.n_systems):
            n_atoms = int((self.system_idx == idx).sum().item())
            self.n_atoms_per_system.append(n_atoms)
            ptr.append(ptr[-1] + n_atoms)

        self.ptr = torch.tensor(ptr, dtype=torch.long, device=self._device)
        self.total_atoms = int(self.atomic_numbers.shape[0])

        atomic_indices = torch.tensor(
            atomic_numbers_to_indices(
                self.atomic_numbers.detach().cpu().numpy(), z_table=self.z_table
            ),
            dtype=torch.long,
            device=self._device,
        ).unsqueeze(-1)

        self.node_attrs = to_one_hot(
            atomic_indices,
            num_classes=self._n_elements,
            dtype=self._dtype,
        )

    def _build_polar_data(
        self,
        sim_state: Any,
        cell_3x3: torch.Tensor,
        n_systems: int,
        n_atoms: int,
    ) -> Dict[str, torch.Tensor]:
        """Compute PolarMACE-specific data_dict entries."""
        volume = torch.linalg.det(cell_3x3)
        # Guard against zero-volume cells (non-periodic / molecular systems).
        # AtomicData.from_config() falls back to zeros(3, 3) for rcell here.
        has_volume = volume.abs() > 1e-10
        if has_volume.all():
            rcell = 2 * torch.pi * torch.linalg.inv(cell_3x3.transpose(-1, -2))
        else:
            rcell = torch.zeros_like(cell_3x3)
            if has_volume.any():
                mask = has_volume.nonzero(as_tuple=True)[0]
                rcell[mask] = (
                    2 * torch.pi * torch.linalg.inv(cell_3x3[mask].transpose(-1, -2))
                )

        external_field = getattr(sim_state, "external_E_field", None)
        if external_field is None:
            external_field = torch.zeros(
                n_systems, 3, device=self._device, dtype=self._dtype
            )

        fermi_level = torch.zeros(n_systems, device=self._device, dtype=self._dtype)

        density_coefficients = getattr(sim_state, "density_coefficients", None)
        if density_coefficients is None:
            density_coefficients = torch.zeros(
                n_atoms, self._density_dim, device=self._device, dtype=self._dtype
            )

        return {
            "rcell": rcell,
            "volume": volume,
            "external_field": external_field,
            "fermi_level": fermi_level,
            "density_coefficients": density_coefficients,
        }

    def _ensure_budgets(self, n_atoms: int, n_edges: int, n_systems: int) -> None:
        changed = False
        # Reserve at least one dummy atom (A - 1) and one dummy system (S - 1)
        # so padding edges and atoms never attach to a real atom or system.
        if n_atoms + 1 > self._atom_budget:
            old = self._atom_budget
            self._atom_budget = _round_up(
                int((n_atoms + 1) * _PAD_HEADROOM), _PAD_MULTIPLE
            )
            if old:
                log.warning("Atom budget %d -> %d (recompile)", old, self._atom_budget)
            changed = True
        if n_edges > self._edge_budget:
            old = self._edge_budget
            self._edge_budget = _round_up(int(n_edges * _PAD_HEADROOM), _PAD_MULTIPLE)
            if old:
                log.warning("Edge budget %d -> %d (recompile)", old, self._edge_budget)
            changed = True
        if n_systems + 1 > self._system_budget:
            old = self._system_budget
            self._system_budget = _round_up(
                int((n_systems + 1) * _PAD_HEADROOM), _PAD_MULTIPLE
            )
            if old:
                log.warning(
                    "System budget %d -> %d (recompile)", old, self._system_budget
                )
            changed = True

        if changed or not self._budgets_ready:
            self._allocate_buffers()
            self._budgets_ready = True
            log.info(
                "Padding budgets: %d atoms, %d edges, %d systems (real: %d, %d, %d)",
                self._atom_budget,
                self._edge_budget,
                self._system_budget,
                n_atoms,
                n_edges,
                n_systems,
            )

    def _allocate_buffers(self) -> None:
        A = self._atom_budget
        E = self._edge_budget
        S = self._system_budget
        dev = self._device
        dt = self._dtype
        cell_scale = self.r_max * 2.0

        self._buf_positions = torch.zeros(A, 3, device=dev, dtype=dt)
        self._buf_node_attrs = torch.zeros(A, self._n_elements, device=dev, dtype=dt)
        self._buf_node_attrs[:, 0] = 1.0
        self._buf_batch = torch.zeros(A, dtype=torch.long, device=dev)

        self._buf_edge_index = torch.full((2, E), A - 1, dtype=torch.long, device=dev)
        self._buf_shifts = torch.zeros(E, 3, device=dev, dtype=dt)
        self._buf_shifts[:, 0] = cell_scale
        self._buf_unit_shifts = torch.zeros(E, 3, device=dev, dtype=dt)
        self._buf_unit_shifts[:, 0] = 1.0

        self._buf_ptr = torch.full((S + 1,), A, dtype=torch.long, device=dev)
        self._buf_ptr[0] = 0
        self._buf_cell = (
            torch.eye(3, device=dev, dtype=dt).unsqueeze(0).expand(S, -1, -1).clone()
            * cell_scale
        )
        self._buf_pbc = torch.zeros(S, 3, dtype=torch.bool, device=dev)
        self._buf_head = torch.full(
            (S,), self._head_index, dtype=torch.long, device=dev
        )

    def _fill_padded_data(
        self,
        data_dict: Dict[str, torch.Tensor],
        n_real_atoms: int,
        n_real_edges: int,
        n_real_systems: int,
    ) -> Dict[str, torch.Tensor]:
        """Copy real data into fixed-size buffers and reset the padding tail."""
        A = self._atom_budget
        S = self._system_budget
        cell_scale = self.r_max * 2.0

        self._buf_node_attrs[:n_real_atoms] = data_dict["node_attrs"]
        self._buf_node_attrs[n_real_atoms:] = 0.0
        self._buf_node_attrs[n_real_atoms:, 0] = 1.0
        self._buf_batch[:n_real_atoms] = data_dict["batch"]
        self._buf_batch[n_real_atoms:] = S - 1

        self._buf_edge_index[:, :n_real_edges] = data_dict["edge_index"]
        self._buf_edge_index[:, n_real_edges:] = A - 1
        self._buf_shifts[:n_real_edges] = data_dict["shifts"]
        self._buf_shifts[n_real_edges:, 0] = cell_scale
        self._buf_shifts[n_real_edges:, 1:] = 0.0
        self._buf_unit_shifts[:n_real_edges] = data_dict["unit_shifts"]
        self._buf_unit_shifts[n_real_edges:, 0] = 1.0
        self._buf_unit_shifts[n_real_edges:, 1:] = 0.0

        real_ptr = data_dict["ptr"]
        self._buf_ptr[: n_real_systems + 1] = real_ptr
        self._buf_ptr[n_real_systems + 1 : S] = n_real_atoms
        self._buf_ptr[S] = A

        self._buf_cell[:n_real_systems] = data_dict["cell"]
        self._buf_cell[n_real_systems:] = 0.0
        self._buf_cell[n_real_systems:, 0, 0] = cell_scale
        self._buf_cell[n_real_systems:, 1, 1] = cell_scale
        self._buf_cell[n_real_systems:, 2, 2] = cell_scale

        real_pbc = data_dict["pbc"]
        if real_pbc.ndim == 1:
            real_pbc = real_pbc.unsqueeze(0).expand(n_real_systems, -1)
        self._buf_pbc[:n_real_systems] = real_pbc
        self._buf_pbc[n_real_systems:] = False

        self._buf_head.fill_(self._head_index)
        self._buf_head[:n_real_systems] = data_dict["head"]

        pad_count = A - n_real_atoms
        pad_pos = torch.zeros(pad_count, 3, device=self._device, dtype=self._dtype)
        padded_positions = torch.cat([data_dict["positions"], pad_pos])

        padded: Dict[str, torch.Tensor] = {
            "positions": padded_positions,
            "node_attrs": self._buf_node_attrs,
            "batch": self._buf_batch,
            "edge_index": self._buf_edge_index,
            "shifts": self._buf_shifts,
            "unit_shifts": self._buf_unit_shifts,
            "ptr": self._buf_ptr,
            "cell": self._buf_cell,
            "head": self._buf_head,
            "pbc": self._buf_pbc,
        }

        if "displacement" in data_dict:
            pad_disp = torch.zeros(
                S - n_real_systems, 3, 3, device=self._device, dtype=self._dtype
            )
            padded["displacement"] = torch.cat([data_dict["displacement"], pad_disp])

        pad_sys = S - n_real_systems
        dev = self._device
        dt = self._dtype

        if "total_charge" in data_dict:
            padded["total_charge"] = torch.cat(
                [data_dict["total_charge"], torch.zeros(pad_sys, device=dev, dtype=dt)]
            )
        if "total_spin" in data_dict:
            padded["total_spin"] = torch.cat(
                [data_dict["total_spin"], torch.ones(pad_sys, device=dev, dtype=dt)]
            )

        if "rcell" in data_dict:
            cell_scale = self.r_max * 2.0
            rcell_pad = (
                (2 * torch.pi * torch.eye(3, device=dev, dtype=dt) / cell_scale)
                .unsqueeze(0)
                .expand(pad_sys, -1, -1)
            )
            padded["rcell"] = torch.cat([data_dict["rcell"], rcell_pad])
            padded["volume"] = torch.cat(
                [
                    data_dict["volume"],
                    torch.full((pad_sys,), cell_scale**3, device=dev, dtype=dt),
                ]
            )
            padded["external_field"] = torch.cat(
                [
                    data_dict["external_field"],
                    torch.zeros(pad_sys, 3, device=dev, dtype=dt),
                ]
            )
            padded["fermi_level"] = torch.cat(
                [data_dict["fermi_level"], torch.zeros(pad_sys, device=dev, dtype=dt)]
            )
        if "density_coefficients" in data_dict:
            pad_atoms = A - n_real_atoms
            density = data_dict["density_coefficients"]
            padded["density_coefficients"] = torch.cat(
                [
                    density,
                    torch.zeros(pad_atoms, density.shape[1], device=dev, dtype=dt),
                ]
            )

        return padded

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def compute_forces(self) -> bool:
        return self._compute_forces

    @property
    def compute_stress(self) -> bool:
        return self._compute_stress

    def forward(self, state: Any, **_kwargs: Any) -> Dict[str, torch.Tensor]:
        if ts is None:
            raise RuntimeError(
                "torch-sim is required to call MaceTorchSimModel.forward"
            )

        if isinstance(state, ts.SimState):
            sim_state = state.clone()
        else:
            state_dict = dict(state)
            if "masses" not in state_dict:
                state_dict["masses"] = torch.ones_like(state_dict["positions"])
            sim_state = ts.SimState(**state_dict)

        if sim_state.device != self.device or sim_state.dtype != self.dtype:
            sim_state = sim_state.to(self.device, self.dtype)

        state_atomic_numbers = getattr(sim_state, "atomic_numbers", None)
        if state_atomic_numbers is None and not self.atomic_numbers_in_init:
            raise ValueError(
                "atomic_numbers must be provided in the constructor or in forward."
            )

        if state_atomic_numbers is not None and self.atomic_numbers_in_init:
            if not torch.equal(state_atomic_numbers, self.atomic_numbers):
                raise ValueError(
                    "atomic_numbers in state do not match constructor values."
                )

        if sim_state.system_idx is None:
            if not hasattr(self, "system_idx"):
                raise ValueError(
                    "system_idx must be provided if not set during initialization"
                )
            sim_state.system_idx = self.system_idx

        if not self.atomic_numbers_in_init:
            cached_atomic_numbers = getattr(self, "atomic_numbers", None)
            cached_system_idx = getattr(self, "system_idx", None)
            needs_setup = state_atomic_numbers is not None and (
                cached_atomic_numbers is None
                or cached_system_idx is None
                or not torch.equal(state_atomic_numbers, cached_atomic_numbers)
                or not torch.equal(sim_state.system_idx, cached_system_idx)
            )
            if needs_setup:
                self.setup_from_system_idx(state_atomic_numbers, sim_state.system_idx)

        wrapped_positions = (
            ts.transforms.pbc_wrap_batched(  # pylint: disable=too-many-function-args
                sim_state.positions,
                sim_state.cell,
                sim_state.system_idx,
                sim_state.pbc,
            )
            if sim_state.pbc.any()
            else sim_state.positions
        )

        cutoff = self.r_max
        if self.neighbor_list_fn is torchsim_nl:
            cutoff = torch.as_tensor(
                self.r_max,
                device=wrapped_positions.device,
                dtype=wrapped_positions.dtype,
            )

        edge_index, mapping_system, unit_shifts = self.neighbor_list_fn(
            wrapped_positions,
            sim_state.row_vector_cell,
            sim_state.pbc,
            cutoff,
            sim_state.system_idx,
        )
        shifts = ts.transforms.compute_cell_shifts(
            sim_state.row_vector_cell, unit_shifts, mapping_system
        )

        n_real_atoms = wrapped_positions.shape[0]
        n_real_edges = edge_index.shape[1]
        wrapped_positions = wrapped_positions.requires_grad_(True)

        data_dict: Dict[str, torch.Tensor] = {
            "ptr": self.ptr,
            "node_attrs": self.node_attrs,
            "batch": sim_state.system_idx,
            "head": torch.full(
                (self.n_systems,),
                self._head_index,
                dtype=torch.long,
                device=self._device,
            ),
            "pbc": sim_state.pbc,
            "cell": sim_state.row_vector_cell,
            "positions": wrapped_positions,
            "edge_index": edge_index,
            "unit_shifts": unit_shifts,
            "shifts": shifts,
        }
        # torch-sim >=0.6 dropped charge/spin from SimState's default fields;
        # they now live in extras and may be absent. Older releases still expose
        # them as attributes. Pull whichever is available; only models that
        # actually consume these (e.g. PolarMACE) require them.
        total_charge = getattr(
            sim_state, "total_charge", getattr(sim_state, "charge", None)
        )
        if total_charge is not None:
            data_dict["total_charge"] = total_charge
        total_spin = getattr(sim_state, "total_spin", getattr(sim_state, "spin", None))
        if total_spin is not None:
            data_dict["total_spin"] = total_spin

        if self._is_polar:
            if "total_charge" not in data_dict:
                data_dict["total_charge"] = torch.zeros(
                    self.n_systems, device=self._device, dtype=self._dtype
                )
            if "total_spin" not in data_dict:
                data_dict["total_spin"] = torch.ones(
                    self.n_systems, device=self._device, dtype=self._dtype
                )
            elif (data_dict["total_spin"] == 0).all():
                log.warning(
                    "PolarMACE detected with total_spin=0 for all systems. "
                    "MACE's default total_spin is 1.0; if this is unintentional, "
                    "set state.spin = torch.ones(...) before calling forward()."
                )
            data_dict.update(
                self._build_polar_data(
                    sim_state,
                    sim_state.row_vector_cell,
                    self.n_systems,
                    n_real_atoms,
                )
            )

        oeq_compile = self._use_compile and self._enable_oeq
        if oeq_compile and self._compute_stress:
            displacement = torch.zeros(
                (self.n_systems, 3, 3),
                dtype=wrapped_positions.dtype,
                device=self._device,
            )
            displacement = displacement + wrapped_positions.sum() * 0.0
            data_dict["displacement"] = displacement

        if self._use_compile:
            self._ensure_budgets(n_real_atoms, n_real_edges, self.n_systems)
            data_dict = self._fill_padded_data(
                data_dict,
                n_real_atoms,
                n_real_edges,
                self.n_systems,
            )

        training = self._use_compile and not oeq_compile

        if self._use_cudagraphs:
            torch.compiler.cudagraph_mark_step_begin()

        out = self.model(
            data_dict,
            compute_force=self._compute_forces,
            compute_stress=self._compute_stress,
            training=training,
        )

        n_systems = self.n_systems
        results: Dict[str, torch.Tensor] = {}

        energy = out.get("energy")
        if energy is None:
            results["energy"] = torch.zeros(
                n_systems, device=self.device, dtype=self.dtype
            )
        else:
            e = energy[:n_systems].detach()
            results["energy"] = e.clone() if self._use_cudagraphs else e

        if self._compute_forces:
            forces = out.get("forces")
            if forces is None:
                forces = torch.zeros_like(sim_state.positions)
            f = forces[:n_real_atoms].detach()
            results["forces"] = f.clone() if self._use_cudagraphs else f

        if self._compute_stress:
            stress = out.get("stress")
            if stress is None:
                stress = torch.zeros(
                    n_systems, 3, 3, device=self.device, dtype=self.dtype
                )
            s = stress[:n_systems].detach()
            results["stress"] = s.clone() if self._use_cudagraphs else s

        if self._is_polar:
            per_system_keys = {
                "dipole",
                "electrostatic_energy",
                "electron_energy",
                "interaction_energy",
                "total_charge",
                "fermi_level",
                "external_field",
                "polarizability",
                "polarizability_sh",
            }
            per_atom_keys = {
                "charges",
                "density_coefficients",
                "spin_density",
                "spin_charge_density",
                "spins",
                "node_energy",
            }
            for key, val in out.items():
                if key in ("energy", "forces", "stress") or not isinstance(
                    val, torch.Tensor
                ):
                    continue
                if key in per_system_keys:
                    v = val[:n_systems].detach()
                elif key in per_atom_keys:
                    v = val[:n_real_atoms].detach()
                else:
                    v = val.detach()
                results[key] = v.clone() if self._use_cudagraphs else v

        return results
