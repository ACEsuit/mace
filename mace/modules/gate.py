"""
Pure-torch gated equivariant nonlinearity, drop-in replacement for e3nn nn.Gate.

Eliminates graph breaks caused by:
  - if gates.shape[-1]: (data-dependent control flow)
  - _Shortcut / Extract (fx.Graph codegen with dynamic slicing)
  - ElementwiseTensorProduct (TorchScript)

Supports both mul_ir (e3nn default) and ir_mul (cuequivariance) layouts,
so callers can drop TransposeIrrepsLayout layers around the gate.
"""

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
from e3nn import o3

_NORM_CACHE: Dict[int, float] = {}


def _normalize2mom_cst(fn: Callable) -> float:
    """Compute the normalize2mom constant for an activation function.

    Same logic as e3nn.math.normalize2mom: draw 1M samples from N(0,1),
    compute sqrt(1 / E[f(z)^2]).  Results are cached by function identity.
    """
    key = id(fn)
    cached = _NORM_CACHE.get(key)
    if cached is not None:
        return cached
    gen = torch.Generator(device="cpu").manual_seed(0)
    z = torch.randn(1_000_000, generator=gen, dtype=torch.float64)
    second_moment = fn(z).pow(2).mean()
    result = second_moment.pow(-0.5).item()
    _NORM_CACHE[key] = result
    return result


def _scalar_parity(act: Callable) -> int:
    """Determine scalar activation parity (+1 even, -1 odd, 0 neither)."""
    x = torch.linspace(0, 10, 256)
    a1, a2 = act(x), act(-x)
    if (a1 - a2).abs().max() < 1e-5:
        return 1
    if (a1 + a2).abs().max() < 1e-5:
        return -1
    return 0


class _SliceActivation(torch.nn.Module):
    """Narrow a contiguous feature slice and apply an optional normalized activation."""

    __constants__ = ["start", "length", "cst", "_has_act"]

    def __init__(
        self,
        start: int,
        length: int,
        act: Optional[Callable],
        cst: float = 1.0,
    ):
        super().__init__()
        self.start = start
        self.length = length
        self.act = act
        self.cst = cst
        self._has_act = act is not None

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        chunk = features.narrow(-1, self.start, self.length)
        if self._has_act:
            return self.act(chunk) * self.cst
        return chunk


def _build_scalar_ops(
    irreps: o3.Irreps,
    acts: Sequence[Optional[Callable]],
    orig_base: int,
    orig_to_sorted: Sequence[int],
    group_offsets: Sequence[int],
    irreps_in_sorted: o3.Irreps,
) -> Tuple[torch.nn.ModuleList, List[Tuple[int, Tuple[int, int]]]]:
    """Build per-group _SliceActivation ops and output irreps in original group order."""
    ops = torch.nn.ModuleList()
    out_irreps: List[Tuple[int, Tuple[int, int]]] = []
    for idx, ((mul, (l_in, p_in)), act) in enumerate(zip(irreps, acts)):
        sorted_idx = int(orig_to_sorted[orig_base + idx])
        start = group_offsets[sorted_idx]
        length = irreps_in_sorted[sorted_idx].dim
        cst = 1.0
        if act is not None:
            p_act = _scalar_parity(act)
            p_out = p_act if p_in == -1 else p_in
            if p_out == 0:
                raise ValueError(
                    "Parity violated: odd scalar input (0o) requires an even or "
                    "odd activation function"
                )
            cst = _normalize2mom_cst(act)
            out_irreps.append((mul, (0, p_out)))
        else:
            out_irreps.append((mul, (l_in, p_in)))
        ops.append(_SliceActivation(start, length, act, cst))
    return ops, out_irreps


class GatedEquivariantBlock(torch.nn.Module):
    """Graph-break-free gated equivariant nonlinearity.

    Drop-in replacement for ``e3nn.nn.Gate`` with identical numerics.
    The input is the sorted direct sum of (scalars, gates, gated) irreps --
    exactly the same convention as e3nn's Gate.

    Supports ``layout="mul_ir"`` (e3nn default, multiplicity-first) and
    ``layout="ir_mul"`` (cuequivariance, irrep-dimension-first).  When layout
    is ``ir_mul``, the gated multiplication is adjusted so that no external
    transpose layers are needed.

    Parameters match ``e3nn.nn.Gate`` for compatibility, with the addition of
    the ``layout`` keyword.
    """

    # TorchScript cannot compare a function attribute with None, so forward
    # branches on these flags, which scripting folds to a single path.
    __constants__ = ["_has_act_scalar", "_has_act_gate"]
    # Declared on the class so scripting knows the element type when it is empty.
    _gated_info: List[Tuple[int, int, int, int, int]]

    def __init__(
        self,
        irreps_scalars: o3.Irreps,
        act_scalars: Sequence[Optional[Callable]],
        irreps_gates: o3.Irreps,
        act_gates: Sequence[Optional[Callable]],
        irreps_gated: o3.Irreps,
        layout: str = "mul_ir",
    ):
        super().__init__()
        irreps_scalars = o3.Irreps(irreps_scalars)
        irreps_gates = o3.Irreps(irreps_gates)
        irreps_gated = o3.Irreps(irreps_gated)

        if len(irreps_gates) > 0 and irreps_gates.lmax > 0:
            raise ValueError(
                f"Gate scalars must be scalars, got irreps_gates = {irreps_gates}"
            )
        if len(irreps_scalars) > 0 and irreps_scalars.lmax > 0:
            raise ValueError(
                f"Scalars must be scalars, got irreps_scalars = {irreps_scalars}"
            )
        if irreps_gates.num_irreps != irreps_gated.num_irreps:
            raise ValueError(
                f"irreps_gated has {irreps_gated.num_irreps} irreps but "
                f"irreps_gates has {irreps_gates.num_irreps}"
            )
        if layout not in ("mul_ir", "ir_mul"):
            raise ValueError(f"layout must be 'mul_ir' or 'ir_mul', got '{layout}'")

        if len(act_scalars) == 1 and len(irreps_scalars) > 1:
            act_scalars = list(act_scalars) * len(irreps_scalars)
        if len(act_gates) == 1 and len(irreps_gates) > 1:
            act_gates = list(act_gates) * len(irreps_gates)
        if len(act_scalars) != len(irreps_scalars):
            raise ValueError(
                f"Expected {len(irreps_scalars)} scalar activations, got {len(act_scalars)}"
            )
        if len(act_gates) != len(irreps_gates):
            raise ValueError(
                f"Expected {len(irreps_gates)} gate activations, got {len(act_gates)}"
            )

        self._layout_is_ir_mul: bool = layout == "ir_mul"

        irreps_in_unsorted = irreps_scalars + irreps_gates + irreps_gated
        # e3nn.Irreps.sort() returns (irreps_sorted, p, inv) where sorted_idx = p[orig]
        irreps_in_sorted, orig_to_sorted, _ = irreps_in_unsorted.sort()
        self._irreps_in = irreps_in_sorted.simplify()

        group_offsets: List[int] = []
        offset = 0
        for mul_ir in irreps_in_sorted:
            group_offsets.append(offset)
            offset += mul_ir.dim

        n_scalar_groups = len(irreps_scalars)
        n_gate_groups = len(irreps_gates)

        self._scalar_ops, scalar_out = _build_scalar_ops(
            irreps_scalars,
            act_scalars,
            orig_base=0,
            orig_to_sorted=orig_to_sorted,
            group_offsets=group_offsets,
            irreps_in_sorted=irreps_in_sorted,
        )
        self._gate_ops, gate_out = _build_scalar_ops(
            irreps_gates,
            act_gates,
            orig_base=n_scalar_groups,
            orig_to_sorted=orig_to_sorted,
            group_offsets=group_offsets,
            irreps_in_sorted=irreps_in_sorted,
        )

        # Gated groups in caller order: (start, total_len, ir_dim, mul, gate_offset)
        gated_info: List[Tuple[int, int, int, int, int]] = []
        g_off = 0
        for gd_idx, mul_ir in enumerate(irreps_gated):
            sorted_idx = int(orig_to_sorted[n_scalar_groups + n_gate_groups + gd_idx])
            gd_start = group_offsets[sorted_idx]
            gated_info.append((gd_start, mul_ir.dim, mul_ir.ir.dim, mul_ir.mul, g_off))
            g_off += mul_ir.mul

        self._gated_info = gated_info
        gated_out = self._compute_gated_output_irreps(irreps_gated, o3.Irreps(gate_out))
        self._irreps_out = o3.Irreps(scalar_out) + gated_out

        self.irreps_scalars = irreps_scalars
        self.irreps_gates = irreps_gates
        self.irreps_gated = irreps_gated

        # Legacy flags kept for compatibility with pickled <= 0.3.17 checkpoints/tests.
        self._act_scalar: Optional[Callable] = (
            act_scalars[0] if len(act_scalars) > 0 else None
        )
        self._scalar_cst: float = (
            _normalize2mom_cst(self._act_scalar)
            if self._act_scalar is not None
            else 1.0
        )
        self._act_gate: Optional[Callable] = (
            act_gates[0] if len(act_gates) > 0 else None
        )
        self._gate_cst: float = (
            _normalize2mom_cst(self._act_gate) if self._act_gate is not None else 1.0
        )
        self._has_act_scalar = any(act is not None for act in act_scalars)
        self._has_act_gate = any(act is not None for act in act_gates)

    @staticmethod
    def _compute_gated_output_irreps(
        irreps_gated: o3.Irreps, irreps_gates_out: o3.Irreps
    ) -> o3.Irreps:
        """Compute elementwise tensor-product output irreps of gated * activated gates."""
        out: List[Tuple[int, Tuple[int, int]]] = []
        gates_iter = iter(irreps_gates_out)
        gate_rem = 0
        gate_p = 1
        for mul_gated, (l_gated, p_gated) in irreps_gated:
            rem = mul_gated
            while rem > 0:
                if gate_rem == 0:
                    gate_rem, (_, gate_p) = next(gates_iter)
                step = min(rem, gate_rem)
                out.append((step, (l_gated, p_gated * gate_p)))
                rem -= step
                gate_rem -= step
        return o3.Irreps(out)

    def __setstate__(self, state):
        super().__setstate__(state)
        # Models pickled before per-group ops / constant flags lack these fields.
        if not hasattr(self, "_has_act_scalar"):
            self._has_act_scalar = getattr(self, "_act_scalar", None) is not None
        if not hasattr(self, "_has_act_gate"):
            self._has_act_gate = getattr(self, "_act_gate", None) is not None
        modules_dict = self.__dict__.get("_modules", {})
        if "_scalar_ops" not in modules_dict:
            scalar_ops = torch.nn.ModuleList()
            if getattr(self, "_s_len", 0) > 0:
                scalar_ops.append(
                    _SliceActivation(
                        self._s_start,
                        self._s_len,
                        getattr(self, "_act_scalar", None),
                        getattr(self, "_scalar_cst", 1.0),
                    )
                )
            self._scalar_ops = scalar_ops
        if "_gate_ops" not in modules_dict:
            gate_ops = torch.nn.ModuleList()
            if getattr(self, "_g_len", 0) > 0:
                gate_ops.append(
                    _SliceActivation(
                        self._g_start,
                        self._g_len,
                        getattr(self, "_act_gate", None),
                        getattr(self, "_gate_cst", 1.0),
                    )
                )
            self._gate_ops = gate_ops

    @property
    @torch.jit.unused
    def irreps_in(self) -> o3.Irreps:
        return self._irreps_in

    @property
    @torch.jit.unused
    def irreps_out(self) -> o3.Irreps:
        return self._irreps_out

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        scalar_parts: List[torch.Tensor] = []
        for op in self._scalar_ops:
            scalar_parts.append(op(features))
        if len(scalar_parts) == 0:
            scalars = features.narrow(-1, 0, 0)
        elif len(scalar_parts) == 1:
            scalars = scalar_parts[0]
        else:
            scalars = torch.cat(scalar_parts, dim=-1)

        if not self._gated_info:
            return scalars

        gate_parts: List[torch.Tensor] = []
        for op in self._gate_ops:
            gate_parts.append(op(features))
        if len(gate_parts) == 1:
            gates = gate_parts[0]
        else:
            gates = torch.cat(gate_parts, dim=-1)

        ir_mul = self._layout_is_ir_mul
        gated_parts: List[torch.Tensor] = []
        for gd_start, gd_len, ir_dim, mul, g_off in self._gated_info:
            gated_chunk = features.narrow(-1, gd_start, gd_len)
            gate_chunk = gates.narrow(-1, g_off, mul)

            batch_shape = list(features.shape[:-1])
            if ir_mul:
                # ir_mul: data is [c1_m1, c1_m2, ..., c2_m1, ...] → (ir_dim, mul)
                gated_3d = gated_chunk.reshape(batch_shape + [ir_dim, mul])
                gate_3d = gate_chunk.unsqueeze(-2)
                result = (gated_3d * gate_3d).reshape(batch_shape + [ir_dim * mul])
            else:
                # mul_ir: data is [m1_c1, m1_c2, ..., m2_c1, ...] → (mul, ir_dim)
                gated_3d = gated_chunk.reshape(batch_shape + [mul, ir_dim])
                gate_3d = gate_chunk.unsqueeze(-1)
                result = (gated_3d * gate_3d).reshape(batch_shape + [mul * ir_dim])
            gated_parts.append(result)

        return torch.cat([scalars] + gated_parts, dim=-1)

    def __repr__(self) -> str:
        layout = "ir_mul" if self._layout_is_ir_mul else "mul_ir"
        return (
            f"{self.__class__.__name__} "
            f"({self.irreps_in} -> {self.irreps_out} | {layout})"
        )
