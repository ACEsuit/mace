"""Fused sparse Triton kernels for MACE v1 equivariant operations.

Each kernel is registered as a ``torch.library.custom_op`` with:
* a symbolic ``register_fake`` meta implementation (no host reads, compatible
  with ``torch.compile(fullgraph=True, dynamic=True)`` and CUDA graphs);
* a double-backward-capable ``register_autograd`` rule (first backward calls a
  second registered custom op whose own ``register_autograd`` computes the
  exact second-order derivatives needed for force training).

Triton is an optional runtime dependency (bundled with PyTorch CUDA wheels on
Linux). Importing this module on CPU-only hosts never fails; callers check
:data:`TRITON_AVAILABLE` and fall back to the reference PyTorch ops on CPU.
"""

from __future__ import annotations

import importlib
from typing import Any, cast

import torch
from torch import Tensor

triton: Any
tl: Any
try:
    triton = cast(Any, importlib.import_module("triton"))
    tl = cast(Any, importlib.import_module("triton.language"))

    TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - CPU-only / no-triton hosts
    triton = cast(Any, None)
    tl = cast(Any, None)
    TRITON_AVAILABLE = False

__all__ = [
    "TRITON_AVAILABLE",
    "triton_sym_contraction_bwd",
    "triton_sym_contraction_bwd2",
    "triton_sym_contraction_fwd",
    "triton_tp_conv_bwd",
    "triton_tp_conv_fwd",
]


def _pick_block_c(num_features: int) -> int:
    if num_features <= 32:
        return 32
    if num_features <= 64:
        return 64
    return 128


if TRITON_AVAILABLE and triton is not None and tl is not None:

    @triton.jit
    def _sym_contraction_fwd_kernel(
        x_ptr,
        w_ptr,
        elem_ptr,
        y_ptr,
        o_ptr,
        o1_a_ptr,
        o1_i0_ptr,
        o1_v_ptr,
        o2_a_ptr,
        o2_i0_ptr,
        o2_i1_ptr,
        o2_v_ptr,
        o3_a_ptr,
        o3_i0_ptr,
        o3_i1_ptr,
        o3_i2_ptr,
        o3_v_ptr,
        stride_xn,
        stride_xi,
        stride_wz,
        stride_wa,
        stride_yn,
        stride_yo,
        stride_optr_ord,
        C,
        BLOCK_C: tl.constexpr,
        IS_FP64: tl.constexpr,
    ):
        node = tl.program_id(0).to(tl.int64)
        c_block = tl.program_id(1).to(tl.int64)
        out_idx = tl.program_id(2).to(tl.int64)

        c_offs = c_block * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < C

        z = tl.load(elem_ptr + node).to(tl.int64)
        x_base = x_ptr + node * stride_xn + c_offs
        w_base = w_ptr + z * stride_wz + c_offs

        acc_dtype = tl.float64 if IS_FP64 else tl.float32
        acc = tl.zeros((BLOCK_C,), dtype=acc_dtype)

        # Order 1
        s1 = tl.load(o_ptr + 0 * stride_optr_ord + out_idx)
        e1 = tl.load(o_ptr + 0 * stride_optr_ord + out_idx + 1)
        for idx in range(s1, e1):
            a = tl.load(o1_a_ptr + idx).to(tl.int64)
            i0 = tl.load(o1_i0_ptr + idx).to(tl.int64)
            val = tl.load(o1_v_ptr + idx)
            w = tl.load(w_base + a * stride_wa, mask=c_mask, other=0.0)
            x0 = tl.load(x_base + i0 * stride_xi, mask=c_mask, other=0.0)
            acc += (val * w) * x0

        # Order 2
        s2 = tl.load(o_ptr + 1 * stride_optr_ord + out_idx)
        e2 = tl.load(o_ptr + 1 * stride_optr_ord + out_idx + 1)
        for idx in range(s2, e2):
            a = tl.load(o2_a_ptr + idx).to(tl.int64)
            i0 = tl.load(o2_i0_ptr + idx).to(tl.int64)
            i1 = tl.load(o2_i1_ptr + idx).to(tl.int64)
            val = tl.load(o2_v_ptr + idx)
            w = tl.load(w_base + a * stride_wa, mask=c_mask, other=0.0)
            x0 = tl.load(x_base + i0 * stride_xi, mask=c_mask, other=0.0)
            x1 = tl.load(x_base + i1 * stride_xi, mask=c_mask, other=0.0)
            acc += (val * w) * (x0 * x1)

        # Order 3
        s3 = tl.load(o_ptr + 2 * stride_optr_ord + out_idx)
        e3 = tl.load(o_ptr + 2 * stride_optr_ord + out_idx + 1)
        for idx in range(s3, e3):
            a = tl.load(o3_a_ptr + idx).to(tl.int64)
            i0 = tl.load(o3_i0_ptr + idx).to(tl.int64)
            i1 = tl.load(o3_i1_ptr + idx).to(tl.int64)
            i2 = tl.load(o3_i2_ptr + idx).to(tl.int64)
            val = tl.load(o3_v_ptr + idx)
            w = tl.load(w_base + a * stride_wa, mask=c_mask, other=0.0)
            x0 = tl.load(x_base + i0 * stride_xi, mask=c_mask, other=0.0)
            x1 = tl.load(x_base + i1 * stride_xi, mask=c_mask, other=0.0)
            x2 = tl.load(x_base + i2 * stride_xi, mask=c_mask, other=0.0)
            acc += (val * w) * (x0 * x1 * x2)

        tl.store(
            y_ptr + node * stride_yn + out_idx * stride_yo + c_offs,
            acc,
            mask=c_mask,
        )

    @triton.jit
    def _sym_contraction_grad_x_kernel(
        gy_ptr,
        x_ptr,
        w_ptr,
        elem_ptr,
        gx_ptr,
        r_ptr,
        r1_a_ptr,
        r1_o_ptr,
        r1_v_ptr,
        r2_a_ptr,
        r2_o_ptr,
        r2_j0_ptr,
        r2_v_ptr,
        r3_a_ptr,
        r3_o_ptr,
        r3_j0_ptr,
        r3_j1_ptr,
        r3_v_ptr,
        stride_gn,
        stride_go,
        stride_xn,
        stride_xi,
        stride_wz,
        stride_wa,
        stride_rptr_ord,
        C,
        BLOCK_C: tl.constexpr,
        IS_FP64: tl.constexpr,
    ):
        node = tl.program_id(0).to(tl.int64)
        c_block = tl.program_id(1).to(tl.int64)
        in_idx = tl.program_id(2).to(tl.int64)

        c_offs = c_block * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < C

        z = tl.load(elem_ptr + node).to(tl.int64)
        g_base = gy_ptr + node * stride_gn + c_offs
        x_base = x_ptr + node * stride_xn + c_offs
        w_base = w_ptr + z * stride_wz + c_offs

        acc_dtype = tl.float64 if IS_FP64 else tl.float32
        acc = tl.zeros((BLOCK_C,), dtype=acc_dtype)

        # Order 1
        s1 = tl.load(r_ptr + 0 * stride_rptr_ord + in_idx)
        e1 = tl.load(r_ptr + 0 * stride_rptr_ord + in_idx + 1)
        for idx in range(s1, e1):
            a = tl.load(r1_a_ptr + idx).to(tl.int64)
            o = tl.load(r1_o_ptr + idx).to(tl.int64)
            val = tl.load(r1_v_ptr + idx)
            g = tl.load(g_base + o * stride_go, mask=c_mask, other=0.0)
            w = tl.load(w_base + a * stride_wa, mask=c_mask, other=0.0)
            acc += (val * g) * w

        # Order 2
        s2 = tl.load(r_ptr + 1 * stride_rptr_ord + in_idx)
        e2 = tl.load(r_ptr + 1 * stride_rptr_ord + in_idx + 1)
        for idx in range(s2, e2):
            a = tl.load(r2_a_ptr + idx).to(tl.int64)
            o = tl.load(r2_o_ptr + idx).to(tl.int64)
            j0 = tl.load(r2_j0_ptr + idx).to(tl.int64)
            val = tl.load(r2_v_ptr + idx)
            g = tl.load(g_base + o * stride_go, mask=c_mask, other=0.0)
            w = tl.load(w_base + a * stride_wa, mask=c_mask, other=0.0)
            x0 = tl.load(x_base + j0 * stride_xi, mask=c_mask, other=0.0)
            acc += (val * g * w) * x0

        # Order 3
        s3 = tl.load(r_ptr + 2 * stride_rptr_ord + in_idx)
        e3 = tl.load(r_ptr + 2 * stride_rptr_ord + in_idx + 1)
        for idx in range(s3, e3):
            a = tl.load(r3_a_ptr + idx).to(tl.int64)
            o = tl.load(r3_o_ptr + idx).to(tl.int64)
            j0 = tl.load(r3_j0_ptr + idx).to(tl.int64)
            j1 = tl.load(r3_j1_ptr + idx).to(tl.int64)
            val = tl.load(r3_v_ptr + idx)
            g = tl.load(g_base + o * stride_go, mask=c_mask, other=0.0)
            w = tl.load(w_base + a * stride_wa, mask=c_mask, other=0.0)
            x0 = tl.load(x_base + j0 * stride_xi, mask=c_mask, other=0.0)
            x1 = tl.load(x_base + j1 * stride_xi, mask=c_mask, other=0.0)
            acc += (val * g * w) * (x0 * x1)

        tl.store(
            gx_ptr + node * stride_xn + in_idx * stride_xi + c_offs,
            acc,
            mask=c_mask,
        )

    @triton.jit
    def _sym_contraction_grad_w_kernel(
        gy_ptr,
        x_ptr,
        elem_ptr,
        gw_ptr,
        p_ptr,
        p1_o_ptr,
        p1_i0_ptr,
        p1_v_ptr,
        p2_o_ptr,
        p2_i0_ptr,
        p2_i1_ptr,
        p2_v_ptr,
        p3_o_ptr,
        p3_i0_ptr,
        p3_i1_ptr,
        p3_i2_ptr,
        p3_v_ptr,
        stride_gn,
        stride_go,
        stride_xn,
        stride_xi,
        stride_wz,
        stride_wa,
        stride_pptr_ord,
        C,
        BLOCK_C: tl.constexpr,
        IS_FP64: tl.constexpr,
    ):
        node = tl.program_id(0).to(tl.int64)
        c_block = tl.program_id(1).to(tl.int64)
        path_idx = tl.program_id(2).to(tl.int64)

        c_offs = c_block * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < C

        z = tl.load(elem_ptr + node).to(tl.int64)
        g_base = gy_ptr + node * stride_gn + c_offs
        x_base = x_ptr + node * stride_xn + c_offs

        acc_dtype = tl.float64 if IS_FP64 else tl.float32
        acc = tl.zeros((BLOCK_C,), dtype=acc_dtype)

        # Order 1
        s1 = tl.load(p_ptr + 0 * stride_pptr_ord + path_idx)
        e1 = tl.load(p_ptr + 0 * stride_pptr_ord + path_idx + 1)
        for idx in range(s1, e1):
            o = tl.load(p1_o_ptr + idx).to(tl.int64)
            i0 = tl.load(p1_i0_ptr + idx).to(tl.int64)
            val = tl.load(p1_v_ptr + idx)
            g = tl.load(g_base + o * stride_go, mask=c_mask, other=0.0)
            x0 = tl.load(x_base + i0 * stride_xi, mask=c_mask, other=0.0)
            acc += (val * g) * x0

        # Order 2
        s2 = tl.load(p_ptr + 1 * stride_pptr_ord + path_idx)
        e2 = tl.load(p_ptr + 1 * stride_pptr_ord + path_idx + 1)
        for idx in range(s2, e2):
            o = tl.load(p2_o_ptr + idx).to(tl.int64)
            i0 = tl.load(p2_i0_ptr + idx).to(tl.int64)
            i1 = tl.load(p2_i1_ptr + idx).to(tl.int64)
            val = tl.load(p2_v_ptr + idx)
            g = tl.load(g_base + o * stride_go, mask=c_mask, other=0.0)
            x0 = tl.load(x_base + i0 * stride_xi, mask=c_mask, other=0.0)
            x1 = tl.load(x_base + i1 * stride_xi, mask=c_mask, other=0.0)
            acc += (val * g) * (x0 * x1)

        # Order 3
        s3 = tl.load(p_ptr + 2 * stride_pptr_ord + path_idx)
        e3 = tl.load(p_ptr + 2 * stride_pptr_ord + path_idx + 1)
        for idx in range(s3, e3):
            o = tl.load(p3_o_ptr + idx).to(tl.int64)
            i0 = tl.load(p3_i0_ptr + idx).to(tl.int64)
            i1 = tl.load(p3_i1_ptr + idx).to(tl.int64)
            i2 = tl.load(p3_i2_ptr + idx).to(tl.int64)
            val = tl.load(p3_v_ptr + idx)
            g = tl.load(g_base + o * stride_go, mask=c_mask, other=0.0)
            x0 = tl.load(x_base + i0 * stride_xi, mask=c_mask, other=0.0)
            x1 = tl.load(x_base + i1 * stride_xi, mask=c_mask, other=0.0)
            x2 = tl.load(x_base + i2 * stride_xi, mask=c_mask, other=0.0)
            acc += (val * g) * (x0 * x1 * x2)

        tl.atomic_add(
            gw_ptr + z * stride_wz + path_idx * stride_wa + c_offs, acc, mask=c_mask
        )

    @triton.jit
    def _sym_contraction_bwd2_dg_kernel(
        ggx_ptr,
        ggw_ptr,
        x_ptr,
        w_ptr,
        elem_ptr,
        dg_ptr,
        o_ptr,
        o1_a_ptr,
        o1_i0_ptr,
        o1_v_ptr,
        o2_a_ptr,
        o2_i0_ptr,
        o2_i1_ptr,
        o2_v_ptr,
        o3_a_ptr,
        o3_i0_ptr,
        o3_i1_ptr,
        o3_i2_ptr,
        o3_v_ptr,
        stride_xn,
        stride_xi,
        stride_wz,
        stride_wa,
        stride_gn,
        stride_go,
        stride_optr_ord,
        C,
        BLOCK_C: tl.constexpr,
        IS_FP64: tl.constexpr,
        HAS_GGX: tl.constexpr,
        HAS_GGW: tl.constexpr,
    ):
        node = tl.program_id(0).to(tl.int64)
        c_block = tl.program_id(1).to(tl.int64)
        out_idx = tl.program_id(2).to(tl.int64)

        c_offs = c_block * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < C

        z = tl.load(elem_ptr + node).to(tl.int64)
        x_base = x_ptr + node * stride_xn + c_offs
        ggx_base = ggx_ptr + node * stride_xn + c_offs
        w_base = w_ptr + z * stride_wz + c_offs
        ggw_base = ggw_ptr + z * stride_wz + c_offs

        acc_dtype = tl.float64 if IS_FP64 else tl.float32
        acc = tl.zeros((BLOCK_C,), dtype=acc_dtype)

        # Order 1
        s1 = tl.load(o_ptr + 0 * stride_optr_ord + out_idx)
        e1 = tl.load(o_ptr + 0 * stride_optr_ord + out_idx + 1)
        for idx in range(s1, e1):
            a = tl.load(o1_a_ptr + idx).to(tl.int64)
            i0 = tl.load(o1_i0_ptr + idx).to(tl.int64)
            val = tl.load(o1_v_ptr + idx)
            if HAS_GGX:
                w = tl.load(w_base + a * stride_wa, mask=c_mask, other=0.0)
                dx0 = tl.load(ggx_base + i0 * stride_xi, mask=c_mask, other=0.0)
                acc += (val * w) * dx0
            if HAS_GGW:
                dw = tl.load(ggw_base + a * stride_wa, mask=c_mask, other=0.0)
                x0 = tl.load(x_base + i0 * stride_xi, mask=c_mask, other=0.0)
                acc += (val * dw) * x0

        # Order 2
        s2 = tl.load(o_ptr + 1 * stride_optr_ord + out_idx)
        e2 = tl.load(o_ptr + 1 * stride_optr_ord + out_idx + 1)
        for idx in range(s2, e2):
            a = tl.load(o2_a_ptr + idx).to(tl.int64)
            i0 = tl.load(o2_i0_ptr + idx).to(tl.int64)
            i1 = tl.load(o2_i1_ptr + idx).to(tl.int64)
            val = tl.load(o2_v_ptr + idx)
            x0 = tl.load(x_base + i0 * stride_xi, mask=c_mask, other=0.0)
            x1 = tl.load(x_base + i1 * stride_xi, mask=c_mask, other=0.0)
            if HAS_GGX:
                w = tl.load(w_base + a * stride_wa, mask=c_mask, other=0.0)
                dx0 = tl.load(ggx_base + i0 * stride_xi, mask=c_mask, other=0.0)
                dx1 = tl.load(ggx_base + i1 * stride_xi, mask=c_mask, other=0.0)
                acc += (val * w) * (dx0 * x1 + x0 * dx1)
            if HAS_GGW:
                dw = tl.load(ggw_base + a * stride_wa, mask=c_mask, other=0.0)
                acc += (val * dw) * (x0 * x1)

        # Order 3
        s3 = tl.load(o_ptr + 2 * stride_optr_ord + out_idx)
        e3 = tl.load(o_ptr + 2 * stride_optr_ord + out_idx + 1)
        for idx in range(s3, e3):
            a = tl.load(o3_a_ptr + idx).to(tl.int64)
            i0 = tl.load(o3_i0_ptr + idx).to(tl.int64)
            i1 = tl.load(o3_i1_ptr + idx).to(tl.int64)
            i2 = tl.load(o3_i2_ptr + idx).to(tl.int64)
            val = tl.load(o3_v_ptr + idx)
            x0 = tl.load(x_base + i0 * stride_xi, mask=c_mask, other=0.0)
            x1 = tl.load(x_base + i1 * stride_xi, mask=c_mask, other=0.0)
            x2 = tl.load(x_base + i2 * stride_xi, mask=c_mask, other=0.0)
            if HAS_GGX:
                w = tl.load(w_base + a * stride_wa, mask=c_mask, other=0.0)
                dx0 = tl.load(ggx_base + i0 * stride_xi, mask=c_mask, other=0.0)
                dx1 = tl.load(ggx_base + i1 * stride_xi, mask=c_mask, other=0.0)
                dx2 = tl.load(ggx_base + i2 * stride_xi, mask=c_mask, other=0.0)
                acc += (val * w) * (dx0 * x1 * x2 + x0 * dx1 * x2 + x0 * x1 * dx2)
            if HAS_GGW:
                dw = tl.load(ggw_base + a * stride_wa, mask=c_mask, other=0.0)
                acc += (val * dw) * (x0 * x1 * x2)

        tl.store(
            dg_ptr + node * stride_gn + out_idx * stride_go + c_offs,
            acc,
            mask=c_mask,
        )

    @triton.jit
    def _sym_contraction_bwd2_dx_kernel(
        ggx_ptr,
        ggw_ptr,
        gy_ptr,
        x_ptr,
        w_ptr,
        elem_ptr,
        dx_ptr,
        r_ptr,
        r1_a_ptr,
        r1_o_ptr,
        r1_v_ptr,
        r2_a_ptr,
        r2_o_ptr,
        r2_j0_ptr,
        r2_v_ptr,
        r3_a_ptr,
        r3_o_ptr,
        r3_j0_ptr,
        r3_j1_ptr,
        r3_v_ptr,
        stride_gn,
        stride_go,
        stride_xn,
        stride_xi,
        stride_wz,
        stride_wa,
        stride_rptr_ord,
        C,
        BLOCK_C: tl.constexpr,
        IS_FP64: tl.constexpr,
        HAS_GGX: tl.constexpr,
        HAS_GGW: tl.constexpr,
    ):
        node = tl.program_id(0).to(tl.int64)
        c_block = tl.program_id(1).to(tl.int64)
        in_idx = tl.program_id(2).to(tl.int64)

        c_offs = c_block * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < C

        z = tl.load(elem_ptr + node).to(tl.int64)
        g_base = gy_ptr + node * stride_gn + c_offs
        x_base = x_ptr + node * stride_xn + c_offs
        ggx_base = ggx_ptr + node * stride_xn + c_offs
        w_base = w_ptr + z * stride_wz + c_offs
        ggw_base = ggw_ptr + z * stride_wz + c_offs

        acc_dtype = tl.float64 if IS_FP64 else tl.float32
        acc = tl.zeros((BLOCK_C,), dtype=acc_dtype)

        # Order 1: only gg_w contributes (2nd derivative of linear term w.r.t. x is 0)
        if HAS_GGW:
            s1 = tl.load(r_ptr + 0 * stride_rptr_ord + in_idx)
            e1 = tl.load(r_ptr + 0 * stride_rptr_ord + in_idx + 1)
            for idx in range(s1, e1):
                a = tl.load(r1_a_ptr + idx).to(tl.int64)
                o = tl.load(r1_o_ptr + idx).to(tl.int64)
                val = tl.load(r1_v_ptr + idx)
                g = tl.load(g_base + o * stride_go, mask=c_mask, other=0.0)
                dw = tl.load(ggw_base + a * stride_wa, mask=c_mask, other=0.0)
                acc += (val * g) * dw

        # Order 2
        s2 = tl.load(r_ptr + 1 * stride_rptr_ord + in_idx)
        e2 = tl.load(r_ptr + 1 * stride_rptr_ord + in_idx + 1)
        for idx in range(s2, e2):
            a = tl.load(r2_a_ptr + idx).to(tl.int64)
            o = tl.load(r2_o_ptr + idx).to(tl.int64)
            j0 = tl.load(r2_j0_ptr + idx).to(tl.int64)
            val = tl.load(r2_v_ptr + idx)
            g = tl.load(g_base + o * stride_go, mask=c_mask, other=0.0)
            if HAS_GGX:
                w = tl.load(w_base + a * stride_wa, mask=c_mask, other=0.0)
                dx0 = tl.load(ggx_base + j0 * stride_xi, mask=c_mask, other=0.0)
                acc += (val * g * w) * dx0
            if HAS_GGW:
                dw = tl.load(ggw_base + a * stride_wa, mask=c_mask, other=0.0)
                x0 = tl.load(x_base + j0 * stride_xi, mask=c_mask, other=0.0)
                acc += (val * g * dw) * x0

        # Order 3
        s3 = tl.load(r_ptr + 2 * stride_rptr_ord + in_idx)
        e3 = tl.load(r_ptr + 2 * stride_rptr_ord + in_idx + 1)
        for idx in range(s3, e3):
            a = tl.load(r3_a_ptr + idx).to(tl.int64)
            o = tl.load(r3_o_ptr + idx).to(tl.int64)
            j0 = tl.load(r3_j0_ptr + idx).to(tl.int64)
            j1 = tl.load(r3_j1_ptr + idx).to(tl.int64)
            val = tl.load(r3_v_ptr + idx)
            g = tl.load(g_base + o * stride_go, mask=c_mask, other=0.0)
            x0 = tl.load(x_base + j0 * stride_xi, mask=c_mask, other=0.0)
            x1 = tl.load(x_base + j1 * stride_xi, mask=c_mask, other=0.0)
            if HAS_GGX:
                w = tl.load(w_base + a * stride_wa, mask=c_mask, other=0.0)
                dx0 = tl.load(ggx_base + j0 * stride_xi, mask=c_mask, other=0.0)
                dx1 = tl.load(ggx_base + j1 * stride_xi, mask=c_mask, other=0.0)
                acc += (val * g * w) * (dx0 * x1 + x0 * dx1)
            if HAS_GGW:
                dw = tl.load(ggw_base + a * stride_wa, mask=c_mask, other=0.0)
                acc += (val * g * dw) * (x0 * x1)

        tl.store(
            dx_ptr + node * stride_xn + in_idx * stride_xi + c_offs,
            acc,
            mask=c_mask,
        )

    @triton.jit
    def _sym_contraction_bwd2_dw_kernel(
        ggx_ptr,
        gy_ptr,
        x_ptr,
        elem_ptr,
        dw_ptr,
        p_ptr,
        p1_o_ptr,
        p1_i0_ptr,
        p1_v_ptr,
        p2_o_ptr,
        p2_i0_ptr,
        p2_i1_ptr,
        p2_v_ptr,
        p3_o_ptr,
        p3_i0_ptr,
        p3_i1_ptr,
        p3_i2_ptr,
        p3_v_ptr,
        stride_gn,
        stride_go,
        stride_xn,
        stride_xi,
        stride_wz,
        stride_wa,
        stride_pptr_ord,
        C,
        BLOCK_C: tl.constexpr,
        IS_FP64: tl.constexpr,
    ):
        node = tl.program_id(0).to(tl.int64)
        c_block = tl.program_id(1).to(tl.int64)
        path_idx = tl.program_id(2).to(tl.int64)

        c_offs = c_block * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < C

        z = tl.load(elem_ptr + node).to(tl.int64)
        g_base = gy_ptr + node * stride_gn + c_offs
        x_base = x_ptr + node * stride_xn + c_offs
        ggx_base = ggx_ptr + node * stride_xn + c_offs

        acc_dtype = tl.float64 if IS_FP64 else tl.float32
        acc = tl.zeros((BLOCK_C,), dtype=acc_dtype)

        # Order 1
        s1 = tl.load(p_ptr + 0 * stride_pptr_ord + path_idx)
        e1 = tl.load(p_ptr + 0 * stride_pptr_ord + path_idx + 1)
        for idx in range(s1, e1):
            o = tl.load(p1_o_ptr + idx).to(tl.int64)
            i0 = tl.load(p1_i0_ptr + idx).to(tl.int64)
            val = tl.load(p1_v_ptr + idx)
            g = tl.load(g_base + o * stride_go, mask=c_mask, other=0.0)
            dx0 = tl.load(ggx_base + i0 * stride_xi, mask=c_mask, other=0.0)
            acc += (val * g) * dx0

        # Order 2
        s2 = tl.load(p_ptr + 1 * stride_pptr_ord + path_idx)
        e2 = tl.load(p_ptr + 1 * stride_pptr_ord + path_idx + 1)
        for idx in range(s2, e2):
            o = tl.load(p2_o_ptr + idx).to(tl.int64)
            i0 = tl.load(p2_i0_ptr + idx).to(tl.int64)
            i1 = tl.load(p2_i1_ptr + idx).to(tl.int64)
            val = tl.load(p2_v_ptr + idx)
            g = tl.load(g_base + o * stride_go, mask=c_mask, other=0.0)
            x0 = tl.load(x_base + i0 * stride_xi, mask=c_mask, other=0.0)
            x1 = tl.load(x_base + i1 * stride_xi, mask=c_mask, other=0.0)
            dx0 = tl.load(ggx_base + i0 * stride_xi, mask=c_mask, other=0.0)
            dx1 = tl.load(ggx_base + i1 * stride_xi, mask=c_mask, other=0.0)
            acc += (val * g) * (dx0 * x1 + x0 * dx1)

        # Order 3
        s3 = tl.load(p_ptr + 2 * stride_pptr_ord + path_idx)
        e3 = tl.load(p_ptr + 2 * stride_pptr_ord + path_idx + 1)
        for idx in range(s3, e3):
            o = tl.load(p3_o_ptr + idx).to(tl.int64)
            i0 = tl.load(p3_i0_ptr + idx).to(tl.int64)
            i1 = tl.load(p3_i1_ptr + idx).to(tl.int64)
            i2 = tl.load(p3_i2_ptr + idx).to(tl.int64)
            val = tl.load(p3_v_ptr + idx)
            g = tl.load(g_base + o * stride_go, mask=c_mask, other=0.0)
            x0 = tl.load(x_base + i0 * stride_xi, mask=c_mask, other=0.0)
            x1 = tl.load(x_base + i1 * stride_xi, mask=c_mask, other=0.0)
            x2 = tl.load(x_base + i2 * stride_xi, mask=c_mask, other=0.0)
            dx0 = tl.load(ggx_base + i0 * stride_xi, mask=c_mask, other=0.0)
            dx1 = tl.load(ggx_base + i1 * stride_xi, mask=c_mask, other=0.0)
            dx2 = tl.load(ggx_base + i2 * stride_xi, mask=c_mask, other=0.0)
            acc += (val * g) * (dx0 * x1 * x2 + x0 * dx1 * x2 + x0 * x1 * dx2)

        tl.atomic_add(
            dw_ptr + z * stride_wz + path_idx * stride_wa + c_offs, acc, mask=c_mask
        )

    @triton.jit
    def _tp_conv_fwd_kernel(
        x_ptr,
        e_ptr,
        r_ptr,
        sender_ptr,
        receiver_ptr,
        y_ptr,
        co_ptr,
        co_p_ptr,
        co_i_ptr,
        co_j_ptr,
        co_v_ptr,
        stride_xn,
        stride_xi,
        stride_ee,
        stride_re,
        stride_rp,
        stride_yn,
        stride_yo,
        C,
        DIM_OUT: tl.constexpr,
        BLOCK_C: tl.constexpr,
        IS_FP64: tl.constexpr,
    ):
        edge = tl.program_id(0).to(tl.int64)
        c_block = tl.program_id(1).to(tl.int64)

        c_offs = c_block * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < C

        s = tl.load(sender_ptr + edge).to(tl.int64)
        r = tl.load(receiver_ptr + edge).to(tl.int64)
        x_base = x_ptr + s * stride_xn + c_offs
        e_base = e_ptr + edge * stride_ee
        r_base = r_ptr + edge * stride_re + c_offs
        y_base = y_ptr + r * stride_yn + c_offs

        acc_dtype = tl.float64 if IS_FP64 else tl.float32
        for o in range(DIM_OUT):
            start = tl.load(co_ptr + o)
            end = tl.load(co_ptr + o + 1)
            if start < end:
                acc = tl.zeros((BLOCK_C,), dtype=acc_dtype)
                for k in range(start, end):
                    p = tl.load(co_p_ptr + k).to(tl.int64)
                    i = tl.load(co_i_ptr + k).to(tl.int64)
                    j = tl.load(co_j_ptr + k).to(tl.int64)
                    val = tl.load(co_v_ptr + k)
                    ej = tl.load(e_base + j)
                    rp = tl.load(r_base + p * stride_rp, mask=c_mask, other=0.0)
                    xi = tl.load(x_base + i * stride_xi, mask=c_mask, other=0.0)
                    acc += (val * ej) * rp * xi
                tl.atomic_add(y_base + o * stride_yo, acc, mask=c_mask)

    @triton.jit
    def _tp_conv_bwd_kernel(
        gy_ptr,
        x_ptr,
        e_ptr,
        r_ptr,
        sender_ptr,
        receiver_ptr,
        gx_ptr,
        ge_ptr,
        gr_ptr,
        ci_ptr,
        ci_p_ptr,
        ci_o_ptr,
        ci_j_ptr,
        ci_v_ptr,
        cp_ptr,
        cp_o_ptr,
        cp_i_ptr,
        cp_j_ptr,
        cp_v_ptr,
        cj_ptr,
        cj_p_ptr,
        cj_o_ptr,
        cj_i_ptr,
        cj_v_ptr,
        stride_gn,
        stride_go,
        stride_xn,
        stride_xi,
        stride_ee,
        stride_re,
        stride_rp,
        C,
        DIM_IN: tl.constexpr,
        N_PATHS: tl.constexpr,
        DIM_EDGE: tl.constexpr,
        BLOCK_C: tl.constexpr,
        IS_FP64: tl.constexpr,
    ):
        edge = tl.program_id(0).to(tl.int64)
        c_block = tl.program_id(1).to(tl.int64)

        c_offs = c_block * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < C

        s = tl.load(sender_ptr + edge).to(tl.int64)
        r = tl.load(receiver_ptr + edge).to(tl.int64)
        g_base = gy_ptr + r * stride_gn + c_offs
        x_base = x_ptr + s * stride_xn + c_offs
        e_base = e_ptr + edge * stride_ee
        r_base = r_ptr + edge * stride_re + c_offs
        gx_base = gx_ptr + s * stride_xn + c_offs
        gr_base = gr_ptr + edge * stride_re + c_offs
        ge_base = ge_ptr + edge * stride_ee

        acc_dtype = tl.float64 if IS_FP64 else tl.float32

        # 1. grad_x
        for i_out in range(DIM_IN):
            start = tl.load(ci_ptr + i_out)
            end = tl.load(ci_ptr + i_out + 1)
            if start < end:
                acc = tl.zeros((BLOCK_C,), dtype=acc_dtype)
                for k in range(start, end):
                    p_idx = tl.load(ci_p_ptr + k).to(tl.int64)
                    o_idx = tl.load(ci_o_ptr + k).to(tl.int64)
                    j_idx = tl.load(ci_j_ptr + k).to(tl.int64)
                    val = tl.load(ci_v_ptr + k)
                    ej = tl.load(e_base + j_idx)
                    rp = tl.load(r_base + p_idx * stride_rp, mask=c_mask, other=0.0)
                    go = tl.load(g_base + o_idx * stride_go, mask=c_mask, other=0.0)
                    acc += (val * ej) * rp * go
                tl.atomic_add(gx_base + i_out * stride_xi, acc, mask=c_mask)

        # 2. grad_radial (unique per edge, no atomics!)
        for p_out in range(N_PATHS):
            start = tl.load(cp_ptr + p_out)
            end = tl.load(cp_ptr + p_out + 1)
            acc = tl.zeros((BLOCK_C,), dtype=acc_dtype)
            for k in range(start, end):
                o_idx2 = tl.load(cp_o_ptr + k).to(tl.int64)
                i_idx2 = tl.load(cp_i_ptr + k).to(tl.int64)
                j_idx2 = tl.load(cp_j_ptr + k).to(tl.int64)
                val = tl.load(cp_v_ptr + k)
                ej = tl.load(e_base + j_idx2)
                xi = tl.load(x_base + i_idx2 * stride_xi, mask=c_mask, other=0.0)
                go = tl.load(g_base + o_idx2 * stride_go, mask=c_mask, other=0.0)
                acc += (val * ej) * xi * go
            tl.store(gr_base + p_out * stride_rp, acc, mask=c_mask)

        # 3. grad_edge_attr (reduce across channels)
        for j_out in range(DIM_EDGE):
            start = tl.load(cj_ptr + j_out)
            end = tl.load(cj_ptr + j_out + 1)
            if start < end:
                acc = tl.zeros((BLOCK_C,), dtype=acc_dtype)
                for k in range(start, end):
                    p_idx3 = tl.load(cj_p_ptr + k).to(tl.int64)
                    o_idx3 = tl.load(cj_o_ptr + k).to(tl.int64)
                    i_idx3 = tl.load(cj_i_ptr + k).to(tl.int64)
                    val = tl.load(cj_v_ptr + k)
                    rp = tl.load(r_base + p_idx3 * stride_rp, mask=c_mask, other=0.0)
                    xi = tl.load(x_base + i_idx3 * stride_xi, mask=c_mask, other=0.0)
                    go = tl.load(g_base + o_idx3 * stride_go, mask=c_mask, other=0.0)
                    acc += val * rp * xi * go
                scalar = tl.sum(acc, axis=0)
                tl.atomic_add(ge_base + j_out, scalar)
else:
    _sym_contraction_fwd_kernel: Any = None
    _sym_contraction_grad_x_kernel: Any = None
    _sym_contraction_grad_w_kernel: Any = None
    _sym_contraction_bwd2_dg_kernel: Any = None
    _sym_contraction_bwd2_dx_kernel: Any = None
    _sym_contraction_bwd2_dw_kernel: Any = None
    _tp_conv_fwd_kernel: Any = None
    _tp_conv_bwd_kernel: Any = None


# ---------------------------------------------------------------------------
# Custom Op Registrations (Forward, 1st Backward, 2nd Backward)
# ---------------------------------------------------------------------------


@torch.library.custom_op("mace::triton_sym_contraction_fwd", mutates_args=())
def triton_sym_contraction_fwd(
    x: Tensor,
    weight: Tensor,
    element: Tensor,
    o_ptr: Tensor,
    o1_idx: Tensor,
    o1_v: Tensor,
    o2_idx: Tensor,
    o2_v: Tensor,
    o3_idx: Tensor,
    o3_v: Tensor,
    p_ptr: Tensor,
    p1_idx: Tensor,
    p1_v: Tensor,
    p2_idx: Tensor,
    p2_v: Tensor,
    p3_idx: Tensor,
    p3_v: Tensor,
    r_ptr: Tensor,
    r1_idx: Tensor,
    r1_v: Tensor,
    r2_idx: Tensor,
    r2_v: Tensor,
    r3_idx: Tensor,
    r3_v: Tensor,
    dim_out: int,
) -> Tensor:
    """Fused sparse Triton symmetric contraction.

    Args:
        x: ``[n_nodes, dim_in, num_features]`` contiguous tensor.
        weight: ``[num_elements, n_paths_total, num_features]`` contiguous.
        element: ``[n_nodes]``, int64.
        o_ptr .. r3_v: Precomputed sparse Clebsch-Gordan CSR index/value tables.
        dim_out: Total output component count, as a plain int.

    Returns:
        ``[n_nodes, dim_out, num_features]``.
    """
    n_nodes, _, num_features = x.shape
    with torch.cuda.device(x.device):
        y = x.new_zeros((n_nodes, dim_out, num_features))
        if n_nodes == 0 or dim_out == 0 or num_features == 0 or weight.shape[1] == 0:
            return y
        if not TRITON_AVAILABLE or triton is None:
            raise RuntimeError("Triton is not available")

        x_c = x.contiguous()
        w_c = weight.contiguous()
        elem_c = element.contiguous()
        block_c = _pick_block_c(num_features)
        grid = (n_nodes, triton.cdiv(num_features, block_c), dim_out)
        _sym_contraction_fwd_kernel[grid](
            x_c,
            w_c,
            elem_c,
            y,
            o_ptr,
            o1_idx[0],
            o1_idx[1],
            o1_v,
            o2_idx[0],
            o2_idx[1],
            o2_idx[2],
            o2_v,
            o3_idx[0],
            o3_idx[1],
            o3_idx[2],
            o3_idx[3],
            o3_v,
            x_c.stride(0),
            x_c.stride(1),
            w_c.stride(0),
            w_c.stride(1),
            y.stride(0),
            y.stride(1),
            o_ptr.stride(0),
            num_features,
            BLOCK_C=block_c,
            IS_FP64=(x_c.dtype == torch.float64),
        )
        return y


@triton_sym_contraction_fwd.register_fake
def _(
    x: Tensor,
    weight: Tensor,
    element: Tensor,
    o_ptr: Tensor,
    o1_idx: Tensor,
    o1_v: Tensor,
    o2_idx: Tensor,
    o2_v: Tensor,
    o3_idx: Tensor,
    o3_v: Tensor,
    p_ptr: Tensor,
    p1_idx: Tensor,
    p1_v: Tensor,
    p2_idx: Tensor,
    p2_v: Tensor,
    p3_idx: Tensor,
    p3_v: Tensor,
    r_ptr: Tensor,
    r1_idx: Tensor,
    r1_v: Tensor,
    r2_idx: Tensor,
    r2_v: Tensor,
    r3_idx: Tensor,
    r3_v: Tensor,
    dim_out: int,
) -> Tensor:
    return x.new_empty((x.shape[0], dim_out, x.shape[2]))


@torch.library.custom_op("mace::triton_sym_contraction_bwd", mutates_args=())
def triton_sym_contraction_bwd(
    grad_y: Tensor,
    x: Tensor,
    weight: Tensor,
    element: Tensor,
    o_ptr: Tensor,
    o1_idx: Tensor,
    o1_v: Tensor,
    o2_idx: Tensor,
    o2_v: Tensor,
    o3_idx: Tensor,
    o3_v: Tensor,
    p_ptr: Tensor,
    p1_idx: Tensor,
    p1_v: Tensor,
    p2_idx: Tensor,
    p2_v: Tensor,
    p3_idx: Tensor,
    p3_v: Tensor,
    r_ptr: Tensor,
    r1_idx: Tensor,
    r1_v: Tensor,
    r2_idx: Tensor,
    r2_v: Tensor,
    r3_idx: Tensor,
    r3_v: Tensor,
) -> tuple[Tensor, Tensor]:
    """First-order backward of ``triton_sym_contraction_fwd``."""
    n_nodes, dim_in, num_features = x.shape
    num_paths = weight.shape[1]
    with torch.cuda.device(x.device):
        grad_x = x.new_zeros((n_nodes, dim_in, num_features))
        grad_w = weight.new_zeros(weight.shape)
        if n_nodes == 0 or num_paths == 0 or num_features == 0:
            return grad_x, grad_w
        if not TRITON_AVAILABLE or triton is None:
            raise RuntimeError("Triton is not available")

        gy_c = grad_y.contiguous()
        x_c = x.contiguous()
        w_c = weight.contiguous()
        elem_c = element.contiguous()
        block_c = _pick_block_c(num_features)
        n_c_blocks = triton.cdiv(num_features, block_c)
        is_fp64 = x_c.dtype == torch.float64

        if dim_in > 0:
            _sym_contraction_grad_x_kernel[(n_nodes, n_c_blocks, dim_in)](
                gy_c,
                x_c,
                w_c,
                elem_c,
                grad_x,
                r_ptr,
                r1_idx[0],
                r1_idx[1],
                r1_v,
                r2_idx[0],
                r2_idx[1],
                r2_idx[2],
                r2_v,
                r3_idx[0],
                r3_idx[1],
                r3_idx[2],
                r3_idx[3],
                r3_v,
                gy_c.stride(0),
                gy_c.stride(1),
                x_c.stride(0),
                x_c.stride(1),
                w_c.stride(0),
                w_c.stride(1),
                r_ptr.stride(0),
                num_features,
                BLOCK_C=block_c,
                IS_FP64=is_fp64,
            )

        _sym_contraction_grad_w_kernel[(n_nodes, n_c_blocks, num_paths)](
            gy_c,
            x_c,
            elem_c,
            grad_w,
            p_ptr,
            p1_idx[0],
            p1_idx[1],
            p1_v,
            p2_idx[0],
            p2_idx[1],
            p2_idx[2],
            p2_v,
            p3_idx[0],
            p3_idx[1],
            p3_idx[2],
            p3_idx[3],
            p3_v,
            gy_c.stride(0),
            gy_c.stride(1),
            x_c.stride(0),
            x_c.stride(1),
            grad_w.stride(0),
            grad_w.stride(1),
            p_ptr.stride(0),
            num_features,
            BLOCK_C=block_c,
            IS_FP64=is_fp64,
        )
        return grad_x, grad_w


@triton_sym_contraction_bwd.register_fake
def _(
    grad_y: Tensor,
    x: Tensor,
    weight: Tensor,
    element: Tensor,
    o_ptr: Tensor,
    o1_idx: Tensor,
    o1_v: Tensor,
    o2_idx: Tensor,
    o2_v: Tensor,
    o3_idx: Tensor,
    o3_v: Tensor,
    p_ptr: Tensor,
    p1_idx: Tensor,
    p1_v: Tensor,
    p2_idx: Tensor,
    p2_v: Tensor,
    p3_idx: Tensor,
    p3_v: Tensor,
    r_ptr: Tensor,
    r1_idx: Tensor,
    r1_v: Tensor,
    r2_idx: Tensor,
    r2_v: Tensor,
    r3_idx: Tensor,
    r3_v: Tensor,
) -> tuple[Tensor, Tensor]:
    return x.new_empty(x.shape), weight.new_empty(weight.shape)


@torch.library.custom_op("mace::triton_sym_contraction_bwd2", mutates_args=())
def triton_sym_contraction_bwd2(
    gg_x: Tensor,
    gg_w: Tensor,
    grad_y: Tensor,
    x: Tensor,
    weight: Tensor,
    element: Tensor,
    o_ptr: Tensor,
    o1_idx: Tensor,
    o1_v: Tensor,
    o2_idx: Tensor,
    o2_v: Tensor,
    o3_idx: Tensor,
    o3_v: Tensor,
    p_ptr: Tensor,
    p1_idx: Tensor,
    p1_v: Tensor,
    p2_idx: Tensor,
    p2_v: Tensor,
    p3_idx: Tensor,
    p3_v: Tensor,
    r_ptr: Tensor,
    r1_idx: Tensor,
    r1_v: Tensor,
    r2_idx: Tensor,
    r2_v: Tensor,
    r3_idx: Tensor,
    r3_v: Tensor,
    has_gg_x: bool,
    has_gg_w: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """Second-order backward of ``triton_sym_contraction_fwd``."""
    n_nodes, dim_in, num_features = x.shape
    dim_out = grad_y.shape[1]
    num_paths = weight.shape[1]

    with torch.cuda.device(x.device):
        d_grad_y = grad_y.new_zeros(grad_y.shape)
        d_x = x.new_zeros(x.shape)
        d_w = weight.new_zeros(weight.shape)
        if (
            n_nodes == 0
            or num_paths == 0
            or num_features == 0
            or (not has_gg_x and not has_gg_w)
        ):
            return d_grad_y, d_x, d_w
        if not TRITON_AVAILABLE or triton is None:
            raise RuntimeError("Triton is not available")

        ggx_c = gg_x.contiguous()
        ggw_c = gg_w.contiguous()
        gy_c = grad_y.contiguous()
        x_c = x.contiguous()
        w_c = weight.contiguous()
        elem_c = element.contiguous()
        block_c = _pick_block_c(num_features)
        n_c_blocks = triton.cdiv(num_features, block_c)
        is_fp64 = x_c.dtype == torch.float64

        if dim_out > 0:
            _sym_contraction_bwd2_dg_kernel[(n_nodes, n_c_blocks, dim_out)](
                ggx_c,
                ggw_c,
                x_c,
                w_c,
                elem_c,
                d_grad_y,
                o_ptr,
                o1_idx[0],
                o1_idx[1],
                o1_v,
                o2_idx[0],
                o2_idx[1],
                o2_idx[2],
                o2_v,
                o3_idx[0],
                o3_idx[1],
                o3_idx[2],
                o3_idx[3],
                o3_v,
                x_c.stride(0),
                x_c.stride(1),
                w_c.stride(0),
                w_c.stride(1),
                d_grad_y.stride(0),
                d_grad_y.stride(1),
                o_ptr.stride(0),
                num_features,
                BLOCK_C=block_c,
                IS_FP64=is_fp64,
                HAS_GGX=has_gg_x,
                HAS_GGW=has_gg_w,
            )

        if dim_in > 0:
            _sym_contraction_bwd2_dx_kernel[(n_nodes, n_c_blocks, dim_in)](
                ggx_c,
                ggw_c,
                gy_c,
                x_c,
                w_c,
                elem_c,
                d_x,
                r_ptr,
                r1_idx[0],
                r1_idx[1],
                r1_v,
                r2_idx[0],
                r2_idx[1],
                r2_idx[2],
                r2_v,
                r3_idx[0],
                r3_idx[1],
                r3_idx[2],
                r3_idx[3],
                r3_v,
                gy_c.stride(0),
                gy_c.stride(1),
                x_c.stride(0),
                x_c.stride(1),
                w_c.stride(0),
                w_c.stride(1),
                r_ptr.stride(0),
                num_features,
                BLOCK_C=block_c,
                IS_FP64=is_fp64,
                HAS_GGX=has_gg_x,
                HAS_GGW=has_gg_w,
            )

        if has_gg_x:
            _sym_contraction_bwd2_dw_kernel[(n_nodes, n_c_blocks, num_paths)](
                ggx_c,
                gy_c,
                x_c,
                elem_c,
                d_w,
                p_ptr,
                p1_idx[0],
                p1_idx[1],
                p1_v,
                p2_idx[0],
                p2_idx[1],
                p2_idx[2],
                p2_v,
                p3_idx[0],
                p3_idx[1],
                p3_idx[2],
                p3_idx[3],
                p3_v,
                gy_c.stride(0),
                gy_c.stride(1),
                x_c.stride(0),
                x_c.stride(1),
                d_w.stride(0),
                d_w.stride(1),
                p_ptr.stride(0),
                num_features,
                BLOCK_C=block_c,
                IS_FP64=is_fp64,
            )

        return d_grad_y, d_x, d_w


@triton_sym_contraction_bwd2.register_fake
def _(
    gg_x: Tensor,
    gg_w: Tensor,
    grad_y: Tensor,
    x: Tensor,
    weight: Tensor,
    element: Tensor,
    o_ptr: Tensor,
    o1_idx: Tensor,
    o1_v: Tensor,
    o2_idx: Tensor,
    o2_v: Tensor,
    o3_idx: Tensor,
    o3_v: Tensor,
    p_ptr: Tensor,
    p1_idx: Tensor,
    p1_v: Tensor,
    p2_idx: Tensor,
    p2_v: Tensor,
    p3_idx: Tensor,
    p3_v: Tensor,
    r_ptr: Tensor,
    r1_idx: Tensor,
    r1_v: Tensor,
    r2_idx: Tensor,
    r2_v: Tensor,
    r3_idx: Tensor,
    r3_v: Tensor,
    has_gg_x: bool,
    has_gg_w: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    return (
        grad_y.new_empty(grad_y.shape),
        x.new_empty(x.shape),
        weight.new_empty(weight.shape),
    )


def _fwd_setup(ctx, inputs, output) -> None:
    # inputs: (x, weight, element, o_ptr..r3_v, dim_out)
    ctx.save_for_backward(*inputs[:-1])


def _fwd_backward(ctx, grad_y: Tensor):
    saved = ctx.saved_tensors
    grad_x, grad_w = triton_sym_contraction_bwd(grad_y, *saved)
    return (grad_x, grad_w) + (None,) * (len(saved) - 1)


triton_sym_contraction_fwd.register_autograd(_fwd_backward, setup_context=_fwd_setup)


def _bwd_setup(ctx, inputs, output) -> None:
    # inputs: (grad_y, x, weight, element, o_ptr..r3_v)
    ctx.save_for_backward(*inputs)


def _bwd_backward(ctx, gg_x: Tensor | None, gg_w: Tensor | None):
    saved = ctx.saved_tensors
    x, weight = saved[1], saved[2]
    has_gg_x = gg_x is not None
    has_gg_w = gg_w is not None
    gg_x_t = gg_x if has_gg_x else x.new_zeros(x.shape)
    gg_w_t = gg_w if has_gg_w else weight.new_zeros(weight.shape)
    d_grad_y, d_x, d_w = triton_sym_contraction_bwd2(
        gg_x_t, gg_w_t, *saved, has_gg_x, has_gg_w
    )
    return (d_grad_y, d_x, d_w) + (None,) * (len(saved) - 3)


triton_sym_contraction_bwd.register_autograd(_bwd_backward, setup_context=_bwd_setup)


# ---------------------------------------------------------------------------
# Custom Op Registrations: Channelwise TP Convolution (Forward + Backward)
# ---------------------------------------------------------------------------


@torch.library.custom_op("mace::triton_tp_conv_fwd", mutates_args=())
def triton_tp_conv_fwd(
    x: Tensor,
    edge_attr: Tensor,
    radial: Tensor,
    sender: Tensor,
    receiver: Tensor,
    co_ptr: Tensor,
    co_idx: Tensor,
    co_v: Tensor,
    ci_ptr: Tensor,
    ci_idx: Tensor,
    ci_v: Tensor,
    cp_ptr: Tensor,
    cp_idx: Tensor,
    cp_v: Tensor,
    cj_ptr: Tensor,
    cj_idx: Tensor,
    cj_v: Tensor,
    num_nodes: int,
    dim_out: int,
) -> Tensor:
    """Fused sparse Triton channelwise tensor-product convolution + scatter-add.

    Args:
        x: ``[n_nodes, dim_in, num_features]`` contiguous.
        edge_attr: ``[n_edges, dim_edge]`` contiguous.
        radial: ``[n_edges, n_paths, num_features]`` contiguous.
        sender: ``[n_edges]``, int64.
        receiver: ``[n_edges]``, int64.
        co_ptr .. cj_v: Precomputed sparse Clebsch-Gordan CSR tables.
        num_nodes: Node count as a plain int.
        dim_out: Sum of output path dimensions as a plain int.

    Returns:
        ``[num_nodes, dim_out, num_features]``.
    """
    n_edges = edge_attr.shape[0]
    num_features = x.shape[2]
    with torch.cuda.device(x.device):
        y = x.new_zeros((num_nodes, dim_out, num_features))
        if n_edges == 0 or num_nodes == 0 or dim_out == 0 or num_features == 0:
            return y
        if not TRITON_AVAILABLE or triton is None:
            raise RuntimeError("Triton is not available")

        x_c = x.contiguous()
        e_c = edge_attr.contiguous()
        r_c = radial.contiguous()
        s_c = sender.contiguous()
        rec_c = receiver.contiguous()
        block_c = _pick_block_c(num_features)
        grid = (n_edges, triton.cdiv(num_features, block_c))
        _tp_conv_fwd_kernel[grid](
            x_c,
            e_c,
            r_c,
            s_c,
            rec_c,
            y,
            co_ptr,
            co_idx[0],
            co_idx[1],
            co_idx[2],
            co_v,
            x_c.stride(0),
            x_c.stride(1),
            e_c.stride(0),
            r_c.stride(0),
            r_c.stride(1),
            y.stride(0),
            y.stride(1),
            num_features,
            DIM_OUT=dim_out,
            BLOCK_C=block_c,
            IS_FP64=(x_c.dtype == torch.float64),
        )
        return y


@triton_tp_conv_fwd.register_fake
def _(
    x: Tensor,
    edge_attr: Tensor,
    radial: Tensor,
    sender: Tensor,
    receiver: Tensor,
    co_ptr: Tensor,
    co_idx: Tensor,
    co_v: Tensor,
    ci_ptr: Tensor,
    ci_idx: Tensor,
    ci_v: Tensor,
    cp_ptr: Tensor,
    cp_idx: Tensor,
    cp_v: Tensor,
    cj_ptr: Tensor,
    cj_idx: Tensor,
    cj_v: Tensor,
    num_nodes: int,
    dim_out: int,
) -> Tensor:
    return x.new_empty((num_nodes, dim_out, x.shape[2]))


@torch.library.custom_op("mace::triton_tp_conv_bwd", mutates_args=())
def triton_tp_conv_bwd(
    grad_y: Tensor,
    x: Tensor,
    edge_attr: Tensor,
    radial: Tensor,
    sender: Tensor,
    receiver: Tensor,
    co_ptr: Tensor,
    co_idx: Tensor,
    co_v: Tensor,
    ci_ptr: Tensor,
    ci_idx: Tensor,
    ci_v: Tensor,
    cp_ptr: Tensor,
    cp_idx: Tensor,
    cp_v: Tensor,
    cj_ptr: Tensor,
    cj_idx: Tensor,
    cj_v: Tensor,
    num_nodes: int,
    dim_out: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """First-order backward of ``triton_tp_conv_fwd``."""
    n_edges = edge_attr.shape[0]
    dim_in = x.shape[1]
    num_features = x.shape[2]
    n_paths = radial.shape[1]
    dim_edge = edge_attr.shape[1]

    with torch.cuda.device(x.device):
        grad_x = x.new_zeros(x.shape)
        grad_e = edge_attr.new_zeros(edge_attr.shape)
        grad_r = radial.new_zeros(radial.shape)
        if n_edges == 0 or num_nodes == 0 or dim_out == 0 or num_features == 0:
            return grad_x, grad_e, grad_r
        if not TRITON_AVAILABLE or triton is None:
            raise RuntimeError("Triton is not available")

        gy_c = grad_y.contiguous()
        x_c = x.contiguous()
        e_c = edge_attr.contiguous()
        r_c = radial.contiguous()
        s_c = sender.contiguous()
        rec_c = receiver.contiguous()
        block_c = _pick_block_c(num_features)
        grid = (n_edges, triton.cdiv(num_features, block_c))
        _tp_conv_bwd_kernel[grid](
            gy_c,
            x_c,
            e_c,
            r_c,
            s_c,
            rec_c,
            grad_x,
            grad_e,
            grad_r,
            ci_ptr,
            ci_idx[0],
            ci_idx[1],
            ci_idx[2],
            ci_v,
            cp_ptr,
            cp_idx[0],
            cp_idx[1],
            cp_idx[2],
            cp_v,
            cj_ptr,
            cj_idx[0],
            cj_idx[1],
            cj_idx[2],
            cj_v,
            gy_c.stride(0),
            gy_c.stride(1),
            x_c.stride(0),
            x_c.stride(1),
            e_c.stride(0),
            r_c.stride(0),
            r_c.stride(1),
            num_features,
            DIM_IN=dim_in,
            N_PATHS=n_paths,
            DIM_EDGE=dim_edge,
            BLOCK_C=block_c,
            IS_FP64=(x_c.dtype == torch.float64),
        )
        return grad_x, grad_e, grad_r


@triton_tp_conv_bwd.register_fake
def _(
    grad_y: Tensor,
    x: Tensor,
    edge_attr: Tensor,
    radial: Tensor,
    sender: Tensor,
    receiver: Tensor,
    co_ptr: Tensor,
    co_idx: Tensor,
    co_v: Tensor,
    ci_ptr: Tensor,
    ci_idx: Tensor,
    ci_v: Tensor,
    cp_ptr: Tensor,
    cp_idx: Tensor,
    cp_v: Tensor,
    cj_ptr: Tensor,
    cj_idx: Tensor,
    cj_v: Tensor,
    num_nodes: int,
    dim_out: int,
) -> tuple[Tensor, Tensor, Tensor]:
    return (
        x.new_empty(x.shape),
        edge_attr.new_empty(edge_attr.shape),
        radial.new_empty(radial.shape),
    )


def _tp_conv_fwd_setup(ctx, inputs, output) -> None:
    ctx.save_for_backward(*inputs[:-2])
    ctx.num_nodes = inputs[-2]
    ctx.dim_out = inputs[-1]


def _tp_conv_fwd_backward(ctx, grad_y: Tensor):
    saved = ctx.saved_tensors
    grad_x, grad_e, grad_r = triton_tp_conv_bwd(
        grad_y, *saved, ctx.num_nodes, ctx.dim_out
    )
    return (grad_x, grad_e, grad_r) + (None,) * (len(saved) - 1)


triton_tp_conv_fwd.register_autograd(
    _tp_conv_fwd_backward, setup_context=_tp_conv_fwd_setup
)


def _tp_conv_bwd_setup(ctx, inputs, output) -> None:
    ctx.save_for_backward(*inputs[:-2])
    ctx.num_nodes = inputs[-2]
    ctx.dim_out = inputs[-1]


def _tp_conv_bwd_backward(
    ctx,
    gg_x: Tensor | None,
    gg_e: Tensor | None,
    gg_r: Tensor | None,
):
    saved = ctx.saved_tensors
    grad_y, x, edge_attr, radial = saved[0], saved[1], saved[2], saved[3]
    rest = saved[4:]  # sender, receiver, co_ptr..cj_v
    num_nodes = ctx.num_nodes
    dim_out = ctx.dim_out

    d_gy = grad_y.new_zeros(grad_y.shape)
    d_x = x.new_zeros(x.shape)
    d_e = edge_attr.new_zeros(edge_attr.shape)
    d_r = radial.new_zeros(radial.shape)

    # Because the op is strictly trilinear in (x, edge_attr, radial), the
    # second-order backward decomposes cleanly into calls to fwd and bwd.
    if gg_x is not None:
        d_gy = d_gy + triton_tp_conv_fwd(
            gg_x, edge_attr, radial, *rest, num_nodes, dim_out
        )
        _, de_1, dr_1 = triton_tp_conv_bwd(
            grad_y, gg_x, edge_attr, radial, *rest, num_nodes, dim_out
        )
        d_e = d_e + de_1
        d_r = d_r + dr_1

    if gg_e is not None:
        d_gy = d_gy + triton_tp_conv_fwd(x, gg_e, radial, *rest, num_nodes, dim_out)
        dx_2, _, dr_2 = triton_tp_conv_bwd(
            grad_y, x, gg_e, radial, *rest, num_nodes, dim_out
        )
        d_x = d_x + dx_2
        d_r = d_r + dr_2

    if gg_r is not None:
        d_gy = d_gy + triton_tp_conv_fwd(x, edge_attr, gg_r, *rest, num_nodes, dim_out)
        dx_3, de_3, _ = triton_tp_conv_bwd(
            grad_y, x, edge_attr, gg_r, *rest, num_nodes, dim_out
        )
        d_x = d_x + dx_3
        d_e = d_e + de_3

    return (d_gy, d_x, d_e, d_r) + (None,) * (len(saved) - 2)


triton_tp_conv_bwd.register_autograd(
    _tp_conv_bwd_backward, setup_context=_tp_conv_bwd_setup
)
