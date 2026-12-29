"""Portable Triton GPU kernel backend for MACE v1.

Subclasses :class:`~mace_torch.backends.reference.ReferenceBackend` and
replaces the memory-bound symmetric contraction with a fused sparse Triton
implementation that never materializes ``[n_nodes, num_features, dim_in ** order]``.

On CPU tensors, when Triton is unavailable, or for body orders above 3, the
module falls back cleanly to the reference PyTorch operator so models remain
portable across CPU and CUDA without extra hard dependencies.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from mace_core.clebsch_gordan.irreps import Irreps
from mace_core.kernels.canonical import symmetric_contraction_initial_scale
from mace_core.kernels.specs import ChannelwiseTPConvSpec, SymmetricContractionSpec
from torch import Tensor, nn

from mace_torch.backends.layout import grouped, per_channel, term_widths
from mace_torch.backends.reference import (
    _BASIS_BUILDERS,
    ReferenceBackend,
    _coupling_coefficients,
)
from mace_torch.kernels.dtypes import TORCH_DTYPES
from mace_torch.kernels.initialization import standard_normal_like
from mace_torch.kernels.ops import (
    channelwise_tp_conv as reference_channelwise_tp_conv,
)
from mace_torch.kernels.ops import (
    symmetric_contraction as reference_symmetric_contraction,
)
from mace_torch.kernels.triton_ops import (
    TRITON_AVAILABLE,
    triton_sym_contraction_fwd,
    triton_tp_conv_fwd,
)

__all__ = [
    "TritonBackend",
    "TritonChannelwiseTPConv",
    "TritonSymmetricContraction",
]

_NZ_TOL = 1e-12


def _pack_csr_buckets(
    buckets: list[list[tuple[int, ...]]],
    values: list[list[float]],
    n_cols: int,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor]:
    """Pack CSR bucket lists into ``(ptr, idx[n_cols, E], val[E])``."""
    ptr = [0]
    flat_idx: list[list[int]] = [[] for _ in range(n_cols)]
    flat_val: list[float] = []
    for b_idx, b_val in zip(buckets, values, strict=True):
        for tup, val in zip(b_idx, b_val, strict=True):
            for col in range(n_cols):
                flat_idx[col].append(tup[col])
            flat_val.append(val)
        ptr.append(len(flat_val))
    ptr_t = torch.tensor(ptr, dtype=torch.int32)
    idx_t = torch.tensor(flat_idx, dtype=torch.int32)
    val_t = torch.tensor(flat_val, dtype=dtype)
    return ptr_t, idx_t, val_t


def _build_sparse_tables(
    kernel_spec: SymmetricContractionSpec, dtype: torch.dtype
) -> dict[str, Tensor]:
    """Compile the reduced/full Clebsch-Gordan basis into sparse CSR tables.

    Symmetric permutations of ``(i_0, ..., i_{nu-1})`` are collapsed onto
    canonical sorted monomials, shrinking L_max=3, nu=3 tables by >1000x.
    Path indices follow the canonical checkpoint order: body order outermost,
    output irrep innermost.
    """
    build = _BASIS_BUILDERS[kernel_spec.basis]
    in_irreps = Irreps.parse(kernel_spec.irreps_in)
    out_irreps = Irreps.parse(kernel_spec.irreps_out)
    dim_in = in_irreps.dimension
    targets = [str(ir) for _, ir in out_irreps]
    target_dims = [ir.dimension for _, ir in out_irreps]
    dim_out = sum(target_dims)

    out_offsets: list[int] = []
    cursor = 0
    for d in target_dims:
        out_offsets.append(cursor)
        cursor += d

    # Canonical path ordering: order outermost (1..correlation), target innermost.
    path_counts: list[int] = []
    collapsed_by_order: dict[int, dict[tuple[int, int, tuple[int, ...]], float]] = {
        1: {},
        2: {},
        3: {},
    }
    path_cursor = 0
    for order in range(1, kernel_spec.correlation + 1):
        for pos, target in enumerate(targets):
            arr = build(kernel_spec.irreps_in, order, target)[target]
            n_paths = int(arr.shape[0])
            path_counts.append(n_paths)
            if n_paths == 0 or order > 3:
                path_cursor += n_paths
                continue
            nz = np.argwhere(np.abs(arr) > _NZ_TOL)
            bucket = collapsed_by_order[order]
            o_base = out_offsets[pos]
            for idx in nz:
                a_global = path_cursor + int(idx[0])
                o_global = o_base + int(idx[1])
                mon = tuple(sorted(int(k) for k in idx[2:]))
                key = (a_global, o_global, mon)
                bucket[key] = bucket.get(key, 0.0) + float(arr[tuple(idx)])
            path_cursor += n_paths

    total_paths = path_cursor
    for order in (1, 2, 3):
        collapsed_by_order[order] = {
            k: v for k, v in collapsed_by_order[order].items() if abs(v) > _NZ_TOL
        }

    # 1. Output-grouped CSR tables (forward & bwd2 dG)
    o_ptrs: list[Tensor] = []
    o_tensors: dict[str, Tensor] = {}
    for order in (1, 2, 3):
        buckets: list[list[tuple[int, ...]]] = [[] for _ in range(dim_out)]
        vals: list[list[float]] = [[] for _ in range(dim_out)]
        for (a, o, mon), v in sorted(collapsed_by_order[order].items()):
            buckets[o].append((a, *mon))
            vals[o].append(v)
        ptr_t, idx_t, val_t = _pack_csr_buckets(buckets, vals, 1 + order, dtype)
        o_ptrs.append(ptr_t)
        o_tensors[f"o{order}_idx"] = idx_t
        o_tensors[f"o{order}_v"] = val_t

    # 2. Path-grouped CSR tables (bwd grad_W & bwd2 dW)
    p_ptrs: list[Tensor] = []
    p_tensors: dict[str, Tensor] = {}
    for order in (1, 2, 3):
        buckets = [[] for _ in range(total_paths)]
        vals = [[] for _ in range(total_paths)]
        for (a, o, mon), v in sorted(collapsed_by_order[order].items()):
            buckets[a].append((o, *mon))
            vals[a].append(v)
        ptr_t, idx_t, val_t = _pack_csr_buckets(buckets, vals, 1 + order, dtype)
        p_ptrs.append(ptr_t)
        p_tensors[f"p{order}_idx"] = idx_t
        p_tensors[f"p{order}_v"] = val_t

    # 3. Input-grouped derivative CSR tables (bwd grad_X & bwd2 dX)
    r_ptrs: list[Tensor] = []
    r_tensors: dict[str, Tensor] = {}
    for order in (1, 2, 3):
        deriv_map: list[dict[tuple[int, ...], float]] = [
            defaultdict(float) for _ in range(dim_in)
        ]
        for (a, o, mon), v in collapsed_by_order[order].items():
            for k in range(order):
                r_idx = mon[k]
                rest = tuple(sorted(mon[:k] + mon[k + 1 :]))
                deriv_map[r_idx][(a, o, *rest)] += v
        buckets = [[] for _ in range(dim_in)]
        vals = [[] for _ in range(dim_in)]
        for r_idx in range(dim_in):
            for key, v in sorted(deriv_map[r_idx].items()):
                if abs(v) > _NZ_TOL:
                    buckets[r_idx].append(key)
                    vals[r_idx].append(v)
        # Order 1: (a, o), Order 2: (a, o, j0), Order 3: (a, o, j0, j1)
        ptr_t, idx_t, val_t = _pack_csr_buckets(buckets, vals, 1 + order, dtype)
        r_ptrs.append(ptr_t)
        r_tensors[f"r{order}_idx"] = idx_t
        r_tensors[f"r{order}_v"] = val_t

    return {
        "o_ptr": torch.stack(o_ptrs, dim=0),
        "p_ptr": torch.stack(p_ptrs, dim=0),
        "r_ptr": torch.stack(r_ptrs, dim=0),
        **o_tensors,
        **p_tensors,
        **r_tensors,
        "path_counts": torch.tensor(path_counts, dtype=torch.long),
    }


class TritonSymmetricContraction(nn.Module):
    """Fused sparse Triton many-body symmetric contraction.

    Holds its weights in the canonical ``[Z, A_total, num_features]`` layout
    (body order outermost, output irrep innermost), matching
    :class:`~mace_torch.backends.reference.ReferenceSymmetricContraction`
    checkpoint-for-checkpoint.
    """

    o_ptr: Tensor
    o1_idx: Tensor
    o1_v: Tensor
    o2_idx: Tensor
    o2_v: Tensor
    o3_idx: Tensor
    o3_v: Tensor
    p_ptr: Tensor
    p1_idx: Tensor
    p1_v: Tensor
    p2_idx: Tensor
    p2_v: Tensor
    p3_idx: Tensor
    p3_v: Tensor
    r_ptr: Tensor
    r1_idx: Tensor
    r1_v: Tensor
    r2_idx: Tensor
    r2_v: Tensor
    r3_idx: Tensor
    r3_v: Tensor
    path_counts: Tensor

    def __init__(self, kernel_spec: SymmetricContractionSpec) -> None:
        super().__init__()
        self.kernel_spec = kernel_spec
        dtype = TORCH_DTYPES[kernel_spec.precision]
        if kernel_spec.basis not in _BASIS_BUILDERS:
            raise ValueError(
                f"basis={kernel_spec.basis!r} is not a Clebsch-Gordan basis this "
                f"backend builds. The bases are {sorted(_BASIS_BUILDERS)}."
            )
        self.orders = kernel_spec.correlation
        self.targets = [str(ir) for _, ir in Irreps.parse(kernel_spec.irreps_out)]
        self.num_features = kernel_spec.num_features
        self.in_widths = term_widths(kernel_spec.irreps_in)
        self.out_widths = term_widths(kernel_spec.irreps_out)
        self.dim_out = Irreps.parse(kernel_spec.irreps_out).dimension
        self._use_triton = TRITON_AVAILABLE and kernel_spec.correlation <= 3

        tables = _build_sparse_tables(kernel_spec, dtype)
        self._path_counts_tuple = tuple(int(c) for c in tables["path_counts"].tolist())
        total_paths = sum(self._path_counts_tuple)
        self.weight = nn.Parameter(
            torch.zeros(
                kernel_spec.num_elements,
                total_paths,
                kernel_spec.num_features,
                dtype=dtype,
            )
        )
        for name, tensor in tables.items():
            self.register_buffer(name, tensor, persistent=False)

        # Keep reference dense bases lazily only if CPU fallback or order > 3 is needed.
        self._fallback_bases: list[list[Tensor]] | None = None
        if not self._use_triton:
            self._ensure_fallback_bases()

    def _ensure_fallback_bases(self) -> list[list[Tensor]]:
        if self._fallback_bases is None:
            build = _BASIS_BUILDERS[self.kernel_spec.basis]
            dtype = self.weight.dtype
            with torch.inference_mode(False):
                bases: list[list[Tensor]] = []
                for target in self.targets:
                    tables: list[Tensor] = []
                    for order in range(1, self.orders + 1):
                        array = build(self.kernel_spec.irreps_in, order, target)[target]
                        trailing = (
                            int(np.prod(array.shape[2:])) if array.ndim > 2 else 1
                        )
                        flat = array.reshape(array.shape[0], array.shape[1], trailing)
                        tables.append(torch.tensor(flat, dtype=dtype))
                    bases.append(tables)
            self._fallback_bases = bases
        return self._fallback_bases

    def initialize_weights(self, seed: int) -> None:
        """Draw canonical-scale weights matching ReferenceSymmetricContraction."""
        n_targets = len(self.targets)
        pieces = torch.split(self.weight, list(self._path_counts_tuple), dim=1)
        with torch.no_grad():
            for order_idx in range(self.orders):
                for target_idx in range(n_targets):
                    canonical_idx = order_idx * n_targets + target_idx
                    # Reference stores target outermost, order innermost:
                    ref_position = target_idx * self.orders + order_idx
                    piece = pieces[canonical_idx]
                    scale = symmetric_contraction_initial_scale(int(piece.shape[1]))
                    piece.copy_(
                        standard_normal_like(piece, seed + ref_position) * scale
                    )

    def _forward_fallback(self, channels: Tensor, element: Tensor) -> Tensor:
        fallback_bases = self._ensure_fallback_bases()
        n_targets = len(self.targets)
        canonical_pieces = torch.split(
            self.weight, list(self._path_counts_tuple), dim=1
        )
        pieces = []
        for target_idx, tables in enumerate(fallback_bases):
            group = [
                canonical_pieces[order_idx * n_targets + target_idx]
                for order_idx in range(self.orders)
            ]
            pieces.append(
                reference_symmetric_contraction(
                    channels,
                    group,
                    [
                        t.to(device=channels.device, dtype=channels.dtype)
                        for t in tables
                    ],
                    element,
                )
            )
        return torch.cat(pieces, dim=-1)

    def forward(self, features: Tensor, element: Tensor) -> Tensor:
        """Grouped features in and out.

        Args:
            features: ``[n_nodes, num_features * dim_in]``, grouped.
            element: ``[n_nodes]``, int64.

        Returns:
            ``[n_nodes, num_features * dim_out]``, grouped.
        """
        channels = per_channel(features, self.in_widths, self.num_features)
        if self._use_triton and features.is_cuda:
            x_nic = channels.transpose(1, 2).contiguous()
            y_noc = triton_sym_contraction_fwd(
                x_nic,
                self.weight,
                element,
                self.o_ptr,
                self.o1_idx,
                self.o1_v,
                self.o2_idx,
                self.o2_v,
                self.o3_idx,
                self.o3_v,
                self.p_ptr,
                self.p1_idx,
                self.p1_v,
                self.p2_idx,
                self.p2_v,
                self.p3_idx,
                self.p3_v,
                self.r_ptr,
                self.r1_idx,
                self.r1_v,
                self.r2_idx,
                self.r2_v,
                self.r3_idx,
                self.r3_v,
                self.dim_out,
            )
            return grouped(y_noc.transpose(1, 2).contiguous(), self.out_widths)
        return grouped(self._forward_fallback(channels, element), self.out_widths)

    def to_canonical(self) -> dict[str, Tensor]:
        return {
            "weight": self.weight.detach(),
            "path_counts": self.path_counts.cpu(),
        }

    def load_canonical(self, state: dict[str, Tensor]) -> None:
        with torch.no_grad():
            self.weight.copy_(state["weight"])


def _build_tp_conv_tables(
    kernel_spec: ChannelwiseTPConvSpec, dtype: torch.dtype
) -> tuple[dict[str, Tensor], int]:
    """Compile sparse Clebsch-Gordan CSR tables for channelwise TP conv."""
    coeffs = _coupling_coefficients(kernel_spec)
    n_paths, dim_out, dim_in, dim_edge = coeffs.shape
    nz = np.argwhere(np.abs(coeffs) > _NZ_TOL)

    co_b: list[list[tuple[int, ...]]] = [[] for _ in range(dim_out)]
    co_v: list[list[float]] = [[] for _ in range(dim_out)]
    ci_b: list[list[tuple[int, ...]]] = [[] for _ in range(dim_in)]
    ci_v: list[list[float]] = [[] for _ in range(dim_in)]
    cp_b: list[list[tuple[int, ...]]] = [[] for _ in range(n_paths)]
    cp_v: list[list[float]] = [[] for _ in range(n_paths)]
    cj_b: list[list[tuple[int, ...]]] = [[] for _ in range(dim_edge)]
    cj_v: list[list[float]] = [[] for _ in range(dim_edge)]

    for p, o, i, j in nz:
        p_i, o_i, i_i, j_i = int(p), int(o), int(i), int(j)
        val = float(coeffs[p_i, o_i, i_i, j_i])
        co_b[o_i].append((p_i, i_i, j_i))
        co_v[o_i].append(val)
        ci_b[i_i].append((p_i, o_i, j_i))
        ci_v[i_i].append(val)
        cp_b[p_i].append((o_i, i_i, j_i))
        cp_v[p_i].append(val)
        cj_b[j_i].append((p_i, o_i, i_i))
        cj_v[j_i].append(val)

    co_ptr, co_idx, co_vt = _pack_csr_buckets(co_b, co_v, 3, dtype)
    ci_ptr, ci_idx, ci_vt = _pack_csr_buckets(ci_b, ci_v, 3, dtype)
    cp_ptr, cp_idx, cp_vt = _pack_csr_buckets(cp_b, cp_v, 3, dtype)
    cj_ptr, cj_idx, cj_vt = _pack_csr_buckets(cj_b, cj_v, 3, dtype)

    return (
        {
            "co_ptr": co_ptr,
            "co_idx": co_idx,
            "co_v": co_vt,
            "ci_ptr": ci_ptr,
            "ci_idx": ci_idx,
            "ci_v": ci_vt,
            "cp_ptr": cp_ptr,
            "cp_idx": cp_idx,
            "cp_v": cp_vt,
            "cj_ptr": cj_ptr,
            "cj_idx": cj_idx,
            "cj_v": cj_vt,
        },
        dim_out,
    )


class TritonChannelwiseTPConv(nn.Module):
    """Fused sparse Triton channelwise tensor-product convolution + scatter.

    Eliminates both the ``[n_edges, num_features, n_paths * dim_in]`` weighted
    expansion and the ``[n_edges, num_features, dim_paths]`` message buffer by
    fusing sparse Wigner 3j contraction with segmented scatter-add directly
    into ``[num_nodes, dim_paths, num_features]``.
    """

    co_ptr: Tensor
    co_idx: Tensor
    co_v: Tensor
    ci_ptr: Tensor
    ci_idx: Tensor
    ci_v: Tensor
    cp_ptr: Tensor
    cp_idx: Tensor
    cp_v: Tensor
    cj_ptr: Tensor
    cj_idx: Tensor
    cj_v: Tensor

    def __init__(self, kernel_spec: ChannelwiseTPConvSpec) -> None:
        super().__init__()
        self.kernel_spec = kernel_spec
        self._dtype = TORCH_DTYPES[kernel_spec.precision]
        self.num_paths = len(kernel_spec.paths)
        self.num_features = kernel_spec.num_features
        self.node_widths = term_widths(kernel_spec.irreps_node)
        self.path_widths = term_widths(kernel_spec.irreps_paths)
        tables, self.dim_out = _build_tp_conv_tables(kernel_spec, self._dtype)
        for name, tensor in tables.items():
            self.register_buffer(name, tensor, persistent=False)
        self._fallback_coefficients: Tensor | None = None

    def _get_fallback_coefficients(
        self, device: torch.device, dtype: torch.dtype
    ) -> Tensor:
        if self._fallback_coefficients is None:
            with torch.inference_mode(False):
                coeffs = _coupling_coefficients(self.kernel_spec)
                self._fallback_coefficients = torch.tensor(coeffs, dtype=self._dtype)
        return self._fallback_coefficients.to(device=device, dtype=dtype)

    def forward(
        self,
        node_features: Tensor,
        edge_attributes: Tensor,
        radial_weights: Tensor,
        sender: Tensor,
        receiver: Tensor,
        num_nodes: int,
    ) -> Tensor:
        channels = per_channel(node_features, self.node_widths, self.num_features)
        if TRITON_AVAILABLE and node_features.is_cuda:
            x_nic = channels.transpose(1, 2).contiguous()
            y_noc = triton_tp_conv_fwd(
                x_nic,
                edge_attributes,
                radial_weights,
                sender,
                receiver,
                self.co_ptr,
                self.co_idx,
                self.co_v,
                self.ci_ptr,
                self.ci_idx,
                self.ci_v,
                self.cp_ptr,
                self.cp_idx,
                self.cp_v,
                self.cj_ptr,
                self.cj_idx,
                self.cj_v,
                num_nodes,
                self.dim_out,
            )
            return grouped(y_noc.transpose(1, 2).contiguous(), self.path_widths)
        message = reference_channelwise_tp_conv(
            channels,
            edge_attributes,
            radial_weights,
            self._get_fallback_coefficients(node_features.device, node_features.dtype),
            sender,
            receiver,
            num_nodes,
        )
        return grouped(message, self.path_widths)


class TritonBackend(ReferenceBackend):
    """Portable Triton GPU backend for MACE v1.

    Uses fused sparse Triton kernels for ``symmetric_contraction`` and
    ``channelwise_tp_conv`` on CUDA and falls back transparently to the
    reference PyTorch ops on CPU.
    """

    name = "triton"

    def make_symmetric_contraction(  # ty: ignore[invalid-method-override]
        self, kernel_spec: SymmetricContractionSpec
    ) -> TritonSymmetricContraction:
        self._check(kernel_spec)
        return TritonSymmetricContraction(kernel_spec)

    def make_channelwise_tp_conv(  # ty: ignore[invalid-method-override]
        self, kernel_spec: ChannelwiseTPConvSpec
    ) -> TritonChannelwiseTPConv:
        self._check(kernel_spec)
        return TritonChannelwiseTPConv(kernel_spec)
