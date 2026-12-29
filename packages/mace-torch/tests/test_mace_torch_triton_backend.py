"""TritonBackend: parity with ReferenceBackend, double-backward, compile, CPU fallback.

All GPU tests are gated on CUDA + Triton availability so CPU-only environments
still exercise the entry point, capability declarations, checkpoint round-trip,
and transparent CPU fallback.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util

import pytest

if importlib.util.find_spec("torch") is None:  # pragma: no cover
    pytest.skip("mace-torch tests need torch", allow_module_level=True)

import torch
from mace_core.clebsch_gordan.irreps import Irreps
from mace_core.kernels import (
    BesselBasisSpec,
    ChannelwiseTPConvSpec,
    NormalizedSiluMLPSpec,
    SegmentReduceSpec,
    SphericalHarmonicsSpec,
    SymmetricContractionSpec,
)
from mace_torch.backends.reference import ReferenceBackend
from mace_torch.backends.triton import TritonBackend
from mace_torch.kernels.triton_ops import TRITON_AVAILABLE

HAS_CUDA_TRITON = torch.cuda.is_available() and TRITON_AVAILABLE
requires_cuda_triton = pytest.mark.skipif(
    not HAS_CUDA_TRITON, reason="requires CUDA GPU and triton"
)


# ---------------------------------------------------------------------------
# Discovery, capabilities, and CPU fallback (runs everywhere)
# ---------------------------------------------------------------------------


def test_triton_backend_is_registered_as_entry_point():
    entries = {
        entry.name: entry
        for entry in importlib.metadata.entry_points(group="mace.kernel_backends.torch")
    }
    assert "triton" in entries, sorted(entries)
    assert entries["triton"].value == "mace_torch.backends.triton:TritonBackend"
    assert entries["triton"].load() is TritonBackend


def test_triton_backend_declares_double_backward_and_all_ops():
    caps = TritonBackend().capabilities()
    assert "symmetric_contraction" in caps.ops
    assert "channelwise_tp_conv" in caps.ops
    assert caps.supports_double_backward
    assert "mul_ir" in caps.layouts


def test_triton_backend_cpu_fallback_matches_reference_exactly():
    ref = ReferenceBackend()
    tri = TritonBackend()

    sym_spec = SymmetricContractionSpec(
        irreps_in="0e+1o+2e",
        irreps_out="0e+1o",
        correlation=3,
        num_elements=2,
        num_features=4,
        precision="float64",
    )
    ref_sym = ref.make_symmetric_contraction(sym_spec)
    tri_sym = tri.make_symmetric_contraction(sym_spec)
    ref_sym.initialize_weights(13)
    tri_sym.initialize_weights(13)
    assert torch.equal(
        ref_sym.to_canonical()["weight"], tri_sym.to_canonical()["weight"]
    )

    gen = torch.Generator().manual_seed(0)
    x = torch.randn(5, 4 * 9, dtype=torch.float64, generator=gen)
    elem = torch.tensor([0, 1, 0, 1, 0], dtype=torch.long)
    torch.testing.assert_close(
        tri_sym(x, elem), ref_sym(x, elem), atol=1e-12, rtol=1e-12
    )

    conv_spec = ChannelwiseTPConvSpec(
        irreps_node="0e+1o",
        irreps_edge="0e+1o",
        irreps_out="0e+1o",
        num_features=4,
        precision="float64",
    )
    ref_conv = ref.make_channelwise_tp_conv(conv_spec)
    tri_conv = tri.make_channelwise_tp_conv(conv_spec)
    nf = torch.randn(4, 4 * 4, dtype=torch.float64, generator=gen)
    ea = torch.randn(6, 4, dtype=torch.float64, generator=gen)
    rw = torch.randn(6, len(conv_spec.paths), 4, dtype=torch.float64, generator=gen)
    sender = torch.tensor([0, 1, 2, 3, 0, 2], dtype=torch.long)
    receiver = torch.tensor([1, 2, 3, 0, 2, 0], dtype=torch.long)
    torch.testing.assert_close(
        tri_conv(nf, ea, rw, sender, receiver, 4),
        ref_conv(nf, ea, rw, sender, receiver, 4),
        atol=1e-12,
        rtol=1e-12,
    )


def test_triton_contraction_checkpoint_round_trip_with_reference():
    ref = ReferenceBackend()
    tri = TritonBackend()
    spec = SymmetricContractionSpec(
        irreps_in="0e+1o+2e",
        irreps_out="0e+1o+2e",
        correlation=3,
        num_elements=3,
        num_features=8,
        precision="float64",
    )
    ref_op = ref.make_symmetric_contraction(spec)
    tri_op = tri.make_symmetric_contraction(spec)
    ref_op.initialize_weights(7)
    tri_op.load_canonical(ref_op.to_canonical())

    restored_ref = ref.make_symmetric_contraction(spec)
    restored_ref.load_canonical(tri_op.to_canonical())

    gen = torch.Generator().manual_seed(1)
    x = torch.randn(6, 8 * 9, dtype=torch.float64, generator=gen)
    elem = torch.tensor([0, 1, 2, 1, 0, 2], dtype=torch.long)
    assert torch.equal(ref_op(x, elem), restored_ref(x, elem))


# ---------------------------------------------------------------------------
# CUDA + Triton parity, double-backward, and compile tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@requires_cuda_triton
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize(
    ("irreps_in", "irreps_out", "correlation"),
    [
        ("0e+1o", "0e", 3),
        ("0e+1o+2e", "0e+1o+2e", 3),
        ("0e+1o+2e+3o", "0e", 3),
        ("0e+1o+2e+3o", "0e+1o+2e", 3),
        ("0e+1o", "2e", 2),
    ],
)
def test_triton_sym_contraction_parity_fwd_bwd_bwd2(
    precision, irreps_in, irreps_out, correlation
):
    dtype = getattr(torch, precision)
    atol_fwd = 1e-12 if precision == "float64" else 2e-5
    atol_bwd = 1e-11 if precision == "float64" else 1e-4

    spec = SymmetricContractionSpec(
        irreps_in=irreps_in,
        irreps_out=irreps_out,
        correlation=correlation,
        num_elements=3,
        num_features=16,
        precision=precision,
    )
    ref_op = ReferenceBackend().make_symmetric_contraction(spec).cuda()
    tri_op = TritonBackend().make_symmetric_contraction(spec).cuda()
    ref_op.initialize_weights(19)
    tri_op.initialize_weights(19)

    dim_in = Irreps.parse(irreps_in).dimension
    torch.manual_seed(3)
    x_ref = torch.randn(12, 16 * dim_in, dtype=dtype, device="cuda", requires_grad=True)
    x_tri = x_ref.detach().clone().requires_grad_(True)
    elem = torch.randint(0, 3, (12,), device="cuda", dtype=torch.long)

    y_ref = ref_op(x_ref, elem)
    y_tri = tri_op(x_tri, elem)
    torch.testing.assert_close(y_tri, y_ref, atol=atol_fwd, rtol=atol_fwd)

    gy = torch.randn_like(y_ref)
    gx_ref, *gw_ref = torch.autograd.grad(
        y_ref, (x_ref, *ref_op.parameters()), gy, create_graph=True
    )
    gx_tri, gw_tri = torch.autograd.grad(
        y_tri, (x_tri, tri_op.weight), gy, create_graph=True
    )
    n_t = len(ref_op.targets)
    gw_ref_canon = torch.cat(
        [gw_ref[t * correlation + o] for o in range(correlation) for t in range(n_t)],
        dim=1,
    )
    torch.testing.assert_close(gx_tri, gx_ref, atol=atol_bwd, rtol=atol_bwd)
    torch.testing.assert_close(gw_tri, gw_ref_canon, atol=atol_bwd, rtol=atol_bwd)

    # Second-order derivative (force-training pattern)
    gg_x = torch.randn_like(gx_ref)
    d2x_ref, *d2w_ref = torch.autograd.grad(
        (gx_ref * gg_x).sum(),
        (x_ref, *ref_op.parameters()),
        allow_unused=True,
    )
    d2x_tri, d2w_tri = torch.autograd.grad(
        (gx_tri * gg_x).sum(),
        (x_tri, tri_op.weight),
        allow_unused=True,
    )
    d2w_ref_filled = [
        torch.zeros_like(p) if g is None else g
        for p, g in zip(ref_op.parameters(), d2w_ref, strict=True)
    ]
    d2w_ref_canon = torch.cat(
        [
            d2w_ref_filled[t * correlation + o]
            for o in range(correlation)
            for t in range(n_t)
        ],
        dim=1,
    )
    torch.testing.assert_close(d2x_tri, d2x_ref, atol=atol_bwd, rtol=atol_bwd)
    torch.testing.assert_close(d2w_tri, d2w_ref_canon, atol=atol_bwd, rtol=atol_bwd)


@pytest.mark.gpu
@requires_cuda_triton
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize(
    ("irreps_node", "irreps_edge", "irreps_out"),
    [
        ("0e", "0e+1o+2e", "0e+1o+2e"),
        ("0e+1o+2e", "0e+1o+2e", "0e+1o+2e"),
        ("0e+1o+2e+3o", "0e+1o+2e+3o", "0e+1o+2e+3o"),
    ],
)
def test_triton_tp_conv_parity_fwd_bwd_bwd2(
    precision, irreps_node, irreps_edge, irreps_out
):
    dtype = getattr(torch, precision)
    atol_fwd = 1e-12 if precision == "float64" else 3e-5
    atol_bwd = 1e-11 if precision == "float64" else 2e-4

    spec = ChannelwiseTPConvSpec(
        irreps_node=irreps_node,
        irreps_edge=irreps_edge,
        irreps_out=irreps_out,
        num_features=16,
        precision=precision,
    )
    ref_op = ReferenceBackend().make_channelwise_tp_conv(spec).cuda()
    tri_op = TritonBackend().make_channelwise_tp_conv(spec).cuda()

    dim_node = Irreps.parse(irreps_node).dimension
    dim_edge = Irreps.parse(irreps_edge).dimension
    n_nodes, n_edges = 10, 28
    torch.manual_seed(5)
    nf_r = torch.randn(
        n_nodes, 16 * dim_node, dtype=dtype, device="cuda", requires_grad=True
    )
    ea_r = torch.randn(
        n_edges, dim_edge, dtype=dtype, device="cuda", requires_grad=True
    )
    rw_r = torch.randn(
        n_edges, len(spec.paths), 16, dtype=dtype, device="cuda", requires_grad=True
    )
    nf_t = nf_r.detach().clone().requires_grad_(True)
    ea_t = ea_r.detach().clone().requires_grad_(True)
    rw_t = rw_r.detach().clone().requires_grad_(True)
    sender = torch.randint(0, n_nodes, (n_edges,), device="cuda", dtype=torch.long)
    receiver = torch.randint(0, n_nodes, (n_edges,), device="cuda", dtype=torch.long)

    y_r = ref_op(nf_r, ea_r, rw_r, sender, receiver, n_nodes)
    y_t = tri_op(nf_t, ea_t, rw_t, sender, receiver, n_nodes)
    torch.testing.assert_close(y_t, y_r, atol=atol_fwd, rtol=atol_fwd)

    gy = torch.randn_like(y_r)
    gnf_r, gea_r, grw_r = torch.autograd.grad(
        y_r, (nf_r, ea_r, rw_r), gy, create_graph=True
    )
    gnf_t, gea_t, grw_t = torch.autograd.grad(
        y_t, (nf_t, ea_t, rw_t), gy, create_graph=True
    )
    torch.testing.assert_close(gnf_t, gnf_r, atol=atol_bwd, rtol=atol_bwd)
    torch.testing.assert_close(gea_t, gea_r, atol=atol_bwd, rtol=atol_bwd)
    torch.testing.assert_close(grw_t, grw_r, atol=atol_bwd, rtol=atol_bwd)

    # Second backward across all three inputs
    c_nf = torch.randn_like(gnf_r)
    c_ea = torch.randn_like(gea_r)
    c_rw = torch.randn_like(grw_r)
    l2_r = (gnf_r * c_nf).sum() + (gea_r * c_ea).sum() + (grw_r * c_rw).sum()
    l2_t = (gnf_t * c_nf).sum() + (gea_t * c_ea).sum() + (grw_t * c_rw).sum()
    d2_r = torch.autograd.grad(l2_r, (nf_r, ea_r, rw_r))
    d2_t = torch.autograd.grad(l2_t, (nf_t, ea_t, rw_t))
    for gt, gr in zip(d2_t, d2_r, strict=True):
        torch.testing.assert_close(gt, gr, atol=atol_bwd, rtol=atol_bwd)


@pytest.mark.gpu
@requires_cuda_triton
def test_triton_ops_pass_gradcheck_and_gradgradcheck():
    tri = TritonBackend()
    torch.manual_seed(0)

    # 1. Symmetric contraction (correlation=3)
    sym_spec = SymmetricContractionSpec(
        irreps_in="0e+1o+2e",
        irreps_out="0e+1o",
        correlation=3,
        num_elements=2,
        num_features=3,
        precision="float64",
    )
    sym_op = tri.make_symmetric_contraction(sym_spec).cuda()
    sym_op.initialize_weights(1)
    x = torch.randn(4, 3 * 9, dtype=torch.float64, device="cuda", requires_grad=True)
    w = sym_op.weight.detach().clone().requires_grad_(True)
    elem = torch.tensor([0, 1, 0, 1], device="cuda", dtype=torch.long)

    def sym_fn(x_in, w_in):
        return torch.func.functional_call(sym_op, {"weight": w_in}, (x_in, elem))

    assert torch.autograd.gradcheck(sym_fn, (x, w))
    assert torch.autograd.gradgradcheck(sym_fn, (x, w))

    # 2. Channelwise TP conv
    conv_spec = ChannelwiseTPConvSpec(
        irreps_node="0e+1o",
        irreps_edge="0e+1o",
        irreps_out="0e+1o",
        num_features=2,
        precision="float64",
    )
    conv_op = tri.make_channelwise_tp_conv(conv_spec).cuda()
    nf = torch.randn(3, 2 * 4, dtype=torch.float64, device="cuda", requires_grad=True)
    ea = torch.randn(6, 4, dtype=torch.float64, device="cuda", requires_grad=True)
    rw = torch.randn(
        6,
        len(conv_spec.paths),
        2,
        dtype=torch.float64,
        device="cuda",
        requires_grad=True,
    )
    sender = torch.tensor([0, 1, 0, 2, 1, 2], device="cuda", dtype=torch.long)
    receiver = torch.tensor([1, 0, 2, 0, 2, 1], device="cuda", dtype=torch.long)

    def conv_fn(nf_in, ea_in, rw_in):
        return conv_op(nf_in, ea_in, rw_in, sender, receiver, 3)

    assert torch.autograd.gradcheck(conv_fn, (nf, ea, rw))
    assert torch.autograd.gradgradcheck(conv_fn, (nf, ea, rw))


@pytest.mark.gpu
@requires_cuda_triton
def test_triton_end_to_end_force_chain_matches_reference_and_differentiates_twice():
    """End-to-end energy -> forces -> d(force_loss)/d(positions, weights) parity."""

    def build_chain(backend):
        harmonics = backend.make_spherical_harmonics(
            SphericalHarmonicsSpec(lmax=2, precision="float64")
        ).cuda()
        radial = backend.make_radial_basis(
            BesselBasisSpec(num_basis=8, cutoff=5.0, precision="float64")
        ).cuda()
        channels = 4
        conv = backend.make_channelwise_tp_conv(
            ChannelwiseTPConvSpec(
                irreps_node="0e+1o",
                irreps_edge="0e+1o+2e",
                irreps_out="0e+1o+2e",
                num_features=channels,
                precision="float64",
            )
        ).cuda()
        mlp = backend.make_radial_mlp(
            NormalizedSiluMLPSpec(
                channels=(8, 16, conv.num_paths * channels), precision="float64"
            )
        ).cuda()
        mlp.initialize_weights(0)
        contraction = backend.make_symmetric_contraction(
            SymmetricContractionSpec(
                irreps_in=conv.kernel_spec.irreps_paths,
                irreps_out="0e",
                correlation=3,
                num_elements=2,
                num_features=channels,
                precision="float64",
            )
        ).cuda()
        contraction.initialize_weights(1)
        reduce = backend.make_segment_reduce(
            SegmentReduceSpec(precision="float64")
        ).cuda()
        return harmonics, radial, conv, mlp, contraction, reduce, channels

    ref_parts = build_chain(ReferenceBackend())
    tri_parts = build_chain(TritonBackend())

    def eval_energy(parts, pos, sender, receiver, elem):
        harmonics, radial, conv, mlp, contraction, reduce, channels = parts
        vec = pos[receiver] - pos[sender]
        lengths = vec.norm(dim=-1, keepdim=True)
        attrs = harmonics(vec)
        basis, env = radial(lengths, lengths)
        rw = mlp(basis * env).view(-1, conv.num_paths, channels)
        feats = torch.zeros(
            pos.shape[0], channels * 4, dtype=pos.dtype, device=pos.device
        )
        feats[:, :channels] = 1.0
        msg = conv(feats, attrs, rw, sender, receiver, pos.shape[0])
        site = contraction(msg, elem)
        return reduce(site, torch.zeros_like(elem), 1).sum()

    pos_r = torch.tensor(
        [[0.0, 0.0, 0.0], [1.1, 0.2, -0.1], [-0.2, 1.3, 0.4], [0.9, 1.0, 1.2]],
        dtype=torch.float64,
        device="cuda",
        requires_grad=True,
    )
    pos_t = pos_r.detach().clone().requires_grad_(True)
    sender = torch.tensor([0, 1, 0, 2, 1, 2, 0, 3, 1, 3, 2, 3], device="cuda")
    receiver = torch.tensor([1, 0, 2, 0, 2, 1, 3, 0, 3, 1, 3, 2], device="cuda")
    elem = torch.tensor([0, 1, 0, 1], device="cuda")

    e_r = eval_energy(ref_parts, pos_r, sender, receiver, elem)
    e_t = eval_energy(tri_parts, pos_t, sender, receiver, elem)
    torch.testing.assert_close(e_t, e_r, atol=1e-12, rtol=1e-12)

    (f_r,) = torch.autograd.grad(e_r, pos_r, create_graph=True)
    (f_t,) = torch.autograd.grad(e_t, pos_t, create_graph=True)
    torch.testing.assert_close(f_t, f_r, atol=1e-12, rtol=1e-12)
    # Newton's third law
    assert f_t.sum(0).abs().max() < 1e-11

    (d2_r,) = torch.autograd.grad(f_r.pow(2).sum(), pos_r)
    (d2_t,) = torch.autograd.grad(f_t.pow(2).sum(), pos_t)
    torch.testing.assert_close(d2_t, d2_r, atol=1e-11, rtol=1e-11)


@pytest.mark.gpu
@requires_cuda_triton
def test_triton_ops_compile_fullgraph_dynamic():
    from torch._dynamo import reset
    from torch._dynamo.testing import CompileCounter

    tri = TritonBackend()
    conv_spec = ChannelwiseTPConvSpec(
        irreps_node="0e+1o",
        irreps_edge="0e+1o",
        irreps_out="0e+1o",
        num_features=16,
        precision="float32",
    )
    conv = tri.make_channelwise_tp_conv(conv_spec).cuda()
    sym = tri.make_symmetric_contraction(
        SymmetricContractionSpec(
            irreps_in=conv_spec.irreps_paths,
            irreps_out="0e+1o",
            correlation=3,
            num_elements=2,
            num_features=16,
            precision="float32",
        )
    ).cuda()
    sym.initialize_weights(3)

    def step(nf, ea, rw, sender, receiver, elem, n_nodes):
        msg = conv(nf, ea, rw, sender, receiver, n_nodes)
        return sym(msg, elem)

    reset()
    counter = CompileCounter()
    compiled = torch.compile(step, backend=counter, fullgraph=True, dynamic=True)
    for n in (4, 8, 16, 32):
        e = 2 * n
        nf = torch.randn(n, 16 * 4, device="cuda", dtype=torch.float32)
        ea = torch.randn(e, 4, device="cuda", dtype=torch.float32)
        rw = torch.randn(
            e, len(conv_spec.paths), 16, device="cuda", dtype=torch.float32
        )
        s = torch.randint(0, n, (e,), device="cuda")
        r = torch.randint(0, n, (e,), device="cuda")
        el = torch.randint(0, 2, (n,), device="cuda")
        torch.testing.assert_close(
            compiled(nf, ea, rw, s, r, el, n), step(nf, ea, rw, s, r, el, n)
        )
    assert counter.frame_count <= 2


def test_triton_cpu_fallback_inference_mode_and_dtype_cast():
    """CPU fallbacks must handle inference_mode, .to(dtype), and keep submodules."""
    ref = ReferenceBackend()
    tri = TritonBackend()

    sym_spec = SymmetricContractionSpec(
        irreps_in="0e+1o+2e",
        irreps_out="0e+1o",
        correlation=3,
        num_elements=2,
        num_features=4,
        precision="float32",
    )
    ref_sym = ref.make_symmetric_contraction(sym_spec)
    tri_sym = tri.make_symmetric_contraction(sym_spec)
    ref_sym.initialize_weights(11)
    tri_sym.initialize_weights(11)
    submodules_before = set(tri_sym._modules)

    x32 = torch.randn(4, 4 * 9, dtype=torch.float32)
    elem = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    with torch.inference_mode():
        y_inf = tri_sym(x32, elem)
    assert set(tri_sym._modules) == submodules_before
    torch.testing.assert_close(y_inf, ref_sym(x32, elem), atol=1e-5, rtol=1e-5)

    # Autograd after inference_mode must succeed without inference-tensor errors
    x_grad = x32.clone().requires_grad_(True)
    tri_sym(x_grad, elem).sum().backward()
    assert x_grad.grad is not None

    # .to(torch.float64) must propagate to fallback tables
    tri_sym64 = tri_sym.to(torch.float64)
    ref_sym64 = ref_sym.to(torch.float64)
    x64 = x32.double().requires_grad_(True)
    y64 = tri_sym64(x64, elem)
    assert y64.dtype == torch.float64
    torch.testing.assert_close(y64, ref_sym64(x64, elem), atol=1e-12, rtol=1e-12)
    y64.sum().backward()
    assert x64.grad is not None

    conv_spec = ChannelwiseTPConvSpec(
        irreps_node="0e+1o",
        irreps_edge="0e+1o",
        irreps_out="0e+1o",
        num_features=4,
        precision="float32",
    )
    ref_conv = ref.make_channelwise_tp_conv(conv_spec)
    tri_conv = tri.make_channelwise_tp_conv(conv_spec)
    nf32 = torch.randn(4, 4 * 4, dtype=torch.float32)
    ea32 = torch.randn(6, 4, dtype=torch.float32)
    rw32 = torch.randn(6, len(conv_spec.paths), 4, dtype=torch.float32)
    sender = torch.tensor([0, 1, 2, 3, 0, 2], dtype=torch.long)
    receiver = torch.tensor([1, 2, 3, 0, 2, 0], dtype=torch.long)

    with torch.inference_mode():
        m_inf = tri_conv(nf32, ea32, rw32, sender, receiver, 4)
    torch.testing.assert_close(
        m_inf, ref_conv(nf32, ea32, rw32, sender, receiver, 4), atol=1e-5, rtol=1e-5
    )

    nf_grad = nf32.clone().requires_grad_(True)
    tri_conv(nf_grad, ea32, rw32, sender, receiver, 4).sum().backward()
    assert nf_grad.grad is not None

    tri_conv64 = tri_conv.to(torch.float64)
    ref_conv64 = ref_conv.to(torch.float64)
    nf64 = nf32.double().requires_grad_(True)
    ea64 = ea32.double()
    rw64 = rw32.double()
    m64 = tri_conv64(nf64, ea64, rw64, sender, receiver, 4)
    assert m64.dtype == torch.float64
    torch.testing.assert_close(
        m64, ref_conv64(nf64, ea64, rw64, sender, receiver, 4), atol=1e-12, rtol=1e-12
    )
    m64.sum().backward()
    assert nf64.grad is not None


@pytest.mark.gpu
@requires_cuda_triton
def test_triton_zero_features_and_empty_inputs_and_dtype_cast():
    """Zero num_features, zero nodes/edges, and .to(float64) on CUDA."""
    from mace_torch.kernels.triton_ops import (
        triton_sym_contraction_fwd,
        triton_tp_conv_fwd,
    )

    tri = TritonBackend()
    sym_spec = SymmetricContractionSpec(
        irreps_in="0e+1o",
        irreps_out="0e+1o",
        correlation=3,
        num_elements=2,
        num_features=4,
        precision="float32",
    )
    sym = tri.make_symmetric_contraction(sym_spec).cuda()
    sym.initialize_weights(2)

    # Zero features directly through custom op (fwd + bwd + bwd2)
    x0 = torch.empty((3, 4, 0), dtype=torch.float32, device="cuda", requires_grad=True)
    w0 = torch.empty(
        (2, sym.weight.shape[1], 0),
        dtype=torch.float32,
        device="cuda",
        requires_grad=True,
    )
    elem = torch.tensor([0, 1, 0], dtype=torch.long, device="cuda")
    y0 = triton_sym_contraction_fwd(
        x0,
        w0,
        elem,
        sym.o_ptr,
        sym.o1_idx,
        sym.o1_v,
        sym.o2_idx,
        sym.o2_v,
        sym.o3_idx,
        sym.o3_v,
        sym.p_ptr,
        sym.p1_idx,
        sym.p1_v,
        sym.p2_idx,
        sym.p2_v,
        sym.p3_idx,
        sym.p3_v,
        sym.r_ptr,
        sym.r1_idx,
        sym.r1_v,
        sym.r2_idx,
        sym.r2_v,
        sym.r3_idx,
        sym.r3_v,
        sym.dim_out,
    )
    assert y0.shape == (3, sym.dim_out, 0)
    gx0, gw0 = torch.autograd.grad(y0.sum(), (x0, w0), create_graph=True)
    assert gx0.shape == x0.shape
    assert gw0.shape == w0.shape
    d2x0, d2w0 = torch.autograd.grad(gx0.sum() + gw0.sum(), (x0, w0))
    assert d2x0.shape == x0.shape
    assert d2w0.shape == w0.shape

    # Zero nodes
    x_empty = torch.empty((0, 4 * 4), dtype=torch.float32, device="cuda")
    elem_empty = torch.empty((0,), dtype=torch.long, device="cuda")
    assert sym(x_empty, elem_empty).shape == (0, 4 * sym.dim_out)

    # Zero features and zero edges for tp_conv
    conv_spec = ChannelwiseTPConvSpec(
        irreps_node="0e+1o",
        irreps_edge="0e+1o",
        irreps_out="0e+1o",
        num_features=4,
        precision="float32",
    )
    conv = tri.make_channelwise_tp_conv(conv_spec).cuda()
    nf0 = torch.empty((3, 4, 0), dtype=torch.float32, device="cuda", requires_grad=True)
    ea = torch.randn((4, 4), dtype=torch.float32, device="cuda", requires_grad=True)
    rw0 = torch.empty(
        (4, conv.num_paths, 0), dtype=torch.float32, device="cuda", requires_grad=True
    )
    s = torch.tensor([0, 1, 2, 0], dtype=torch.long, device="cuda")
    r = torch.tensor([1, 2, 0, 2], dtype=torch.long, device="cuda")
    m0 = triton_tp_conv_fwd(
        nf0,
        ea,
        rw0,
        s,
        r,
        conv.co_ptr,
        conv.co_idx,
        conv.co_v,
        conv.ci_ptr,
        conv.ci_idx,
        conv.ci_v,
        conv.cp_ptr,
        conv.cp_idx,
        conv.cp_v,
        conv.cj_ptr,
        conv.cj_idx,
        conv.cj_v,
        3,
        conv.dim_out,
    )
    assert m0.shape == (3, conv.dim_out, 0)
    gnf0, gea0, grw0 = torch.autograd.grad(m0.sum(), (nf0, ea, rw0), create_graph=True)
    assert gnf0.shape == nf0.shape
    assert gea0.shape == ea.shape
    assert grw0.shape == rw0.shape
    assert torch.all(gea0 == 0)

    # Zero edges
    nf_ok = torch.randn((3, 4 * 4), dtype=torch.float32, device="cuda")
    ea_empty = torch.empty((0, 4), dtype=torch.float32, device="cuda")
    rw_empty = torch.empty((0, conv.num_paths, 4), dtype=torch.float32, device="cuda")
    s_empty = torch.empty((0,), dtype=torch.long, device="cuda")
    r_empty = torch.empty((0,), dtype=torch.long, device="cuda")
    assert conv(nf_ok, ea_empty, rw_empty, s_empty, r_empty, 3).shape == (
        3,
        4 * conv.dim_out,
    )

    # .to(torch.float64) on CUDA
    sym64 = sym.to(torch.float64)
    x64 = torch.randn((3, 4 * 4), dtype=torch.float64, device="cuda")
    assert sym64(x64, elem).dtype == torch.float64
    conv64 = conv.to(torch.float64)
    assert (
        conv64(
            nf_ok.double(),
            ea.double(),
            torch.randn((4, conv.num_paths, 4), dtype=torch.float64, device="cuda"),
            s,
            r,
            3,
        ).dtype
        == torch.float64
    )
