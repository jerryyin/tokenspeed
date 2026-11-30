# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""DeepSeek V4.1 monokernel K1 attention front (``deepseek_v41/front.py``)
against TokenSpeed's regular decode kernels, bit for bit:

* ``qkv_a`` + ``q_norm``: ``launch_gluon_mm_mxfp8_decode_gfx950`` of
  ``wq_a_wkv`` then ``rmsnorm_quantize_fp8_group32`` (``solution="triton"``,
  canonical scales) of the q latent: the normed latent, its codes and scales;
* ``kv_insert``: ``swa_rope_scatter`` of the KV part with the deferred
  ``kv_norm`` into a ``"swa"`` (528 B) paged cache: every cache byte;
* ``wq_b``: ``launch_gluon_mm_mxfp8_decode_gfx950`` of the rank's ``wq_b``
  on those codes, then ``rope_pad_query``: the padded query.

``test_k1_equals_regular_chain`` runs the whole K1 of an SWA layer, the seam
(``seam.py``) and the front in one launch, against ``mhc_post`` ->
``mhc_apply_pre_quantize_fp8`` -> the same front chain."""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from test_deepseek_v41_seam_gfx950 import (  # noqa: E402
    HC_EPS,
    SINKHORN_ITERS,
)
from test_deepseek_v41_seam_gfx950 import _inputs as _seam_inputs  # noqa: E402
from tokenspeed_kernel.ops.attention.dsv41 import (  # noqa: E402
    rope_pad_query,
    swa_rope_scatter,
)
from tokenspeed_kernel.ops.gemm import mm  # noqa: E402
from tokenspeed_kernel.ops.quantization import (  # noqa: E402
    rmsnorm_quantize_fp8_group32,
)
from tokenspeed_kernel.ops.residual import (  # noqa: E402
    mhc_apply_pre_quantize_fp8,
    mhc_mixes,
    mhc_post,
)
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (  # noqa: E402
    gluon_mm_mxfp8_decode_num_counters_gfx950,
    launch_gluon_mm_mxfp8_decode_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (  # noqa: E402
    front,
    k1,
    seam,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (  # noqa: E402
    HEAD_DIM,
    HIDDEN,
    KV_PAGE_ROWS,
    MAX_ROWS,
    Q_RANK,
    SWA_RECORD_BYTES,
)

PAGES = 16  # SWA cache pages of the test (page 0 is the null page)
POSITIONS = 4096  # rows of the test's RoPE table
HEADS_PADDED = k1.HEADS_PADDED


def _fp8(shape, scale, g):
    values = torch.randn(*shape, generator=g) * scale
    return values.clamp(-448, 448).to(torch.float8_e4m3fn)


def _weights(heads: int, seed: int):
    """Random FP8 weights with UE8M0 group-32 scales (the layouts the
    regular decode GEMM reads), norm weights and a RoPE table."""
    g = torch.Generator().manual_seed(seed)
    n_q = heads * HEAD_DIM
    wqkv = _fp8((front.QKV_N, HIDDEN), 32.0, g)
    wqkv_scales = torch.randint(110, 118, (front.QKV_N, HIDDEN // 32), generator=g)
    wq_b = _fp8((n_q, Q_RANK), 32.0, g)
    wq_b_scales = torch.randint(110, 118, (n_q, Q_RANK // 32), generator=g)
    q_norm_weight = (1 + 0.1 * torch.randn(Q_RANK, generator=g)).bfloat16()
    kv_norm_weight = (1 + 0.1 * torch.randn(HEAD_DIM, generator=g)).bfloat16()
    angles = torch.rand(POSITIONS, 32, generator=g, dtype=torch.float64) * 6.3
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=1).float()
    tensors = (
        wqkv,
        wqkv_scales.to(torch.uint8),
        wq_b,
        wq_b_scales.to(torch.uint8),
        q_norm_weight,
        kv_norm_weight,
        cos_sin,
    )
    return [t.cuda().contiguous() for t in tensors]


def _rows(rows: int, seed: int):
    """Positions (row 0 a padding -1 at rows > 1), distinct SWA slots past
    the null page (one null slot at rows > 2) and a random cache."""
    g = torch.Generator().manual_seed(seed)
    positions = torch.randint(0, POSITIONS, (rows,), generator=g)
    slots = torch.randperm((PAGES - 1) * KV_PAGE_ROWS, generator=g)[:rows]
    slots = slots + KV_PAGE_ROWS
    if rows > 1:
        positions[0] = -1
    if rows > 2:
        slots[1] = -1
    cache = torch.randint(
        0, 256, (PAGES, KV_PAGE_ROWS, SWA_RECORD_BYTES), generator=g
    ).to(torch.uint8)
    return positions.cuda(), slots.cuda(), cache.cuda()


def _gemm(a, a_scales, w, w_scales):
    m, k = a.shape
    n = w.shape[0]
    counters = torch.zeros(
        max(1, gluon_mm_mxfp8_decode_num_counters_gfx950(m, n, k)),
        dtype=torch.int32,
        device="cuda",
    )
    return launch_gluon_mm_mxfp8_decode_gfx950(
        a,
        w,
        a_scales,
        w_scales,
        torch.bfloat16,
        alpha=None,
        block_size=[1, 32],
        counters=counters,
        out=None,
    )


def _regular_front(codes, scales, weights, positions, slots, cache, heads, eps):
    """TokenSpeed's regular gfx950 decode front, kernel by kernel."""
    wqkv, wqkv_scales, wq_b, wq_b_scales, q_norm_w, kv_norm_w, cos_sin = weights
    qkv = _gemm(codes, scales, wqkv, wqkv_scales)
    qr, swa = qkv.split((Q_RANK, HEAD_DIM), dim=-1)
    qr, q_codes, q_scales = rmsnorm_quantize_fp8_group32(
        qr, q_norm_w, eps, scale_layout="canonical", override=None, solution="triton"
    )
    q = _gemm(q_codes, q_scales, wq_b, wq_b_scales).unflatten(-1, (heads, HEAD_DIM))
    q = rope_pad_query(q, positions, cos_sin, None)
    swa_rope_scatter(swa, positions, cos_sin, cache, slots, "swa", None, kv_norm_w, eps)
    return qr, q_codes, q_scales, q


def _front_operands(codes, scales, weights, positions, slots, cache, rows, heads):
    wqkv, wqkv_scales, wq_b, wq_b_scales, q_norm_w, kv_norm_w, cos_sin = weights
    splits = front.qkv_splits(rows)
    out = {
        "partial": torch.empty(splits, rows, front.QKV_N, device="cuda"),
        "qr": torch.empty(rows, Q_RANK, dtype=torch.bfloat16, device="cuda"),
        "q_codes": torch.empty(rows, Q_RANK, dtype=torch.float8_e4m3fn, device="cuda"),
        "q_scales": torch.empty(rows, Q_RANK // 32, dtype=torch.uint8, device="cuda"),
        # Padded heads are never written: the buffer starts zeroed.
        "q_out": torch.zeros(
            rows, HEADS_PADDED, HEAD_DIM, dtype=torch.bfloat16, device="cuda"
        ),
    }
    operands = (
        *(codes, scales, wqkv, wqkv_scales, out["partial"], q_norm_w),
        *(out["qr"], out["q_codes"], out["q_scales"], kv_norm_w, positions),
        *(cos_sin, cache.view(PAGES, -1), slots, wq_b, wq_b_scales, out["q_out"]),
    )
    return operands, out


def _check_front(out, cache, ref, ref_cache, heads):
    qr, q_codes, q_scales, q = ref
    assert torch.equal(out["qr"], qr)
    assert torch.equal(out["q_codes"].view(torch.uint8), q_codes.view(torch.uint8))
    assert torch.equal(out["q_scales"], q_scales)
    assert torch.equal(out["q_out"][:, :heads], q[:, :heads])
    assert torch.equal(out["q_out"], q)  # padded heads zero, as the regular
    assert torch.equal(cache, ref_cache)


def _padded(cache, page_pad: int):
    """``cache`` copied into pages ``page_pad`` bytes apart (a pool that pads
    its SWA pages, as the V4.1 cache pool does), and the backing buffer."""
    pages = cache.shape[0]
    backing = torch.randint(
        0, 256, (pages, cache[0].numel() + page_pad), dtype=torch.uint8
    ).cuda()
    view = backing[:, : cache[0].numel()].view(pages, *cache.shape[1:])
    view.copy_(cache)
    return view


def _front_launch(plan, scratch, rows, heads, step, eps, seed, page_pad=0):
    g = torch.Generator().manual_seed(seed)
    codes = _fp8((rows, HIDDEN), 64.0, g).cuda()
    scales = torch.randint(118, 126, (rows, HIDDEN // 32), generator=g)
    scales = scales.to(torch.uint8).cuda()
    weights = _weights(heads, seed + 1)
    positions, slots, cache = _rows(rows, seed + 2)
    ref_cache = cache.clone()
    if page_pad:
        cache = _padded(cache, page_pad)
        assert cache.stride(0) == KV_PAGE_ROWS * SWA_RECORD_BYTES + page_pad
    ref = _regular_front(
        codes, scales, weights, positions, slots, ref_cache, heads, eps
    )
    operands, out = _front_operands(
        codes, scales, weights, positions, slots, cache, rows, heads
    )
    k1.front_kernel[(plan.grid,)](
        scratch,
        torch.full((1,), step, dtype=torch.int32, device="cuda"),
        operands,
        PAGES,
        cache.stride(0),
        None,
        plan.key,
        eps,
        eps,
        front.qkv_splits(rows),
        HEADS_PADDED,
        num_warps=front.NUM_WARPS,
        **extern_compile_options(),
    )
    torch.cuda.synchronize()
    _check_front(out, cache, ref, ref_cache, heads)


@pytest.mark.parametrize("eps", [1e-20, 1e-6])
@pytest.mark.parametrize("heads", [16, 32])
@pytest.mark.parametrize("rows", [1, 6, 8, 48])
def test_front_equals_regular_kernels(rows, heads, eps):
    assert rows <= MAX_ROWS
    plan = k1.front_plan(rows, heads)
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    for step in range(1, 5):  # the same scratch serves every launch (new tag)
        _front_launch(plan, scratch, rows, heads, step, eps, 1000 * rows + step)


@pytest.mark.parametrize("rows", [1, 6, 48])
def test_front_writes_padded_swa_pages(rows):
    """The SWA record lands at the pool's page stride: pages padded as the
    V4.1 cache pool pads them (its page stride is not 64 x 528 B) hold the
    regular kernel's bytes."""
    plan = k1.front_plan(rows, 16)
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    for step in range(1, 3):
        _front_launch(
            plan, scratch, rows, 16, step, 1e-20, 5000 + 10 * rows + step, 4096
        )


def test_front_alternating_rows_share_scratch():
    """6- and 48-row launches (5 and 4 qkv_a splits) alternate on one
    scratch buffer, each step a new tag."""
    plans = {rows: k1.front_plan(rows, 16) for rows in (6, 48)}
    pairs = max(plan.scratch_pairs for plan in plans.values())
    scratch = torch.zeros(pairs, dtype=torch.int64, device="cuda")
    for step in range(1, 33):
        rows = 6 if step % 2 else 48
        _front_launch(plans[rows], scratch, rows, 16, step, 1e-20, 9000 + step)


# K1 at TP4 (16 heads a rank) and TP2 (32 heads: wq_b 16384 x 1280).
K1_CASES = [(r, 16) for r in (1, 6, 8, 48)] + [(r, 32) for r in (1, 6, 12, 24, 48)]


@pytest.mark.parametrize(("rows", "heads"), K1_CASES)
def test_k1_equals_regular_chain(rows, heads):
    """The seam and the front in one launch (the K1 of an SWA layer)
    against the regular seam kernels and the regular front."""
    eps = 1e-20
    plan = k1.k1_plan(rows, heads)
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    for step in range(1, 5):
        seed = 5000 + 10 * rows + step
        x, residual, post, comb, pre, weight, hc_fn, hc_scale, hc_base = _seam_inputs(
            rows, seed
        )
        settled = mhc_post(x, residual, post.unsqueeze(-1), comb)
        ref_normed, ref_codes, ref_scales = mhc_apply_pre_quantize_fp8(
            settled, pre, weight, eps
        )
        ref_mixes = mhc_mixes(
            settled, hc_fn, hc_scale, hc_base, eps, HC_EPS, SINKHORN_ITERS
        )
        weights = _weights(heads, seed + 1)
        positions, slots, cache = _rows(rows, seed + 2)
        ref_cache = cache.clone()
        ref = _regular_front(
            ref_codes, ref_scales, weights, positions, slots, ref_cache, heads, eps
        )
        res_out = torch.empty_like(residual)
        lin = torch.empty_like(x)
        normed = torch.empty_like(x)
        codes = torch.empty(rows, HIDDEN, dtype=torch.float8_e4m3fn, device="cuda")
        scales = torch.empty(rows, HIDDEN // 32, dtype=torch.uint8, device="cuda")
        splits = int(seam.MIX_SPLITS)
        projection = torch.empty(splits, rows, 24, device="cuda")
        square_sum = torch.empty(splits, rows, device="cuda")
        mixes = [torch.empty(rows, n, device="cuda") for n in (4, 4, 16)]
        seam_operands = (
            *(x, residual, post, comb, pre, weight, res_out, lin, normed, codes),
            *(scales, hc_fn, hc_scale, hc_base, projection, square_sum, *mixes),
        )
        operands, out = _front_operands(
            codes, scales, weights, positions, slots, cache, rows, heads
        )
        k1.k1_kernel[(plan.grid,)](
            scratch,
            torch.full((1,), step, dtype=torch.int32, device="cuda"),
            seam_operands,
            operands,
            PAGES,
            cache.stride(0),
            None,
            plan.key,
            eps,
            HC_EPS,
            SINKHORN_ITERS,
            front.qkv_splits(rows),
            HEADS_PADDED,
            num_warps=front.NUM_WARPS,
            **extern_compile_options(),
        )
        torch.cuda.synchronize()
        assert torch.equal(res_out, settled)
        assert torch.equal(normed, ref_normed)
        assert torch.equal(codes.view(torch.uint8), ref_codes.view(torch.uint8))
        assert torch.equal(scales.view(torch.uint8), ref_scales.view(torch.uint8))
        assert torch.equal(mixes[0], ref_mixes[0])
        assert torch.equal(mixes[1], ref_mixes[1])
        assert torch.equal(mixes[2].view(rows, 4, 4), ref_mixes[2])
        _check_front(out, cache, ref, ref_cache, heads)


@pytest.mark.parametrize("rows", [1, 6, 8, 48])
def test_mm_selects_the_decode_gemm(rows):
    """The reference above calls ``launch_gluon_mm_mxfp8_decode_gfx950``,
    the kernel a TP4 decode trace shows for ``wq_a_wkv`` and ``wq_b``. This
    checks that ``mm(quant="mxfp8")``, the entry the model's FP8 linear
    takes, gives the same bits at these row counts (so the reference is the
    regular path's), for the front's shapes at TP4 and TP2 (wq_b of 16 and
    32 heads). A failure here means the regular path runs another kernel at
    that row count, not that a stage is wrong."""
    g = torch.Generator().manual_seed(77 + rows)
    shapes = ((front.QKV_N, HIDDEN), (16 * HEAD_DIM, Q_RANK), (32 * HEAD_DIM, Q_RANK))
    for n, k in shapes:
        a = _fp8((rows, k), 64.0, g).cuda()
        a_scales = torch.randint(118, 126, (rows, k // 32), generator=g)
        w = _fp8((n, k), 32.0, g).cuda()
        w_scales = torch.randint(110, 118, (n, k // 32), generator=g)
        a_scales = a_scales.to(torch.uint8).cuda()
        w_scales = w_scales.to(torch.uint8).cuda()
        expected = _gemm(a, a_scales, w, w_scales)
        got = mm(
            a,
            w,
            A_scales=a_scales,
            B_scales=w_scales,
            out_dtype=torch.bfloat16,
            quant="mxfp8",
            block_size=[1, 32],
        )
        assert torch.equal(got, expected)
