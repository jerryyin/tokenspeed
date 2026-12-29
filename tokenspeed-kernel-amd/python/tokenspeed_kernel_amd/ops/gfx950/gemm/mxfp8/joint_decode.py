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

"""EXPERIMENT. Preshuffled TP1 shared expert, one writer per output tile."""

from contextlib import contextmanager

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (
    _remap_xcd,
    preshuffle_mxfp8_decode_weight,
)

cdna4 = gl.amd.cdna4


@contextmanager
def packed_projection(weight):
    """Temporarily permute one exclusive fixture in place, outside capture."""
    n, k = weight.shape
    if (n, k) not in ((4608, 5120), (5120, 2304)) or not weight.is_contiguous():
        raise ValueError("Expected contiguous TP1 shared expert weights")
    if weight.dtype != torch.float8_e4m3fn:
        raise TypeError("Expected E4M3 weights")
    group = 32 if n == 4608 else 16
    if group == 16:
        weight.copy_(preshuffle_mxfp8_decode_weight(weight))
    else:
        weight.copy_(
            weight.view(n // 32, 32, k // 32, 2, 16)
            .permute(0, 2, 3, 1, 4)
            .reshape(n, k)
        )
    try:
        yield
    finally:
        weight.copy_(
            weight.view(n // group, k // (1024 // group), 64 // group, group, 16)
            .permute(0, 3, 1, 2, 4)
            .reshape(n, k)
        )


@gluon.jit(do_not_specialize=("M",))
def joint_decode_projection(
    a,
    b,
    sa,
    sb,
    c,
    M,
    N: gl.constexpr,
    K: gl.constexpr,
    STRIDE_AM,
    STRIDE_AS,
    STRIDE_ASK,
    STRIDE_BS,
    STRIDE_BSK,
):
    # Match the native 32x32 gate/up and decode 16x16 down instructions.
    # Three independent row fragments reuse each down weight load.
    GATE: gl.constexpr = N == 4608
    GROUP: gl.constexpr = 32 if GATE else 16
    ROWS: gl.constexpr = 64 if GATE else 32
    FRAGS: gl.constexpr = 1 if GATE else 3
    PARTS: gl.constexpr = 3 if GATE else 1
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[32, 32, 64] if GATE else [16, 16, 128],
        transposed=True,
        warps_per_cta=[2, 2] if GATE else [1, 4],
    )
    da: gl.constexpr = gl.DotOperandLayout(0, mfma, 16)
    db: gl.constexpr = gl.DotOperandLayout(1, mfma, 16)
    la: gl.constexpr = cdna4.get_mfma_scale_layout(da, [ROWS, 4])
    lb: gl.constexpr = cdna4.get_mfma_scale_layout(db, [128, 4])
    pid = _remap_xcd(gl.program_id(0), gl.num_programs(0), 8)
    tiles = gl.cdiv(M, ROWS * FRAGS)
    row = (pid % tiles) * (ROWS * FRAGS)
    col = (pid // tiles) * 128
    am = row + gl.arange(0, ROWS, gl.SliceLayout(1, da))
    ak = gl.arange(0, 128, gl.SliceLayout(0, da))
    bn = col + gl.arange(0, 128, gl.SliceLayout(0, db))
    bk = gl.arange(0, 128, gl.SliceLayout(1, db))
    bo = ((bn // GROUP) * (GROUP * K) + (bn % GROUP) * 16)[None, :] + (
        (bk // 16) * GROUP * 16 + bk % 16
    )[:, None]
    bo = gl.max_contiguous(gl.multiple_of(bo, [16, 1]), [16, 1])
    sm = row + gl.arange(0, ROWS, gl.SliceLayout(1, la))
    sn = col + gl.arange(0, 128, gl.SliceLayout(1, lb))
    ska = gl.arange(0, 4, gl.SliceLayout(0, la))
    skb = gl.arange(0, 4, gl.SliceLayout(0, lb))
    zero = gl.zeros((ROWS, 128), gl.float32, mfma)
    total = (zero,) * FRAGS
    # Keep the large GEMM's K256 partition boundaries (6, 7, 7 pairs)
    # and FP32 addition order without writing global partials.
    for part in gl.static_range(PARTS):
        accum = (zero,) * FRAGS
        for t in range(
            2 * (part * (K // 256) // PARTS), 2 * ((part + 1) * (K // 256) // PARTS)
        ):
            bv = cdna4.buffer_load(b + t * (128 * GROUP), bo)
            bs = cdna4.buffer_load(
                sb + t * 4 * STRIDE_BSK,
                sn[:, None] * STRIDE_BS + skb[None, :] * STRIDE_BSK,
            )
            updated = ()
            for i in gl.static_range(FRAGS):
                r = am + i * ROWS
                av = cdna4.buffer_load(
                    a + t * 128,
                    r[:, None] * STRIDE_AM + ak[None, :],
                    mask=(r < M)[:, None],
                    other=0.0,
                )
                scale_row = gl.minimum(sm + i * ROWS, M - 1)
                asc = cdna4.buffer_load(
                    sa + t * 4 * STRIDE_ASK,
                    scale_row[:, None] * STRIDE_AS + ska[None, :] * STRIDE_ASK,
                )
                updated += (
                    cdna4.mfma_scaled(av, asc, "e4m3", bv, bs, "e4m3", accum[i]),
                )
            accum = updated
        summed = ()
        for j in gl.static_range(FRAGS):
            summed += (total[j] + accum[j] if GATE else accum[j],)
        total = summed
    cm = row + gl.arange(0, ROWS, gl.SliceLayout(1, mfma))
    cn = col + gl.arange(0, 128, gl.SliceLayout(0, mfma))
    for f in gl.static_range(FRAGS):
        out_row = cm + f * ROWS
        cdna4.buffer_store(
            total[f].to(gl.bfloat16),
            c,
            out_row[:, None] * N + cn[None, :],
            mask=(out_row < M)[:, None],
        )


def _validate_projection(codes, scales, packed, weight_scales):
    m, k = codes.shape
    n, width = packed.shape
    if (n, k) not in ((4608, 5120), (5120, 2304)) or width != k:
        raise ValueError("Expected a TP1 shared projection")
    if (
        codes.dtype != torch.float8_e4m3fn
        or codes.stride(1) != 1
        or packed.dtype != codes.dtype
        or not packed.is_contiguous()
    ):
        raise ValueError("Expected K-contiguous E4M3 operands")
    for scale, rows in ((scales, m), (weight_scales, n)):
        if (
            scale.shape != (rows, k // 32)
            or scale.dtype != torch.uint8
            or scale.device != codes.device
        ):
            raise ValueError("Expected colocated group-32 UE8M0 scales")
    if packed.device != codes.device:
        raise ValueError("Expected colocated weights")
    return m, n, k


def project(codes, scales, packed, weight_scales):
    """Apply an already packed shared projection to group-32 E4M3 rows."""
    m, n, k = _validate_projection(codes, scales, packed, weight_scales)
    out = torch.empty((m, n), device=codes.device, dtype=torch.bfloat16)
    grid = (triton.cdiv(m, 64 if n == 4608 else 96) * (n // 128),)
    joint_decode_projection[grid](
        codes,
        packed,
        scales,
        weight_scales,
        out,
        m,
        n,
        k,
        codes.stride(0),
        *scales.stride(),
        *weight_scales.stride(),
        num_warps=4,
        enable_fp_fusion=False
    )
    return out
