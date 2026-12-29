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

"""EXPERIMENT. Four-wave preshuffled Flash projections after Petit."""

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import _remap_xcd
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.joint_decode import (
    _validate_projection,
)

cdna4 = gl.amd.cdna4


def _metadata(grid, kernel, args):
    m, n, k = args["M"], args["N"], args["K"]
    tensors = 1 + int(args["routed"] is not None) + int(args["snapshot"] is not None)
    return {
        "name": f"EXPERIMENT {kernel.name}",
        "flops8": 2 * m * n * k,
        "bytes": (m + n) * (k + k // 32) + 2 * m * n * tensors,
    }


@gluon.jit
def _load_tile(a, b, sa, sb, t, ao, bo, aso, bso, valid, GROUP: gl.constexpr):
    # Each lane reads its own 16-byte K vectors from the preshuffle.
    bv = cdna4.buffer_load(b + t * (128 * GROUP), bo)
    av = cdna4.buffer_load(a + t * 128, ao, mask=valid[:, None], other=0.0)
    bs = cdna4.buffer_load(sb + t * 4, bso)
    asc = cdna4.buffer_load(sa + t * 4, aso)
    return av, asc, bv, bs


@gluon.jit(launch_metadata=_metadata, do_not_specialize=("M",))
def joint_prompt_projection(
    a, b, sa, sb, routed, c, snapshot, M, N: gl.constexpr, K: gl.constexpr
):
    GROUP: gl.constexpr = 32 if N == 4608 else 16
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[32, 32, 64], transposed=True, warps_per_cta=[2, 2]
    )
    da: gl.constexpr = gl.DotOperandLayout(0, mfma, 16)
    db: gl.constexpr = gl.DotOperandLayout(1, mfma, 16)
    la: gl.constexpr = cdna4.get_mfma_scale_layout(da, [128, 4])
    lb: gl.constexpr = cdna4.get_mfma_scale_layout(db, [128, 4])
    pid = _remap_xcd(gl.program_id(0), gl.num_programs(0), 8)
    tiles = gl.cdiv(M, 128)
    row = (pid % tiles) * 128
    col = (pid // tiles) * 128
    am = row + gl.arange(0, 128, gl.SliceLayout(1, da))
    ak = gl.arange(0, 128, gl.SliceLayout(0, da))
    bn = col + gl.arange(0, 128, gl.SliceLayout(0, db))
    bk = gl.arange(0, 128, gl.SliceLayout(1, db))
    ao = am[:, None] * K + ak[None, :]
    bo = ((bn // GROUP) * (GROUP * K) + (bn % GROUP) * 16)[None, :] + (
        (bk // 16) * GROUP * 16 + bk % 16
    )[:, None]
    bo = gl.max_contiguous(gl.multiple_of(bo, [16, 1]), [16, 1])
    sm = row + gl.arange(0, 128, gl.SliceLayout(1, la))
    sn = col + gl.arange(0, 128, gl.SliceLayout(1, lb))
    aso = (
        gl.minimum(sm, M - 1)[:, None] * (K // 32)
        + gl.arange(0, 4, gl.SliceLayout(0, la))[None, :]
    )
    bso = sn[:, None] * (K // 32) + gl.arange(0, 4, gl.SliceLayout(0, lb))[None, :]
    # Load the next pair of K64 instructions before consuming this one.
    acc = gl.zeros((128, 128), gl.float32, mfma)
    data = _load_tile(a, b, sa, sb, 0, ao, bo, aso, bso, am < M, GROUP)
    for t in range(1, K // 128):
        av, asc, bv, bs = data
        data = _load_tile(a, b, sa, sb, t, ao, bo, aso, bso, am < M, GROUP)
        acc = cdna4.mfma_scaled(av, asc, "e4m3", bv, bs, "e4m3", acc)
    av, asc, bv, bs = data
    acc = cdna4.mfma_scaled(av, asc, "e4m3", bv, bs, "e4m3", acc)
    cm = row + gl.arange(0, 128, gl.SliceLayout(1, mfma))
    cn = col + gl.arange(0, 128, gl.SliceLayout(0, mfma))
    offset = cm[:, None] * N + cn[None, :]
    live = (cm < M)[:, None]
    rounded = acc.to(gl.bfloat16)
    if snapshot is not None:
        cdna4.buffer_store(rounded, snapshot, offset, mask=live)
    if routed is not None:
        r = cdna4.buffer_load(routed, offset, mask=live, other=0.0)
        rounded = (r.to(gl.float32) + rounded.to(gl.float32)).to(gl.bfloat16)
    cdna4.buffer_store(rounded, c, offset, mask=live)


def project(codes, scales, packed, weight_scales, *, routed, out, snapshot=None):
    """Project packed TP1 rows, optionally recording the rounded down for checks."""
    m, n, k = _validate_projection(codes, scales, packed, weight_scales)
    if (routed is None) != (n == 4608) or (snapshot is not None and routed is None):
        raise ValueError("Only the down projection consumes routed rows")
    # CDNA buffer offsets, including the padded last tile, fit in signed i32 bytes.
    if not 0 < m <= 32768 or not all(
        t.is_contiguous() for t in (codes, scales, weight_scales)
    ):
        raise ValueError("Expected contiguous EXPERIMENT rows at Flash capacity")
    for t in (out, routed, snapshot):
        if t is not None and (
            t.shape != (m, n)
            or t.dtype != torch.bfloat16
            or t.device != codes.device
            or not t.is_contiguous()
        ):
            raise ValueError("Expected contiguous colocated BF16 rows")
    if out is None:
        out = torch.empty((m, n), device=codes.device, dtype=torch.bfloat16)
    grid = (triton.cdiv(m, 128) * (n // 128),)
    joint_prompt_projection[grid](
        codes,
        packed,
        scales,
        weight_scales,
        routed,
        out,
        snapshot,
        m,
        n,
        k,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out
