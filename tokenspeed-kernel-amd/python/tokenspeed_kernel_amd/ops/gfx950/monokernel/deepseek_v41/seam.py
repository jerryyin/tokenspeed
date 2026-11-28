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

"""The mHC seam in front of a sublayer: ``slice`` and ``norm`` stages.

TokenSpeed's regular decode runs the attention seam as three kernels
(``models/deepseek_v41.py`` ``_v41_hc_post_pre`` without a fused join):

* ``mhc_post``: the pending post folded into the residual streams,
  ``r'_h = bf16(fma(c_3h, r_3, fma(c_2h, r_2, fma(c_1h, r_1, fma(c_0h, r_0,
  p_h x)))))`` with ``comb`` indexed [input, output];
* ``mhc_apply_pre`` with the norm: the settled streams collapsed with the
  incoming ``pre_mix``, ``s = bf16(sum_h pre_h r'_h)`` (from 0, each product
  rounded), then
  ``bf16(s * rsqrt(mean(s^2) + eps) * w)``;
* with the FP8 projection, the group-32 E4M3 codes and UE8M0 scales of that
  output (``mhc_apply_pre_quantize_fp8``).

Two stages run it, equal to those kernels bit for bit
(``gfx950/mhc.py``: the same FP32 operation order, the same rounding points
and, for the norm, the same reduction layout):

* ``slice``, ``SLICES`` (160) tasks: task ``t`` takes hidden columns
  ``32 t .. 32 t + 31`` of every row and all four streams, stores the
  settled streams (``res_out``) and the collapsed input (``lin``, plain
  words written through to memory), then raises flag ``t`` of
  ``seam_lin``. The settled streams also feed the seam's mixes (stage
  ``gate``, next).
* ``norm``, one task per row: polls the 160 flags, loads its row of ``lin``
  past the caches and runs the RMSNorm and the quantization exactly as
  ``gluon_mhc_apply_pre_gfx950`` does (one CTA a row, 4 waves, an
  8192-wide block), so the sum of squares reduces in the same tree.

A launch that runs these stages is compiled without FP contraction
(``enable_fp_fusion=False``; the FMAs ``mhc_post`` takes are explicit): the
regular gfx950 collapse rounds each product before adding it, measured
against ``launch_gluon_mhc_apply_pre_gfx950`` (an FMA collapse differs in
about one element of 30,000), and with
``_extern.extern_compile_options()`` (``raise_flag`` waits for its stores
with an extern intrinsic).
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import HC, HIDDEN
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

cdna4 = gl.amd.cdna4

H = gl.constexpr(HIDDEN)
COLS = gl.constexpr(32)  # hidden columns a slice task
SLICES = gl.constexpr(HIDDEN // 32)
ROW_TILE = gl.constexpr(64)  # rows a slice task holds (MAX_ROWS padded)
NORM_BLOCK = gl.constexpr(triton.next_power_of_2(HIDDEN))
# The waves of a launch with these stages: the regular norm's reduction tree.
NUM_WARPS = 4

# One flag a slice task, polled by every row's norm task in row 0's copy.
REGIONS = (("seam_lin", HIDDEN // 32),)

assert HC == 4, "the seam stages are written for four streams"


def stages(bases: dict[str, int], rows: int) -> tuple[Stage, ...]:
    """The seam's two stages at ``bases`` (``slice``, ``norm``)."""
    first_slice, first_norm = placement(bases, ("slice", "norm"))
    return (
        Stage("slice", int(SLICES), first_slice, writes=("seam_lin",)),
        Stage("norm", rows, first_norm, reads=("seam_lin",)),
    )


@aggregate
class SeamOperands:
    """The seam's tensors (contiguous, row-major, ``R`` rows)."""

    x: gl.tensor  # BF16 [R, H]: the previous sublayer's reduced output
    residual: gl.tensor  # BF16 [R, 4, H]
    post: gl.tensor  # FP32 [R, 4]: the pending post
    comb: gl.tensor  # FP32 [R, 4, 4]: the pending comb, [input, output]
    pre: gl.tensor  # FP32 [R, 4]: the incoming pre_mix
    norm_weight: gl.tensor  # [H]: the sublayer's RMSNorm weight
    res_out: gl.tensor  # BF16 [R, 4, H]: the settled streams
    lin: gl.tensor  # BF16 [R, H]: the collapsed input (launch scratch)
    out: gl.tensor  # BF16 [R, H]: the normed input
    codes: gl.tensor  # E4M3 [R, H]
    scales: gl.tensor  # UE8M0 [R, H / 32]


@gluon.jit
def slice_stage(mb, task, ops, STAGE: gl.constexpr):
    """Columns ``32 task ..`` of every row: settle the streams, collapse."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    gl.static_assert(R <= ROW_TILE)
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [16, 4], [gl.num_warps(), 1], [1, 0]
    )
    r = gl.arange(0, ROW_TILE, gl.SliceLayout(1, layout))
    c = task * COLS + gl.arange(0, COLS, gl.SliceLayout(0, layout))
    live = r < R
    mask = live[:, None] & (c < H)[None, :]
    x = gl.load(ops.x + r[:, None] * H + c[None, :], mask=mask, other=0.0)
    x = x.to(gl.float32)
    base = r[:, None] * (4 * H) + c[None, :]
    r0 = gl.load(ops.residual + base, mask=mask, other=0.0).to(gl.float32)
    r1 = gl.load(ops.residual + base + H, mask=mask, other=0.0).to(gl.float32)
    r2 = gl.load(ops.residual + base + 2 * H, mask=mask, other=0.0).to(gl.float32)
    r3 = gl.load(ops.residual + base + 3 * H, mask=mask, other=0.0).to(gl.float32)
    acc = gl.zeros([ROW_TILE, COLS], gl.float32, layout)
    for h in gl.static_range(4):
        p = gl.load(ops.post + r * 4 + h, mask=live, other=0.0)
        c0 = gl.load(ops.comb + r * 16 + h, mask=live, other=0.0)
        c1 = gl.load(ops.comb + r * 16 + 4 + h, mask=live, other=0.0)
        c2 = gl.load(ops.comb + r * 16 + 8 + h, mask=live, other=0.0)
        c3 = gl.load(ops.comb + r * 16 + 12 + h, mask=live, other=0.0)
        # mhc_post's order: post * x, then FMA over input streams 0..3.
        settled = p[:, None] * x
        settled = gl.fma(c0[:, None], r0, settled)
        settled = gl.fma(c1[:, None], r1, settled)
        settled = gl.fma(c2[:, None], r2, settled)
        settled = gl.fma(c3[:, None], r3, settled)
        settled = settled.to(gl.bfloat16)
        gl.store(ops.res_out + base + h * H, settled, mask=mask)
        # mhc_apply_pre's collapse of the BF16 streams from 0: each product
        # rounded, then added (its gfx950 kernel does not contract them; the
        # launch compiles without FP contraction so this one does not either).
        coefficient = gl.load(ops.pre + r * 4 + h, mask=live, other=0.0)
        acc = acc + coefficient[:, None] * settled.to(gl.float32)
    mb.stamp(STAGE, trace.COMPUTED)
    cdna4.buffer_store(
        acc.to(gl.bfloat16),
        ops.lin,
        r[:, None] * H + c[None, :],
        mask=mask,
        cache=".wt",
    )
    mb.raise_flag("seam_lin", task)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def norm_stage(
    mb, row, ops, EPS: gl.constexpr, QUANT: gl.constexpr, STAGE: gl.constexpr
):
    """Row ``row``'s RMSNorm (and group-32 FP8) of the collapsed input, as
    ``gluon_mhc_apply_pre_gfx950`` computes it. ``mb`` is the launch's
    row-0 view (the flags live there)."""
    mb.stamp(STAGE, trace.START)
    NW: gl.constexpr = gl.num_warps()
    flags: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    task = gl.minimum(gl.arange(0, 256, flags), SLICES - 1)
    mb.poll_flags("seam_lin", task)
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    layout: gl.constexpr = gl.BlockedLayout([8], [64], [NW], [0])
    hidden = gl.arange(0, NORM_BLOCK, layout=layout)
    mask = hidden < H
    values = cdna4.buffer_load(ops.lin, row * H + hidden, mask=mask, cache=".cv")
    normed = values.to(gl.float32)
    variance = gl.sum(normed * normed, axis=0) / H
    scale = gl.rsqrt(variance + EPS)
    weight = cdna4.buffer_load(ops.norm_weight, hidden, mask=mask).to(gl.float32)
    values = (normed * scale * weight).to(gl.bfloat16)
    cdna4.buffer_store(values, ops.out, row * H + hidden, mask=mask)
    if QUANT:
        groups = gl.reshape(values.to(gl.float32), [NORM_BLOCK // 32, 32])
        amax = gl.maximum(gl.max(gl.abs(groups), 1), 1.0e-4)
        bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
        exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
        inverse = 1.0 / (exponent << 23).to(gl.float32, bitcast=True)
        quantized = (groups * inverse[:, None]).to(gl.float8e4nv)
        quantized = gl.convert_layout(gl.reshape(quantized, [NORM_BLOCK]), layout)
        cdna4.buffer_store(quantized, ops.codes, row * H + hidden, mask=mask)
        group = gl.arange(
            0, NORM_BLOCK // 32, layout=gl.SliceLayout(1, groups.type.layout)
        )
        cdna4.buffer_store(
            exponent.to(gl.uint8),
            ops.scales,
            row * (H // 32) + group,
            mask=group < H // 32,
        )
    mb.stamp(STAGE, trace.END)


__all__ = [
    "NUM_WARPS",
    "REGIONS",
    "SLICES",
    "SeamOperands",
    "norm_stage",
    "slice_stage",
    "stages",
]
