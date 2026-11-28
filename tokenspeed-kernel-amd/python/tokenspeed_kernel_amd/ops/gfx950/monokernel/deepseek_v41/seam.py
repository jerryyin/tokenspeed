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

"""The mHC seam in front of a sublayer: ``slice``, ``norm``, ``mix`` and
``gate`` stages.

TokenSpeed's regular decode runs the attention seam as these kernels
(``models/deepseek_v41.py`` ``_v41_hc_post_pre`` without a fused join):

* ``mhc_post``: the pending post folded into the residual streams,
  ``r'_h = bf16(fma(c_3h, r_3, fma(c_2h, r_2, fma(c_1h, r_1, fma(c_0h, r_0,
  p_h x)))))`` with ``comb`` indexed [input, output];
* ``mhc_apply_pre`` with the norm: the settled streams collapsed with the
  incoming ``pre_mix``, ``s = bf16(sum_h pre_h r'_h)`` (from 0, each product
  rounded), then
  ``bf16(s * rsqrt(mean(s^2) + eps) * w)``;
* with the FP8 projection, the group-32 E4M3 codes and UE8M0 scales of that
  output (``mhc_apply_pre_quantize_fp8``);
* ``mhc_mixes``: the seam's own pre / post / comb from the settled streams
  (the 24-column projection, the RMS of the streams, sigmoids and 20
  Sinkhorn iterations), consumed by the next seam.

Four stages run it, equal to those kernels bit for bit
(``gfx950/mhc.py``: the same FP32 operation order, the same rounding points
and, for the norm, the same reduction layout):

* ``slice``, ``SLICES`` (160) tasks: task ``t`` takes hidden columns
  ``32 t .. 32 t + 31`` of every row and all four streams, stores the
  settled streams (``res_out``) and the collapsed input (``lin``, plain
  words written through to memory), then raises flag ``t`` of
  ``seam_lin``.
* ``norm``, one task per row: polls the 160 flags, loads its row of ``lin``
  past the caches and runs the RMSNorm and the quantization exactly as
  ``gluon_mhc_apply_pre_gfx950`` does (one CTA a row, 4 waves, an
  8192-wide block), so the sum of squares reduces in the same tree.
* ``mix``, ``MIX_SPLITS`` (160) tasks after ``slice`` on the same CTAs: task
  ``s`` is split ``s`` of ``gluon_mhc_mixes_project_gfx950`` at its decode
  configuration (one 64-row block, 4 waves, two 64-wide K tiles of the
  flattened streams, the weight split into three BF16 terms), reading the
  settled streams past the caches once every slice has flagged; it stores
  the partial projection and sum of squares and raises flag ``s`` of
  ``seam_mix``. That configuration serves every step of up to 64 rows, so
  the regular mixes are the same for a row at any row count here.
* ``gate``, one task per row: polls the 160 flags and reduces the partials
  as ``gluon_mhc_mixes_reduce_gfx950`` does at decode (splits over 8
  registers x 4 lanes x 4 waves, one token a CTA), then the sigmoids and the
  Sinkhorn chain with the same hardware reciprocal.

The FFN seam (K2, ``k2.attn_wo_kernel`` with ``FFN_SEAM``) runs the same
four stages with the layer's ``hc_ffn_*`` weights and ``ffn_norm``: the
regular decode FFN seam is the same kernels (``DeepseekV41DecoderLayer.
forward``: ``V41HCPost.finish`` -> ``mhc_post`` of the all-reduced attention
output with the attention seam's post / comb, ``_v41_hc_input`` ->
``mhc_apply_pre`` with the attention seam's pre, ``v41_hc_mixes`` ->
``mhc_mixes``). There ``slice`` polls the attention all-reduce
(``WAIT``: ``attn_reduce`` task ``t`` sums exactly slice ``t``'s columns)
and ``norm`` publishes the BF16 input with its group-32 codes and scales
(the shared expert's ``v41_quantize_fp8`` of that input, the same
quantization).

The regular gfx950 collapse rounds each product before adding it (measured
against ``launch_gluon_mhc_apply_pre_gfx950``: an FMA collapse differs in
about one element of 30,000), so ``slice`` multiplies with an explicit
``v_mul_f32`` and the launch keeps the default FP contraction, as the regular
mixes kernels do. A launch that runs these stages is compiled with
``_extern.extern_compile_options()`` (``raise_flag`` waits for its stores
with an extern intrinsic).
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.mhc import (
    _mhc_mixes_k_permutation,
    _mhc_mixes_split_weight,
    _reciprocal,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (
    HC,
    HIDDEN,
    MAX_ROWS,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

cdna4 = gl.amd.cdna4

H = gl.constexpr(HIDDEN)
COLS = gl.constexpr(32)  # hidden columns a slice task
SLICES = gl.constexpr(HIDDEN // 32)
ROW_TILE = gl.constexpr(64)  # rows a slice task holds (MAX_ROWS padded)
NORM_BLOCK = gl.constexpr(triton.next_power_of_2(HIDDEN))
# The waves of a launch with these stages: the regular norm's reduction tree.
NUM_WARPS = 4

# The mixes' projection: ``gluon_mhc_mixes_project_gfx950``'s decode split
# (up to 64 rows: one 64-row block, 160 splits of two 64-wide K tiles of the
# flattened 4 x HIDDEN streams), one task a split.
MIX_K = gl.constexpr(4 * HIDDEN)
MIX_BLOCK_K = gl.constexpr(64)
MIX_SPLITS = gl.constexpr(160)
MIX_TILES = gl.constexpr(4 * HIDDEN // 64 // 160)

# One flag a slice task and one a projection split, polled in row 0's copy.
REGIONS = (("seam_lin", HIDDEN // 32), ("seam_mix", 160))
# One flag a row of the normed input, raised by ``norm`` with ``PUBLISH`` in
# a launch whose later stages (the front's ``qkv_a``) read it.
PUBLISH_REGIONS = (("seam_in", MAX_ROWS),)

assert HC == 4, "the seam stages are written for four streams"


def stages(
    bases: dict[str, int],
    rows: int,
    publish: bool = False,
    wait: bool = False,
    reduce_reads: tuple[str, ...] = (),
) -> tuple[Stage, ...]:
    """The seam's stages at ``bases`` (``slice``, ``norm``, ``mix``,
    ``gate``); with ``publish``, ``norm`` raises ``seam_in``
    (``PUBLISH_REGIONS``, ``norm_stage(..., PUBLISH=True)``); with ``wait``
    (K2's FFN seam), ``slice`` task ``t`` polls flag ``t`` of the attention
    all-reduce's ``attn_sum`` (``slice_stage(..., WAIT=True)``); with
    ``reduce_reads`` (K2 with the all-reduce folded into ``slice``) it
    polls those regions instead (``slice_operands`` + ``slice_finish``)."""
    first_slice, first_norm, first_mix, first_gate = placement(
        bases, ("slice", "norm", "mix", "gate")
    )
    return (
        Stage(
            "slice",
            int(SLICES),
            first_slice,
            reads=reduce_reads or (("attn_sum",) if wait else ()),
            writes=("seam_lin",),
        ),
        Stage(
            "norm",
            rows,
            first_norm,
            reads=("seam_lin",),
            writes=("seam_in",) if publish else (),
        ),
        Stage(
            "mix", int(MIX_SPLITS), first_mix, reads=("seam_lin",), writes=("seam_mix",)
        ),
        Stage("gate", rows, first_gate, reads=("seam_mix",)),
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
    hc_fn: gl.tensor  # FP32 [24, 4 H]: the seam's mixing projection
    hc_scale: gl.tensor  # FP32 [3]
    hc_base: gl.tensor  # FP32 [24]
    projection: gl.tensor  # FP32 [MIX_SPLITS, R, 24] (launch scratch)
    square_sum: gl.tensor  # FP32 [MIX_SPLITS, R] (launch scratch)
    pre_out: gl.tensor  # FP32 [R, 4]
    post_out: gl.tensor  # FP32 [R, 4]
    comb_out: gl.tensor  # FP32 [R, 4, 4]


OPERANDS = 19  # SeamOperands' fields (``operand_table``)


def operand_table(tensors) -> "torch.Tensor":  # noqa: F821
    """The ``int64 [OPERANDS]`` device table of ``SeamOperands``' base
    addresses (``load_operands``), for a launch that cannot hold 19 more
    pointers in scalar registers (K2's FFN seam). Under graph capture the
    tensors, hence the table, stay fixed."""
    import torch

    if len(tensors) != OPERANDS:
        raise ValueError(f"expected {OPERANDS} seam operands, got {len(tensors)}")
    return torch.tensor(
        [t.data_ptr() for t in tensors], dtype=torch.int64, device=tensors[0].device
    )


@gluon.jit
def _pointer(table, i: gl.constexpr, dtype: gl.constexpr):
    return gl.load(table + i).to(gl.pointer_type(dtype))


@gluon.jit
def load_operands(table):
    """``SeamOperands`` from ``operand_table``'s addresses, loaded where the
    seam runs (scalar loads, so the 19 pointers are not live in scalar
    registers through the stages before it)."""
    bf16: gl.constexpr = gl.bfloat16
    f32: gl.constexpr = gl.float32
    return SeamOperands(
        _pointer(table, 0, bf16),  # x
        _pointer(table, 1, bf16),  # residual
        _pointer(table, 2, f32),  # post
        _pointer(table, 3, f32),  # comb
        _pointer(table, 4, f32),  # pre
        _pointer(table, 5, bf16),  # norm_weight
        _pointer(table, 6, bf16),  # res_out
        _pointer(table, 7, bf16),  # lin
        _pointer(table, 8, bf16),  # out
        _pointer(table, 9, gl.float8e4nv),  # codes
        _pointer(table, 10, gl.uint8),  # scales
        _pointer(table, 11, f32),  # hc_fn
        _pointer(table, 12, f32),  # hc_scale
        _pointer(table, 13, f32),  # hc_base
        _pointer(table, 14, f32),  # projection
        _pointer(table, 15, f32),  # square_sum
        _pointer(table, 16, f32),  # pre_out
        _pointer(table, 17, f32),  # post_out
        _pointer(table, 18, f32),  # comb_out
    )


@gluon.jit
def _mul_rn(a, b):
    """``a * b`` rounded once, never contracted into a later add."""
    return gl.inline_asm_elementwise(
        "v_mul_f32 $0, $1, $2", "=v,v,v", [a, b], dtype=gl.float32, is_pure=True, pack=1
    )


@gluon.constexpr_function
def slice_layout(num_warps):
    """``slice``'s ``[ROW_TILE, COLS]`` register layout."""
    return gl.BlockedLayout([1, 8], [16, 4], [num_warps, 1], [1, 0])


@gluon.jit
def slice_operands(mb, task, ops):
    """``slice`` task ``task``'s operands that do not depend on ``x``, in
    ``slice_layout``: ``(r, c, mask, base, streams, posts, combs, pres)``.
    Loaded first, so their latency overlaps the wait for ``x``."""
    R: gl.constexpr = schedule.rows(mb.plan)
    gl.static_assert(R <= ROW_TILE)
    layout: gl.constexpr = slice_layout(gl.num_warps())
    r = gl.arange(0, ROW_TILE, gl.SliceLayout(1, layout))
    c = task * COLS + gl.arange(0, COLS, gl.SliceLayout(0, layout))
    live = r < R
    mask = live[:, None] & (c < H)[None, :]
    base = r[:, None] * (4 * H) + c[None, :]
    r0 = gl.load(ops.residual + base, mask=mask, other=0.0).to(gl.float32)
    r1 = gl.load(ops.residual + base + H, mask=mask, other=0.0).to(gl.float32)
    r2 = gl.load(ops.residual + base + 2 * H, mask=mask, other=0.0).to(gl.float32)
    r3 = gl.load(ops.residual + base + 3 * H, mask=mask, other=0.0).to(gl.float32)
    p0 = gl.load(ops.post + r * 4, mask=live, other=0.0)
    p1 = gl.load(ops.post + r * 4 + 1, mask=live, other=0.0)
    p2 = gl.load(ops.post + r * 4 + 2, mask=live, other=0.0)
    p3 = gl.load(ops.post + r * 4 + 3, mask=live, other=0.0)
    posts = (p0, p1, p2, p3)
    combs = ()
    for k in gl.static_range(16):
        combs += (gl.load(ops.comb + r * 16 + k, mask=live, other=0.0),)
    e0 = gl.load(ops.pre + r * 4, mask=live, other=0.0)
    e1 = gl.load(ops.pre + r * 4 + 1, mask=live, other=0.0)
    e2 = gl.load(ops.pre + r * 4 + 2, mask=live, other=0.0)
    e3 = gl.load(ops.pre + r * 4 + 3, mask=live, other=0.0)
    pres = (e0, e1, e2, e3)
    return r, c, mask, base, (r0, r1, r2, r3), posts, combs, pres


@gluon.jit
def slice_finish(mb, task, ops, operands, x, STAGE: gl.constexpr):
    """``slice``'s arithmetic on ``slice_operands``' ``operands`` and the
    FP32 ``x`` tile (``slice_layout``); writes and raises ``seam_lin``."""
    r, c, mask, base, streams, posts, combs, pres = operands
    r0, r1, r2, r3 = streams
    layout: gl.constexpr = slice_layout(gl.num_warps())
    acc = gl.zeros([ROW_TILE, COLS], gl.float32, layout)
    for h in gl.static_range(4):
        p = posts[h]
        c0 = combs[h]
        c1 = combs[4 + h]
        c2 = combs[8 + h]
        c3 = combs[12 + h]
        # mhc_post's order: post * x, then FMA over input streams 0..3.
        settled = p[:, None] * x
        settled = gl.fma(c0[:, None], r0, settled)
        settled = gl.fma(c1[:, None], r1, settled)
        settled = gl.fma(c2[:, None], r2, settled)
        settled = gl.fma(c3[:, None], r3, settled)
        settled = settled.to(gl.bfloat16)
        # Written through: the mix projection of other CTAs reads it.
        cdna4.buffer_store(settled, ops.res_out, base + h * H, mask=mask, cache=".wt")
        # mhc_apply_pre's collapse of the BF16 streams from 0: each product
        # rounded, then added (its gfx950 kernel does not contract them), so
        # the product is one explicit multiply the compiler cannot contract.
        coefficient = pres[h]
        acc = acc + _mul_rn(coefficient[:, None] + acc * 0.0, settled.to(gl.float32))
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
def slice_stage(mb, task, ops, STAGE: gl.constexpr, WAIT: gl.constexpr = False):
    """Columns ``32 task ..`` of every row: settle the streams, collapse.
    With ``WAIT`` (K2's FFN seam) ``x`` is the same launch's attention
    all-reduce output: the task polls flag ``task`` of ``attn_sum``
    (``wo.attn_reduce_stage`` task ``task`` sums exactly these 32 columns of
    every row) and loads ``x`` past the caches."""
    mb.stamp(STAGE, trace.START)
    # The operands that do not depend on x load first: with WAIT their
    # latency then overlaps the poll instead of following it.
    operands = slice_operands(mb, task, ops)
    r, c, mask = operands[0], operands[1], operands[2]
    if WAIT:
        lanes = gl.arange(0, 64, gl.BlockedLayout([1], [64], [gl.num_warps()], [0]))
        mb.poll_flags("attn_sum", lanes * 0 + task)
        gl.barrier()
        mb.stamp(STAGE, trace.READY)
        x = cdna4.buffer_load(
            ops.x, r[:, None] * H + c[None, :], mask=mask, other=0.0, cache=".cv"
        )
    else:
        x = gl.load(ops.x + r[:, None] * H + c[None, :], mask=mask, other=0.0)
    slice_finish(mb, task, ops, operands, x.to(gl.float32), STAGE)


@gluon.jit
def norm_stage(
    mb,
    row,
    ops,
    EPS: gl.constexpr,
    QUANT: gl.constexpr,
    STAGE: gl.constexpr,
    PUBLISH: gl.constexpr = False,
):
    """Row ``row``'s RMSNorm (and group-32 FP8) of the collapsed input, as
    ``gluon_mhc_apply_pre_gfx950`` computes it. ``mb`` is the launch's
    row-0 view (the flags live there). With ``PUBLISH`` the outputs are
    written through and flag ``row`` of ``seam_in`` (``PUBLISH_REGIONS``)
    is raised, for the front's ``qkv_a`` of the same launch."""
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
    if PUBLISH:
        cdna4.buffer_store(values, ops.out, row * H + hidden, mask=mask, cache=".wt")
    else:
        cdna4.buffer_store(values, ops.out, row * H + hidden, mask=mask)
    if QUANT:
        groups = gl.reshape(values.to(gl.float32), [NORM_BLOCK // 32, 32])
        amax = gl.maximum(gl.max(gl.abs(groups), 1), 1.0e-4)
        bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
        exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
        inverse = 1.0 / (exponent << 23).to(gl.float32, bitcast=True)
        quantized = (groups * inverse[:, None]).to(gl.float8e4nv)
        quantized = gl.convert_layout(gl.reshape(quantized, [NORM_BLOCK]), layout)
        group = gl.arange(
            0, NORM_BLOCK // 32, layout=gl.SliceLayout(1, groups.type.layout)
        )
        if PUBLISH:
            cdna4.buffer_store(
                quantized, ops.codes, row * H + hidden, mask=mask, cache=".wt"
            )
            cdna4.buffer_store(
                exponent.to(gl.uint8),
                ops.scales,
                row * (H // 32) + group,
                mask=group < H // 32,
                cache=".wt",
            )
        else:
            cdna4.buffer_store(quantized, ops.codes, row * H + hidden, mask=mask)
            cdna4.buffer_store(
                exponent.to(gl.uint8),
                ops.scales,
                row * (H // 32) + group,
                mask=group < H // 32,
            )
    if PUBLISH:
        mb.raise_flag("seam_in", row)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def mix_stage(mb, task, ops, STAGE: gl.constexpr):
    """Split ``task`` of the mixes' projection of the settled streams,
    ``gluon_mhc_mixes_project_gfx950``'s split of the same index at its
    decode configuration (64-row block, 4 waves, two K tiles), so each
    partial is the regular one's bits. Waits for every slice (the settled
    streams), then reads them past the caches."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    flags: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    mb.poll_flags("seam_lin", gl.minimum(gl.arange(0, 256, flags), SLICES - 1))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[NW, 1]
    )
    a_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma_layout, k_width=8
    )
    b_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mfma_layout, k_width=8
    )
    W_PER_LANE: gl.constexpr = MIX_BLOCK_K * 32 // (64 * NW)
    w_layout: gl.constexpr = gl.BlockedLayout(
        [W_PER_LANE, 1],
        [MIX_BLOCK_K // W_PER_LANE, 64 * W_PER_LANE // MIX_BLOCK_K],
        [1, NW],
        [0, 1],
    )
    w_shared_layout: gl.constexpr = gl.SwizzledSharedLayout(8, 1, 8, order=[0, 1])
    w_shared = gl.allocate_shared_memory(
        gl.bfloat16, [3, MIX_BLOCK_K, 32], w_shared_layout
    )
    rows = gl.arange(0, ROW_TILE, layout=gl.SliceLayout(1, a_layout))
    a_k = _mhc_mixes_k_permutation(
        gl.arange(0, MIX_BLOCK_K, layout=gl.SliceLayout(0, a_layout)), MIX_BLOCK_K
    )
    w_k = _mhc_mixes_k_permutation(
        gl.arange(0, MIX_BLOCK_K, layout=gl.SliceLayout(1, w_layout)), MIX_BLOCK_K
    )
    w_cols = gl.arange(0, 32, layout=gl.SliceLayout(0, w_layout))
    a_mask = rows[:, None] < R
    w_mask = w_cols[None, :] < 24
    k_start = task * MIX_TILES * MIX_BLOCK_K
    a_offsets = rows[:, None] * MIX_K + k_start + a_k[None, :]
    w_offsets = w_cols[None, :] * MIX_K + k_start + w_k[:, None]
    acc = gl.zeros([ROW_TILE, 32], gl.float32, mfma_layout)
    square_sum = gl.zeros([ROW_TILE], gl.float32, gl.SliceLayout(1, a_layout))
    for tile in gl.static_range(MIX_TILES):
        x = cdna4.buffer_load(
            ops.res_out, a_offsets + tile * MIX_BLOCK_K, mask=a_mask, cache=".cv"
        )
        w = cdna4.buffer_load(ops.hc_fn, w_offsets + tile * MIX_BLOCK_K, mask=w_mask)
        hi, mid, lo = _mhc_mixes_split_weight(w)
        if tile > 0:
            gl.barrier()  # every wave has read the previous tile's terms
        w_shared.index(0).store(lo)
        w_shared.index(1).store(mid)
        w_shared.index(2).store(hi)
        x_fp32 = x.to(gl.float32)
        square_sum += gl.sum(x_fp32 * x_fp32, axis=1)
        for term in gl.static_range(3):
            acc = cdna4.mfma(x, w_shared.index(term).load(b_layout), acc)
    mb.stamp(STAGE, trace.COMPUTED)
    out_rows = gl.arange(0, ROW_TILE, layout=gl.SliceLayout(1, mfma_layout))
    out_cols = gl.arange(0, 32, layout=gl.SliceLayout(0, mfma_layout))
    cdna4.buffer_store(
        acc,
        ops.projection,
        (task * R + out_rows[:, None]) * 24 + out_cols[None, :],
        mask=(out_rows[:, None] < R) & (out_cols[None, :] < 24),
        cache=".wt",
    )
    cdna4.buffer_store(
        square_sum, ops.square_sum, task * R + rows, mask=rows < R, cache=".wt"
    )
    mb.raise_flag("seam_mix", task)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def gate_stage(
    mb,
    row,
    ops,
    RMS_EPS: gl.constexpr,
    HC_EPS: gl.constexpr,
    SINKHORN_ITERS: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Row ``row``'s pre / post / comb from the 160 partials, as
    ``gluon_mhc_mixes_reduce_gfx950`` computes a token at decode (splits over
    8 registers x 4 lanes x 4 waves, one token a CTA)."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    gl.static_assert(NW == 4)
    flags: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    mb.poll_flags("seam_mix", gl.minimum(gl.arange(0, 256, flags), MIX_SPLITS - 1))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    SPLIT_BLOCK: gl.constexpr = 128
    layout: gl.constexpr = gl.BlockedLayout(
        [8, 1, 1, 1], [4, 1, 4, 4], [4, 1, 1, 1], [3, 2, 1, 0]
    )
    matrix_layout: gl.constexpr = gl.SliceLayout(0, layout)
    splits = gl.arange(
        0,
        SPLIT_BLOCK,
        layout=gl.SliceLayout(1, gl.SliceLayout(2, gl.SliceLayout(3, layout))),
    )
    tokens = row + gl.arange(
        0, 1, layout=gl.SliceLayout(0, gl.SliceLayout(2, gl.SliceLayout(3, layout)))
    )
    rows = gl.arange(
        0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(3, layout)))
    )
    cols = gl.arange(
        0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, layout)))
    )
    matrix = rows[None, None, :, None] * 4 + cols[None, None, None, :]
    head = gl.zeros([SPLIT_BLOCK, 1, 4, 4], gl.float32, layout)
    comb = gl.zeros([SPLIT_BLOCK, 1, 4, 4], gl.float32, layout)
    squares = gl.zeros([SPLIT_BLOCK, 1, 4, 4], gl.float32, layout)
    for split_start in gl.static_range(0, MIX_SPLITS, SPLIT_BLOCK):
        split = (split_start + splits)[:, None, None, None]
        live = (split < MIX_SPLITS) & (tokens < R)[None, :, None, None]
        at = split * R + tokens[None, :, None, None]
        head += cdna4.buffer_load(
            ops.projection, at * 24 + matrix, mask=live, cache=".cv"
        )
        comb += cdna4.buffer_load(
            ops.projection, at * 24 + 8 + matrix, mask=live, cache=".cv"
        )
        squares += cdna4.buffer_load(
            ops.square_sum, at + matrix * 0, mask=live, cache=".cv"
        )
    head = gl.sum(head, axis=0)
    comb = gl.sum(comb, axis=0)
    inverse_rms = gl.rsqrt(gl.sum(squares, axis=0) / (4 * H) + RMS_EPS)
    out_rows = gl.arange(
        0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, matrix_layout))
    )[None, :, None]
    out_cols = gl.arange(
        0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, matrix_layout))
    )[None, None, :]
    out_tokens = (
        row
        + gl.arange(0, 1, layout=gl.SliceLayout(1, gl.SliceLayout(2, matrix_layout)))[
            :, None, None
        ]
    )
    out_matrix = out_rows * 4 + out_cols
    out_live = out_tokens < R
    head_scale = gl.where(
        out_rows == 0, gl.load(ops.hc_scale), gl.load(ops.hc_scale + 1)
    )
    head_base = gl.load(ops.hc_base + out_matrix, mask=out_rows < 2, other=0.0)
    head = 1.0 / (1.0 + gl.exp(-(head * inverse_rms * head_scale + head_base)))
    gl.store(
        ops.pre_out + out_tokens * 4 + out_matrix,
        head + HC_EPS,
        mask=out_live & (out_rows == 0),
    )
    gl.store(
        ops.post_out + out_tokens * 4 + out_matrix - 4,
        head * 2.0,
        mask=out_live & (out_rows == 1),
    )
    comb = comb * inverse_rms * gl.load(ops.hc_scale + 2) + gl.load(
        ops.hc_base + 8 + out_matrix
    )
    row_max = gl.max(comb, axis=2)
    comb = gl.exp(comb - row_max[:, :, None])
    row_sum = gl.sum(comb, axis=2)
    comb = comb * _reciprocal(row_sum)[:, :, None] + HC_EPS
    col_sum = gl.sum(comb, axis=1)
    comb = comb * _reciprocal(col_sum + HC_EPS)[:, None, :]
    for _ in gl.static_range(1, SINKHORN_ITERS):
        row_sum = gl.sum(comb, axis=2)
        comb = comb * _reciprocal(row_sum + HC_EPS)[:, :, None]
        col_sum = gl.sum(comb, axis=1)
        comb = comb * _reciprocal(col_sum + HC_EPS)[:, None, :]
    gl.store(ops.comb_out + out_tokens * 16 + out_matrix, comb, mask=out_live)
    mb.stamp(STAGE, trace.END)


__all__ = [
    "MIX_SPLITS",
    "NUM_WARPS",
    "OPERANDS",
    "PUBLISH_REGIONS",
    "REGIONS",
    "SLICES",
    "SeamOperands",
    "gate_stage",
    "load_operands",
    "mix_stage",
    "norm_stage",
    "operand_table",
    "slice_finish",
    "slice_layout",
    "slice_operands",
    "slice_stage",
    "stages",
]
