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

"""K2's routed MXFP4 expert stages: the FFN's top-6 routed experts of a rank
and their join with the shared expert, bit for bit the regular gfx950 decode.

TokenSpeed's regular decode at MoE TP (every rank holds all 384 experts with
``moe_intermediate_size / tp`` columns, 576 at TP4) runs three kernels a
layer (as a TP4 decode trace shows): ``_mxfp4_quantize_cdna4_scale_kernel``
(``fused/quantize.py``, E2M1 activations, CDNA4-swizzled E8M0 scales),
``_stage1_mxfp4_direct_mfma_gluon`` (``decode_stage1.py``, one program a
route and 64-column gate/up slice, SwiGLU and MXFP4 requantization fused)
and ``_stage2_mxfp4_direct_mfma_gluon`` (``decode_stage2.py``, finalized:
one program a row and down column tile, the six routes summed in slot order
with their top-k weights, BF16), then ``torch.add(routed, shared)``
(``models/deepseek_v41_moe.py`` ``forward_normal``) before the MoE
all-reduce. The dispatch (``fused/moe.py``) and its tables pick each
stage's tiles by row count (``regular_config``).

Three stages run it:

* ``ex_quant``, one task a row: ``_mxfp4_quantize_cdna4_scale_kernel``'s
  arithmetic (``_mxfp4_quantize_block``: the amax rounded up to a power of
  two, its exponent - 2 the scale, software RNE to E2M1 with saturation
  and the denormal path) for the row's 160 groups, packed bytes and
  swizzled scales written through; flag ``row`` of ``ex_q``.
* ``expert_ug``, the regular stage 1's programs as tasks
  (``decode_stage1.stage1_direct_program``): polls ``ex_q`` of its row,
  activation rows and top-k IDs read past the caches (``".cv"``), the MXFP4
  intermediate and its scales written through; flag ``task`` of ``ex_ug``.
* ``expert_down``, the regular stage 2's programs as tasks
  (``decode_stage2.stage2_direct_program``, the regular slot-parallel
  choice of the row count, on wider column tiles: ``stage_config``): polls
  its row's ``ex_ug`` flags, then, with
  ``JOIN``, adds the shared expert's BF16 tile to the BF16 routed tile as
  ``torch.add`` does; the rank's MoE partial is written through and flag
  ``task`` of ``ex_out`` raised for the MoE all-reduce.

The instructions are the regular kernels' (the programs are their bodies),
so every element equals the regular path's whatever the CTA's wave count:
each is one scaled-MFMA chain over the K tiles in order and one slot-order
route sum in one lane. For the same reason the launch may take other
tiles and load depths than the regular dispatch (``stage_config``): the
down tile's width and stage 1's prefetch depth change which elements a
task holds and when its loads issue, not any element's arithmetic, so the
GPU test still compares every output with ``torch.equal``. A persistent
launch runs one task a CU at a time where the regular grid overlaps
several programs a CU, so fewer, wider down tasks and deeper stage-1
prefetch cut its rounds of latency-bound tasks (``k2_bench.py --part
moe`` times the launch against the regular MoE block).

Technique (routed experts as stages of the decode megakernel, the shared
expert joined in the down stage's epilogue): ATOM
``atom/models/deepseek_v41/mono/`` at
380aeb8a094e6506ae08d31f6e0189af302420c5 (MIT) and vLLM's DeepSeek V4
monokernel ``stages/moe.py`` at e719b41e2233db39041ba78a70ac8f425a7f03e1
(Apache-2.0), by feature only; no code of either is used, the arithmetic
is TokenSpeed's own regular kernels'.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import front, wo
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (
    HIDDEN,
    MAX_ROWS,
    SWIGLU_LIMIT,
    TOPK,
    inter,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (
    ROUTED as N_ROUTED,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.decode_stage1 import (
    stage1_direct_program,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.decode_stage2 import (
    stage2_direct_program,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.quantize_gluon import (
    _mxfp4_store_cdna4_scale,
)

NUM_WARPS = front.NUM_WARPS
LIMIT = SWIGLU_LIMIT
H = gl.constexpr(HIDDEN)
K_SCALE = gl.constexpr(HIDDEN // 32)
STAGE1_BLOCK_N = 64  # fused/moe.py: stage1_block_n
STAGE1_BLOCK_K = 128
M_DUP = 4
# The same constants for the jit functions below.
S1_BN = gl.constexpr(STAGE1_BLOCK_N)
S1_BK = gl.constexpr(STAGE1_BLOCK_K)
MD = gl.constexpr(M_DUP)
K6 = gl.constexpr(TOPK)
E = gl.constexpr(N_ROUTED)
W13_OFFSET_LIMIT = 2**31  # the int32 buffer offsets of stage 1's W13 loads


@gluon.constexpr_function
def w13_expert_in_base(inter):
    """Whether the rank's W13 (``N_ROUTED x HIDDEN / 2 x 2 inter`` bytes)
    ends past 2**31 bytes, so ``expert_ug`` moves the expert's offset into
    the buffer base (``stage1_direct_program``'s ``W_EXPERT_IN_BASE``, which
    the regular launch, ``decode_stage1.invoke_stage1_mxfp4_mfma_decode_gluon``,
    takes from the tensor's experts x expert stride; ``stride_table`` refuses
    a W13 where the two disagree): at MoE TP2 (inter 1152) the int32 offsets
    of experts 364 and above wrap and their loads read zeros; TP4's W13
    stays below. Host code calls it too (a plain ``bool`` there)."""
    return N_ROUTED * (HIDDEN // 2) * 2 * inter > W13_OFFSET_LIMIT


def regular_config(rows: int, inter: int) -> dict[str, object]:
    """The regular dispatch's choices at ``rows`` (``fused/moe.py``
    ``gluon_mxfp_precomputed_mxfp4_fused_moe`` -> finalized direct decode):
    stage 1's prefetch depth, stage 2's slot parallelism and tiles.

    The finalized direct decode serves a row count only through
    ``_DIRECT_DECODE_MAX_M`` (2) or, for this shape, the slot-parallel bound
    (``_SLOT_PARALLEL_DIRECT_DECODE_MAX_M``: 32); above it (48 rows) the
    regular dispatch runs another kernel family, which these stages do not
    reproduce, so they refuse it."""
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused import moe as fused_moe
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused import tuning

    shape = dict(
        hidden_dim=HIDDEN,
        inter_dim=inter,
        num_local_experts=N_ROUTED,
        num_experts=N_ROUTED,
        top_k=TOPK,
    )
    prefetch = tuning._select_direct_stage1_prefetch_tiles(**shape)
    slot_parallel = rows <= fused_moe._SLOT_PARALLEL_DIRECT_DECODE_MAX_M.get(
        (HIDDEN, inter, N_ROUTED, TOPK), 0
    )
    if rows > max(fused_moe._DIRECT_DECODE_MAX_M, 32 if slot_parallel else 0):
        raise ValueError(
            f"the regular decode does not run the direct MXFP4 stages at {rows} rows"
        )
    block_n, block_k = fused_moe._select_direct_stage2_tiles(
        rows, ep_deferred=False, **shape
    )
    if slot_parallel:
        block_n = 32 if rows >= 12 else 16
    return {
        "PREFETCH": prefetch,
        "SLOT_PARALLEL": slot_parallel,
        "S2_BLOCK_N": block_n,
        "S2_BLOCK_K": block_k,
    }


# The launch's own choices (``stage_config``): the down stage's columns a
# task in the slot-parallel schedule, stage 1's K-loop prefetch depth, and
# stage 1's gate/up columns a task from ``UG_WIDE_ROWS`` rows on.
DOWN_BLOCK_N = 128
UG_PREFETCH = 4
UG_WIDE_ROWS = 8
UG_WIDE_BLOCK_N = 128


def stage_config(rows: int, inter: int) -> dict[str, object]:
    """The launch's tiles at ``rows``: ``regular_config``'s slot-parallel
    choice and down ``BLOCK_K``, with ``DOWN_BLOCK_N`` columns a down task
    (slot-parallel only), ``UG_PREFETCH`` stage-1 prefetch tiles and
    ``UG_BLOCK_N`` stage-1 columns a task (the regular ``STAGE1_BLOCK_N``,
    ``UG_WIDE_BLOCK_N`` from ``UG_WIDE_ROWS`` rows). None changes an
    element's arithmetic (module docstring). Chosen with both weight
    strides' alignment stated (``load_strides``) by timing the experts
    launch with ``k2_bench.py --part moe`` at TP4: 128-column down tasks
    with prefetch 4 beat 64-column ones with prefetch 8 at 6 and 12 rows,
    and 128 stage-1 columns are faster than 64 from 8 rows, not at 6."""
    config = dict(regular_config(rows, inter))
    if config["SLOT_PARALLEL"]:
        config["S2_BLOCK_N"] = DOWN_BLOCK_N
    config["PREFETCH"] = UG_PREFETCH
    config["UG_BLOCK_N"] = UG_WIDE_BLOCK_N if rows >= UG_WIDE_ROWS else STAGE1_BLOCK_N
    return config


def ug_tasks(rows: int, inter: int, ug_block_n: int = STAGE1_BLOCK_N) -> int:
    """Stage 1's grid: a task a route and ``ug_block_n``-column gate/up
    slice (the regular 64 by default)."""
    return rows * TOPK * (2 * inter // ug_block_n)


def down_tasks(rows: int, block_n: int) -> int:
    """Stage 2's finalized grid: a task a row and down column tile."""
    return rows * (HIDDEN // block_n)


REGIONS = (
    ("ex_q", MAX_ROWS),
    ("ex_ug", ug_tasks(MAX_ROWS, inter(2))),
    ("ex_out", down_tasks(MAX_ROWS, 16)),
    ("moe_sum", wo.RED_TASKS),  # one flag a moe_reduce task
)


def peer_regions(world: int) -> tuple[tuple[str, int], ...]:
    """The MoE all-reduce's peer regions at ``world`` ranks (per row; the
    plan keeps two copies), shaped as the attention all-reduce's."""
    return (
        ("moe_red", world * wo.RED_WORDS // 2),
        ("moe_red_flag", world * wo.PRODUCERS),
    )


PEERS = ("moe_red", "moe_red_flag")
FLAGS = ("moe_red_flag",)


# Byte alignment ``load_strides`` states for the experts' weight strides
# (the regular kernels' stride specialization; the checkpoint's are
# multiples of 2^15); ``stride_table`` refuses tensors that break it.
W_STRIDE_ALIGN_BYTES = 16
W_STRIDE_ALIGN = gl.constexpr(W_STRIDE_ALIGN_BYTES)


def stride_table(q_hidden_scale, w13, w13_scale, q_inter_scale, w2, w2_scale):
    """The ``ExpertStrides`` values, as the regular invokers pass them. The
    weights' expert strides must be multiples of ``W_STRIDE_ALIGN_BYTES``
    (``load_strides`` states it to the compiler)."""
    for name, w in (("w13", w13), ("w2", w2)):
        if w.stride(0) % W_STRIDE_ALIGN_BYTES:
            raise ValueError(
                f"{name} expert stride {w.stride(0)} is not a multiple of "
                f"{W_STRIDE_ALIGN_BYTES} bytes"
            )
    in_base = w13_expert_in_base(w13.shape[2] // 2)
    if (w13.shape[0] * w13.stride(0) > W13_OFFSET_LIMIT) != in_base:
        raise ValueError(
            f"w13 of {w13.shape[0]} x {w13.stride(0)} bytes: expert_ug takes "
            f"W_EXPERT_IN_BASE={in_base} from its unpadded size"
        )
    return [
        q_hidden_scale.stride(0),
        q_hidden_scale.stride(1),
        w13.stride(0),
        w13_scale.stride(0),
        w13_scale.stride(1),
        w13_scale.stride(2),
        q_inter_scale.stride(0),
        q_inter_scale.stride(1),
        w2.stride(0),
        w2_scale.stride(0),
        w2_scale.stride(1),
        w2_scale.stride(2),
    ]


def stages(
    bases: dict[str, int],
    rows: int,
    inter: int,
    block_n: int,
    world: int = 1,
    ug_block_n: int = STAGE1_BLOCK_N,
    chained: bool = False,
) -> tuple[Stage, ...]:
    """``ex_quant``, ``expert_ug`` and ``expert_down`` at ``bases``; at
    ``world`` > 1 also ``moe_push`` and ``moe_reduce`` (the MoE all-reduce;
    their ``bases`` entries are read only then). ``chained`` (the chained
    K2, ``expert_stages(CHAIN=True)``): ``ex_quant`` polls the FFN seam's
    ``seam_in``, ``expert_ug`` also the route's ``route_row`` and
    ``expert_down`` also the shared expert's ``sh_out``."""
    if ug_block_n not in (64, 128):
        raise ValueError(f"stage 1 tiles of 64 or 128 columns, not {ug_block_n}")
    if 2 * inter % ug_block_n or HIDDEN % block_n:
        raise ValueError(f"unsupported expert tiles at intermediate {inter}")
    core = ("ex_quant", "expert_ug", "expert_down")
    first_q, first_ug, first_down = placement({k: bases[k] for k in core}, core)
    reduce = ()
    if world > 1:
        tail = ("moe_push", "moe_reduce")
        first_push, first_red = placement({k: bases[k] for k in tail}, tail)
        reduce = (
            Stage(
                "moe_push",
                rows,
                first_push,
                reads=("ex_out",),
                writes=("moe_red", "moe_red_flag"),
            ),
            Stage(
                "moe_reduce",
                wo.RED_TASKS,
                first_red,
                reads=("moe_red", "moe_red_flag"),
                writes=("moe_sum",),
            ),
        )
    return (
        Stage(
            "ex_quant",
            rows,
            first_q,
            reads=("seam_in",) if chained else (),
            writes=("ex_q",),
        ),
        Stage(
            "expert_ug",
            ug_tasks(rows, inter, ug_block_n),
            first_ug,
            reads=("ex_q", "route_row") if chained else ("ex_q",),
            writes=("ex_ug",),
        ),
        Stage(
            "expert_down",
            down_tasks(rows, block_n),
            first_down,
            reads=("ex_ug", "sh_out") if chained else ("ex_ug",),
            writes=("ex_out",),
        ),
    ) + reduce


@aggregate
class ExpertOperands:
    """The routed experts' tensors (``R`` rows; ``I`` the rank's intermediate
    size; weights as the regular path prepares them: gdot128-shuffled,
    CDNA4-swizzled scales)."""

    hidden: gl.tensor  # BF16 [R, 5120]: the MoE input
    q_hidden: gl.tensor  # uint8 [R, 2560]: its E2M1 codes (launch scratch)
    q_hidden_scale: gl.tensor  # uint8 CDNA4-swizzled [K_SCALE_PAD * 32, ceil(R / 32)]
    w13: gl.tensor  # uint8 [384, 2560 (padded), 2 I]
    w13_scale: gl.tensor  # uint8 [384, Kscale * 32, ceil(2 I / 32)]
    topk_ids: gl.tensor  # int32 [R, 6]
    topk_weights: gl.tensor  # FP32 [R, 6]
    q_inter: gl.tensor  # uint8 [R * 6, I / 2] (launch scratch)
    q_inter_scale: gl.tensor  # uint8 CDNA4-swizzled (launch scratch)
    w2: gl.tensor  # uint8 [384, I / 2 (padded), 5120]
    w2_scale: gl.tensor  # uint8 [384, Iscale * 32, 160]
    shared: gl.tensor  # BF16 [R, 5120]: the rank's shared-expert partial
    out: gl.tensor  # BF16 [R, 5120]: routed + shared, the MoE partial


@aggregate
class ExpertStrides:
    """The regular invokers' runtime strides (``q_hidden_scale``,
    ``w13`` / ``w13_scale``, ``q_inter_scale``, ``w2`` / ``w2_scale``)."""

    xs0: gl.tensor
    xs1: gl.tensor
    w13_e: gl.tensor
    w13s_e: gl.tensor
    w13s_0: gl.tensor
    w13s_1: gl.tensor
    is0: gl.tensor
    is1: gl.tensor
    w2_e: gl.tensor
    w2s_e: gl.tensor
    w2s_0: gl.tensor
    w2s_1: gl.tensor


@gluon.jit
def load_strides(strides, ALIGN_W2: gl.constexpr = True):
    """``ExpertStrides`` from the launch's int32 ``[12]`` stride table (in
    the field order; ``stride_table`` builds it), so a unit stride is not
    specialized into a launch constant.

    A stride read from memory carries no alignment, where the regular
    kernels' stride arguments are specialized (divisible by 16): the stage
    programs then load every weight tile a byte at a time
    (``buffer_load_ubyte``, 18 for each 16-byte load), and those byte loads
    dominate the launch's latency. The gate/up weights' expert stride is
    stated as a multiple of ``W_STRIDE_ALIGN`` bytes, and with ``ALIGN_W2``
    (on; off only as ``k2_bench.py --experts-unaligned-w2``'s probe) the down
    weights' too, which keeps the 16-byte loads; the bits are equal either
    way. The 4-rank build stays spill-free with both because
    ``k2.experts_kernel`` loads the MoE all-reduce's peers only after the
    expert stages."""
    w13_e = gl.multiple_of(gl.load(strides + 2), W_STRIDE_ALIGN)
    if ALIGN_W2:
        w2_e = gl.multiple_of(gl.load(strides + 8), W_STRIDE_ALIGN)
    else:
        w2_e = gl.load(strides + 8)
    return ExpertStrides(
        gl.load(strides + 0),
        gl.load(strides + 1),
        w13_e,
        gl.load(strides + 3),
        gl.load(strides + 4),
        gl.load(strides + 5),
        gl.load(strides + 6),
        gl.load(strides + 7),
        w2_e,
        gl.load(strides + 9),
        gl.load(strides + 10),
        gl.load(strides + 11),
    )


@gluon.jit
def _mxfp4_quantize_groups(x):
    """``fused/quantize.py`` ``_mxfp4_quantize_block`` on every group (axis
    1) of ``x``: the same operations in the same order."""
    amax = gl.max(gl.abs(x), axis=1)
    amax = amax.to(gl.int32, bitcast=True)
    amax = (amax + 0x200000).to(gl.uint32, bitcast=True) & 0xFF800000
    amax = amax.to(gl.float32, bitcast=True)
    unbiased = gl.floor(gl.log2(amax)) - 2
    unbiased = gl.minimum(gl.maximum(unbiased, -127.0), 127.0)
    scale_byte = (unbiased + 127).to(gl.uint8)
    qx = x * gl.exp2(-unbiased)[:, None]
    qx = qx.to(gl.uint32, bitcast=True)
    sign = qx & 0x80000000
    qx = qx ^ sign
    qx_fp32 = qx.to(gl.float32, bitcast=True)
    saturate = qx_fp32 >= 6.0
    denormal = (~saturate) & (qx_fp32 < 1.0)
    normal = ~(saturate | denormal)
    DENORM_INT: gl.constexpr = ((127 - 1) + (23 - 1) + 1) << 23
    denorm_float = gl.full(x.shape, DENORM_INT, gl.int32, x.type.layout).to(
        gl.float32, bitcast=True
    )
    denormal_x = (qx_fp32 + denorm_float).to(gl.uint32, bitcast=True)
    denormal_x -= DENORM_INT
    denormal_x = denormal_x.to(gl.uint8)
    normal_x = qx
    mant_odd = (normal_x >> 22) & 1
    normal_x += 0xC11FFFFF
    normal_x += mant_odd
    normal_x = (normal_x >> 22).to(gl.uint8)
    e2m1 = gl.full(x.shape, 0x7, gl.uint8, x.type.layout)
    e2m1 = gl.where(normal, normal_x, e2m1)
    e2m1 = gl.where(denormal, denormal_x, e2m1)
    e2m1 = e2m1 | (sign >> 28).to(gl.uint8)
    return e2m1, scale_byte


@gluon.jit
def quant_stage(mb, row, ops, st, STAGE: gl.constexpr, WAIT: gl.constexpr = False):
    """Row ``row``'s E2M1 codes and swizzled E8M0 scales, as the regular
    activation quantizer (``M_SWIZZLE`` 32, ``K_SWIZZLE`` 8) writes them.
    ``WAIT`` (the chained K2): after the row's ``seam_in`` flag."""
    mb.stamp(STAGE, trace.START)
    NW: gl.constexpr = gl.num_warps()
    if WAIT:
        lanes = gl.arange(0, 64, gl.BlockedLayout([1], [64], [NW], [0]))
        mb.poll_flags("seam_in", row + lanes * 0)
        gl.barrier()
    mb.stamp(STAGE, trace.READY)
    # [160 groups, 32 values]: a group's values in one thread's row of 32.
    layout: gl.constexpr = gl.BlockedLayout([1, 32], [64, 1], [NW, 1], [1, 0])
    GP: gl.constexpr = 256
    g = gl.arange(0, GP, gl.SliceLayout(1, layout))
    v = gl.arange(0, 32, gl.SliceLayout(0, layout))
    live = (g < K_SCALE)[:, None] & (v < 32)[None, :]
    x = gl.load(
        ops.hidden + row * H + g[:, None] * 32 + v[None, :],
        mask=live,
        other=0.0,
        cache_modifier=".cv",
    ).to(gl.float32)
    e2m1, scale_byte = _mxfp4_quantize_groups(x)
    e2m1 = gl.reshape(e2m1, [GP, 16, 2])
    evens, odds = gl.split(e2m1)
    packed = evens | (odds << 4)
    plain: gl.constexpr = gl.BlockedLayout([1, 16], [64, 1], [NW, 1], [1, 0])
    packed = gl.convert_layout(packed, plain)
    pg = gl.arange(0, GP, gl.SliceLayout(1, plain))
    pb = gl.arange(0, 16, gl.SliceLayout(0, plain))
    gl.store(
        ops.q_hidden + row * (H // 2) + pg[:, None] * 16 + pb[None, :],
        packed,
        mask=(pg < K_SCALE)[:, None] & (pb < 16)[None, :],
        cache_modifier=".wt",
    )
    sg = gl.arange(0, GP, scale_byte.type.layout)
    valid = sg < K_SCALE
    _mxfp4_store_cdna4_scale(
        ops.q_hidden_scale,
        gl.where(valid, scale_byte, 0),
        row + sg * 0,
        sg,
        st.xs0,
        st.xs1,
        valid,
        M_SWIZZLE=32,
        K_SWIZZLE=8,
        CACHE=".wt",
    )
    mb.raise_flag("ex_q", row)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def ug_stage(
    mb,
    task,
    ops,
    st,
    INTER: gl.constexpr,
    PREFETCH: gl.constexpr,
    ALPHA: gl.constexpr,
    LIMIT: gl.constexpr,
    BETA: gl.constexpr,
    STAGE: gl.constexpr,
    X_CACHE: gl.constexpr = ".cv",
    UG_BLOCK_N: gl.constexpr = S1_BN,
    CHAIN: gl.constexpr = False,
):
    """Stage 1's program ``task`` (route ``task // slices``, gate/up slice
    ``task % slices`` of ``UG_BLOCK_N`` columns) after its row's ``ex_q``
    flag (``CHAIN``: and its row's ``route_row`` flag first); the expert's
    W13 offset in the buffer base where W13 ends past 2**31 bytes
    (``w13_expert_in_base``)."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    SLICES: gl.constexpr = 2 * INTER // UG_BLOCK_N
    NW: gl.constexpr = gl.num_warps()
    lanes = gl.arange(0, 64, gl.BlockedLayout([1], [64], [NW], [0]))
    if CHAIN:
        mb.poll_flags("route_row", task // (SLICES * K6) + lanes * 0)
    mb.poll_flags("ex_q", task // (SLICES * K6) + lanes * 0)
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    stage1_direct_program(
        task,
        ops.q_hidden,
        ops.q_hidden_scale,
        ops.w13,
        ops.w13_scale,
        ops.topk_ids,
        ops.q_inter,
        ops.q_inter_scale,
        R,
        H,
        2 * INTER,
        0,
        E,
        2 * INTER,
        H // 2,
        1,
        st.xs0,
        st.xs1,
        st.w13_e,
        st.w13s_e,
        st.w13s_0,
        st.w13s_1,
        INTER // 2,
        1,
        st.is0,
        st.is1,
        K6,
        1,
        H // 2,
        K6,
        S1_BK,
        UG_BLOCK_N,
        MD,
        True,
        ALPHA,
        LIMIT,
        BETA,
        PREFETCH,
        X_CACHE,
        ".wt",
        w13_expert_in_base(INTER),
    )
    mb.raise_flag("ex_ug", task)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def down_stage(
    mb,
    task,
    ops,
    st,
    INTER: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    SLOT_PARALLEL: gl.constexpr,
    JOIN: gl.constexpr,
    STAGE: gl.constexpr,
    X_CACHE: gl.constexpr = ".cv",
    UG_BLOCK_N: gl.constexpr = S1_BN,
    CHAIN: gl.constexpr = False,
):
    """Stage 2's program ``task`` (row ``task // tiles``) after every
    ``ex_ug`` flag of its row; with ``JOIN`` the shared partial is added
    (``CHAIN``: after the ``sh_out`` flags of the shared-expert down tiles
    its columns cover, ``front.gemv_tile(R)`` columns a flag)."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    SLICES: gl.constexpr = 2 * INTER // UG_BLOCK_N
    PER_ROW: gl.constexpr = SLICES * K6
    gl.static_assert(PER_ROW <= 256)
    NW: gl.constexpr = gl.num_warps()
    row = task // (H // BLOCK_N)
    lanes = gl.arange(0, 256, gl.BlockedLayout([1], [64], [NW], [0]))
    if CHAIN:
        CT: gl.constexpr = front._ct(R)
        SH_TILES: gl.constexpr = (BLOCK_N + CT - 1) // CT
        sh0 = (task % (H // BLOCK_N)) * BLOCK_N // CT
        mb.poll_flags("sh_out", sh0 + gl.minimum(lanes, SH_TILES - 1))
    mb.poll_flags("ex_ug", row * PER_ROW + gl.minimum(lanes, PER_ROW - 1))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    stage2_direct_program(
        task,
        ops.q_inter,
        ops.q_inter_scale,
        ops.w2,
        ops.w2_scale,
        ops.topk_ids,
        ops.topk_weights,
        ops.out,
        ops.out,
        R,
        H,
        0,
        E,
        H,
        INTER,
        INTER // 2,
        1,
        st.is0,
        st.is1,
        st.w2_e,
        st.w2s_e,
        st.w2s_0,
        st.w2s_1,
        H,
        1,
        K6,
        1,
        K6,
        1,
        INTER // 2,
        K6,
        BLOCK_K,
        BLOCK_N,
        MD,
        True,
        False,
        SLOT_PARALLEL,
        ops.shared,
        X_CACHE,
        ".wt",
        JOIN,
    )
    mb.raise_flag("ex_out", task)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def push_stage(
    mb,
    row,
    ops,
    BLOCK_N: gl.constexpr,
    RANK: gl.constexpr,
    WORLD: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Row ``row``'s MoE partial (routed + shared, BF16) after every
    ``ex_out`` flag of the row, put as BF16 pairs to every rank's
    ``moe_red`` copy; flag ``RANK x 512 + row`` of every rank's
    ``moe_red_flag``."""
    mb.stamp(STAGE, trace.START)
    NW: gl.constexpr = gl.num_warps()
    TILES: gl.constexpr = H // BLOCK_N
    gl.static_assert(TILES <= 512)
    flags: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    lanes = gl.arange(0, 512, flags)
    mb.poll_flags("ex_out", row * TILES + gl.minimum(lanes, TILES - 1))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    layout: gl.constexpr = gl.BlockedLayout([4], [64], [NW], [0])
    for b in gl.static_range(H // 1024):
        col = b * 1024 + gl.arange(0, 1024, layout)
        part = gl.amd.cdna4.buffer_load(ops.out, row * H + col, cache=".cv")
        words = wo._pack_pairs_1d(part.to(gl.float32), 1024)
        w = b * 512 + gl.arange(0, 512, words.type.layout)
        for p in gl.static_range(WORLD):
            mb.store_words_peer(
                "moe_red", p, 2 * mb.row_offset(row) + RANK * wo.RW + w, words
            )
    mb.raise_flag_peers("moe_red_flag", RANK * wo.PROD + row)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def expert_stages(
    mb,
    ops,
    st,
    PLAN: gl.constexpr,
    INTER: gl.constexpr,
    PREFETCH: gl.constexpr,
    ALPHA: gl.constexpr,
    LIMIT: gl.constexpr,
    BETA: gl.constexpr,
    S2_BLOCK_N: gl.constexpr,
    S2_BLOCK_K: gl.constexpr,
    SLOT_PARALLEL: gl.constexpr,
    JOIN: gl.constexpr,
    X_CACHE: gl.constexpr = ".cv",
    UG_BLOCK_N: gl.constexpr = S1_BN,
    CHAIN: gl.constexpr = False,
):
    """The quantize rows, then the stage-1 tasks in rounds, then the
    stage-2 tasks in rounds; at ``WORLD`` > 1 ``moe_reduce_stages``
    follows. A CTA's stages poll only earlier ones.
    ``X_CACHE``: the cache modifier of the stage programs' loads of rows
    other CTAs wrote (``".cv"``; another value is a speed probe only, see
    ``k2.experts_kernel``). ``CHAIN`` (the chained K2, ``stages(chained=
    True)``): the stages also poll the FFN seam's, the route's and the
    shared expert's flags."""
    task, active = schedule.stage_task(PLAN, "ex_quant")
    if active:
        quant_stage(mb, task, ops, st, "ex_quant", CHAIN)
    first, rounds = schedule.stage_rounds(PLAN, "expert_ug")
    G: gl.constexpr = schedule.grid(PLAN)
    for i in range(rounds):
        ug_stage(
            mb,
            first + i * G,
            ops,
            st,
            INTER,
            PREFETCH,
            ALPHA,
            LIMIT,
            BETA,
            "expert_ug",
            X_CACHE,
            UG_BLOCK_N,
            CHAIN,
        )
    first, rounds = schedule.stage_rounds(PLAN, "expert_down")
    for i in range(rounds):
        down_stage(
            mb,
            first + i * G,
            ops,
            st,
            INTER,
            S2_BLOCK_N,
            S2_BLOCK_K,
            SLOT_PARALLEL,
            JOIN,
            "expert_down",
            X_CACHE,
            UG_BLOCK_N,
            CHAIN,
        )


@gluon.jit
def moe_reduce_stages(
    mb,
    ops,
    PLAN: gl.constexpr,
    S2_BLOCK_N: gl.constexpr,
    reduced,
    RANK: gl.constexpr,
    WORLD: gl.constexpr,
    TWO_SHOT: gl.constexpr,
):
    """The row pushes and the MoE all-reduce into ``reduced`` in the regular
    Iris order (``wo.attn_reduce_stage`` on the MoE regions; ``TWO_SHOT`` as
    ``wo.attn_reduce_two_shot``), after ``expert_stages`` at ``WORLD`` > 1.
    ``mb`` carries the peers; ``expert_stages`` takes a mailbox without them
    (``k2.experts_kernel`` loads the peers after the stage-2 rounds, so
    they hold no registers there)."""
    G: gl.constexpr = schedule.grid(PLAN)
    task, active = schedule.stage_task(PLAN, "moe_push")
    if active:
        push_stage(mb, task, ops, S2_BLOCK_N, RANK, WORLD, "moe_push")
    first, rounds = schedule.stage_rounds(PLAN, "moe_reduce")
    for i in range(rounds):
        wo.attn_reduce_stage(
            mb,
            first + i * G,
            reduced,
            1,
            RANK,
            WORLD,
            TWO_SHOT,
            "moe_reduce",
            "moe_red",
            "moe_red_flag",
            "moe_sum",
            True,
        )


__all__ = [
    "ExpertOperands",
    "ExpertStrides",
    "LIMIT",
    "FLAGS",
    "NUM_WARPS",
    "PEERS",
    "REGIONS",
    "down_stage",
    "down_tasks",
    "expert_stages",
    "quant_stage",
    "regular_config",
    "stage_config",
    "load_strides",
    "moe_reduce_stages",
    "peer_regions",
    "push_stage",
    "stages",
    "stride_table",
    "ug_stage",
    "ug_tasks",
    "w13_expert_in_base",
]
