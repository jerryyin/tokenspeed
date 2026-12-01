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

"""K2 launches of the DeepSeek V4.1 decode monokernel as built so far.

* ``attn_kernel`` / ``attn_plan``: the selected sparse attention alone
  (``attn.py``: ``attn_split`` then ``attn_combine``) on K1's padded query
  and the layer's caches, equal to ``selected.py``'s two kernels bit for bit.

* ``wo_b_kernel`` / ``wo_b_plan``: the attention output projection
  ``wo_b`` alone (``wo.py``) on wo_a's FP8 codes the host supplies, equal
  to the regular ``gluon_mm_mxfp8_decode_gfx950`` bit for bit.

* ``wo_a_kernel`` / ``wo_a_plan``: ``wo_a`` alone (``wo.py``) with wo_b's
  FP8 input quantization, equal to the regular grouped decode GEMM with its
  quantizing epilogue bit for bit.

* ``attn_wo_kernel`` / ``attn_wo_plan``: the three chained in one launch,
  ``attn_split`` -> ``attn_combine`` -> ``wo_a`` -> ``wo_a_quant`` ->
  ``wo_b`` (-> ``wo_b_sum``): ``wo_a`` polls ``attn_combine``'s
  ``attn_out`` flags, ``wo_b`` polls ``wo_a_quant``'s ``wo_a_row`` flags;
  every hand-off is written through and read past the caches. The output
  is the rank's BF16 ``wo_b`` partial ``[R, 5120]`` the attention
  all-reduce sums, equal to the regular ``selected_attention_rope`` ->
  grouped ``wo_a`` (``quantize=True``) -> ``gluon_mm_mxfp8_decode_gfx950``
  chain bit for bit. TP4 (2 ``wo_a`` groups a rank) or TP2 (4), and
  launches with an ``attn_combine`` (more than one attention split: every
  row count up to ``MAX_ROWS``). With ``WORLD`` > 1
  (``attn_wo_plan(world=)``) the launch also all-reduces the partials over
  the tensor-parallel group in the regular Iris order (``wo.py``: the
  producers' peer puts, then ``attn_reduce``) into ``reduced``. With
  ``FFN_SEAM`` (``attn_wo_plan(world=, ffn_seam=True)``, ``WORLD`` > 1) the
  FFN's mHC seam follows in the same launch: K1's seam stages (``seam.py``:
  ``slice``, ``norm``, ``mix``, ``gate``) on ``seam_table``'s operands with the
  layer's ``hc_ffn_*`` weights and ``ffn_norm``, with ``attn_reduce``
  folded into ``slice``: task ``t`` sums the ranks' partials of its 32
  columns of every row itself (``wo.attn_reduce_tile``, the same order),
  writes ``reduced`` and settles the streams on it; ``norm`` publishes the
  FFN input (BF16, and its group-32 E4M3 codes / UE8M0 scales) under
  ``seam_in`` flags for the MoE stages that follow. Equal to TokenSpeed's
  decode FFN seam (``models/deepseek_v41.py`` ``DeepseekV41DecoderLayer.
  forward``: ``mhc_post`` of the reduced attention output with the
  attention seam's post / comb, ``mhc_apply_pre`` with its pre and
  ``ffn_norm``, ``mhc_mixes`` with ``hc_ffn_*``; the shared expert's
  ``v41_quantize_fp8`` of that input) bit for bit.

* ``router_kernel`` / ``router_plan``: the MoE gate alone (``route.py``:
  ``router`` then ``route``) on an ``x`` the host supplies, equal to the
  regular ``gluon_router_sqrt_softplus_topk_gfx950`` (split-K router GEMV,
  then the sqrt-softplus top-6) bit for bit.

* ``shared_kernel`` / ``shared_plan``: the FFN's shared expert alone
  (``shared.py``: ``sh_gate_up`` -> ``sh_act`` -> ``sh_down``) on the FFN
  input's codes and scales the host supplies, equal to the regular
  ``GatedMLP`` decode chain (``gluon_mm_mxfp8_decode_gfx950`` ->
  ``silu_and_mul_quantize_fp8_group32`` -> ``gluon_mm_mxfp8_decode_gfx950``)
  bit for bit, at TP4 and TP2.

With ``moe=True`` (``attn_wo_plan`` / ``attn_wo_constants``, ``FFN_SEAM``,
TP4 or TP2) the FFN's MoE follows the seam in ``attn_wo_kernel``
(``moe_stages``: router, route, shared expert, routed experts with the
shared join, MoE all-reduce), equal to the regular decode MoE block bit
for bit (README, "The MoE chained into K2"). Placement (``attn_kernel``):
both stages run in rounds from CTA 0; ``attn_split`` comes first in every
CTA's program order and polls nothing, so the launch is deadlock-free with
all 256 CTAs resident. Launch with ``num_warps=attn.NUM_WARPS`` and
``_extern.extern_compile_options()``.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon, tl
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
    attn,
    experts,
    route,
    seam,
    shared,
    wo,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (
    ROUTED_SCALE,
    SINKHORN_ITERS,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan

GRID = 256


@gluon.jit
def attn_kernel(
    scratch,
    step,
    operands,
    trace_buf,
    stride_q_t: tl.int64,
    stride_q_h: tl.int64,
    swa_page_stride: tl.int64,
    swa_slot_stride: tl.int64,
    swa_width,
    global_page_stride: tl.int64,
    global_slot_stride: tl.int64,
    global_width,
    stride_o_t: tl.int64,
    stride_o_h: tl.int64,
    softmax_scale: tl.float32,
    swa_capacity,
    global_capacity,
    num_heads,
    stride_rope: tl.int64,
    PLAN: gl.constexpr,
    SPLITS: gl.constexpr,
    HEAD_BLOCKS: gl.constexpr,
    HEAD_GROUPS: gl.constexpr,
    GROUPS16: gl.constexpr,
    LIVE16: gl.constexpr,
    HAS_GLOBAL: gl.constexpr,
):
    """The selected attention of one layer: the regular kernels' scalars
    (same names and types as ``gluon_dsv41_selected_attention_gfx950``'s)
    and the launch's split / head grouping (``attn.grid``)."""
    table = trace.allocate(trace_buf)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, table)
    ops = attn.AttnOperands(*operands)
    shp = attn.AttnShape(
        stride_q_t,
        stride_q_h,
        swa_page_stride,
        swa_slot_stride,
        swa_width,
        global_page_stride,
        global_slot_stride,
        global_width,
        stride_o_t,
        stride_o_h,
        softmax_scale,
        swa_capacity,
        global_capacity,
        num_heads,
        stride_rope,
    )
    G: gl.constexpr = schedule.grid(PLAN)
    first, rounds = schedule.stage_rounds(PLAN, "attn_split")
    if schedule.has_region(PLAN, "attn_count"):
        # The fused variant (attn_plan(fused=True)): no attn_combine.
        for i in range(rounds):
            attn.attn_split_fused_stage(
                mb,
                first + i * G,
                ops,
                shp,
                SPLITS,
                HEAD_BLOCKS,
                HAS_GLOBAL,
                "attn_split",
            )
    else:
        for i in range(rounds):
            attn.attn_split_stage(
                mb,
                first + i * G,
                ops,
                shp,
                SPLITS,
                HEAD_BLOCKS,
                HEAD_GROUPS,
                HAS_GLOBAL,
                "attn_split",
            )
    if schedule.has_stage(PLAN, "attn_combine"):
        first, rounds = schedule.stage_rounds(PLAN, "attn_combine")
        for i in range(rounds):
            attn.attn_combine_stage(
                mb,
                first + i * G,
                ops,
                shp,
                SPLITS,
                HEAD_BLOCKS,
                HEAD_GROUPS,
                GROUPS16,
                LIVE16,
                "attn_combine",
            )
    trace.flush(table, trace_buf)


def attn_constants(
    rows: int,
    heads: int,
    swa_width: int,
    global_width: int,
    live_heads: int | None = None,
    fused: bool = False,
) -> dict[str, int]:
    """The launch's compile-time split and head grouping (the regular
    launcher's, ``selected.py`` ``selected_attention_grid``; ``fused``: the
    decode-shaped variant's, ``attn.fused_grid``) and ``attn_combine``'s
    live 16-head groups (``attn.live_groups``)."""
    if fused:
        head_groups, head_blocks, splits = attn.fused_grid(
            rows, heads, swa_width, global_width, live_heads
        )
    else:
        head_groups, head_blocks, splits = attn.grid(
            rows, heads, swa_width, global_width
        )
    return {
        "SPLITS": splits,
        "HEAD_BLOCKS": head_blocks,
        "HEAD_GROUPS": head_groups,
        "GROUPS16": -(-heads // 16),
        "LIVE16": attn.live_groups(heads, live_heads),
        "HAS_GLOBAL": global_width > 0,
    }


def attn_plan(
    rows: int,
    heads: int,
    swa_width: int,
    global_width: int,
    live_heads: int | None = None,
    fused: bool = False,
) -> Plan:
    """``fused``: the decode-shaped variant (``attn.fused_stages``)."""
    if fused:
        return Plan(
            grid=GRID,
            stages=attn.fused_stages(
                {"attn_split": 0}, rows, heads, swa_width, global_width, live_heads
            ),
            regions=attn.FUSED_REGIONS,
            rows=rows,
            chain=1,
        )
    return Plan(
        grid=GRID,
        stages=attn.stages(
            {"attn_split": 0, "attn_combine": 0},
            rows,
            heads,
            swa_width,
            global_width,
            live_heads,
        ),
        regions=attn.REGIONS,
        rows=rows,
        chain=1,
    )


@gluon.jit
def wo_b_kernel(
    scratch,
    step,
    operands,
    trace_buf,
    PLAN: gl.constexpr,
    K: gl.constexpr,
    SPLITS: gl.constexpr,
):
    """``wo_b`` of ``R`` rows (``K`` the rank's share); launch with
    ``num_warps=wo.NUM_WARPS``."""
    table = trace.allocate(trace_buf)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, table)
    ops = wo.WoOperands(*operands)
    wo.wo_b_stages(mb, ops, PLAN, K, SPLITS, False)
    trace.flush(table, trace_buf)


def wo_b_plan(rows: int, k: int) -> Plan:
    # wo_b in rounds from CTA 0; the split sum's row tasks on CTAs 160..
    return Plan(
        grid=GRID,
        stages=wo.stages({"wo_b": 0, "wo_b_sum": 160}, rows, k),
        regions=wo.REGIONS,
        rows=rows,
        chain=1,
    )


@gluon.jit
def wo_a_kernel(
    scratch,
    step,
    operands,
    trace_buf,
    PLAN: gl.constexpr,
    GROUPS: gl.constexpr,
    X_ROW: gl.constexpr,
    BLOCK_K: gl.constexpr,
    SPLITS: gl.constexpr,
):
    """``wo_a`` of ``R`` rows of ``GROUPS`` groups with its FP8 output
    quantization; launch with ``num_warps=wo.NUM_WARPS``."""
    table = trace.allocate(trace_buf)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, table)
    ops = wo.WoaOperands(*operands)
    wo.wo_a_stages(mb, ops, PLAN, GROUPS, X_ROW, BLOCK_K, SPLITS, 0)
    trace.flush(table, trace_buf)


def wo_a_plan(rows: int, groups: int) -> Plan:
    # wo_a in rounds from CTA 0; the row quantization on CTAs 160..
    return Plan(
        grid=GRID,
        stages=wo.wo_a_plan_stages({"wo_a": 0, "wo_a_quant": 160}, rows, groups),
        regions=wo.REGIONS,
        rows=rows,
        chain=1,
    )


@gluon.jit
def attn_wo_kernel(
    scratch,
    step,
    operands,
    woa_operands,
    wo_operands,
    bases,
    reduced,
    seam_table,
    trace_buf,
    stride_q_t: tl.int64,
    stride_q_h: tl.int64,
    swa_page_stride: tl.int64,
    swa_slot_stride: tl.int64,
    swa_width,
    global_page_stride: tl.int64,
    global_slot_stride: tl.int64,
    global_width,
    stride_o_t: tl.int64,
    stride_o_h: tl.int64,
    softmax_scale: tl.float32,
    swa_capacity,
    global_capacity,
    num_heads,
    stride_rope: tl.int64,
    PLAN: gl.constexpr,
    SPLITS: gl.constexpr,
    HEAD_BLOCKS: gl.constexpr,
    HEAD_GROUPS: gl.constexpr,
    GROUPS16: gl.constexpr,
    LIVE16: gl.constexpr,
    HAS_GLOBAL: gl.constexpr,
    GROUPS: gl.constexpr,
    X_ROW: gl.constexpr,
    BLOCK_K: gl.constexpr,
    WOA_SPLITS: gl.constexpr,
    K: gl.constexpr,
    WO_SPLITS: gl.constexpr,
    RANK: gl.constexpr,
    WORLD: gl.constexpr,
    TWO_SHOT: gl.constexpr,
    FFN_SEAM: gl.constexpr,
    EPS: gl.constexpr,
    HC_EPS: gl.constexpr,
    SINKHORN_ITERS: gl.constexpr,
    MOE: gl.constexpr,
    INTER: gl.constexpr,
    SH_SPLITS: gl.constexpr,
    SH_TAIL: gl.constexpr,
    PREFETCH: gl.constexpr,
    ALPHA: gl.constexpr,
    LIMIT: gl.constexpr,
    BETA: gl.constexpr,
    S2_BLOCK_N: gl.constexpr,
    S2_BLOCK_K: gl.constexpr,
    SLOT_PARALLEL: gl.constexpr,
    UG_BLOCK_N: gl.constexpr,
    ROUTE_SCALE: gl.constexpr,
    moe_table=None,
):
    """Attention, ``wo_a`` and ``wo_b`` of one layer in one launch:
    ``attn_kernel``'s scalars, ``wo_a_kernel``'s and ``wo_b_kernel``'s
    constants (``attn_wo_constants``). ``woa_operands.x`` is the attention
    output ``operands.out`` (row stride ``X_ROW`` = ``stride_o_t``) and
    ``wo_operands.codes`` / ``scales`` are ``woa_operands.codes`` /
    ``scales``. ``WORLD`` > 1: ``bases`` are the group's ``int64 [WORLD]``
    symmetric heap bases (``scratch`` on that heap) and ``reduced`` the BF16
    ``[R, 5120]`` all-reduced output; ``TWO_SHOT`` is
    ``wo.attn_reduce_two_shot(R, WORLD)``. ``FFN_SEAM``: the FFN seam on
    the ``seam.SeamOperands`` whose addresses ``seam_table`` holds
    (``seam.operand_table``, ``x`` = ``reduced``; a table rather than 19
    more pointer arguments, which spilled scalar registers to scratch at 8
    rows; ``EPS`` the ``ffn_norm`` / mixes RMS epsilon, ``HC_EPS`` and
    ``SINKHORN_ITERS`` the checkpoint's), else ``seam_table`` is None.
    ``MOE`` (``attn_wo_plan(moe=True)``, with ``FFN_SEAM``): the FFN's MoE
    follows in the same launch (``moe_stages``) on the operands whose
    addresses ``moe_table`` holds (``moe_operand_table``), with
    ``INTER`` .. ``ROUTE_SCALE`` from ``attn_wo_constants(moe=True)``;
    else ``moe_table`` is None and those constants are unused. Launch with
    ``num_warps=attn.NUM_WARPS`` (= ``wo``'s = ``seam.NUM_WARPS``)."""
    gl.static_assert(SPLITS > 1, "the chained K2 needs attn_combine")
    gl.static_assert(not FFN_SEAM or WORLD > 1, "the FFN seam sums the ranks' partials")
    gl.static_assert(not MOE or FFN_SEAM, "the MoE reads the FFN seam's input")
    table = trace.allocate(trace_buf)
    if WORLD > 1:
        peers = mailbox.load_peers(bases, RANK, gl.load(step) & 1, WORLD)
        mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, table, peers)
    else:
        mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, table)
    ops = attn.AttnOperands(*operands)
    shp = attn.AttnShape(
        stride_q_t,
        stride_q_h,
        swa_page_stride,
        swa_slot_stride,
        swa_width,
        global_page_stride,
        global_slot_stride,
        global_width,
        stride_o_t,
        stride_o_h,
        softmax_scale,
        swa_capacity,
        global_capacity,
        num_heads,
        stride_rope,
    )
    G: gl.constexpr = schedule.grid(PLAN)
    first, rounds = schedule.stage_rounds(PLAN, "attn_split")
    if schedule.has_region(PLAN, "attn_count"):
        # The fused variant (attn_wo_plan(fused_attn=True)): the row's last
        # split task merges it; no attn_combine stage.
        for i in range(rounds):
            attn.attn_split_fused_stage(
                mb,
                first + i * G,
                ops,
                shp,
                SPLITS,
                HEAD_BLOCKS,
                HAS_GLOBAL,
                "attn_split",
            )
    else:
        for i in range(rounds):
            attn.attn_split_stage(
                mb,
                first + i * G,
                ops,
                shp,
                SPLITS,
                HEAD_BLOCKS,
                HEAD_GROUPS,
                HAS_GLOBAL,
                "attn_split",
            )
        first, rounds = schedule.stage_rounds(PLAN, "attn_combine")
        for i in range(rounds):
            attn.attn_combine_stage(
                mb,
                first + i * G,
                ops,
                shp,
                SPLITS,
                HEAD_BLOCKS,
                HEAD_GROUPS,
                GROUPS16,
                LIVE16,
                "attn_combine",
            )
    wo.wo_a_stages(
        mb,
        wo.WoaOperands(*woa_operands),
        PLAN,
        GROUPS,
        X_ROW,
        BLOCK_K,
        WOA_SPLITS,
        GROUPS16 * attn.LIVE_B,
    )
    wo.wo_b_stages(
        mb, wo.WoOperands(*wo_operands), PLAN, K, WO_SPLITS, True, RANK, WORLD
    )
    if WORLD > 1 and not FFN_SEAM:
        first, rounds = schedule.stage_rounds(PLAN, "attn_reduce")
        for i in range(rounds):
            wo.attn_reduce_stage(
                mb,
                first + i * G,
                reduced,
                WO_SPLITS,
                RANK,
                WORLD,
                TWO_SHOT,
                "attn_reduce",
            )
    if FFN_SEAM:
        s_ops = seam.load_operands(seam_table)
        task, active = schedule.stage_task(PLAN, "slice")
        if active:
            # The attention all-reduce folded into slice: task t sums the
            # ranks' partials of its own 32 columns (attn_reduce task t's
            # order) in registers, after loading the operands that do not
            # depend on them.
            mb.stamp("slice", trace.START)
            s_in = seam.slice_operands(mb, task, s_ops)
            x = wo.attn_reduce_tile(
                mb,
                task,
                reduced,
                s_in[0],
                s_in[1],
                WO_SPLITS,
                RANK,
                WORLD,
                TWO_SHOT,
                seam.slice_layout(gl.num_warps()),
            )
            mb.stamp("slice", trace.READY)
            seam.slice_finish(mb, task, s_ops, s_in, x, "slice")
        task, active = schedule.stage_task(PLAN, "norm")
        if active:
            seam.norm_stage(mb, task, s_ops, EPS, True, "norm", True)
        task, active = schedule.stage_task(PLAN, "mix")
        if active:
            seam.mix_stage(mb, task, s_ops, "mix")
        task, active = schedule.stage_task(PLAN, "gate")
        if active:
            seam.gate_stage(mb, task, s_ops, EPS, HC_EPS, SINKHORN_ITERS, "gate")
    if MOE:
        moe_stages(
            scratch,
            mb.tag,
            table,
            step,
            bases,
            moe_table,
            PLAN,
            RANK,
            WORLD,
            TWO_SHOT,
            INTER,
            SH_SPLITS,
            SH_TAIL,
            PREFETCH,
            ALPHA,
            LIMIT,
            BETA,
            S2_BLOCK_N,
            S2_BLOCK_K,
            SLOT_PARALLEL,
            UG_BLOCK_N,
            ROUTE_SCALE,
        )
    trace.flush(table, trace_buf)


# The chained MoE's operands (``moe_operand_table``), in table order: the
# fields of route.RouterOperands, shared.SharedOperands and
# experts.ExpertOperands that are not the same tensor, then the experts'
# stride table and the all-reduced MoE output.
MOE_OPERANDS = (
    "x",  # BF16 [R, 5120]: the FFN input (the seam's ``out``)
    "codes",  # E4M3 [R, 5120]: its group-32 codes (the seam's)
    "scales",  # UE8M0 [R, 160]
    "gate",  # BF16 [384, 5120]: the router's gate weight
    "router_partial",  # FP32 [10, R, 384] (launch scratch)
    "bias",  # FP32 [384]: the correction bias
    "topk_weights",  # FP32 [R, 6]
    "topk_ids",  # int32 [R, 6]
    "w_gu",  # E4M3 [2 INTER, 5120]: the shared expert's gate rows, up rows
    "w_gu_scales",  # UE8M0 [2 INTER, 160]
    "gu_partial",  # FP32 [splits, R, 2 INTER] (launch scratch)
    "act_codes",  # E4M3 [R, INTER]
    "act_scales",  # UE8M0 [R, INTER / 32]
    "w_down",  # E4M3 [5120, INTER]
    "w_down_scales",  # UE8M0 [5120, INTER / 32]
    "shared",  # BF16 [R, 5120]: the shared-expert partial
    "q_hidden",  # uint8 [R, 2560] (launch scratch)
    "q_hidden_scale",  # uint8 CDNA4-swizzled (launch scratch)
    "w13",  # uint8 [384, 2560, 2 INTER] (the regular prepared layout)
    "w13_scale",  # uint8 CDNA4-swizzled
    "q_inter",  # uint8 [R * 6, INTER / 2] (launch scratch)
    "q_inter_scale",  # uint8 CDNA4-swizzled (launch scratch)
    "w2",  # uint8 [384, INTER / 2, 5120]
    "w2_scale",  # uint8 CDNA4-swizzled
    "moe_out",  # BF16 [R, 5120]: routed + shared, the rank's MoE partial
    "strides",  # int32 [12]: experts.stride_table
    "moe_reduced",  # BF16 [R, 5120]: the all-reduced MoE output
)


def moe_operand_table(tensors) -> "torch.Tensor":  # noqa: F821
    """The ``int64 [len(MOE_OPERANDS)]`` device table of the chained MoE's
    base addresses (``MOE_OPERANDS`` order; ``load_moe_operands``), so the
    K2 launch takes one pointer for them, as it takes ``seam.operand_table``
    for the seam's. Under graph capture the tensors, hence the table, stay
    fixed. Every address must be ``MOE_OPERAND_ALIGN_BYTES``-aligned: the
    launch states it (``_moe_pointer``), as Triton specializes the
    stand-alone launches' pointer arguments that are."""
    import torch

    if len(tensors) != len(MOE_OPERANDS):
        raise ValueError(
            f"expected {len(MOE_OPERANDS)} MoE operands, got {len(tensors)}"
        )
    for name, t in zip(MOE_OPERANDS, tensors):
        if t.data_ptr() % MOE_OPERAND_ALIGN_BYTES:
            raise ValueError(
                f"MoE operand {name} at {t.data_ptr():#x} is not "
                f"{MOE_OPERAND_ALIGN_BYTES}-byte aligned"
            )
    return torch.tensor(
        [t.data_ptr() for t in tensors], dtype=torch.int64, device=tensors[0].device
    )


# The alignment every chained-MoE operand address has (``moe_operand_table``
# checks it): a 16-byte load's.
MOE_OPERAND_ALIGN_BYTES = 16
MOE_OPERAND_ALIGN = gl.constexpr(MOE_OPERAND_ALIGN_BYTES)


@gluon.jit
def _moe_pointer(table, i: gl.constexpr, dtype: gl.constexpr):
    """Operand ``i``'s address, read with a scalar load into SGPRs and
    stated ``MOE_OPERAND_ALIGN``-aligned, so the compiler knows it is
    uniform and aligned, as it knows the stand-alone ``experts_kernel``'s
    pointer arguments. A vector load (``gl.load``) left both unknown: every
    16-byte weight or activation load of the expert stages became 16
    ``buffer_load_ubyte``, each in a waterfall loop over the buffer
    resource's lanes (23,721 instructions an ``expert_ug`` task at TP4 6
    rows against the stand-alone launch's 863). ``is_pure``: the table is
    written before the launch and only read in it, so the load is a function
    of its address; an unused one is dead, as an unused ``gl.load`` was. The
    asm waits for its own load (``lgkmcnt``), which the compiler does not
    track."""
    v = gl.inline_asm(
        "s_load_dwordx2 $0, $1, 0\ns_waitcnt lgkmcnt(0)",
        "=s,s",
        [table + i],
        gl.int64,
        is_pure=True,
    )
    return gl.multiple_of(v.to(gl.pointer_type(dtype)), MOE_OPERAND_ALIGN)


@gluon.jit
def load_moe_operands(table):
    """``(RouterOperands, SharedOperands, ExpertOperands)`` from
    ``moe_operand_table``'s addresses, loaded where the MoE runs. V4.1 has
    no hash routing, so the router's hash table and token ids (read only
    with ``HASH_ROUTING``) are the ids buffer."""
    bf16: gl.constexpr = gl.bfloat16
    f32: gl.constexpr = gl.float32
    u8: gl.constexpr = gl.uint8
    fp8: gl.constexpr = gl.float8e4nv
    x = _moe_pointer(table, 0, bf16)
    ids = _moe_pointer(table, 7, gl.int32)
    weights = _moe_pointer(table, 6, f32)
    shared_out = _moe_pointer(table, 15, bf16)
    r_ops = route.RouterOperands(
        x,
        _moe_pointer(table, 3, bf16),
        _moe_pointer(table, 4, f32),
        _moe_pointer(table, 5, f32),
        ids,
        ids,
        weights,
        ids,
    )
    s_ops = shared.SharedOperands(
        _moe_pointer(table, 1, fp8),
        _moe_pointer(table, 2, u8),
        _moe_pointer(table, 8, fp8),
        _moe_pointer(table, 9, u8),
        _moe_pointer(table, 10, f32),
        _moe_pointer(table, 11, fp8),
        _moe_pointer(table, 12, u8),
        _moe_pointer(table, 13, fp8),
        _moe_pointer(table, 14, u8),
        shared_out,
    )
    e_ops = experts.ExpertOperands(
        x,
        _moe_pointer(table, 16, u8),
        _moe_pointer(table, 17, u8),
        _moe_pointer(table, 18, u8),
        _moe_pointer(table, 19, u8),
        ids,
        weights,
        _moe_pointer(table, 20, u8),
        _moe_pointer(table, 21, u8),
        _moe_pointer(table, 22, u8),
        _moe_pointer(table, 23, u8),
        shared_out,
        _moe_pointer(table, 24, bf16),
    )
    return r_ops, s_ops, e_ops


@gluon.jit
def moe_stages(
    scratch,
    tag,
    table,
    step,
    bases,
    moe_table,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
    WORLD: gl.constexpr,
    TWO_SHOT: gl.constexpr,
    INTER: gl.constexpr,
    SH_SPLITS: gl.constexpr,
    SH_TAIL: gl.constexpr,
    PREFETCH: gl.constexpr,
    ALPHA: gl.constexpr,
    LIMIT: gl.constexpr,
    BETA: gl.constexpr,
    S2_BLOCK_N: gl.constexpr,
    S2_BLOCK_K: gl.constexpr,
    SLOT_PARALLEL: gl.constexpr,
    UG_BLOCK_N: gl.constexpr,
    ROUTE_SCALE: gl.constexpr,
):
    """The chained K2's MoE after its FFN seam: ``router`` -> ``route``,
    ``ex_quant``, the shared expert (``sh_gate_up`` -> ``sh_act`` ->
    ``sh_down``), ``expert_ug`` -> ``expert_down`` (the shared partial
    joined as ``torch.add`` does) -> ``moe_push`` -> ``moe_reduce`` into
    ``moe_reduced``, each stage the stand-alone launches' own
    (``router_kernel``, ``shared_kernel``, ``experts_kernel``) polling the
    flags of the stages before it (``attn_wo_plan(moe=True)``). As in
    ``experts_kernel``, the stages before the all-reduce take a mailbox
    without peers and the peers are loaded again for it, so the peer
    deltas hold no registers through the expert rounds."""
    mb = mailbox.Mailbox(scratch, tag, PLAN, table)
    G: gl.constexpr = schedule.grid(PLAN)
    # Each stage loads the addresses it reads where it runs (the unused
    # ones are dead), so none is live in a scalar register through the
    # stages before it.
    first, rounds = schedule.stage_rounds(PLAN, "router")
    if rounds > 0:
        r_ops = load_moe_operands(moe_table)[0]
        for i in range(rounds):
            route.router_stage(mb, first + i * G, r_ops, "router", True)
    task, active = schedule.stage_task(PLAN, "route")
    if active:
        route.route_stage(
            mb,
            task,
            load_moe_operands(moe_table)[0],
            True,
            False,
            True,
            ROUTE_SCALE,
            "route",
            True,
        )
    task, active = schedule.stage_task(PLAN, "ex_quant")
    if active:
        experts.quant_stage(
            mb,
            task,
            load_moe_operands(moe_table)[2],
            _moe_strides(moe_table),
            "ex_quant",
            True,
        )
    shared.shared_stages(
        mb,
        load_moe_operands(moe_table)[1],
        PLAN,
        INTER,
        SH_SPLITS,
        SH_TAIL,
        LIMIT,
        True,
    )
    first, rounds = schedule.stage_rounds(PLAN, "expert_ug")
    if rounds > 0:
        e_ops = load_moe_operands(moe_table)[2]
        st = _moe_strides(moe_table)
        for i in range(rounds):
            experts.ug_stage(
                mb,
                first + i * G,
                e_ops,
                st,
                INTER,
                PREFETCH,
                ALPHA,
                LIMIT,
                BETA,
                "expert_ug",
                ".cv",
                UG_BLOCK_N,
                True,
            )
    first, rounds = schedule.stage_rounds(PLAN, "expert_down")
    if rounds > 0:
        e_ops = load_moe_operands(moe_table)[2]
        st = _moe_strides(moe_table)
        for i in range(rounds):
            experts.down_stage(
                mb,
                first + i * G,
                e_ops,
                st,
                INTER,
                S2_BLOCK_N,
                S2_BLOCK_K,
                SLOT_PARALLEL,
                True,
                "expert_down",
                ".cv",
                UG_BLOCK_N,
                True,
            )
    peers = mailbox.load_peers(bases, RANK, gl.load(step) & 1, WORLD)
    experts.moe_reduce_stages(
        mailbox.Mailbox(scratch, tag, PLAN, table, peers),
        load_moe_operands(moe_table)[2],
        PLAN,
        S2_BLOCK_N,
        _moe_pointer(moe_table, 26, gl.bfloat16),
        RANK,
        WORLD,
        TWO_SHOT,
    )


@gluon.jit
def _moe_strides(moe_table):
    return experts.load_strides(_moe_pointer(moe_table, 25, gl.int32), True)


def attn_wo_constants(
    rows: int,
    heads: int,
    swa_width: int,
    global_width: int,
    groups: int,
    k: int,
    rank: int = 0,
    world: int = 1,
    ffn_seam: bool = False,
    eps: float = 1e-6,
    hc_eps: float = 1e-6,
    live_heads: int | None = None,
    fused_attn: bool = False,
    moe: bool = False,
    inter: int = 0,
) -> dict[str, int]:
    """``attn_wo_kernel``'s compile-time constants: the attention's
    (``attn_constants``), wo_a's regular ``BLOCK_K`` / split count
    (``wo.wo_a_config``), wo_b's split count (``wo.wo_b_splits``), the
    all-reduce's rank, world and order (``wo.attn_reduce_two_shot``) and
    whether the FFN seam follows (``FFN_SEAM``, with the ``ffn_norm`` /
    mixes RMS ``eps`` and ``hc_eps``, both 1e-6 in the checkpoint, and the
    checkpoint's ``SINKHORN_ITERS``) and, with ``moe`` (the rank's expert
    intermediate width ``inter``), the chained MoE's: the shared expert's
    (``shared_constants``), the routed experts' (``experts_constants``,
    joined, the attention all-reduce's order) and the routing scale. Without
    ``moe`` those constants are placeholders the launch does not read."""
    block_k, woa_splits = wo.wo_a_config(rows, groups)
    if moe:
        sh = shared_constants(rows, inter)
        ex = {**experts_constants(rows, inter, rank=rank, world=world)}
        ex.update(moe_config(rows, inter))
        moe_constants = {
            "MOE": True,
            "INTER": inter,
            "SH_SPLITS": sh["SPLITS"],
            "SH_TAIL": sh["TAIL"],
            "PREFETCH": ex["PREFETCH"],
            "ALPHA": ex["ALPHA"],
            "LIMIT": ex["LIMIT"],
            "BETA": ex["BETA"],
            "S2_BLOCK_N": ex["S2_BLOCK_N"],
            "S2_BLOCK_K": ex["S2_BLOCK_K"],
            "SLOT_PARALLEL": ex["SLOT_PARALLEL"],
            "UG_BLOCK_N": ex["UG_BLOCK_N"],
            "ROUTE_SCALE": ROUTED_SCALE,
        }
    else:
        moe_constants = {
            "MOE": False,
            **dict.fromkeys(
                ("INTER", "SH_SPLITS", "SH_TAIL", "PREFETCH", "S2_BLOCK_N"), 0
            ),
            **dict.fromkeys(("S2_BLOCK_K", "SLOT_PARALLEL", "UG_BLOCK_N"), 0),
            **dict.fromkeys(("ALPHA", "LIMIT", "BETA", "ROUTE_SCALE"), 0.0),
        }
    return {
        **attn_constants(rows, heads, swa_width, global_width, live_heads, fused_attn),
        "GROUPS": groups,
        "X_ROW": heads * 512,
        "BLOCK_K": block_k,
        "WOA_SPLITS": woa_splits,
        "K": k,
        "WO_SPLITS": wo.wo_b_splits(rows, k),
        "RANK": rank,
        "WORLD": world,
        "TWO_SHOT": world > 1 and wo.attn_reduce_two_shot(rows, world),
        "FFN_SEAM": ffn_seam,
        "EPS": eps,
        "HC_EPS": hc_eps,
        "SINKHORN_ITERS": SINKHORN_ITERS,
        **moe_constants,
    }


# expert_down's columns a task in the chained K2. The stand-alone experts
# launch takes 128 (experts.DOWN_BLOCK_N); in the K2 launch, whose attention
# and seam already hold most of a lane's VGPRs (a one-wave occupancy
# target, so the scheduler keeps more of a stage's loads in flight), a
# 128-column down task spills VGPRs to scratch at 6 rows and a 64-column one
# does not (test_deepseek_v41_attn_compile.py's MoE cases). The tile changes
# which elements a task holds, not any element's arithmetic
# (experts.stage_config).
MOE_DOWN_BLOCK_N = 64
# The widest rank intermediate (expert down K) whose down task keeps the
# regular slot-parallel schedule in the chained K2: at TP4 (576, 5 K tiles
# of 128) a task issues the six routes' K tiles together; at TP2 (1152, 9
# K tiles) those 54 tiles' loads spill VGPRs in the K2 build, so
# the down task sums the routes one after another (the regular program's
# other schedule, SLOT_PARALLEL off: the same per-route MFMA chain over the
# K tiles in order and the same slot-order sum, so the same bits).
MOE_SLOT_PARALLEL_INTER = 576


def moe_config(rows: int, inter: int) -> dict[str, object]:
    """The routed experts' tiles in the chained K2: ``experts.stage_config``
    with ``MOE_DOWN_BLOCK_N`` down columns a task, slot-parallel only up to
    ``MOE_SLOT_PARALLEL_INTER``."""
    config = dict(experts.stage_config(rows, inter))
    config["S2_BLOCK_N"] = MOE_DOWN_BLOCK_N
    config["SLOT_PARALLEL"] = (
        bool(config["SLOT_PARALLEL"]) and inter <= MOE_SLOT_PARALLEL_INTER
    )
    return config


def moe_bases(rows: int, inter: int) -> dict[str, int]:
    """The chained MoE's placement (``attn_wo_plan(moe=True)``), every
    stage's first CTA. ``router`` on the last 60 CTAs, which run no stage
    before it through 7 rows (the step-4 K2's row stages fill CTAs 160 ..
    160 + 6 rows - 1, and attn_combine stays below them): its gate weights
    are issued at launch start and wait there for ``seam_in``; at 12 rows
    attn_combine (240 tasks from CTA 0) and wo_b_sum reach them first. The row stages ``route``, ``ex_quant`` and
    ``sh_act`` follow the seam's ``norm`` / ``gate`` rows from CTA 160;
    ``sh_gate_up`` on the CTAs before the router's, ``sh_down`` on the last
    CTAs (which hold one round fewer of ``expert_ug`` at 6 and 12 rows);
    ``expert_ug``, ``expert_down`` and ``moe_reduce`` from CTA 0, and
    ``moe_push`` a row from CTA 160. The trace (``trace.py``) decides every
    change."""
    router0 = GRID - route.TASKS
    rows0 = int(seam.SLICES)  # the seam's first row-stage CTA
    return {
        "router": router0,
        "route": (rows0 + 2 * rows) % GRID,
        "ex_quant": (rows0 + 3 * rows) % GRID,
        "sh_gate_up": (router0 - shared.gate_up_tasks(rows, inter)) % GRID,
        "sh_act": (rows0 + 4 * rows) % GRID,
        "sh_down": GRID - shared.down_tasks(rows),
        "expert_ug": 0,
        "expert_down": 0,
        "moe_push": rows0,
        "moe_reduce": 0,
    }


def moe_plan_stages(rows: int, inter: int, world: int) -> tuple:
    """The chained MoE's stages (``moe_bases``) in program order: each polls
    only stages before it, the FFN seam's ``seam_in`` first."""
    bases = moe_bases(rows, inter)
    config = moe_config(rows, inter)
    pick = lambda names: {n: bases[n] for n in names}  # noqa: E731
    router = route.stages(pick(("router", "route")), rows, chained=True)
    # ex_quant runs before the shared expert, the expert rounds after it.
    expert = experts.stages(
        pick(("ex_quant", "expert_ug", "expert_down", "moe_push", "moe_reduce")),
        rows,
        inter,
        config["S2_BLOCK_N"],
        world,
        config["UG_BLOCK_N"],
        chained=True,
    )
    return (
        router
        + expert[:1]
        + shared.stages(
            pick(("sh_gate_up", "sh_act", "sh_down")), rows, inter, wait=True
        )
        + expert[1:]
    )


def moe_regions(world: int) -> tuple:
    """The chained MoE's mailbox regions."""
    return (
        route.REGIONS
        + route.CHAIN_REGIONS
        + shared.REGIONS
        + experts.REGIONS
        + experts.peer_regions(world)
    )


def attn_wo_plan(
    rows: int,
    heads: int,
    swa_width: int,
    global_width: int,
    groups: int,
    k: int,
    world: int = 1,
    ffn_seam: bool = False,
    live_heads: int | None = None,
    fused_attn: bool = False,
    moe: bool = False,
    inter: int = 0,
) -> Plan:
    """The chained launch: the attention, then ``wo_a`` in rounds from CTA 0
    with its row quantization on CTAs 160.., then ``wo_b`` from CTA 0 (and
    its split sum, a task a row and column block, from 160 on, wrapping
    round). Every CTA runs the stages in this order and
    each polls only earlier stages, so all 256 resident CTAs cannot
    deadlock. ``world`` > 1 adds ``attn_reduce`` on CTAs 0-159 after
    ``wo_b`` (every rank runs the same plan). ``ffn_seam`` (``world`` > 1)
    adds the FFN seam as K1 places it, with ``attn_reduce`` folded into
    ``slice`` (CTAs 0-159 after ``wo_b``: task ``t`` polls the ranks'
    tagged pairs of its columns in ``attn_red`` itself), then ``mix`` there; ``norm``
    and ``gate`` row tasks on CTAs 160.., after ``wo_a_quant`` /
    ``wo_b_sum``. ``live_heads``: ``attn.combine_tasks``. ``fused_attn``
    (default off): the decode-shaped attention variant (``attn.fused_stages``,
    ``attn_split`` alone, its last task a row merges it), with ``wo_a`` on the
    CTAs past the split's when they fit. ``moe`` (default off; with
    ``ffn_seam``, the rank's expert intermediate width ``inter``): the FFN's
    MoE follows the seam in the same launch (``moe_plan_stages``, placed by
    ``moe_bases``), with its all-reduce's peer regions beside the
    attention's."""
    if ffn_seam and world < 2:
        raise ValueError("the FFN seam follows the attention all-reduce")
    if moe and not ffn_seam:
        raise ValueError("the chained MoE reads the FFN seam's input")
    moe_stage_defs = moe_plan_stages(rows, inter, world) if moe else ()
    moe_region_defs = moe_regions(world) if moe else ()
    moe_peers = experts.PEERS if moe else ()
    moe_flags = experts.FLAGS if moe else ()
    slices = int(seam.SLICES)
    seam_stages = (
        seam.stages(
            {"slice": 0, "norm": slices, "mix": 0, "gate": slices + rows},
            rows,
            publish=True,
            reduce_reads=("attn_red", "attn_red_flag"),
        )
        if ffn_seam
        else ()
    )
    if fused_attn:
        att = attn.fused_stages(
            {"attn_split": 0}, rows, heads, swa_width, global_width, live_heads
        )
        woa_base = (
            att[0].tasks if att[0].tasks + wo.wo_a_tasks(rows, groups) <= GRID else 0
        )
        return Plan(
            grid=GRID,
            stages=att
            + wo.wo_a_plan_stages(
                {"wo_a": woa_base, "wo_a_quant": 160}, rows, groups, chained=True
            )
            + wo.stages(
                {"wo_b": 0, "wo_b_sum": 160}, rows, k, chained=True, world=world
            )
            + ((wo.reduce_stage_def(0, rows, k),) if world > 1 and not ffn_seam else ())
            + seam_stages
            + moe_stage_defs,
            regions=attn.FUSED_REGIONS
            + wo.REGIONS
            + (wo.peer_regions(world) if world > 1 else ())
            + ((seam.REGIONS + seam.PUBLISH_REGIONS) if ffn_seam else ())
            + moe_region_defs,
            rows=rows,
            chain=1,
            world=world,
            peers=(wo.PEERS if world > 1 else ()) + moe_peers,
            flags=(wo.FLAGS if world > 1 else ()) + moe_flags,
        )
    # attn_combine on the CTAs past the split's when both fit in one round
    # (its live tasks first, so they poll at launch start instead of
    # behind a split task); else from CTA 0.
    _, head_blocks, splits = attn.grid(rows, heads, swa_width, global_width)
    split_tasks = rows * splits * head_blocks
    combine_base = (
        split_tasks
        if split_tasks + attn.combine_tasks(rows, heads, live_heads) <= GRID
        else 0
    )
    att = attn.stages(
        {"attn_split": 0, "attn_combine": combine_base},
        rows,
        heads,
        swa_width,
        global_width,
        live_heads,
    )
    if len(att) != 2:
        raise ValueError(f"no attn_combine at {rows} rows: one attention split")
    return Plan(
        grid=GRID,
        stages=att
        + wo.wo_a_plan_stages(
            {"wo_a": 0, "wo_a_quant": 160}, rows, groups, chained=True
        )
        + wo.stages({"wo_b": 0, "wo_b_sum": 160}, rows, k, chained=True, world=world)
        + ((wo.reduce_stage_def(0, rows, k),) if world > 1 and not ffn_seam else ())
        + seam_stages
        + moe_stage_defs,
        regions=attn.REGIONS
        + wo.REGIONS
        + (wo.peer_regions(world) if world > 1 else ())
        + ((seam.REGIONS + seam.PUBLISH_REGIONS) if ffn_seam else ())
        + moe_region_defs,
        rows=rows,
        chain=1,
        world=world,
        peers=(wo.PEERS if world > 1 else ()) + moe_peers,
        flags=(wo.FLAGS if world > 1 else ()) + moe_flags,
    )


@gluon.jit
def router_kernel(
    scratch,
    step,
    operands,
    trace_buf,
    PLAN: gl.constexpr,
    HAS_BIAS: gl.constexpr,
    HASH_ROUTING: gl.constexpr,
    RENORMALIZE: gl.constexpr,
    SCALE: gl.constexpr,
):
    """The MoE gate of ``R`` rows (``route.RouterOperands``); launch with
    ``num_warps=route.NUM_WARPS``. The routing constants are the regular
    top-k launcher's (bias routing without a hash table, hash routing with
    one, ``RENORMALIZE`` and ``SCALE`` the model's)."""
    table = trace.allocate(trace_buf)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, table)
    ops = route.RouterOperands(*operands)
    route.router_stages(mb, ops, PLAN, HAS_BIAS, HASH_ROUTING, RENORMALIZE, SCALE)
    trace.flush(table, trace_buf)


def router_plan(rows: int) -> Plan:
    # router in rounds from CTA 0 (60 tasks); one route task a row on 160..
    return Plan(
        grid=GRID,
        stages=route.stages({"router": 0, "route": 160}, rows),
        regions=route.REGIONS,
        rows=rows,
        chain=1,
    )


@gluon.jit
def shared_kernel(
    scratch,
    step,
    operands,
    trace_buf,
    PLAN: gl.constexpr,
    INTER: gl.constexpr,
    SPLITS: gl.constexpr,
    TAIL: gl.constexpr,
    LIMIT: gl.constexpr,
):
    """The shared expert of ``R`` rows (``shared.SharedOperands``) of a rank
    with intermediate size ``INTER`` (``shared_constants``); launch with
    ``num_warps=shared.NUM_WARPS``."""
    table = trace.allocate(trace_buf)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, table)
    ops = shared.SharedOperands(*operands)
    shared.shared_stages(mb, ops, PLAN, INTER, SPLITS, TAIL, LIMIT, False)
    trace.flush(table, trace_buf)


def shared_constants(rows: int, inter: int) -> dict[str, int]:
    """``shared_kernel``'s constants: the regular gate/up split count
    (``shared.gate_up_splits``), the down GEMV's K tail
    (``shared.down_tail``) and the checkpoint's SwiGLU limit."""
    return {
        "INTER": inter,
        "SPLITS": shared.gate_up_splits(rows, inter),
        "TAIL": shared.down_tail(rows, inter),
        "LIMIT": shared.LIMIT,
    }


def shared_plan(rows: int, inter: int) -> Plan:
    # gate/up in rounds from CTA 0; one activation task a row on 160..;
    # down from CTA 0 (one task a column tile, at most 160).
    return Plan(
        grid=GRID,
        stages=shared.stages(
            {"sh_gate_up": 0, "sh_act": 160, "sh_down": 0}, rows, inter
        ),
        regions=shared.REGIONS,
        rows=rows,
        chain=1,
    )


@gluon.jit
def experts_kernel(
    scratch,
    step,
    operands,
    strides,
    bases,
    reduced,
    trace_buf,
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
    RANK: gl.constexpr,
    WORLD: gl.constexpr,
    TWO_SHOT: gl.constexpr,
    X_CACHE: gl.constexpr = ".cv",
    UG_BLOCK_N: gl.constexpr = 64,
    ALIGN_W2_STRIDE: gl.constexpr = True,
):
    """The routed MXFP4 experts of ``R`` rows (``experts.ExpertOperands``;
    ``strides`` the int32 ``experts.stride_table``) of a rank, joined with its shared partial
    when ``JOIN`` (``experts_constants``); launch with
    ``num_warps=experts.NUM_WARPS``. At ``WORLD`` > 1 the rank's MoE
    partial is all-reduced in the launch into ``reduced`` (``bases``: the
    peers' scratch bases, as ``attn_wo_kernel`` takes them). ``X_CACHE``:
    the stage programs' cache modifier for the activation rows and top-k
    IDs other CTAs wrote, ``".cv"``. ``".cg"`` (not volatile) is a speed
    probe only (``k2_bench.py --experts-x-cache``): it is not coherent with
    another CTA's write-through stores, so it is never served or tested;
    it is no faster, so the volatile loads are not what makes the stage
    tasks slow."""
    table = trace.allocate(trace_buf)
    tag = mailbox.launch_tag(step, 0)
    ops = experts.ExpertOperands(*operands)
    st = experts.load_strides(strides, ALIGN_W2_STRIDE)
    # The expert stages touch no peer region: their mailbox has no peers,
    # which are loaded only for the all-reduce, so the peer deltas hold no
    # registers through the stage-1 and stage-2 rounds.
    experts.expert_stages(
        mailbox.Mailbox(scratch, tag, PLAN, table),
        ops,
        st,
        PLAN,
        INTER,
        PREFETCH,
        ALPHA,
        LIMIT,
        BETA,
        S2_BLOCK_N,
        S2_BLOCK_K,
        SLOT_PARALLEL,
        JOIN,
        X_CACHE,
        UG_BLOCK_N,
    )
    if WORLD > 1:
        peers = mailbox.load_peers(bases, RANK, gl.load(step) & 1, WORLD)
        experts.moe_reduce_stages(
            mailbox.Mailbox(scratch, tag, PLAN, table, peers),
            ops,
            PLAN,
            S2_BLOCK_N,
            reduced,
            RANK,
            WORLD,
            TWO_SHOT,
        )
    trace.flush(table, trace_buf)


def experts_constants(
    rows: int,
    inter: int,
    alpha: float = 1.0,
    limit: float = experts.LIMIT,
    beta: float = 0.0,
    join: bool = True,
    rank: int = 0,
    world: int = 1,
) -> dict[str, object]:
    """``experts_kernel``'s constants: the launch's tiles at ``rows``
    (``experts.stage_config``: the regular dispatch's schedule on wider down
    tiles, a stage-1 prefetch and stage 1's columns a task, ``UG_BLOCK_N``),
    the SwiGLU of the checkpoint and the MoE all-reduce's rank, world and
    order (``wo.attn_reduce_two_shot``: the post-MoE producer all-reduce has
    the attention one's size); the stage programs' loads of rows other CTAs
    wrote (``X_CACHE``); both weight strides' alignment stated
    (``experts.load_strides``)."""
    return {
        "RANK": rank,
        "WORLD": world,
        "TWO_SHOT": world > 1 and wo.attn_reduce_two_shot(rows, world),
        "INTER": inter,
        **experts.stage_config(rows, inter),
        "ALPHA": float(alpha),
        "LIMIT": float(limit),
        "BETA": float(beta),
        "JOIN": join,
        "X_CACHE": ".cv",
        "ALIGN_W2_STRIDE": True,
    }


def experts_plan(
    rows: int,
    inter: int,
    world: int = 1,
    grid: int = GRID,
    block_n: int | None = None,
    ug_block_n: int | None = None,
) -> Plan:
    # quantize rows on 160..; stage 1 then stage 2 in rounds from CTA 0;
    # at world > 1 the row pushes on 160.. and moe_reduce on 0-159.
    # ``grid``: resident CTAs (512 = two 4-wave CTAs a CU, which only a
    # build of at most 128 VGPR pairs a lane allows; on a larger build, as
    # deeper stage-1 prefetch makes (the experts compile test's
    # ``--spill-probe`` prints a build's count), a 512 grid hangs until the
    # stuck-poll fail-stop; a probe of how much the rounds of latency-bound
    # tasks cost, not a served layout).
    # ``block_n``: the down tile's columns (``experts.stage_config``'s by
    # default; the launch's ``S2_BLOCK_N`` must be the same), ``ug_block_n``
    # stage 1's columns a task (likewise, ``UG_BLOCK_N``).
    if block_n is None:
        block_n = experts.stage_config(rows, inter)["S2_BLOCK_N"]
    if ug_block_n is None:
        ug_block_n = experts.stage_config(rows, inter)["UG_BLOCK_N"]
    return Plan(
        grid=grid,
        stages=experts.stages(
            {
                "ex_quant": 160,
                "expert_ug": 0,
                "expert_down": 0,
                "moe_push": 160,
                "moe_reduce": 0,
            },
            rows,
            inter,
            block_n,
            world,
            ug_block_n,
        ),
        regions=experts.REGIONS + (experts.peer_regions(world) if world > 1 else ()),
        rows=rows,
        chain=1,
        world=world,
        peers=experts.PEERS if world > 1 else (),
        flags=experts.FLAGS if world > 1 else (),
    )


__all__ = [
    "GRID",
    "attn_constants",
    "attn_kernel",
    "attn_plan",
    "attn_wo_constants",
    "attn_wo_kernel",
    "attn_wo_plan",
    "experts_constants",
    "experts_kernel",
    "experts_plan",
    "load_moe_operands",
    "moe_bases",
    "moe_operand_table",
    "moe_plan_stages",
    "moe_regions",
    "moe_stages",
    "router_kernel",
    "router_plan",
    "shared_constants",
    "shared_kernel",
    "shared_plan",
    "wo_a_kernel",
    "wo_a_plan",
    "wo_b_kernel",
    "wo_b_plan",
]
