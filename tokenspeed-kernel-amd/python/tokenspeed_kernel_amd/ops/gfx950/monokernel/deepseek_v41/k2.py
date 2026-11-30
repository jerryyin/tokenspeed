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
  chain bit for bit. TP4 (2 ``wo_a`` groups a rank) and launches with an
  ``attn_combine`` (more than one attention split: every row count up to
  ``MAX_ROWS``). With ``WORLD`` > 1 (``attn_wo_plan(world=)``) the launch
  also all-reduces the partials over the tensor-parallel group in the
  regular Iris order (``wo.py``: the producers' peer puts, then
  ``attn_reduce``) into ``reduced``. With ``FFN_SEAM``
  (``attn_wo_plan(world=, ffn_seam=True)``, ``WORLD`` > 1) the FFN's mHC
  seam follows in the same launch: K1's seam stages (``seam.py``:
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
  bit for bit, at TP4.

The MoE (router and shared expert into this launch, then the routed
experts) joins this launch in later steps (README, build order). Placement: both stages run
in rounds from CTA 0; ``attn_split`` comes first in every CTA's program
order and polls nothing, so the launch is deadlock-free with all 256 CTAs
resident. Launch with ``num_warps=attn.NUM_WARPS`` and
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
    ``SINKHORN_ITERS`` the checkpoint's), else ``seam_table`` is None. Launch with
    ``num_warps=attn.NUM_WARPS`` (= ``wo``'s = ``seam.NUM_WARPS``)."""
    gl.static_assert(SPLITS > 1, "the chained K2 needs attn_combine")
    gl.static_assert(not FFN_SEAM or WORLD > 1, "the FFN seam sums the ranks' partials")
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
    trace.flush(table, trace_buf)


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
) -> dict[str, int]:
    """``attn_wo_kernel``'s compile-time constants: the attention's
    (``attn_constants``), wo_a's regular ``BLOCK_K`` / split count
    (``wo.wo_a_config``), wo_b's split count (``wo.wo_b_splits``), the
    all-reduce's rank, world and order (``wo.attn_reduce_two_shot``) and
    whether the FFN seam follows (``FFN_SEAM``, with the ``ffn_norm`` /
    mixes RMS ``eps`` and ``hc_eps``, both 1e-6 in the checkpoint, and the
    checkpoint's ``SINKHORN_ITERS``)."""
    block_k, woa_splits = wo.wo_a_config(rows, groups)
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
    }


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
    CTAs past the split's when they fit."""
    if ffn_seam and world < 2:
        raise ValueError("the FFN seam follows the attention all-reduce")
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
            + seam_stages,
            regions=attn.FUSED_REGIONS
            + wo.REGIONS
            + (wo.peer_regions(world) if world > 1 else ())
            + ((seam.REGIONS + seam.PUBLISH_REGIONS) if ffn_seam else ()),
            rows=rows,
            chain=1,
            world=world,
            peers=wo.PEERS if world > 1 else (),
            flags=wo.FLAGS if world > 1 else (),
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
        + seam_stages,
        regions=attn.REGIONS
        + wo.REGIONS
        + (wo.peer_regions(world) if world > 1 else ())
        + ((seam.REGIONS + seam.PUBLISH_REGIONS) if ffn_seam else ()),
        rows=rows,
        chain=1,
        world=world,
        peers=wo.PEERS if world > 1 else (),
        flags=wo.FLAGS if world > 1 else (),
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
    ALIGN_W13_STRIDE: gl.constexpr = True,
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
    st = experts.load_strides(strides, ALIGN_W13_STRIDE, ALIGN_W2_STRIDE)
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
        "ALIGN_W13_STRIDE": True,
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
