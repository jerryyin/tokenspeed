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

The attention all-reduce, the FFN seam and the MoE join
this launch in later steps (README, build order). Placement: both stages run
in rounds from CTA 0; ``attn_split`` comes first in every CTA's program
order and polls nothing, so the launch is deadlock-free with all 256 CTAs
resident. Launch with ``num_warps=attn.NUM_WARPS`` and
``_extern.extern_compile_options()``.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon, tl
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import attn, wo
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
                "attn_combine",
            )
    trace.flush(table, trace_buf)


def attn_constants(
    rows: int, heads: int, swa_width: int, global_width: int
) -> dict[str, int]:
    """The launch's compile-time split and head grouping (the regular
    launcher's, ``selected.py`` ``selected_attention_grid``)."""
    head_groups, head_blocks, splits = attn.grid(rows, heads, swa_width, global_width)
    return {
        "SPLITS": splits,
        "HEAD_BLOCKS": head_blocks,
        "HEAD_GROUPS": head_groups,
        "GROUPS16": -(-heads // 16),
        "HAS_GLOBAL": global_width > 0,
    }


def attn_plan(rows: int, heads: int, swa_width: int, global_width: int) -> Plan:
    return Plan(
        grid=GRID,
        stages=attn.stages(
            {"attn_split": 0, "attn_combine": 0}, rows, heads, swa_width, global_width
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
    wo.wo_b_stages(mb, ops, PLAN, K, SPLITS)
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
    wo.wo_a_stages(mb, ops, PLAN, GROUPS, X_ROW, BLOCK_K, SPLITS)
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


__all__ = [
    "GRID",
    "attn_constants",
    "attn_kernel",
    "attn_plan",
    "wo_a_kernel",
    "wo_a_plan",
    "wo_b_kernel",
    "wo_b_plan",
]
