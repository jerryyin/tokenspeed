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

"""K1 launches of the DeepSeek V4.1 decode monokernel as built so far.

* ``seam_kernel`` / ``seam_plan``: the mHC seam alone (``seam.py``);
* ``front_kernel`` / ``front_plan``: the attention front alone
  (``front.py``: ``qkv_a``, ``q_norm``, ``kv_insert``, ``wq_b``) on codes
  and scales the host supplies;
* ``k1_kernel`` / ``k1_plan``: the K1 of an SWA layer, the mHC seam
  (``seam.py``) and the front in one launch, ``norm`` publishing the codes
  ``qkv_a`` polls.

The compressor (1h), the index query (1i) and the DSpark tap (1j) join this
launch in later steps (README, build order). Placement: ``qkv_a`` and
``wq_b`` run in rounds from CTA 0 (their weight streams over every CTA); the
row tasks sit after the seam's row tasks from CTA 160. Every stage polls
only stages earlier in the kernel's program order, so any placement is
deadlock-free with all 256 CTAs resident. Launch with ``num_warps=
front.NUM_WARPS`` and ``_extern.extern_compile_options()``.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon, tl
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import front, seam
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan

GRID = 256
HEADS_PADDED = 64  # rope_pad_query's query heads for <= 64 real heads


@gluon.jit
def seam_kernel(
    scratch,
    step,
    operands,
    trace_buf,
    PLAN: gl.constexpr,
    EPS: gl.constexpr,
    QUANT: gl.constexpr,
    HC_EPS: gl.constexpr,
    SINKHORN_ITERS: gl.constexpr,
):
    table = trace.allocate(trace_buf)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, table)
    ops = seam.SeamOperands(*operands)
    task, active = schedule.stage_task(PLAN, "slice")
    if active:
        seam.slice_stage(mb, task, ops, "slice")
    task, active = schedule.stage_task(PLAN, "norm")
    if active:
        seam.norm_stage(mb, task, ops, EPS, QUANT, "norm")
    task, active = schedule.stage_task(PLAN, "mix")
    if active:
        seam.mix_stage(mb, task, ops, "mix")
    task, active = schedule.stage_task(PLAN, "gate")
    if active:
        seam.gate_stage(mb, task, ops, EPS, HC_EPS, SINKHORN_ITERS, "gate")
    trace.flush(table, trace_buf)


def _seam_bases(rows: int) -> dict[str, int]:
    # norm's and gate's tasks sit on CTAs that slice and mix do not use, so
    # they poll while those compute; mix follows slice on CTAs 0-159.
    slices = int(seam.SLICES)
    return {"slice": 0, "norm": slices, "mix": 0, "gate": slices + rows}


def seam_plan(rows: int) -> Plan:
    return Plan(
        grid=GRID,
        stages=seam.stages(_seam_bases(rows), rows),
        regions=seam.REGIONS,
        rows=rows,
        chain=1,
    )


@gluon.jit
def _front_stages(
    mb, ops, num_pages, page_stride, PLAN, Q_EPS, KV_EPS, SPLITS, HP, WAIT
):
    G: gl.constexpr = schedule.grid(PLAN)
    R: gl.constexpr = schedule.rows(PLAN)
    # Every round's weights of both GEMV stages are issued first: they need
    # nothing the launch computes, so their stream overlaps qkv_a's wait for
    # the seam and wq_b's wait for q_norm. A CTA with fewer rounds loads its
    # last task's weights again (clamped), which it never uses.
    QKV_TASKS: gl.constexpr = schedule.stage_tasks(PLAN, "qkv_a")
    QKV_ROUNDS: gl.constexpr = (QKV_TASKS + G - 1) // G
    WQB_TASKS: gl.constexpr = schedule.stage_tasks(PLAN, "wq_b")
    WQB_ROUNDS: gl.constexpr = (WQB_TASKS + G - 1) // G
    first, rounds = schedule.stage_rounds(PLAN, "qkv_a")
    qkv_w = ()
    for i in gl.static_range(QKV_ROUNDS):
        t = gl.minimum(first + i * G, QKV_TASKS - 1)
        qkv_w += (front.qkv_a_weights(t, ops, SPLITS, R),)
    first_b, rounds_b = schedule.stage_rounds(PLAN, "wq_b")
    wqb_w = ()
    for i in gl.static_range(WQB_ROUNDS):
        t = gl.minimum(first_b + i * G, WQB_TASKS - 1)
        wqb_w += (front.wq_b_weights(t, ops, R),)
    for i in gl.static_range(QKV_ROUNDS):
        if i < rounds:
            front.qkv_a_stage(mb, first + i * G, ops, qkv_w[i], SPLITS, WAIT, "qkv_a")
    task, active = schedule.stage_task(PLAN, "q_norm")
    if active:
        front.q_norm_stage(mb, task, ops, Q_EPS, SPLITS, "q_norm")
    task, active = schedule.stage_task(PLAN, "kv_insert")
    if active:
        front.kv_insert_stage(
            mb, task, ops, num_pages, page_stride, KV_EPS, SPLITS, "kv_insert"
        )
    for i in gl.static_range(WQB_ROUNDS):
        if i < rounds_b:
            front.wq_b_stage(mb, first_b + i * G, ops, wqb_w[i], HP, "wq_b")


@gluon.jit(do_not_specialize=("num_pages", "swa_page_stride"))
def front_kernel(
    scratch,
    step,
    operands,
    num_pages,
    swa_page_stride: tl.int64,
    trace_buf,
    PLAN: gl.constexpr,
    Q_EPS: gl.constexpr,
    KV_EPS: gl.constexpr,
    SPLITS: gl.constexpr,
    HP: gl.constexpr,
):
    table = trace.allocate(trace_buf)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, table)
    ops = front.FrontOperands(*operands)
    _front_stages(
        mb, ops, num_pages, swa_page_stride, PLAN, Q_EPS, KV_EPS, SPLITS, HP, False
    )
    trace.flush(table, trace_buf)


@gluon.jit(do_not_specialize=("num_pages", "swa_page_stride"))
def k1_kernel(
    scratch,
    step,
    seam_operands,
    operands,
    num_pages,
    swa_page_stride: tl.int64,
    trace_buf,
    PLAN: gl.constexpr,
    EPS: gl.constexpr,
    HC_EPS: gl.constexpr,
    SINKHORN_ITERS: gl.constexpr,
    SPLITS: gl.constexpr,
    HP: gl.constexpr,
):
    """The K1 of an SWA layer: the seam, then the front on its codes."""
    table = trace.allocate(trace_buf)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, table)
    s_ops = seam.SeamOperands(*seam_operands)
    ops = front.FrontOperands(*operands)
    task, active = schedule.stage_task(PLAN, "slice")
    if active:
        seam.slice_stage(mb, task, s_ops, "slice")
    task, active = schedule.stage_task(PLAN, "norm")
    if active:
        seam.norm_stage(mb, task, s_ops, EPS, True, "norm", True)
    task, active = schedule.stage_task(PLAN, "mix")
    if active:
        seam.mix_stage(mb, task, s_ops, "mix")
    task, active = schedule.stage_task(PLAN, "gate")
    if active:
        seam.gate_stage(mb, task, s_ops, EPS, HC_EPS, SINKHORN_ITERS, "gate")
    _front_stages(mb, ops, num_pages, swa_page_stride, PLAN, EPS, EPS, SPLITS, HP, True)
    trace.flush(table, trace_buf)


def _front_bases(rows: int) -> dict[str, int]:
    # qkv_a in rounds from CTA 0; the row tasks on CTAs 160.. (after the
    # seam's slice / mix CTAs in the K1 launch); wq_b in rounds from CTA 0.
    return {"qkv_a": 0, "q_norm": 160, "kv_insert": 160 + rows, "wq_b": 0}


def front_plan(rows: int, heads: int) -> Plan:
    return Plan(
        grid=GRID,
        stages=front.stages(_front_bases(rows), rows, heads),
        regions=front.REGIONS,
        rows=rows,
        chain=1,
    )


def k1_plan(rows: int, heads: int) -> Plan:
    slices = int(seam.SLICES)
    # The front's row tasks after the seam's (norm, gate) on CTAs 160..;
    # past CTA 255 they wrap to CTAs 0.., which ran slice / mix / qkv_a.
    bases = {
        "qkv_a": 0,
        "q_norm": (slices + 2 * rows) % GRID,
        "kv_insert": (slices + 3 * rows) % GRID,
        "wq_b": 0,
    }
    return Plan(
        grid=GRID,
        stages=seam.stages(_seam_bases(rows), rows, publish=True)
        + front.stages(bases, rows, heads, wait=True),
        regions=seam.REGIONS + seam.PUBLISH_REGIONS + front.REGIONS,
        rows=rows,
        chain=1,
    )


__all__ = [
    "GRID",
    "HEADS_PADDED",
    "seam_kernel",
    "seam_plan",
    "front_kernel",
    "front_plan",
    "k1_kernel",
    "k1_plan",
]
