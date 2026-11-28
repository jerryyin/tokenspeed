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

"""DeepSeek V4.1 monokernel mHC seam stages (``deepseek_v41/seam.py``) against
TokenSpeed's regular seam kernels, bit for bit: ``mhc_post`` for the settled
streams, ``mhc_apply_pre`` (with the norm) and ``mhc_apply_pre_quantize_fp8``
for the sublayer input and its group-32 FP8 codes and scales."""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.residual import (  # noqa: E402
    mhc_apply_pre,
    mhc_apply_pre_quantize_fp8,
    mhc_mixes,
    mhc_post,
)
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel import (  # noqa: E402
    mailbox,
    schedule,
    trace,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (  # noqa: E402
    seam,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (  # noqa: E402
    HIDDEN,
    MAX_ROWS,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan  # noqa: E402

HC_EPS = 1e-6  # the checkpoint's hc_eps
SINKHORN_ITERS = 20  # the checkpoint's hc_sinkhorn_iters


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


def seam_plan(rows: int) -> Plan:
    # norm's and gate's tasks sit on CTAs that slice and mix do not use, so
    # they poll while those compute; mix follows slice on CTAs 0-159.
    slices = int(seam.SLICES)
    bases = {"slice": 0, "norm": slices, "mix": 0, "gate": slices + rows}
    return Plan(
        grid=256,
        stages=seam.stages(bases, rows),
        regions=seam.REGIONS,
        rows=rows,
        chain=1,
    )


def _inputs(rows: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, HIDDEN, generator=g).bfloat16()
    residual = (torch.randn(rows, 4, HIDDEN, generator=g) * 4).bfloat16()
    post = 2 * torch.sigmoid(torch.randn(rows, 4, generator=g))
    comb = torch.rand(rows, 4, 4, generator=g) + 1e-6
    for _ in range(20):  # a Sinkhorn-like doubly stochastic comb
        comb = comb / comb.sum(-1, keepdim=True)
        comb = comb / comb.sum(-2, keepdim=True)
    pre = torch.sigmoid(torch.randn(rows, 4, generator=g)) + 1e-6
    weight = (1 + 0.1 * torch.randn(HIDDEN, generator=g)).bfloat16()
    hc_fn = torch.randn(24, 4 * HIDDEN, generator=g) * 0.01
    hc_scale = 0.5 + torch.rand(3, generator=g)
    hc_base = torch.randn(24, generator=g) * 0.5
    return [
        t.cuda().contiguous()
        for t in (x, residual, post, comb, pre, weight, hc_fn, hc_scale, hc_base)
    ]


def _launch_and_check(plan, scratch, rows, step, eps, seed):
    """One launch at step on scratch, compared with the regular
    kernels bit for bit."""
    inputs = _inputs(rows, seed)
    x, residual, post, comb, pre, weight, hc_fn, hc_scale, hc_base = inputs
    res_out = torch.empty_like(residual)
    lin = torch.empty_like(x)
    out = torch.empty_like(x)
    codes = torch.empty(rows, HIDDEN, dtype=torch.float8_e4m3fn, device="cuda")
    scales = torch.empty(rows, HIDDEN // 32, dtype=torch.uint8, device="cuda")
    splits = int(seam.MIX_SPLITS)
    projection = torch.empty(splits, rows, 24, device="cuda")
    square_sum = torch.empty(splits, rows, device="cuda")
    mixes = [torch.empty(rows, n, device="cuda") for n in (4, 4, 16)]
    seam_kernel[(plan.grid,)](
        scratch,
        torch.full((1,), step, dtype=torch.int32, device="cuda"),
        (
            *(x, residual, post, comb, pre, weight, res_out, lin, out, codes),
            *(scales, hc_fn, hc_scale, hc_base, projection, square_sum, *mixes),
        ),
        None,
        plan.key,
        eps,
        True,
        HC_EPS,
        SINKHORN_ITERS,
        num_warps=seam.NUM_WARPS,
        # raise_flag waits for its stores with an extern intrinsic.
        **extern_compile_options(),
    )
    torch.cuda.synchronize()
    settled = mhc_post(x, residual, post.unsqueeze(-1), comb)
    assert torch.equal(res_out, settled)
    normed = mhc_apply_pre(settled, pre, norm_weight=weight, norm_eps=eps)
    assert torch.equal(out, normed)
    ref_out, ref_codes, ref_scales = mhc_apply_pre_quantize_fp8(
        settled, pre, weight, eps
    )
    assert torch.equal(out, ref_out)
    assert torch.equal(codes.view(torch.uint8), ref_codes.view(torch.uint8))
    assert torch.equal(scales.view(torch.uint8), ref_scales.view(torch.uint8))
    ref_pre, ref_post, ref_comb = mhc_mixes(
        settled, hc_fn, hc_scale, hc_base, eps, HC_EPS, SINKHORN_ITERS
    )
    assert torch.equal(mixes[0], ref_pre)
    assert torch.equal(mixes[1], ref_post)
    assert torch.equal(mixes[2].view(rows, 4, 4), ref_comb)


@pytest.mark.parametrize("eps", [1e-20, 1e-6])
@pytest.mark.parametrize("rows", [1, 6, 8, 48])
def test_seam_equals_regular_kernels(rows, eps):
    assert rows <= MAX_ROWS
    plan = seam_plan(rows)
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    for step in range(1, 9):  # the same scratch serves every launch (new tag)
        _launch_and_check(plan, scratch, rows, step, eps, 100 * rows + step)


def test_seam_alternating_rows_share_scratch():
    """6- and 48-row launches alternate on one scratch buffer, as decode
    and verify steps do, each step a new tag: a stale flag of another row
    count never satisfies a poll."""
    plans = {rows: seam_plan(rows) for rows in (6, 48)}
    pairs = max(plan.scratch_pairs for plan in plans.values())
    scratch = torch.zeros(pairs, dtype=torch.int64, device="cuda")
    for step in range(1, 65):
        rows = 6 if step % 2 else 48
        _launch_and_check(plans[rows], scratch, rows, step, 1e-20, 7000 + step)
