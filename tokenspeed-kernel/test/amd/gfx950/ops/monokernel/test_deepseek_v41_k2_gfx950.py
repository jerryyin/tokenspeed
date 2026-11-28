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
"""DeepSeek V4.1 monokernel K2 chained launch (``k2.attn_wo_kernel``):
``attn_split`` -> ``attn_combine`` -> ``wo_a`` -> ``wo_a_quant`` -> ``wo_b``
(-> ``wo_b_sum``) in one launch against TokenSpeed's regular decode chain,
bit for bit: ``selected_attention_rope`` (the attention output), the grouped
``wo_a`` decode GEMM with its quantizing epilogue (the codes and scales) and
``gluon_mm_mxfp8_decode_gfx950`` (the rank's ``wo_b`` partial), at TP4
(16 real heads of 64 padded, 2 ``wo_a`` groups, ``wo_b`` K 2048) and
1/6/8/16/32/48 rows. Each intermediate the launch hands from stage to stage
through the mailbox is compared too, so a missing flag or a stale cache
line shows as a wrong attention output, wrong codes or wrong ``wo_b``
bits. Every output starts as NaN / 0x7F / 0xFF, and one scratch serves
three launches (a new tag each)."""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from test_deepseek_v41_attn_gfx950 import (  # noqa: E402
    GLOBAL_WIDTH,
    HEADS,
    SCALE,
    SWA_WIDTH,
    _inputs,
    _reference,
)
from test_deepseek_v41_front_gfx950 import _fp8, _gemm  # noqa: E402
from test_deepseek_v41_wo_gfx950 import GROUPS, _woa_regular  # noqa: E402
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (  # noqa: E402
    attn,
    k2,
    wo,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (  # noqa: E402
    HIDDEN,
)

K = GROUPS * wo.WOA_N  # wo_b's K at TP4
REAL_HEADS = 16  # TP4


def _weights(seed: int):
    g = torch.Generator().manual_seed(seed)
    w_a = (torch.randn(GROUPS, wo.WOA_N, wo.WOA_K, generator=g) * 0.02).bfloat16()
    w_b = _fp8((HIDDEN, K), 32.0, g)
    w_b_scales = torch.randint(110, 118, (HIDDEN, K // 32), generator=g)
    return w_a.cuda(), w_b.cuda(), w_b_scales.to(torch.uint8).cuda()


def _launch(plan, scratch, step, inputs, weights):
    q, sink, segments, positions, cos_sin = inputs
    w_a, w_b, w_b_scales = weights
    rows = q.shape[0]
    swa, swa_slots, swa_lens, glob, global_slots, global_lens = segments
    with_global = glob is not None
    global_width = GLOBAL_WIDTH if with_global else 0
    constants = k2.attn_wo_constants(rows, HEADS, SWA_WIDTH, global_width, GROUPS, K)
    splits, head_blocks = constants["SPLITS"], constants["HEAD_BLOCKS"]
    dev = dict(device="cuda")
    out = torch.full_like(q, float("nan"))
    part = (
        torch.empty(rows, splits, HEADS, 2, **dev),
        torch.empty(rows, splits, HEADS, 512, **dev),
        torch.empty(rows, splits, 512, **dev),
        torch.empty(rows, splits, dtype=torch.int32, **dev),
        torch.empty(rows, head_blocks, dtype=torch.int32, **dev),
    )
    if not with_global:
        glob, global_slots, global_lens = swa, swa_slots, swa_lens
    operands = (
        *(q, swa, swa_slots, swa_lens, glob, global_slots, global_lens, sink, out),
        *part,
        positions,
        cos_sin,
    )
    cols = GROUPS * wo.WOA_N
    codes = torch.full((rows, cols), 0x7F, dtype=torch.uint8, **dev)
    scales = torch.full((rows, cols // 32), 0xFF, dtype=torch.uint8, **dev)
    woa_operands = (
        out,
        w_a,
        torch.empty(constants["WOA_SPLITS"], rows, cols, **dev),
        codes.view(torch.float8_e4m3fn),
        scales,
    )
    out_b = torch.full((rows, HIDDEN), float("nan"), dtype=torch.bfloat16, **dev)
    wo_operands = (
        codes.view(torch.float8_e4m3fn),
        scales,
        w_b,
        w_b_scales,
        torch.empty(constants["WO_SPLITS"], rows, HIDDEN, **dev),
        out_b,
    )
    k2.attn_wo_kernel[(plan.grid,)](
        scratch,
        torch.full((1,), step, dtype=torch.int32, **dev),
        operands,
        woa_operands,
        wo_operands,
        None,
        q.stride(0),
        q.stride(1),
        swa.stride(0),
        swa_slots.stride(0),
        swa_slots.shape[1],
        glob.stride(0) if with_global else 0,
        global_slots.stride(0) if with_global else 0,
        global_width,
        out.stride(0),
        out.stride(1),
        SCALE,
        swa.shape[0] * 64,
        glob.shape[0] * 64 if with_global else 0,
        HEADS,
        cos_sin.stride(0),
        PLAN=plan.key,
        **constants,
        num_warps=attn.NUM_WARPS,
        **extern_compile_options(),
    )
    torch.cuda.synchronize()
    return out, codes, scales, out_b


def _check(rows, context, with_global, seed, plan=None, scratch=None):
    global_width = GLOBAL_WIDTH if with_global else 0
    if plan is None:
        plan = k2.attn_wo_plan(rows, HEADS, SWA_WIDTH, global_width, GROUPS, K)
        scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    inputs = _inputs(rows, context, REAL_HEADS, with_global, seed)
    weights = _weights(seed + 1)
    ref = _reference(*inputs)
    x = ref.view(rows, HEADS // 8, wo.WOA_K)[:, :GROUPS]
    ref_codes, ref_scales = _woa_regular(x, weights[0])
    ref_b = _gemm(ref_codes, ref_scales, weights[1], weights[2])
    ref_codes = ref_codes.view(torch.uint8)
    for step in range(1, 4):  # the same scratch serves every launch (new tag)
        out, codes, scales, out_b = _launch(
            plan, scratch, seed * 8 + step, inputs, weights
        )
        assert torch.equal(out, ref), (step, (out != ref).sum().item())
        assert torch.equal(codes, ref_codes), (step, (codes != ref_codes).sum().item())
        assert torch.equal(scales, ref_scales), (step, "scales")
        assert torch.equal(out_b, ref_b), (step, (out_b != ref_b).sum().item())


@pytest.mark.parametrize("context", [3000, 70000])
@pytest.mark.parametrize("rows", [1, 6, 8, 16, 32, 48])
def test_attn_wo_equals_regular_chain(rows, context):
    _check(rows, context, True, 11 * rows + context % 97)


@pytest.mark.parametrize("rows", [6, 48])
def test_attn_wo_swa_only_layer(rows):
    _check(rows, 3000, False, 500 + rows)


def test_attn_wo_alternating_rows_share_scratch():
    """6- and 48-row launches (10 / 5 attention splits, unsplit / split
    wo_b) alternate on one scratch."""
    plans = {
        r: k2.attn_wo_plan(r, HEADS, SWA_WIDTH, GLOBAL_WIDTH, GROUPS, K)
        for r in (6, 48)
    }
    pairs = max(p.scratch_pairs for p in plans.values())
    scratch = torch.zeros(pairs, dtype=torch.int64, device="cuda")
    for i in range(4):
        rows = 6 if i % 2 == 0 else 48
        _check(rows, 70000, True, 9100 + i, plans[rows], scratch)
