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
"""DeepSeek V4.1 monokernel K2 shared expert (``deepseek_v41/shared.py``,
launched alone by ``k2.shared_kernel``) against TokenSpeed's regular gfx950
decode shared expert, bit for bit: ``GatedMLP`` with the V4.1 FP8 linear
method (``models/deepseek_v41.py`` ``_ReferenceFp8LinearMethod``) runs
``mm(quant="mxfp8")`` for ``gate_up_proj`` on ``v41_quantize_fp8``'s codes
of the FFN input, ``silu_and_mul_quantize_fp8_group32`` (SwiGLU limit 10)
and ``mm(quant="mxfp8")`` for ``down_proj``; the down GEMM's input codes
and scales and its BF16 output are compared. TP4 (intermediate 576 a rank:
gate/up ``[1152, 5120]`` split 5 ways, down ``[5120, 576]`` with a K
tail), 1/6/8/16/32/48 rows, typical weights and weights large enough that
most activations hit the clamp, and 6/48-row launches alternating on one
scratch. Outputs start as NaN / 0x7F / 0xFF and one scratch serves three
launches (a new tag each). The ``_tp2`` cases run TP2's shard
(intermediate 1152: down ``[5120, 1152]``, whose regular GEMM has no K
tail, so the GEMV takes ``front.EXACT_TAIL``) at 1/6/12 rows."""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from test_deepseek_v41_front_gfx950 import _fp8, _gemm  # noqa: E402
from tokenspeed_kernel.ops.gemm import mm  # noqa: E402
from tokenspeed_kernel.ops.quantization import (  # noqa: E402
    quantize_fp8,
    silu_and_mul_quantize_fp8_group32,
)
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (  # noqa: E402
    k2,
    shared,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (  # noqa: E402
    HIDDEN,
    SWIGLU_LIMIT,
    inter,
)

INTER = inter(4)  # TP4
# Weight scale codes: typical, and large enough that most gate / up
# values pass the SwiGLU limit (the clamp branches).
WEIGHT_SCALES = {"typical": (110, 118), "clamped": (119, 125)}


def _inputs(rows: int, seed: int, regime: str, width: int = INTER):
    """The FFN input's codes and scales (``v41_quantize_fp8`` of BF16 rows)
    and the rank's gate/up and down FP8 weights with UE8M0 group-32 scales."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, HIDDEN, generator=g).bfloat16().cuda()
    codes, scales = quantize_fp8(
        x,
        granularity="token_group",
        group_size=32,
        scale_encoding="ue8m0",
        enable_pdl=False,
        override=None,
        solution=None,
    )
    lo, hi = WEIGHT_SCALES[regime]
    w_gu = _fp8((2 * width, HIDDEN), 32.0, g)
    w_gu_scales = torch.randint(lo, hi, (2 * width, HIDDEN // 32), generator=g)
    w_down = _fp8((HIDDEN, width), 32.0, g)
    w_down_scales = torch.randint(110, 118, (HIDDEN, width // 32), generator=g)
    return (
        codes,
        scales,
        w_gu.cuda(),
        w_gu_scales.to(torch.uint8).cuda(),
        w_down.cuda(),
        w_down_scales.to(torch.uint8).cuda(),
    )


def _mm(a, a_scales, w, w_scales):
    """The model's FP8 linear entry (``_ReferenceFp8LinearMethod.apply`` with
    canonical activation scales -> ``Fp8LinearMethod.apply`` -> ``mm``)."""
    return mm(
        a,
        w,
        A_scales=a_scales,
        B_scales=w_scales,
        out_dtype=torch.bfloat16,
        quant="mxfp8",
        block_size=[1, 32],
    )


def _regular(inputs):
    codes, scales, w_gu, w_gu_scales, w_down, w_down_scales = inputs
    gate_up = _mm(codes, scales, w_gu, w_gu_scales)
    # The decode GEMM the stages mirror gives the same bits (else the
    # regular path runs another kernel at this row count).
    assert torch.equal(gate_up, _gemm(codes, scales, w_gu, w_gu_scales))
    act_codes, act_scales = silu_and_mul_quantize_fp8_group32(gate_up, SWIGLU_LIMIT)
    out = _mm(act_codes, act_scales, w_down, w_down_scales)
    assert torch.equal(out, _gemm(act_codes, act_scales, w_down, w_down_scales))
    return gate_up, act_codes.view(torch.uint8), act_scales, out


def _launch(plan, scratch, step, inputs, width=INTER):
    codes, scales, w_gu, w_gu_scales, w_down, w_down_scales = inputs
    rows = codes.shape[0]
    constants = k2.shared_constants(rows, width)
    dev = dict(device="cuda")
    act_codes = torch.full((rows, width), 0x7F, dtype=torch.uint8, **dev)
    act_scales = torch.full((rows, width // 32), 0xFF, dtype=torch.uint8, **dev)
    out = torch.full((rows, HIDDEN), float("nan"), dtype=torch.bfloat16, **dev)
    operands = (
        *(codes, scales, w_gu, w_gu_scales),
        torch.empty(constants["SPLITS"], rows, 2 * width, **dev),
        act_codes.view(torch.float8_e4m3fn),
        act_scales,
        *(w_down, w_down_scales, out),
    )
    k2.shared_kernel[(plan.grid,)](
        scratch,
        torch.full((1,), step, dtype=torch.int32, **dev),
        operands,
        None,
        PLAN=plan.key,
        **constants,
        num_warps=shared.NUM_WARPS,
        **extern_compile_options(),
    )
    torch.cuda.synchronize()
    return act_codes, act_scales, out


def _check(rows, regime, seed, plan=None, scratch=None, width=INTER):
    if plan is None:
        plan = k2.shared_plan(rows, width)
        scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    inputs = _inputs(rows, seed, regime, width)
    gate_up, ref_codes, ref_scales, ref_out = _regular(inputs)
    if regime == "clamped":  # the clamp branches are taken
        assert (gate_up.float().abs() > SWIGLU_LIMIT).float().mean() > 0.5
    for step in range(1, 4):  # the same scratch serves every launch (new tag)
        act_codes, act_scales, out = _launch(
            plan, scratch, seed * 8 + step, inputs, width
        )
        assert torch.equal(act_codes, ref_codes), (
            step,
            (act_codes != ref_codes).sum().item(),
        )
        assert torch.equal(act_scales, ref_scales), (step, "act scales")
        assert torch.equal(out, ref_out), (step, (out != ref_out).sum().item())


@pytest.mark.parametrize("regime", sorted(WEIGHT_SCALES))
@pytest.mark.parametrize("rows", [1, 6, 8, 16, 32, 48])
def test_shared_equals_regular_chain(rows, regime):
    _check(rows, regime, 300 + rows + (1000 if regime == "clamped" else 0))


@pytest.mark.parametrize("regime", sorted(WEIGHT_SCALES))
@pytest.mark.parametrize("rows", [1, 6, 12])
def test_shared_equals_regular_chain_tp2(rows, regime):
    """TP2's shard: the down GEMV's exact K tail (36 groups, the regular
    BLOCK_K 128 dividing K 1152) against the regular down GEMM."""
    seed = 400 + rows + (1000 if regime == "clamped" else 0)
    _check(rows, regime, seed, width=inter(2))


def test_shared_alternating_rows_share_scratch():
    """6- and 48-row launches (64- and 32-column tiles) alternate on one
    scratch."""
    plans = {r: k2.shared_plan(r, INTER) for r in (6, 48)}
    pairs = max(p.scratch_pairs for p in plans.values())
    scratch = torch.zeros(pairs, dtype=torch.int64, device="cuda")
    for i in range(4):
        rows = 6 if i % 2 == 0 else 48
        _check(rows, "typical", 9300 + i, plans[rows], scratch)
