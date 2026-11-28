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


"""DeepSeek V4.1 monokernel K2 ``wo_b`` stage (``deepseek_v41/wo.py``,
launched alone by ``k2.wo_b_kernel``) against TokenSpeed's regular decode
kernel, bit for bit: ``launch_gluon_mm_mxfp8_decode_gfx950`` of the rank's
5120 x K ``wo_b`` on wo_a's group-32 E4M3 codes and UE8M0 scales, at K 2048
(TP4) and 4096 (TP2), at 1/6/8/32/48 rows (unsplit up to 32 rows, two K
splits and the ``wo_b_sum`` stage at 48 rows and K 2048).
``test_mm_selects_the_decode_gemm_for_wo_b`` checks that ``mm(quant=
"mxfp8")``, the entry the model's FP8 linear takes, gives the same bits."""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from test_deepseek_v41_front_gfx950 import _fp8, _gemm  # noqa: E402
from tokenspeed_kernel.ops.gemm import mm  # noqa: E402
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (  # noqa: E402
    k2,
    wo,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (  # noqa: E402
    HIDDEN,
)


def _inputs(rows: int, k: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    a = _fp8((rows, k), 64.0, g).cuda()
    a_scales = torch.randint(118, 126, (rows, k // 32), generator=g)
    w = _fp8((HIDDEN, k), 32.0, g).cuda()
    w_scales = torch.randint(110, 118, (HIDDEN, k // 32), generator=g)
    return a, a_scales.to(torch.uint8).cuda(), w, w_scales.to(torch.uint8).cuda()


def _launch(plan, scratch, rows, k, step, seed):
    a, a_scales, w, w_scales = _inputs(rows, k, seed)
    expected = _gemm(a, a_scales, w, w_scales)
    splits = wo.wo_b_splits(rows, k)
    partial = torch.empty(splits, rows, HIDDEN, device="cuda")
    # NaN: an element the stages never write fails the comparison.
    out = torch.full((rows, HIDDEN), float("nan"), dtype=torch.bfloat16).cuda()
    k2.wo_b_kernel[(plan.grid,)](
        scratch,
        torch.full((1,), step, dtype=torch.int32, device="cuda"),
        (a, a_scales, w, w_scales, partial, out),
        None,
        plan.key,
        k,
        splits,
        num_warps=wo.NUM_WARPS,
        **extern_compile_options(),
    )
    torch.cuda.synchronize()
    assert torch.equal(out, expected), (step, (out != expected).sum().item())


@pytest.mark.parametrize("k", [2048, 4096])
@pytest.mark.parametrize("rows", [1, 6, 8, 32, 48])
def test_wo_b_equals_regular_gemm(rows, k):
    plan = k2.wo_b_plan(rows, k)
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    for step in range(1, 4):  # the same scratch serves every launch (new tag)
        _launch(plan, scratch, rows, k, step, 100 * rows + k + step)


def test_wo_b_alternating_rows():
    """6- and 48-row launches (unsplit and split) on one scratch."""
    plans = {r: k2.wo_b_plan(r, 2048) for r in (6, 48)}
    pairs = max(p.scratch_pairs for p in plans.values())
    scratch = torch.zeros(pairs, dtype=torch.int64, device="cuda")
    for step in range(1, 7):
        rows = 6 if step % 2 else 48
        _launch(plans[rows], scratch, rows, 2048, step, 7000 + step)


def test_wo_b_splits_follow_the_regular_gemm():
    assert [wo.wo_b_splits(r, 2048) for r in (1, 6, 8, 16, 32)] == [1] * 5
    assert wo.wo_b_splits(48, 2048) == 2
    assert all(wo.wo_b_splits(r, 4096) == 1 for r in (1, 6, 8, 32, 48))


@pytest.mark.parametrize("rows", [1, 6, 8, 32, 48])
def test_mm_selects_the_decode_gemm_for_wo_b(rows):
    """The reference above calls ``launch_gluon_mm_mxfp8_decode_gfx950``;
    ``mm(quant="mxfp8")`` must give the same bits for ``wo_b``'s shapes. A
    failure means the regular path runs another kernel at that row count,
    not that the stage is wrong."""
    for k in (2048, 4096):
        a, a_scales, w, w_scales = _inputs(rows, k, 55 + rows)
        got = mm(
            a,
            w,
            A_scales=a_scales,
            B_scales=w_scales,
            out_dtype=torch.bfloat16,
            quant="mxfp8",
            block_size=[1, 32],
        )
        assert torch.equal(got, _gemm(a, a_scales, w, w_scales))
