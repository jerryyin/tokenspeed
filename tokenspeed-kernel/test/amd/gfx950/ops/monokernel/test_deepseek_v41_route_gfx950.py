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
"""DeepSeek V4.1 monokernel K2 MoE gate (``deepseek_v41/route.py``,
launched alone by ``k2.router_kernel``) against TokenSpeed's regular gfx950
routing, bit for bit: ``launch_gluon_router_sqrt_softplus_topk_gemv_gfx950``
(the split-K partials, compared too) then
``launch_gluon_sqrt_softplus_topk_gfx950`` (top-6 ids and weights,
renormalized, x 1.5), the two kernels ``gluon_router_sqrt_softplus_topk_gfx950``
runs, at 1/6/8/16/32/48 rows, for bias routing and hash routing, with equal
scores (the lowest-id tie rule), and 6/48-row launches alternating on one
scratch. Outputs start as NaN / -1 and one scratch serves three launches
(a new tag each)."""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.moe import (  # noqa: E402
    launch_gluon_router_sqrt_softplus_topk_gemv_gfx950,
    launch_gluon_sqrt_softplus_topk_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (  # noqa: E402
    k2,
    route,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (  # noqa: E402
    HIDDEN,
    ROUTED,
    ROUTED_SCALE,
    TOPK,
)

VOCAB = 1000


def _inputs(rows: int, seed: int, zero_x: bool = False):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, HIDDEN, generator=g).bfloat16()
    if zero_x:
        x.zero_()  # every logit 0: equal scores, the tie rule decides
    w = (torch.randn(ROUTED, HIDDEN, generator=g) * 0.02).bfloat16()
    bias = torch.randn(ROUTED, generator=g) * 0.01
    if zero_x:
        bias.zero_()
    table = torch.stack(
        [torch.randperm(ROUTED, generator=g)[:TOPK] for _ in range(VOCAB)]
    )
    ids = torch.randint(0, VOCAB, (rows,), generator=g)
    return x.cuda(), w.cuda(), bias.cuda(), table.int().cuda(), ids.int().cuda()


def _regular(x, w, bias, table, ids, hash_routing):
    partials = launch_gluon_router_sqrt_softplus_topk_gemv_gfx950(x, w)
    weights, topk_ids, _ = launch_gluon_sqrt_softplus_topk_gfx950(
        partials,
        TOPK,
        True,
        bias,
        table if hash_routing else None,
        ids if hash_routing else None,
        False,
        ROUTED_SCALE,
    )
    return partials, weights, topk_ids


def _launch(plan, scratch, step, inputs, hash_routing):
    x, w, bias, table, ids = inputs
    rows = x.shape[0]
    dev = dict(device="cuda")
    partial = torch.full((route.SPLITS, rows, ROUTED), float("nan"), **dev)
    weights = torch.full((rows, TOPK), float("nan"), **dev)
    topk_ids = torch.full((rows, TOPK), -1, dtype=torch.int32, **dev)
    k2.router_kernel[(plan.grid,)](
        scratch,
        torch.full((1,), step, dtype=torch.int32, **dev),
        (x, w, partial, bias, table, ids, weights, topk_ids),
        None,
        plan.key,
        not hash_routing,
        hash_routing,
        True,
        ROUTED_SCALE,
        num_warps=route.NUM_WARPS,
        **extern_compile_options(),
    )
    torch.cuda.synchronize()
    return partial, weights, topk_ids


def _check(rows, hash_routing, seed, plan=None, scratch=None, zero_x=False):
    if plan is None:
        plan = k2.router_plan(rows)
        scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    inputs = _inputs(rows, seed, zero_x)
    ref = _regular(*inputs, hash_routing)
    for step in range(1, 4):  # the same scratch serves every launch (new tag)
        got = _launch(plan, scratch, seed * 8 + step, inputs, hash_routing)
        for name, a, b in zip(("partials", "weights", "ids"), got, ref):
            assert torch.equal(a, b), (step, name, (a != b).sum().item())


@pytest.mark.parametrize("hash_routing", [False, True])
@pytest.mark.parametrize("rows", [1, 6, 8, 16, 32, 48])
def test_router_equals_regular_routing(rows, hash_routing):
    _check(rows, hash_routing, 40 * rows + hash_routing)


def test_router_equal_scores_take_the_lowest_ids():
    _check(6, False, 77, zero_x=True)


def test_router_alternating_rows_share_scratch():
    plans = {r: k2.router_plan(r) for r in (6, 48)}
    pairs = max(p.scratch_pairs for p in plans.values())
    scratch = torch.zeros(pairs, dtype=torch.int64, device="cuda")
    for i in range(4):
        rows = 6 if i % 2 == 0 else 48
        _check(rows, False, 8800 + i, plans[rows], scratch)
