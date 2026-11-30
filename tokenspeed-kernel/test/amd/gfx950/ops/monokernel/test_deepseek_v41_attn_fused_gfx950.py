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

"""The decode-shaped K2 attention variant (``attn.fused_stages``,
``k2.attn_plan(fused=True)`` / ``k2.attn_wo_plan(fused_attn=True)``,
default off): one live 16-head group a split task, the row's last split
task merging the row, against an FP64 reference of selected attention and
against the regular kernel (``selected_attention_rope``), at a stated
tolerance; the chained launch's ``wo_a`` codes and ``wo_b`` output against
the regular ``wo_a`` / ``wo_b`` of the variant's own attention output, bit
for bit.

Tolerance (per element, live heads; padded heads are not written by the
variant and no stage reads them). Both the variant and the regular kernel
dequantize the same cache records exactly, take a BF16 query, accumulate
QK^T and PV in FP32 and round three times to BF16: the probabilities
before PV (relative 2^-8 each, so at most 2^-8 A in the output, where
``A = sum_j p_j |v_j| / denominator`` is the output's absolute-value
envelope), the merged output before the inverse RoPE (2^-8 |o|, with
|o| <= A, rotated: 2^-8 A_rot) and the stored output (2^-8 |ref|). The FP32
logit error (512-term dot products) is below 2^-11 relative in each
probability. So |out - ref| <= 2^-8 |ref| + 2^-7 A_rot + 2^-11 A_rot;
the tests assert ``|out - ref| <= 2^-7 |ref| + 2^-6 A_rot + 1e-6`` (twice
that bound), ``A_rot`` being ``A`` on unrotated dims and
``|cos| A_d + |sin| A_partner`` on the inverse-RoPE tail. ``--errors``
prints the max abs / relative errors per shape."""

from __future__ import annotations

import functools
import json
import sys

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
from tokenspeed_kernel.ops.attention import dsv41  # noqa: E402
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (  # noqa: E402
    attn,
    k2,
)

ROPE = 64


def reference_fp64(q, sink, segments, positions, cos_sin, real_heads):
    """FP64 selected attention with sink and inverse RoPE on the exactly
    dequantized records: ``(out, envelope)`` [rows, real_heads, 512], the
    envelope being ``A_rot`` of the module docstring."""
    swa, swa_slots, swa_lens, glob, global_slots, global_lens = segments
    rows = q.shape[0]
    outs, envs = [], []
    for r in range(rows):
        parts = []
        for cache, slots, lens, fmt in (
            (swa, swa_slots, swa_lens, "swa"),
            (glob, global_slots, global_lens, "global"),
        ):
            if cache is None:
                continue
            n = int(lens[r].clamp(min=0, max=slots.shape[1]))
            sel = slots[r, :n].long()
            ok = (sel >= 0) & (sel < cache.shape[0] * 64)
            sel = sel[ok]
            if sel.numel():
                rows_f32 = torch.empty(sel.numel(), 512, device="cuda")
                dsv41.cache_gather(cache, sel.int(), fmt, rows_f32)
                parts.append(rows_f32.double())
        kv = torch.cat(parts) if parts else torch.zeros(0, 512, device="cuda").double()
        qr = q[r, :real_heads].double()
        s = qr @ kv.T * SCALE  # [H, n]
        sk = sink[:real_heads].double()
        m = torch.maximum(s.max(dim=1).values if kv.shape[0] else sk, sk)
        w = torch.exp(s - m[:, None])
        den = w.sum(dim=1) + torch.exp(sk - m)
        o = (w @ kv) / den[:, None]
        a = (w @ kv.abs()) / den[:, None]
        pos = int(positions[r].clamp(min=0))
        c = cos_sin[pos, : ROPE // 2].double()
        sn = cos_sin[pos, ROPE // 2 :].double()
        tail, atail = o[:, -ROPE:], a[:, -ROPE:]
        ev, od = tail[:, 0::2], tail[:, 1::2]
        aev, aod = atail[:, 0::2], atail[:, 1::2]
        rot = torch.empty_like(tail)
        rot[:, 0::2] = ev * c - od * sn
        rot[:, 1::2] = od * c + ev * sn
        arot = torch.empty_like(atail)
        arot[:, 0::2] = aev * c.abs() + aod * sn.abs()
        arot[:, 1::2] = aod * c.abs() + aev * sn.abs()
        outs.append(torch.cat((o[:, :-ROPE], rot), dim=1))
        envs.append(torch.cat((a[:, :-ROPE], arot), dim=1))
    return torch.stack(outs), torch.stack(envs)


def bound(ref, env):
    return 2**-7 * ref.abs() + 2**-6 * env + 1e-6


def errors(out, ref):
    """Max abs and max relative (to max |ref|) error of ``out``."""
    d = (out.double() - ref.double()).abs()
    return d.max().item(), (d.max() / ref.double().abs().max()).item()


def _launch_fused(
    plan, scratch, step, q, sink, segments, positions, cos_sin, real_heads
):
    rows = q.shape[0]
    swa, swa_slots, swa_lens, glob, global_slots, global_lens = segments
    with_global = glob is not None
    global_width = GLOBAL_WIDTH if with_global else 0
    constants = k2.attn_constants(
        rows, HEADS, SWA_WIDTH, global_width, real_heads, fused=True
    )
    splits, head_blocks = constants["SPLITS"], constants["HEAD_BLOCKS"]
    out = torch.full_like(q, float("nan"))
    dev = dict(device="cuda")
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
    k2.attn_kernel[(plan.grid,)](
        scratch,
        torch.full((1,), step, dtype=torch.int32, **dev),
        operands,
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
    return out


def _measure(rows, context, real_heads, with_global, seed, plan=None, scratch=None):
    global_width = GLOBAL_WIDTH if with_global else 0
    if plan is None:
        plan = k2.attn_plan(
            rows, HEADS, SWA_WIDTH, global_width, real_heads, fused=True
        )
        scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    inputs = _inputs(rows, context, real_heads, with_global, seed)
    regular = _reference(*inputs)[:, :real_heads]
    ref, env = reference_fp64(*inputs, real_heads)
    tol = bound(ref, env)
    stats = []
    for step in range(1, 4):  # the same scratch serves every launch (new tag)
        out = _launch_fused(plan, scratch, seed * 8 + step, *inputs, real_heads)
        live = out[:, :real_heads]
        assert not live.isnan().any(), (step, "unwritten live output")
        stats.append(
            {
                "fp64": errors(live, ref),
                "regular": errors(live, regular),
                "regular_vs_fp64": errors(regular, ref),
                "bits_equal_regular": torch.equal(live, regular),
                "over_fp64": int(((live.double() - ref).abs() > tol).sum()),
                "over_regular": int(
                    ((live.double() - regular.double()).abs() > tol).sum()
                ),
            }
        )
    return stats


def _check(*args, **kwargs):
    for step, s in enumerate(_measure(*args, **kwargs)):
        assert s["over_fp64"] == 0, (step, s)
        assert s["over_regular"] == 0, (step, s)


@pytest.mark.parametrize("real_heads", [16, 32])
@pytest.mark.parametrize("context", [37, 3000, 70000])
@pytest.mark.parametrize("rows", [1, 6, 12, 48])
def test_fused_attn_within_tolerance(rows, context, real_heads):
    """SWA window + global selection; 16 real heads (TP4, one live group)
    or 32 (TP2, two live groups: two head blocks a split)."""
    _check(rows, context, real_heads, True, 300 * rows + context % 97 + real_heads)


@pytest.mark.parametrize("rows", [1, 6, 48])
def test_fused_attn_swa_only_layer(rows):
    """A layer without a global segment (2 splits)."""
    _check(rows, 3000, 16, False, 7100 + rows)


def test_fused_attn_alternating_rows_share_scratch():
    """6- and 48-row fused launches alternate on one scratch (the arrival
    counts are tagged, so a stale count restarts)."""
    plans = {
        r: k2.attn_plan(r, HEADS, SWA_WIDTH, GLOBAL_WIDTH, 16, fused=True)
        for r in (6, 48)
    }
    pairs = max(plan.scratch_pairs for plan in plans.values())
    scratch = torch.zeros(pairs, dtype=torch.int64, device="cuda")
    for i in range(6):
        rows = 6 if i % 2 else 48
        _check(rows, 70000, 16, True, 9100 + i, plans[rows], scratch)


def test_fused_plan_grid():
    """6 / 12 rows at TP4: 60 / 120 split tasks (10 splits), no attn_combine,
    wo_a on the CTAs past the split's; the default plan is unchanged."""
    for rows, tasks in ((6, 60), (12, 120)):
        plan = k2.attn_wo_plan(
            rows,
            HEADS,
            SWA_WIDTH,
            GLOBAL_WIDTH,
            2,
            1024,
            live_heads=16,
            fused_attn=True,
        )
        names = [s.name for s in plan.stages]
        assert "attn_combine" not in names
        assert plan.stage("attn_split").tasks == tasks
        assert plan.stage("wo_a").base == tasks
        default = k2.attn_wo_plan(
            rows, HEADS, SWA_WIDTH, GLOBAL_WIDTH, 2, 1024, live_heads=16
        )
        assert "attn_combine" in [s.name for s in default.stages]
        assert "attn_count" not in dict(default.regions)


@pytest.mark.parametrize("context", [3000, 70000])
@pytest.mark.parametrize("rows", [1, 6, 12, 48])
def test_fused_attn_wo_chain(rows, context, monkeypatch):
    """The chained launch with the variant (``attn_wo_plan(fused_attn=True)``):
    the attention output within tolerance of the FP64 reference, ``wo_a``'s
    codes / scales and ``wo_b``'s output equal to the regular ``wo_a`` /
    ``wo_b`` of that attention output (``wo_a`` polls the flags the merging
    task raises)."""
    import test_deepseek_v41_k2_gfx950 as k2t

    monkeypatch.setattr(
        k2,
        "attn_wo_constants",
        functools.partial(k2.attn_wo_constants, fused_attn=True),
    )
    plan = k2.attn_wo_plan(
        rows,
        HEADS,
        SWA_WIDTH,
        GLOBAL_WIDTH,
        k2t.GROUPS,
        k2t.K,
        live_heads=k2t.REAL_HEADS,
        fused_attn=True,
    )
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    seed = 500 + rows + context % 89
    inputs = _inputs(rows, context, k2t.REAL_HEADS, True, seed)
    weights = k2t._weights(seed + 1)
    ref, env = reference_fp64(*inputs, k2t.REAL_HEADS)
    for step in range(1, 4):
        out, codes, scales, out_b = k2t._launch(
            plan, scratch, seed * 8 + step, inputs, weights
        )
        live = out[:, : k2t.REAL_HEADS]
        assert int(((live.double() - ref).abs() > bound(ref, env)).sum()) == 0, step
        x = out.view(rows, HEADS // 8, k2t.wo.WOA_K)[:, : k2t.GROUPS]
        ref_codes, ref_scales = k2t._woa_regular(x, weights[0])
        ref_b = k2t._gemm(ref_codes, ref_scales, weights[1], weights[2])
        assert torch.equal(codes, ref_codes.view(torch.uint8)), step
        assert torch.equal(scales, ref_scales), step
        assert torch.equal(out_b, ref_b), step


if __name__ == "__main__" and "--errors" in sys.argv:
    # Max abs / relative errors of the variant per shape (TP4, 16 heads).
    for rows in (1, 6, 12, 48):
        for context in (3000, 70000):
            s = _measure(rows, context, 16, True, 300 * rows + context % 97 + 16)
            print(json.dumps({"rows": rows, "context": context, "launches": s}))
