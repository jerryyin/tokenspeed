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

"""DeepSeek V4.1 monokernel K2 selected attention (``deepseek_v41/attn.py``:
``attn_split`` + ``attn_combine``, launched by ``k2.attn_kernel``) against
TokenSpeed's own ``selected_attention_rope`` (the op the model's decode
calls; on gfx950 ``selected.py``'s main kernel and its split reduce, inverse
RoPE in the epilogue), bit for bit (``torch.equal`` on every output element,
padded heads included).

Inputs are decode-shaped: a 128-slot SWA window and a 512-slot global
selection a row, the records written by TokenSpeed's ``cache_scatter``
(E4M3 / UE8M0 528 B SWA, E2M1 / E4M3 288 B global). The selected-attention
kernel sees a request's context only through its lengths and slots, so a
context of ``n`` tokens is modelled as ``min(n, 128)`` window rows and
``min(n // 4, 512)`` global rows drawn from a pool of ``max(n // 4, 1024)``
compressed rows (``n = 70000``: 512 of 17500, the selection path), with a
few null (-1) and out-of-pool slots."""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.attention import dsv41  # noqa: E402
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (  # noqa: E402
    attn,
    k2,
)

HEADS = 64  # rope_pad_query's padded query heads
SWA_WIDTH = 128
GLOBAL_WIDTH = 512
POSITIONS = 4096  # rows of the inverse RoPE table
SCALE = 512**-0.5


def _arena(rows: torch.Tensor, fmt: str, page_pad: int) -> torch.Tensor:
    """A page-planar cache field (arena-style padded page stride) holding
    ``rows`` at slots 0.., written by ``cache_scatter``."""
    width = {"swa": 528, "global": 288}[fmt]
    pages = (rows.shape[0] + 63) // 64
    stride = 64 * width + page_pad
    raw = torch.zeros(pages * stride, dtype=torch.uint8, device="cuda")
    cache = raw.as_strided((pages, 64, width), (stride, width, 1))
    slots = torch.arange(rows.shape[0], device="cuda")
    dsv41.cache_scatter(rows, cache, slots, fmt)
    return cache


def _inputs(rows: int, context: int, real_heads: int, with_global: bool, seed: int):
    g = torch.Generator().manual_seed(seed)
    q = torch.zeros(rows, HEADS, 512, dtype=torch.bfloat16)
    q[:, :real_heads] = torch.randn(rows, real_heads, 512, generator=g)
    sink = torch.full((HEADS,), -torch.inf)
    sink[:real_heads] = torch.linspace(-3, 3, real_heads)
    # SWA: each row's window in its own 128 slots of a shared pool.
    swa_pool = rows * SWA_WIDTH
    swa = _arena(torch.randn(swa_pool, 512, generator=g).bfloat16().cuda(), "swa", 512)
    swa_slots = torch.stack(
        [r * SWA_WIDTH + torch.randperm(SWA_WIDTH, generator=g) for r in range(rows)]
    )
    swa_lens = torch.full((rows,), min(context, SWA_WIDTH))
    swa_slots[0, 3] = -1  # a null slot inside the prefix
    if rows > 1:
        swa_lens[1] = min(context, 5)  # a shorter row
    segments = [swa, swa_slots.int().cuda(), swa_lens.int().cuda()]
    if with_global:
        pool = max(context // 4, 1024)
        glob = _arena(
            torch.randn(pool, 512, generator=g).bfloat16().cuda(), "global", 256
        )
        global_slots = torch.stack(
            [torch.randperm(pool, generator=g)[:GLOBAL_WIDTH] for _ in range(rows)]
        )
        global_lens = torch.full((rows,), min(context // 4, GLOBAL_WIDTH))
        global_slots[0, 1] = -1  # null
        global_slots[-1, 2] = glob.shape[0] * 64 + 7  # past the pool
        segments += [glob, global_slots.int().cuda(), global_lens.int().cuda()]
    else:
        segments += [None, None, None]
    positions = torch.randint(0, POSITIONS, (rows,), generator=g)
    if rows > 1:
        positions[0] = -1  # a padding row, rotated as position 0
    angles = torch.rand(POSITIONS, 32, generator=g, dtype=torch.float64) * 6.3
    cos_sin = torch.cat((angles.cos(), -angles.sin()), dim=1).float()
    return q.cuda(), sink.cuda(), segments, positions.cuda(), cos_sin.cuda()


def _reference(q, sink, segments, positions, cos_sin):
    swa, swa_slots, swa_lens, glob, global_slots, global_lens = segments
    return dsv41.selected_attention_rope(
        q,
        swa,
        swa_slots,
        swa_lens,
        glob,
        global_slots,
        global_lens,
        sink,
        SCALE,
        None,
        positions,
        cos_sin,
    )


def _launch(plan, scratch, step, q, sink, segments, positions, cos_sin):
    rows = q.shape[0]
    swa, swa_slots, swa_lens, glob, global_slots, global_lens = segments
    with_global = glob is not None
    global_width = GLOBAL_WIDTH if with_global else 0
    constants = k2.attn_constants(rows, HEADS, SWA_WIDTH, global_width)
    splits, head_blocks = constants["SPLITS"], constants["HEAD_BLOCKS"]
    out = torch.full_like(q, float("nan"))  # every element must be written
    dev = dict(device="cuda")
    part = {
        "stats": torch.empty(rows, splits, HEADS, 2, **dev),
        "acc": torch.empty(rows, splits, HEADS, 512, **dev),
        "row_sum": torch.empty(rows, splits, 512, **dev),
        "count": torch.empty(rows, splits, dtype=torch.int32, **dev),
        "active": torch.empty(rows, head_blocks, dtype=torch.int32, **dev),
    }
    # The regular launcher's stand-ins for an absent global segment.
    if not with_global:
        glob, global_slots, global_lens = swa, swa_slots, swa_lens
    operands = (
        *(q, swa, swa_slots, swa_lens, glob, global_slots, global_lens, sink, out),
        *(part["stats"], part["acc"], part["row_sum"], part["count"]),
        *(part["active"], positions, cos_sin),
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


def _check(rows, context, real_heads, with_global, seed, plan=None, scratch=None):
    global_width = GLOBAL_WIDTH if with_global else 0
    if plan is None:
        plan = k2.attn_plan(rows, HEADS, SWA_WIDTH, global_width)
        scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    inputs = _inputs(rows, context, real_heads, with_global, seed)
    ref = _reference(*inputs)
    for step in range(1, 4):  # the same scratch serves every launch (new tag)
        out = _launch(plan, scratch, seed * 8 + step, *inputs)
        assert torch.equal(out, ref), (step, (out != ref).sum().item())


@pytest.mark.parametrize("real_heads", [16, 64])
@pytest.mark.parametrize("context", [37, 3000, 70000])
@pytest.mark.parametrize("rows", [1, 6, 8, 48])
def test_attn_equals_selected_attention(rows, context, real_heads):
    """SWA window + global selection: 10 splits at 1-8 rows, 5 at 48; 16
    real heads (TP4: three zero-query head groups take the row-sum path) or
    64 (every group computes)."""
    _check(rows, context, real_heads, True, 100 * rows + context % 97 + real_heads)


@pytest.mark.parametrize("rows", [1, 6, 8, 48])
def test_attn_swa_only_layer(rows):
    """A layer without a global segment (2 splits)."""
    _check(rows, 3000, 16, False, 7000 + rows)


def test_attn_alternating_rows_share_scratch():
    """6- and 48-row launches (10 and 5 splits) alternate on one scratch."""
    plans = {r: k2.attn_plan(r, HEADS, SWA_WIDTH, GLOBAL_WIDTH) for r in (6, 48)}
    pairs = max(plan.scratch_pairs for plan in plans.values())
    scratch = torch.zeros(pairs, dtype=torch.int64, device="cuda")
    for i in range(6):
        rows = 6 if i % 2 else 48
        _check(rows, 70000, 16, True, 9000 + i, plans[rows], scratch)
