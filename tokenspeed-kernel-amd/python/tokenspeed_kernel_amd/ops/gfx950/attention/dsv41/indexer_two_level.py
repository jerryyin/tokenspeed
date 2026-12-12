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

"""GFX950 DeepSeek V4.1 CSA2 two-level selection over walk32 block maxima.

``gluon_dsv41_index_two_level_gfx950``: one workgroup a row selects the row's
``topk`` best rows from the 8-row block maxima of the walk32 walk
(``indexer_walk32.py``), the design of amd_kernels'
``indexer_mxfp4_h32_d128_top512`` ``kernel_select`` (Apache-2.0):

1. the block maxima are bucketed into 2048 equal FP32 buckets between the
   row's extremes (a monotone map, so the buckets spread the values and the
   LDS histogram's atomics rarely collide); the buckets from the top until
   ``topk`` blocks are covered give a superset of the ``topk`` best blocks
   (at most ``SUPERSET`` blocks; otherwise an exact radix select of
   ``topk``). A row's ``topk`` best rows (logit descending, position
   ascending) lie in its ``topk`` best blocks (maximum descending, block
   ascending): a block outside them has its best row below ``topk`` others;
2. the candidate source also selects its candidate blocks exactly: the
   newest visible block (forced in when finite) and the best others, ties to
   the lower block, as ``launch_gluon_dsv41_index_block_select_gfx950``;
3. every row of the kept blocks is scored again with the walk's arithmetic
   (``walk32_logits``: the same MFMA layout and head sum, so a row scores the
   same bits as in the walk's maxima) into LDS;
4. the ``topk`` best of those logits are selected exactly (bucket, then an
   11 + 11 + 10-bit radix select inside the boundary bucket; ties to the
   lower position) and written as row ids, ascending, -1 padded.

Rows of any width are handled: a row of at most ``E * 64 * NUM_WARPS``
blocks is read once into registers, a longer one is streamed in chunks of
that size by every pass (L2-resident after the walk).

``gluon_dsv41_index_token_select_gfx950``: the consumer layers' selection
from candidate logits (``dsv41_index_cand32_gfx950``), one smaller
workgroup a row with the same bucket + radix select (amd_kernels'
``kernel_tokens`` role).
"""

from __future__ import annotations

import os

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, tl, triton
from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import indexer_route
from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer_route import (
    two_level_short_keys,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer import (
    _select_order_key,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer_walk32 import (
    _HEADS,
    _PACKED,
    _PAGE,
    _SCALES,
    _row_order_rank,
    _walk32_query,
    walk32_fp_fusion,
    walk32_logits,
)

__all__ = [
    "two_level_short_keys",
    "walk_writes_order",
    "dsv41_index_token_select_capacity",
    "dsv41_index_token_select_gfx950",
    "dsv41_index_two_level_select_gfx950",
    "gluon_dsv41_index_row_order_gfx950",
    "gluon_dsv41_index_token_select_gfx950",
    "gluon_dsv41_index_two_level_gfx950",
]

_BINS = 2048  # buckets and radix digits (11 bits)
_WARPS = 16
_BLOCK_E = 8  # block maxima a thread holds: 8 x 64 x 16 = 8192 blocks resident
_KB = 1024  # most blocks rescored (LDS scores: 8 x _KB FP32)
_SUPERSET = 768  # most blocks of a bucketed superset before an exact block select
_TILES = 2  # 32-key MFMA tiles a wave rescores per step (the next step's in flight)
_ORDER_ROWS = 8192  # most rows ordered longest first (O(rows) a row)
_ORDER_BLOCK = 16  # rows a row-order workgroup ranks (4 a lane in each of its waves)
_ORDER_WARPS = 4
_TOKEN_WARPS = 16
# Rows of at most indexer_route.two_level_short_keys() visible keys select
# from the walk's token logits (TOKENSPEED_DSV41_TWO_LEVEL_SHORT).
# Most keys of a short row: two of the select's 8 * _KB-key chunks.
_SHORT_MAX = 16 * _KB
assert indexer_route.SHORT_MAX == _SHORT_MAX and indexer_route.SOURCE_SHORT_MAX == 8 * _KB
_TOKEN_E = 16  # a consumer row's 16384 candidate logits, 16 a thread


# ------------------------------------------------------------ select pieces


@gluon.constexpr_function
def _tl_layouts(NUM_WARPS: gl.constexpr, N: gl.constexpr):
    """walk32's MFMA layouts (32x32x64, heads in M, warps along the keys)
    for a tile of N keys: N / (32 NUM_WARPS) MFMA tiles a wave."""
    mfma = gl.amd.cdna4.AMDMFMALayout(
        version=4,
        instr_shape=[32, 32, 64],
        transposed=False,
        warps_per_cta=[1, NUM_WARPS],
    )
    dot_a = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=16)
    dot_b = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=16)
    a_scale = gl.amd.cdna4.get_mfma_scale_layout(dot_a, [_HEADS, _SCALES])
    b_scale = gl.amd.cdna4.get_mfma_scale_layout(dot_b, [N, _SCALES])
    return mfma, dot_a, dot_b, a_scale, b_scale


@gluon.jit
def _tl_maxmin(a, b, c, d):
    return gl.maximum(a, c), gl.minimum(b, d)


@gluon.jit
def _tl_find_combine(a0, b0, c0, a1, b1, c1):
    return a0 + a1, gl.minimum(b0, b1), gl.maximum(c0, c1)


@gluon.jit
def _tl_bucket(v, vmin, inv, BINS: gl.constexpr):
    """Bucket of live values: monotone non-decreasing in ``v``."""
    x = (v - vmin) * inv
    # Callers pass vmin for dead values; NaN (an infinite span) buckets at 0.
    b = gl.where(x == x, x, 0.0).to(gl.int32)
    return gl.minimum(gl.maximum(b, 0), BINS - 1)


@gluon.jit
def _tl_raw(row, c0, width, lane, v0, RESIDENT: gl.constexpr):
    """Columns ``c0 + lane`` of the row as loaded (``v0`` when resident):
    whole 4-column groups are loaded (vector loads; a row's buffer ends on
    a multiple of 4 columns), ``_tl_take`` masks the columns past ``width``."""
    if RESIDENT:
        v = v0
    else:
        group = c0 + (lane // 4) * 4
        v = gl.load(row + c0 + lane, mask=group < width, other=-float("inf"))
    return v


@gluon.jit
def _tl_take(v, c0, width, lane):
    """A chunk's columns and values, -inf past ``width``; NaN counts as -inf
    (never selected)."""
    col = c0 + lane
    v = gl.where((col < width) & (v == v), v, -float("inf"))
    return v, col


@gluon.jit
def _tl_chunk(row, c0, width, lane, v0, RESIDENT: gl.constexpr):
    """Columns ``c0 + lane`` of the row: ``v0`` when the row is resident,
    else loaded (-inf past ``width``); NaN counts as -inf (never selected)."""
    col = c0 + lane
    if RESIDENT:
        v = v0
    else:
        v = gl.load(row + col, mask=col < width, other=-float("inf"))
    v = gl.where((col < width) & (v == v), v, -float("inf"))
    return v, col


@gluon.jit
def _tl_clear(hist_smem, LBIN: gl.constexpr, BINS: gl.constexpr):
    # Earlier readers finish before the clear, which lands before any add.
    gl.barrier()
    hist_smem.store(gl.zeros([BINS], gl.int32, layout=LBIN))
    gl.barrier()


@gluon.jit
def _tl_digit(hist_smem, need, d, LBIN: gl.constexpr):
    """The largest bin d* with at least ``need`` counts at or above it, and
    the count above it."""
    hist = hist_smem.load(LBIN)
    at_or_above = gl.cumsum(hist, 0, reverse=True)
    pick = gl.maximum(gl.sum((at_or_above >= need).to(gl.int32), 0) - 1, 0)
    higher = gl.sum(gl.where(d > pick, hist, 0), 0)
    return pick, higher


@gluon.jit
def _tl_hist(
    row,
    width,
    v0,
    hist_smem,
    L: gl.constexpr,
    LBIN: gl.constexpr,
    CH: gl.constexpr,
    BINS: gl.constexpr,
    RESIDENT: gl.constexpr,
):
    """The row's extremes and its live values' bucket histogram in
    ``hist_smem``. Returns (lo, inv) of the bucket map."""
    lane = gl.arange(0, CH, layout=L)
    ones = gl.full([CH], 1, gl.int32, layout=L)
    hi = -float("inf")
    lo = float("inf")
    vn = _tl_raw(row, 0, width, lane, v0, RESIDENT)
    for c0 in range(0, width, CH):
        v, col = _tl_take(vn, c0, width, lane)
        # The next chunk's loads are in flight while this one is used.
        vn = _tl_raw(row, c0 + CH, width, lane, v0, RESIDENT)
        live = v > -float("inf")
        h, l = gl.reduce((v, gl.where(live, v, float("inf"))), 0, _tl_maxmin)
        hi = gl.maximum(hi, h)
        lo = gl.minimum(lo, l)
    # No live value: lo = 0 keeps the dead values' buckets defined.
    lo = gl.where(hi >= lo, lo, 0.0)
    span = hi - lo
    inv = gl.where(span > 0.0, (BINS - 1) * 0.999999 / span, 0.0)
    _tl_clear(hist_smem, LBIN, BINS)
    vn = _tl_raw(row, 0, width, lane, v0, RESIDENT)
    for c0 in range(0, width, CH):
        v, col = _tl_take(vn, c0, width, lane)
        # The next chunk's loads are in flight while this one is used.
        vn = _tl_raw(row, c0 + CH, width, lane, v0, RESIDENT)
        live = v > -float("inf")
        b = _tl_bucket(gl.where(live, v, lo), lo, inv, BINS)
        hist_smem.atomic_scatter_add(ones, b, axis=0, mask=live)
    gl.barrier()
    return lo, inv


@gluon.jit
def _tl_find(hist_smem, take, d, LBIN: gl.constexpr):
    """The bucket bs holding the ``take``-th best counted value, the count
    above it, in it, and ``take`` clipped to the count."""
    hist = hist_smem.load(LBIN)
    at_or_above = gl.cumsum(hist, 0, reverse=True)
    total = gl.max(at_or_above, 0)
    rem = gl.minimum(take, total)
    # at_or_above is non-increasing: bs is the last bin with at least rem at
    # or above it, cab the count above bs, at_or_above[bs] - cab in bs.
    ge = at_or_above >= rem
    n_ge, at_bs, cab = gl.reduce(
        (ge.to(gl.int32), gl.where(ge, at_or_above, 2147483647), gl.where(ge, 0, at_or_above)),
        0,
        _tl_find_combine,
    )
    bs = gl.maximum(n_ge - 1, 0)
    # rem = 0: every bin qualifies; bs is the last, nothing above it.
    mc = gl.where(n_ge > 0, at_bs - cab, 0)
    return bs, cab, mc, rem


@gluon.jit
def _tl_resolve(
    row,
    width,
    v0,
    lo,
    inv,
    bs,
    need,
    mc,
    exclude,
    hist_smem,
    key_smem,
    L: gl.constexpr,
    LBIN: gl.constexpr,
    CH: gl.constexpr,
    BINS: gl.constexpr,
    CAPM: gl.constexpr,
    RESIDENT: gl.constexpr,
):
    """The ``need`` best of bucket ``bs`` (``mc`` live values, column
    ``exclude`` left out) as (T, ties): a bucket value is selected when its
    order key is above T, or equal to T and among the first ``ties`` such in
    column order. ``need`` = ``mc`` keeps the whole bucket (T = 0), 0 none.
    A bucket of at most CAPM values is collected into LDS and ranked there;
    a larger one takes an 11 + 11 + 10-bit MSD radix select over the row."""
    zero_u = (need - need).to(gl.uint32)
    threshold = zero_u
    ties = need
    if need == 0:
        threshold = ~zero_u
    elif need < mc:
        lane = gl.arange(0, CH, layout=L)
        ones = gl.full([CH], 1, gl.int32, layout=L)
        d = gl.arange(0, BINS, layout=LBIN)
        if mc <= CAPM:
            # Collect the bucket's keys in column order, rank them in LDS.
            gl.barrier()
            n_in = 0
            vn = _tl_raw(row, 0, width, lane, v0, RESIDENT)
            for c0 in range(0, width, CH):
                v, col = _tl_take(vn, c0, width, lane)
                # The next chunk's loads are in flight while this one is used.
                vn = _tl_raw(row, c0 + CH, width, lane, v0, RESIDENT)
                live = v > -float("inf")
                vv = gl.where(live, v, lo)
                m = live & (_tl_bucket(vv, lo, inv, BINS) == bs) & (col != exclude)
                h = m.to(gl.int32)
                slot = n_in + gl.cumsum(h, 0) - h
                key_smem.scatter(
                    _select_order_key(vv),
                    gl.where(m, slot, CAPM + lane % 64),
                    axis=0,
                )
                n_in += gl.sum(h, 0)
            gl.barrier()
            LT: gl.constexpr = gl.BlockedLayout([1, 16], [64, 1], [gl.num_warps(), 1], [1, 0])
            LR: gl.constexpr = gl.SliceLayout(1, LT)
            LC: gl.constexpr = gl.SliceLayout(0, LT)
            SL: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
            i = gl.arange(0, CAPM, layout=LR)
            mine = key_smem.slice(0, CAPM).load(LR)
            rank = gl.zeros([CAPM], gl.int32, layout=LR)
            chunks = key_smem.reinterpret(shape=[2 * CAPM // 16, 16], layout=SL)
            jj = gl.arange(0, 16, layout=LC)
            for j in range(0, gl.cdiv(mc, 16)):
                other = chunks.index(j).load(LC)
                jcol = j * 16 + jj
                better = (gl.expand_dims(other, 0) > gl.expand_dims(mine, 1)) | (
                    (gl.expand_dims(other, 0) == gl.expand_dims(mine, 1))
                    & (gl.expand_dims(jcol, 0) < gl.expand_dims(i, 1))
                )
                better = better & (gl.expand_dims(jcol, 0) < mc)
                rank += gl.sum(better.to(gl.int32), axis=1)
            mine = gl.where(i < mc, mine, zero_u)
            threshold = gl.max(gl.where((i < mc) & (rank == need - 1), mine, zero_u), 0)
            ties = need - gl.sum(((i < mc) & (mine > threshold)).to(gl.int32), 0)
        else:
            _tl_clear(hist_smem, LBIN, BINS)
            vn = _tl_raw(row, 0, width, lane, v0, RESIDENT)
            for c0 in range(0, width, CH):
                v, col = _tl_take(vn, c0, width, lane)
                # The next chunk's loads are in flight while this one is used.
                vn = _tl_raw(row, c0 + CH, width, lane, v0, RESIDENT)
                live = v > -float("inf")
                vv = gl.where(live, v, lo)
                m = live & (_tl_bucket(vv, lo, inv, BINS) == bs) & (col != exclude)
                key = _select_order_key(vv)
                hist_smem.atomic_scatter_add(
                    ones, (key >> 21).to(gl.int32), axis=0, mask=m
                )
            gl.barrier()
            pick, higher = _tl_digit(hist_smem, ties, d, LBIN)
            prefix = pick.to(gl.uint32)
            ties = ties - higher
            _tl_clear(hist_smem, LBIN, BINS)
            vn = _tl_raw(row, 0, width, lane, v0, RESIDENT)
            for c0 in range(0, width, CH):
                v, col = _tl_take(vn, c0, width, lane)
                # The next chunk's loads are in flight while this one is used.
                vn = _tl_raw(row, c0 + CH, width, lane, v0, RESIDENT)
                live = v > -float("inf")
                vv = gl.where(live, v, lo)
                key = _select_order_key(vv)
                m = live & (_tl_bucket(vv, lo, inv, BINS) == bs) & (col != exclude)
                m = m & ((key >> 21) == prefix)
                hist_smem.atomic_scatter_add(
                    ones, ((key >> 10) & 2047).to(gl.int32), axis=0, mask=m
                )
            gl.barrier()
            pick, higher = _tl_digit(hist_smem, ties, d, LBIN)
            prefix = (prefix << 11) | pick.to(gl.uint32)
            ties = ties - higher
            _tl_clear(hist_smem, LBIN, BINS)
            vn = _tl_raw(row, 0, width, lane, v0, RESIDENT)
            for c0 in range(0, width, CH):
                v, col = _tl_take(vn, c0, width, lane)
                # The next chunk's loads are in flight while this one is used.
                vn = _tl_raw(row, c0 + CH, width, lane, v0, RESIDENT)
                live = v > -float("inf")
                vv = gl.where(live, v, lo)
                key = _select_order_key(vv)
                m = live & (_tl_bucket(vv, lo, inv, BINS) == bs) & (col != exclude)
                m = m & ((key >> 10) == prefix)
                hist_smem.atomic_scatter_add(
                    ones, (key & 1023).to(gl.int32), axis=0, mask=m
                )
            gl.barrier()
            pick, higher = _tl_digit(hist_smem, ties, d, LBIN)
            threshold = (prefix << 10) | pick.to(gl.uint32)
            ties = ties - higher
    return threshold, ties


@gluon.jit
def _tl_pick(v, col, lo, inv, bs, threshold, need, exclude, n_above, n_ties, BINS: gl.constexpr):
    """Which of a chunk's values are selected and their output slots (column
    order), and the running counts after the chunk."""
    live = (v > -float("inf")) & (col != exclude)
    vv = gl.where(live, v, lo)
    b = _tl_bucket(vv, lo, inv, BINS)
    key = _select_order_key(vv)
    is_above = live & ((b > bs) | ((b == bs) & (key > threshold)))
    is_tie = live & (b == bs) & (key == threshold)
    # Low 16 bits count keys above, high 16 bits ties (a chunk < 2**16).
    packed = is_above.to(gl.int32) | (is_tie.to(gl.int32) << 16)
    before = gl.cumsum(packed, 0) - packed
    ties_before = n_ties + (before >> 16)
    take_it = is_above | (is_tie & (ties_before < need))
    slot = n_above + (before & 0xFFFF) + gl.minimum(ties_before, need)
    total = gl.sum(packed, 0)
    return take_it, slot, n_above + (total & 0xFFFF), n_ties + (total >> 16)


@gluon.jit
def _tl_select(
    row,
    width,
    take,
    v0,
    hist_smem,
    key_smem,
    L: gl.constexpr,
    LBIN: gl.constexpr,
    CH: gl.constexpr,
    BINS: gl.constexpr,
    CAPM: gl.constexpr,
    RESIDENT: gl.constexpr,
):
    """Exact selection of the ``take`` best live values of the row: (lo,
    inv, bs, T, ties, count) for ``_tl_pick``."""
    lo, inv = _tl_hist(row, width, v0, hist_smem, L, LBIN, CH, BINS, RESIDENT)
    d = gl.arange(0, BINS, layout=LBIN)
    bs, cab, mc, rem = _tl_find(hist_smem, take, d, LBIN)
    threshold, ties = _tl_resolve(
        row, width, v0, lo, inv, bs, rem - cab, mc, -1, hist_smem, key_smem,
        L, LBIN, CH, BINS, CAPM, RESIDENT,
    )
    return lo, inv, bs, threshold, ties, rem


# ------------------------------------------------------------ fused select


@gluon.jit
def _tl_blocks_stage(
    bm,
    nb,
    topk,
    co,
    cand_topk,
    hist_smem,
    key_smem,
    blk_smem,
    EMIT_CANDIDATES: gl.constexpr,
    L: gl.constexpr,
    LBIN: gl.constexpr,
    CH: gl.constexpr,
    BINS: gl.constexpr,
    KB: gl.constexpr,
    SUPERSET: gl.constexpr,
    CAPM: gl.constexpr,
    RESIDENT: gl.constexpr,
):
    """From the row's ``nb`` block maxima ``bm``: the blocks to rescore (a
    bucketed superset of the ``topk`` best, at most SUPERSET, else exactly
    ``topk``) ascending into ``blk_smem``; with EMIT_CANDIDATES the
    candidate blocks (the newest, block nb - 1, when finite, then the
    ``cand_topk`` - 1 best others, ties to the lower block) ascending at
    ``co``. One histogram serves both. Returns (kept, candidates written
    before the newest, whether the newest is pinned)."""
    lane = gl.arange(0, CH, layout=L)
    if RESIDENT:
        v0 = gl.load(bm + lane, mask=(lane // 4) * 4 < nb, other=-float("inf"))
    else:
        v0 = gl.full([CH], -float("inf"), gl.float32, layout=L)
    lo, inv = _tl_hist(bm, nb, v0, hist_smem, L, LBIN, CH, BINS, RESIDENT)
    d = gl.arange(0, BINS, layout=LBIN)
    bs, cab, mc, rem = _tl_find(hist_smem, topk, d, LBIN)
    need = rem - cab
    whole = (need == mc) | (cab + mc <= SUPERSET)
    nsel = gl.where(whole, cab + mc, rem)
    need = gl.where(whole, mc, need)
    newest = nb - 1
    pin = nb < 0
    bs2 = bs
    need2 = need
    if EMIT_CANDIDATES:
        last = gl.load(bm + gl.maximum(newest, 0), mask=nb > 0, other=-float("inf"))
        pin = (nb > 0) & (last > -float("inf")) & (cand_topk > 0)
        # The candidates' histogram: the row's without the newest block.
        gl.barrier()
        hist_smem.atomic_scatter_add(
            gl.full([CH], -1, gl.int32, layout=L),
            gl.full([CH], 0, gl.int32, layout=L) + _tl_bucket(gl.where(pin, last, lo), lo, inv, BINS),
            axis=0,
            mask=(lane == 0) & pin,
        )
        gl.barrier()
        bs2, cab2, mc2, rem2 = _tl_find(
            hist_smem, gl.maximum(cand_topk - pin.to(gl.int32), 0), d, LBIN
        )
        need2 = rem2 - cab2
        t2, ties2 = _tl_resolve(
            bm, nb, v0, lo, inv, bs2, need2, mc2, newest, hist_smem, key_smem,
            L, LBIN, CH, BINS, CAPM, RESIDENT,
        )
    threshold, ties = _tl_resolve(
        bm, nb, v0, lo, inv, bs, need, mc, -1, hist_smem, key_smem,
        L, LBIN, CH, BINS, CAPM, RESIDENT,
    )
    n_above = 0
    n_ties = 0
    c_above = 0
    c_ties = 0
    vn = _tl_raw(bm, 0, nb, lane, v0, RESIDENT)
    for c0 in range(0, nb, CH):
        v, col = _tl_take(vn, c0, nb, lane)
        # The next chunk's loads are in flight while this one is used.
        vn = _tl_raw(bm, c0 + CH, nb, lane, v0, RESIDENT)
        take_it, slot, n_above, n_ties = _tl_pick(
            v, col, lo, inv, bs, threshold, ties, -1, n_above, n_ties, BINS
        )
        blk_smem.scatter(
            gl.where(take_it, col, 0),
            gl.where(take_it, slot, KB + lane % 64),
            axis=0,
        )
        if EMIT_CANDIDATES:
            take2, slot2, c_above, c_ties = _tl_pick(
                v, col, lo, inv, bs2, t2, ties2, newest, c_above, c_ties, BINS
            )
            gl.store(co + slot2, col, mask=take2)
    ncand = c_above * 0
    if EMIT_CANDIDATES:
        ncand = c_above + gl.minimum(c_ties, ties2)
    return nsel, ncand, pin


@gluon.jit
def _tl_tile_rows(
    blk_smem,
    pg_smem,
    e,
    nsel,
    vis,
    num_pages,
    KB: gl.constexpr,
):
    """Page, row in page and liveness of kept-block rows ``e`` (row e % 8 of
    the (e // 8)-th kept block); a row is live when visible and its
    page-table entry is a page of the cache, as in the walk."""
    slot = gl.minimum(e // 8, KB - 1)
    block = blk_smem.gather(slot, axis=0)
    page = pg_smem.gather(slot, axis=0)
    logical = block * 8 + e % 8
    live = (e // 8 < nsel) & (logical < vis) & (page >= 0) & (page < num_pages)
    return gl.where(live, page, 0).to(gl.int64), logical % _PAGE, live


@gluon.jit
def _tl_tile_keys(
    cache,
    blk_smem,
    pg_smem,
    t0,
    nsel,
    vis,
    num_pages,
    page_stride_bytes,
    TILE: gl.constexpr,
    KB: gl.constexpr,
    dot_b_layout: gl.constexpr,
    b_scale_layout: gl.constexpr,
):
    """Codes [64, TILE] and scales [TILE, 4] of kept rows t0 .. t0 + TILE."""
    eb = t0 + gl.arange(0, TILE, layout=gl.SliceLayout(0, dot_b_layout))
    page, slot, live = _tl_tile_rows(blk_smem, pg_smem, eb, nsel, vis, num_pages, KB)
    dims = gl.arange(0, _PACKED, layout=gl.SliceLayout(1, dot_b_layout))[:, None]
    codes = gl.load(
        cache + (page * page_stride_bytes + slot * _PACKED)[None, :] + dims,
        mask=live[None, :],
        other=0,
    )
    es = t0 + gl.arange(0, TILE, layout=gl.SliceLayout(1, b_scale_layout))
    page_s, slot_s, live_s = _tl_tile_rows(blk_smem, pg_smem, es, nsel, vis, num_pages, KB)
    groups = gl.arange(0, _SCALES, layout=gl.SliceLayout(0, b_scale_layout))[None, :]
    scales = gl.load(
        cache
        + (page_s * page_stride_bytes + _PAGE * _PACKED + slot_s * _SCALES)[:, None]
        + groups,
        mask=live_s[:, None],
        other=127,
    )
    return codes, scales


@gluon.jit
def _tl_short_row(
    trow,
    vis,
    topk,
    ro,
    co,
    cand_topk,
    cand_width,
    hist_smem,
    key_smem,
    EMIT_CANDIDATES: gl.constexpr,
    LT: gl.constexpr,
    LBIN: gl.constexpr,
    LP: gl.constexpr,
    TCH: gl.constexpr,
    BINS: gl.constexpr,
    CAPM: gl.constexpr,
):
    """A short row from the logits the walk wrote for it (``trow``: its
    visible keys' logits, -inf where masked, the bits its block maxima
    reduce): its ``topk`` best rows exactly (every live row when it has at
    most ``topk``), the row (at most TCH keys) held in registers; with
    EMIT_CANDIDATES its live blocks as the candidate blocks (the caller takes
    this path only when they all fit: the newest when finite, the others
    ascending). Returns (rows selected, candidates)."""
    lane = gl.arange(0, TCH, layout=LT)
    ncand = vis * 0
    v0 = gl.load(trow + lane, mask=lane < vis, other=-float("inf"))
    v, col = _tl_chunk(trow, 0, vis, lane, v0, True)
    if EMIT_CANDIDATES:
        # The walk's block maxima of these logits (NaN-propagating, as the
        # walk reduces them): a block is a candidate when its maximum is
        # finite or +inf, as in _tl_blocks_stage.
        TB: gl.constexpr = TCH // 8
        LB: gl.constexpr = gl.BlockedLayout(
            [TB // (64 * gl.num_warps())], [64], [gl.num_warps()], [0]
        )
        bmax = gl.convert_layout(
            gl.reduce(gl.reshape(v0, [TB, 8]), 1, _tl_max_nan), LB
        )
        bid = gl.arange(0, TB, layout=LB)
        nb = (vis + 7) // 8
        newest = nb - 1
        live_b = (bid < nb) & (bmax > -float("inf"))
        pin = (nb > 0) & (cand_topk > 0) & gl.max(
            ((bid == newest) & live_b).to(gl.int32), 0
        ).to(gl.int1)
        others = live_b & (bid != newest)
        hb = others.to(gl.int32)
        bslot = gl.cumsum(hb, 0) - hb
        n_oth = gl.sum(hb, 0)
        gl.store(co + bslot, bid, mask=others)
        gl.store(co + n_oth, newest, mask=pin)
        ncand = n_oth + pin.to(gl.int32)
        cl = gl.arange(0, 1024, layout=LP)
        for c0 in range(0, cand_width, 1024):
            idx = c0 + cl
            gl.store(co + idx, gl.full([1024], -1, gl.int32, layout=LP),
                     mask=(idx >= ncand) & (idx < cand_width))
    if vis <= topk:
        # Every live row is selected: no histogram.
        live = v > -float("inf")
        h = live.to(gl.int32)
        slot = gl.cumsum(h, 0) - h
        count = gl.sum(h, 0)
        gl.store(ro + slot, col, mask=live)
    else:
        lo, inv, bs, threshold, ties, count = _tl_select(
            trow, vis, topk, v0, hist_smem, key_smem, LT, LBIN, TCH, BINS,
            CAPM, True,
        )
        take_it, slot, _a, _t = _tl_pick(
            v, col, lo, inv, bs, threshold, ties, -1, 0, 0, BINS
        )
        gl.store(ro + slot, col, mask=take_it)
    return count, ncand


@gluon.jit
def _tl_short_row_wide(
    trow,
    vis,
    topk,
    ro,
    co,
    cand_topk,
    cand_width,
    hist_smem,
    key_smem,
    EMIT_CANDIDATES: gl.constexpr,
    LT: gl.constexpr,
    LT2: gl.constexpr,
    LBIN: gl.constexpr,
    LP: gl.constexpr,
    TCH: gl.constexpr,
    BINS: gl.constexpr,
    CAPM: gl.constexpr,
):
    """``_tl_short_row`` for rows of up to 2 TCH keys (dense rows only: the
    caller sends candidate-source rows of more than TCH keys to the block
    path): a row of more than TCH keys is held in LT2 (2 TE a thread)."""
    if vis > TCH:
        ncand = vis * 0
        # Up to 2 TCH keys, held in registers too (2 TE a thread).
        lane2 = gl.arange(0, 2 * TCH, layout=LT2)
        w0 = gl.load(trow + lane2, mask=lane2 < vis, other=-float("inf"))
        lo, inv, bs, threshold, ties, count = _tl_select(
            trow, vis, topk, w0, hist_smem, key_smem, LT2, LBIN, 2 * TCH, BINS,
            CAPM, True,
        )
        w, col2 = _tl_chunk(trow, 0, vis, lane2, w0, True)
        take2, slot2, _a2, _t2 = _tl_pick(
            w, col2, lo, inv, bs, threshold, ties, -1, 0, 0, BINS
        )
        gl.store(ro + slot2, col2, mask=take2)
    else:
        count, ncand = _tl_short_row(
            trow, vis, topk, ro, co, cand_topk, cand_width, hist_smem, key_smem,
            EMIT_CANDIDATES, LT, LBIN, LP, TCH, BINS, CAPM,
        )
    return count, ncand


@gluon.jit
def _tl_max_nan(a, b):
    return gl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@gluon.jit(
    do_not_specialize=(
        "rows",
        "table_stride",
        "out_stride",
        "cand_stride",
        "num_pages",
        "table_width",
        "topk",
        "cand_width",
        "cand_topk",
        "tok_stride",
    ),
)
def gluon_dsv41_index_two_level_gfx950(
    q,
    q_scales,
    weights,
    index_k_cache,
    visible,
    page_table,
    block_max,
    row_out,
    row_lens,
    cand_out,
    cand_lens,
    order,
    rows,
    table_stride,
    block_stride,
    out_stride,
    cand_stride,
    page_stride_bytes,
    num_pages,
    table_width,
    topk,
    cand_width,
    cand_topk,
    EMIT_CANDIDATES: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    E: gl.constexpr,
    KB: gl.constexpr,
    SUPERSET: gl.constexpr,
    TILES: gl.constexpr,
    tokens,
    tok_stride,
    SHORT: gl.constexpr,
):
    """Row ``program_id(0)``: its ``topk`` best rows (ascending, -1 padded)
    from its block maxima, and with EMIT_CANDIDATES its ``cand_topk``
    candidate blocks (ascending, -1 padded to ``cand_width``).

    SHORT > 0 (at most 16 KB): a row of at most SHORT visible keys (with
    EMIT_CANDIDATES, at most 8 KB keys and ``cand_topk`` blocks) selects
    from the logits the walk wrote for it (``tokens``, row stride
    ``tok_stride``) instead: no block stage, no rescoring
    (``_tl_short_row``)."""
    BINS: gl.constexpr = 2048
    CAPM: gl.constexpr = 1024
    CH: gl.constexpr = E * 64 * NUM_WARPS
    L: gl.constexpr = gl.BlockedLayout([E], [64], [NUM_WARPS], [0])
    TE: gl.constexpr = 8 * KB // (64 * NUM_WARPS)
    LT: gl.constexpr = gl.BlockedLayout([TE], [64], [NUM_WARPS], [0])
    LT2: gl.constexpr = gl.BlockedLayout([2 * TE], [64], [NUM_WARPS], [0])
    LBIN: gl.constexpr = gl.BlockedLayout(
        [BINS // (64 * NUM_WARPS)], [64], [NUM_WARPS], [0]
    )
    LK: gl.constexpr = gl.BlockedLayout([KB // (64 * NUM_WARPS)], [64], [NUM_WARPS], [0])
    LP: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    SL: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    # Longest rows first (``order``, gluon_dsv41_index_row_order_gfx950):
    # a long row's chain of passes starts in the first wave of workgroups.
    row = gl.load(order + gl.program_id(0))
    capacity = table_width * _PAGE
    vis = gl.minimum(gl.maximum(gl.load(visible + row), 0), capacity)
    nb = (vis + 7) // 8
    bm = block_max + row.to(gl.int64) * block_stride
    co = cand_out + row.to(gl.int64) * cand_stride
    hist_smem = gl.allocate_shared_memory(gl.int32, [BINS], SL)
    key_smem = gl.allocate_shared_memory(gl.uint32, [2 * CAPM], SL)
    blk_smem = gl.allocate_shared_memory(gl.int32, [2 * KB], SL)
    pg_smem = gl.allocate_shared_memory(gl.int32, [KB], SL)
    scores_smem = gl.allocate_shared_memory(gl.float32, [8 * KB], SL)

    if SHORT > 0:
        short = vis <= SHORT
        if EMIT_CANDIDATES:
            short = short & (vis <= 8 * KB) & (nb <= cand_topk)
        if short:
            ro = row_out + row.to(gl.int64) * out_stride
            trow = tokens + row.to(gl.int64) * tok_stride
            if SHORT > 8 * KB:
                count, ncand = _tl_short_row_wide(
                    trow, vis, topk, ro, co, cand_topk, cand_width, hist_smem,
                    key_smem, EMIT_CANDIDATES, LT, LT2, LBIN, LP, 8 * KB, BINS, CAPM,
                )
            else:
                count, ncand = _tl_short_row(
                    trow, vis, topk, ro, co, cand_topk, cand_width, hist_smem,
                    key_smem, EMIT_CANDIDATES, LT, LBIN, LP, 8 * KB, BINS, CAPM,
                )
            if EMIT_CANDIDATES:
                gl.store(cand_lens + row, ncand)
            pad = gl.arange(0, 1024, layout=LP)
            for c0 in range(0, topk, 1024):
                idx = c0 + pad
                gl.store(ro + idx, gl.full([1024], -1, gl.int32, layout=LP),
                         mask=(idx >= count) & (idx < topk))
            gl.store(row_lens + row, count)
        else:
            _tl_long_row(
                q, q_scales, weights, index_k_cache, page_table, row_out,
                row_lens, cand_lens, row, vis, nb, bm, co, table_stride,
                out_stride, page_stride_bytes, num_pages, table_width, topk,
                cand_width, cand_topk, hist_smem, key_smem, blk_smem, pg_smem,
                scores_smem, EMIT_CANDIDATES, NUM_WARPS, KB, SUPERSET, TILES,
                L, LT, LBIN, LK, LP, CH, BINS, CAPM,
            )
    else:
        _tl_long_row(
            q, q_scales, weights, index_k_cache, page_table, row_out,
            row_lens, cand_lens, row, vis, nb, bm, co, table_stride,
            out_stride, page_stride_bytes, num_pages, table_width, topk,
            cand_width, cand_topk, hist_smem, key_smem, blk_smem, pg_smem,
            scores_smem, EMIT_CANDIDATES, NUM_WARPS, KB, SUPERSET, TILES, L,
            LT, LBIN, LK, LP, CH, BINS, CAPM,
        )


@gluon.jit
def _tl_long_row(
    q,
    q_scales,
    weights,
    index_k_cache,
    page_table,
    row_out,
    row_lens,
    cand_lens,
    row,
    vis,
    nb,
    bm,
    co,
    table_stride,
    out_stride,
    page_stride_bytes,
    num_pages,
    table_width,
    topk,
    cand_width,
    cand_topk,
    hist_smem,
    key_smem,
    blk_smem,
    pg_smem,
    scores_smem,
    EMIT_CANDIDATES: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    KB: gl.constexpr,
    SUPERSET: gl.constexpr,
    TILES: gl.constexpr,
    L: gl.constexpr,
    LT: gl.constexpr,
    LBIN: gl.constexpr,
    LK: gl.constexpr,
    LP: gl.constexpr,
    CH: gl.constexpr,
    BINS: gl.constexpr,
    CAPM: gl.constexpr,
):
    """The fused select of one row from its block maxima (the steps below)."""
    # 1-2. the blocks to rescore and the candidate source's blocks.
    if nb <= CH:
        nsel, ncand, pin = _tl_blocks_stage(
            bm, nb, topk, co, cand_topk, hist_smem, key_smem, blk_smem,
            EMIT_CANDIDATES, L, LBIN, CH, BINS, KB, SUPERSET, CAPM, True,
        )
    else:
        nsel, ncand, pin = _tl_blocks_stage(
            bm, nb, topk, co, cand_topk, hist_smem, key_smem, blk_smem,
            EMIT_CANDIDATES, L, LBIN, CH, BINS, KB, SUPERSET, CAPM, False,
        )
    if EMIT_CANDIDATES:
        # The newest block is the row's last: appended, ids stay ascending.
        gl.store(co + ncand, nb - 1, mask=pin)
        ncand = ncand + pin.to(gl.int32)
        cl = gl.arange(0, 1024, layout=LP)
        for c0 in range(0, cand_width, 1024):
            idx = c0 + cl
            gl.store(co + idx, gl.full([1024], -1, gl.int32, layout=LP),
                     mask=(idx >= ncand) & (idx < cand_width))
        gl.store(cand_lens + row, ncand)

    # 3. rescore every row of the kept blocks with the walk's arithmetic:
    # each kept block's page first, then the rows a tile at a time with the
    # next tile's keys in flight.
    gl.barrier()
    table_row = page_table + row.to(gl.int64) * table_stride
    jk = gl.arange(0, KB, layout=LK)
    kept = blk_smem.slice(0, KB).load(LK)
    page_col = gl.minimum(gl.maximum(kept // 8, 0), table_width - 1)
    pg_smem.store(gl.load(table_row + page_col, mask=jk < nsel, other=-1))
    gl.barrier()
    TILE: gl.constexpr = 32 * NUM_WARPS * TILES
    layouts: gl.constexpr = _tl_layouts(NUM_WARPS, TILE)
    mfma_layout: gl.constexpr = layouts[0]
    dot_a_layout: gl.constexpr = layouts[1]
    dot_b_layout: gl.constexpr = layouts[2]
    a_scale_layout: gl.constexpr = layouts[3]
    b_scale_layout: gl.constexpr = layouts[4]
    query, query_scales, head_weights = _walk32_query(
        q, q_scales, weights, row, mfma_layout, dot_a_layout, a_scale_layout
    )
    ntok = nsel * 8
    codes, scales = _tl_tile_keys(
        index_k_cache, blk_smem, pg_smem, 0, nsel, vis, num_pages,
        page_stride_bytes, TILE, KB, dot_b_layout, b_scale_layout,
    )
    for t0 in range(0, ntok, TILE):
        next_codes, next_scales = _tl_tile_keys(
            index_k_cache, blk_smem, pg_smem, t0 + TILE, nsel, vis, num_pages,
            page_stride_bytes, TILE, KB, dot_b_layout, b_scale_layout,
        )
        logits = walk32_logits(
            codes, scales, query, query_scales, head_weights, mfma_layout
        )
        eo = t0 + gl.arange(0, TILE, layout=gl.SliceLayout(0, mfma_layout))
        _p, _s, live_o = _tl_tile_rows(blk_smem, pg_smem, eo, nsel, vis, num_pages, KB)
        scores_smem.scatter(gl.where(live_o, logits, -float("inf")), eo, axis=0)
        codes = next_codes
        scales = next_scales
    gl.barrier()

    # 4. the topk best rows, exactly, ascending.
    TCH: gl.constexpr = 8 * KB
    lane = gl.arange(0, TCH, layout=LT)
    v0 = scores_smem.load(LT)
    lo, inv, bs, threshold, ties, count = _tl_select(
        scores_smem, ntok, topk, v0, hist_smem, key_smem, LT, LBIN, TCH, BINS,
        CAPM, True,
    )
    v, col = _tl_chunk(scores_smem, 0, ntok, lane, v0, True)
    take_it, slot, _a, _t = _tl_pick(
        v, col, lo, inv, bs, threshold, ties, -1, 0, 0, BINS
    )
    block = blk_smem.gather(gl.minimum(col // 8, KB - 1), axis=0)
    ro = row_out + row.to(gl.int64) * out_stride
    gl.store(ro + slot, block * 8 + col % 8, mask=take_it)
    pad = gl.arange(0, 1024, layout=LP)
    for c0 in range(0, topk, 1024):
        idx = c0 + pad
        gl.store(ro + idx, gl.full([1024], -1, gl.int32, layout=LP),
                 mask=(idx >= count) & (idx < topk))
    gl.store(row_lens + row, count)


@gluon.jit(do_not_specialize=("rows", "capacity"))
def gluon_dsv41_index_row_order_gfx950(
    visible,
    order,
    rows,
    capacity,
    BLOCK: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """``order``: the rows by visible length descending (equal lengths by
    row); workgroup g ranks rows g BLOCK .. (``_row_order_rank``, which the
    walk's launch also runs when it writes the order itself)."""
    _row_order_rank(visible, order, rows, capacity, gl.program_id(0), BLOCK, NUM_WARPS)


def walk_writes_order(rows: int, shared_table: bool) -> bool:
    """Whether the decode walk's launch writes the select's row order (the
    longest-first order the select would launch the row-order kernel for):
    per-row tables of 2 .. _ORDER_ROWS rows with TOKENSPEED_TWO_LEVEL_LPT on
    and TOKENSPEED_TWO_LEVEL_WALK_ORDER not 0."""
    return (
        not shared_table
        and 1 < int(rows) <= _ORDER_ROWS
        and os.environ.get("TOKENSPEED_TWO_LEVEL_LPT", "1") == "1"
        and os.environ.get("TOKENSPEED_TWO_LEVEL_WALK_ORDER", "1") != "0"
    )


def dsv41_index_two_level_select_gfx950(
    values,
    scales,
    w,
    cache_2d,
    table,
    visible,
    block_max,
    row_out,
    row_lens,
    cand_out=None,
    cand_lens=None,
    candidate_topk=0,
    *,
    tokens=None,
    order=None,
    short_keys=0,
):
    """Select each row's ``row_out.shape[1]`` (<= 512) best rows, ascending
    and -1 padded, and their count into ``row_lens``, from the walk32 block
    maxima ``block_max`` (``dsv41_index_walk32_gfx950`` without pinning) of
    the packed queries; with ``cand_out`` also the candidate source's
    ``candidate_topk`` blocks (``launch_gluon_dsv41_index_block_select_gfx950``'s
    contract) and their count into ``cand_lens``.

    ``tokens`` [>= rows, >= min(short_keys, the table's keys)] FP32: the
    logits the walk wrote for rows of at most ``short_keys`` (<= _SHORT_MAX,
    a compile-time constant) visible keys (its ``tokens``); those rows select
    from them without the block stage or rescoring, the same rows (the same
    logits, the same exact select). ``order``: the row order the
    walk's launch wrote (its ``order``), instead of a launch here."""
    rows = values.shape[0]
    if not rows:
        return
    topk = int(row_out.shape[1])
    if not 1 <= topk <= 512:
        raise ValueError("the two-level select takes at most 512 rows a row")
    emit = cand_out is not None
    if emit:
        candidate_topk = min(int(candidate_topk), int(cand_out.shape[1]))
    capacity = int(table.shape[1]) * 64
    short = 0
    if tokens is not None:
        short = int(short_keys)
        if (
            tokens.dtype != torch.float32
            or tokens.stride(1) != 1
            or tokens.shape[0] < rows
            or not 0 < short <= _SHORT_MAX
            or tokens.shape[1] < min(short, capacity)
        ):
            raise ValueError(
                f"tokens must be FP32 [>= rows, >= min(short_keys, capacity)] with "
                f"0 < short_keys <= {_SHORT_MAX}, unit inner stride"
            )
    if order is not None:
        if order.dtype != torch.int32 or order.shape[0] != rows:
            raise ValueError("order must be int32 [rows]")
    elif rows > 1 and table.stride(0) == 0:
        # One request's consecutive rows (a prefill window): visible counts
        # grow with the row, so the last row first is longest first.
        order = torch.arange(rows - 1, -1, -1, dtype=torch.int32, device=values.device)
    elif rows > 1 and rows <= _ORDER_ROWS and os.environ.get(
        "TOKENSPEED_TWO_LEVEL_LPT", "1"
    ) == "1":
        order = torch.empty((rows,), dtype=torch.int32, device=values.device)
        gluon_dsv41_index_row_order_gfx950[(triton.cdiv(rows, _ORDER_BLOCK),)](
            visible,
            order,
            rows,
            capacity,
            BLOCK=_ORDER_BLOCK,
            NUM_WARPS=_ORDER_WARPS,
            num_warps=_ORDER_WARPS,
        )
    else:
        order = torch.arange(rows, dtype=torch.int32, device=values.device)
    # Tuning override (r2-idx-build screens it): waves a workgroup.
    warps = int(os.environ.get("TOKENSPEED_TWO_LEVEL_WARPS", _WARPS))
    gluon_dsv41_index_two_level_gfx950[(rows,)](
        values,
        scales.view(torch.uint8),
        w,
        cache_2d,
        visible,
        table,
        block_max,
        row_out,
        row_lens,
        cand_out if emit else row_out,
        cand_lens if emit else row_lens,
        order,
        rows,
        table.stride(0),
        block_max.stride(0),
        row_out.stride(0),
        cand_out.stride(0) if emit else 0,
        int(cache_2d.stride(0)),
        int(cache_2d.shape[0]),
        int(table.shape[1]),
        topk,
        int(cand_out.shape[1]) if emit else 0,
        candidate_topk if emit else 0,
        EMIT_CANDIDATES=emit,
        NUM_WARPS=warps,
        # Tuning override (r2-idx-build screens it): the most blocks a
        # superset keeps.
        E=_BLOCK_E,
        KB=_KB,
        SUPERSET=int(os.environ.get("TOKENSPEED_TWO_LEVEL_SUPERSET", _SUPERSET)),
        TILES=int(os.environ.get("TOKENSPEED_TWO_LEVEL_TILES", _TILES)),
        tokens=block_max if tokens is None else tokens,
        tok_stride=0 if tokens is None else tokens.stride(0),
        SHORT=short,
        num_warps=warps,
        enable_fp_fusion=walk32_fp_fusion(),
    )


# ------------------------------------------------------------ token select


@gluon.jit
def _tl_token_select_row(
    row,
    width,
    topk,
    cand_row,
    out,
    hist_smem,
    key_smem,
    picked_smem,
    L: gl.constexpr,
    LBIN: gl.constexpr,
    CH: gl.constexpr,
    BINS: gl.constexpr,
    CAPM: gl.constexpr,
    TOPK_CAP: gl.constexpr,
    RESIDENT: gl.constexpr,
):
    """The row's ``topk`` best logits (exact, ties to the lower column) as
    logical rows ``cand_row[c // 8] * 8 + c % 8`` in column order into
    ``picked_smem``; returns their count."""
    lane = gl.arange(0, CH, layout=L)
    if RESIDENT:
        v0 = gl.load(row + lane, mask=(lane // 4) * 4 < width, other=-float("inf"))
    else:
        v0 = gl.full([CH], -float("inf"), gl.float32, layout=L)
    lo, inv, bs, threshold, ties, count = _tl_select(
        row, width, topk, v0, hist_smem, key_smem, L, LBIN, CH, BINS, CAPM, RESIDENT
    )
    n_above = 0
    n_ties = 0
    vn = _tl_raw(row, 0, width, lane, v0, RESIDENT)
    for c0 in range(0, width, CH):
        v, col = _tl_take(vn, c0, width, lane)
        # The next chunk's loads are in flight while this one is used.
        vn = _tl_raw(row, c0 + CH, width, lane, v0, RESIDENT)
        take_it, slot, n_above, n_ties = _tl_pick(
            v, col, lo, inv, bs, threshold, ties, -1, n_above, n_ties, BINS
        )
        block = gl.load(cand_row + col // 8, mask=take_it, other=0)
        picked_smem.scatter(
            block * 8 + col % 8,
            gl.where(take_it, slot, TOPK_CAP + lane % TOPK_CAP),
            axis=0,
        )
    return count


@gluon.jit(
    do_not_specialize=(
        "cand_stride",
        "out_stride",
        "width",
        "topk",
    ),
)
def gluon_dsv41_index_token_select_gfx950(
    logits,
    candidates,
    row_out,
    row_lens,
    logits_stride,
    cand_stride,
    out_stride,
    width,
    topk,
    NUM_WARPS: gl.constexpr,
    E: gl.constexpr,
    TOPK_CAP: gl.constexpr,
):
    """Row ``program_id(0)``'s ``topk`` best candidate logits (column c is
    row ``candidates[q, c // 8] * 8 + c % 8``; -inf: none) as position-sorted
    ids, -1 padded, and their count: the contract of
    ``launch_gluon_dsv41_index_topk_select_gfx950`` with candidates, equal
    logits to the lower column."""
    BINS: gl.constexpr = 2048
    CH: gl.constexpr = E * 64 * NUM_WARPS
    L: gl.constexpr = gl.BlockedLayout([E], [64], [NUM_WARPS], [0])
    LBIN: gl.constexpr = gl.BlockedLayout(
        [BINS // (64 * NUM_WARPS)], [64], [NUM_WARPS], [0]
    )
    SL: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    LP: gl.constexpr = gl.BlockedLayout(
        [2 * TOPK_CAP // (64 * NUM_WARPS)], [64], [NUM_WARPS], [0]
    )
    EMPTY: gl.constexpr = 0x7FFFFFFF
    q = gl.program_id(0).to(gl.int64)
    row = logits + q * logits_stride
    cand_row = candidates + q * cand_stride
    CAPM: gl.constexpr = 1024
    hist_smem = gl.allocate_shared_memory(gl.int32, [BINS], SL)
    key_smem = gl.allocate_shared_memory(gl.uint32, [2 * CAPM], SL)
    picked_smem = gl.allocate_shared_memory(gl.int32, [2 * TOPK_CAP], SL)
    picked_smem.store(gl.full([2 * TOPK_CAP], EMPTY, gl.int32, layout=LP))
    gl.barrier()
    # A row (at most 2,048 candidate blocks: E x 64 x NUM_WARPS logits) is
    # held in registers.
    count = _tl_token_select_row(
        row, width, topk, cand_row, row_out, hist_smem, key_smem, picked_smem,
        L, LBIN, CH, BINS, CAPM, TOPK_CAP, True,
    )
    gl.barrier()
    # Candidate blocks listed in ascending order (the source's) keep column
    # order = position order; otherwise rank-sort the picked ids.
    LT: gl.constexpr = gl.BlockedLayout([1, 16], [64, 1], [NUM_WARPS, 1], [1, 0])
    LR: gl.constexpr = gl.SliceLayout(1, LT)
    LC: gl.constexpr = gl.SliceLayout(0, LT)
    i = gl.arange(0, TOPK_CAP, layout=LR)
    mine = picked_smem.slice(0, TOPK_CAP).load(LR)
    previous = gl.gather(mine, gl.maximum(i - 1, 0), axis=0)
    descents = gl.sum(((i > 0) & (i < count) & (mine < previous)).to(gl.int32), 0)
    rank = i
    if descents > 0:
        rank = gl.zeros([TOPK_CAP], gl.int32, layout=LR)
        chunks = picked_smem.reinterpret(shape=[2 * TOPK_CAP // 16, 16], layout=SL)
        for j in range(0, gl.cdiv(count, 16)):
            other = chunks.index(j).load(LC)
            rank += gl.sum(
                (gl.expand_dims(other, 0) < gl.expand_dims(mine, 1)).to(gl.int32),
                axis=1,
            )
    out = row_out + q * out_stride
    gl.store(out + rank, mine, mask=i < count)
    gl.store(out + i, gl.full([TOPK_CAP], -1, gl.int32, layout=LR),
             mask=(i >= count) & (i < topk))
    gl.store(row_lens + q, count)


def dsv41_index_token_select_capacity() -> int:
    """Most logits a row ``dsv41_index_token_select_gfx950`` holds."""
    warps = int(os.environ.get("TOKENSPEED_TOKEN_SELECT_WARPS", _TOKEN_WARPS))
    return _TOKEN_E * 64 * warps


def dsv41_index_token_select_gfx950(logits, candidates, topk, row_out, row_lens):
    """``launch_gluon_dsv41_index_topk_select_gfx950(logits, candidates, None,
    topk, row_out, row_lens)`` for candidate logits (the consumers' 2,048
    blocks of ``dsv41_index_cand32_gfx950``): one 512-thread workgroup a
    row, the fused select's bucket + radix select, topk <= 512."""
    queries, width = logits.shape
    if not queries:
        return
    topk = int(topk)
    if not 1 <= topk <= 512:
        raise ValueError("the token select takes at most 512 rows a row")
    if logits.stride(1) != 1 or candidates.stride(1) != 1 or row_out.stride(1) != 1:
        raise ValueError("token select requires unit inner strides")
    if candidates.shape[0] != queries or candidates.shape[1] * 8 < width:
        raise ValueError(f"candidates must be [{queries}, >= {-(-width // 8)}]")
    warps = int(os.environ.get("TOKENSPEED_TOKEN_SELECT_WARPS", _TOKEN_WARPS))
    if width > dsv41_index_token_select_capacity():
        raise ValueError(
            f"token select holds at most {dsv41_index_token_select_capacity()} logits a row"
        )
    gluon_dsv41_index_token_select_gfx950[(queries,)](
        logits,
        candidates,
        row_out,
        row_lens,
        logits.stride(0),
        candidates.stride(0),
        row_out.stride(0),
        width,
        topk,
        NUM_WARPS=warps,
        E=_TOKEN_E,
        TOPK_CAP=512,
        num_warps=warps,
    )
