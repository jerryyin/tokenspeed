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

"""GFX950 DeepSeek V4.1 CSA2 block-maxima walk with heads in the MFMA M dim.

One workgroup of two waves scores a segment of one request's history for
``ROWS`` of the request's ``NN`` verify rows (3 of 6 by default, two
workgroups a request): each 64-row page of TokenSpeed's page-planar MXFP4
index cache is loaded once a workgroup (one wave per 32 keys) and scored for
each of its rows with
``v_mfma_scale_f32_32x32x64_f8f6f4`` (32 heads in M, 32 keys in N, two K steps
of 64), so a lane's 16 accumulators are 16 heads of one key: the relu-weighted
head sum is an in-lane chain plus one lane ^ 32 exchange, the arrangement of
amd_kernels' ``indexer_mxfp4_h32_d128_top512`` walk (``kernel_scores.py``,
Apache-2.0). The walk writes the maximum logit of every 8-key block, never the
[rows, columns] logits; a two-level select (``run_dsv41_csa2_index_topk_two_level``)
takes each row's best blocks from them, rescores those blocks' keys with the
per-row scorer and selects exactly.
"""

from __future__ import annotations

import os

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, tl, triton

__all__ = [
    "cand32_supports",
    "dsv41_index_cand32_gfx950",
    "dsv41_index_prefill32_gfx950",
    "dsv41_index_walk32_gfx950",
    "gluon_dsv41_index_cand32_gfx950",
    "gluon_dsv41_index_prefill32_gfx950",
    "gluon_dsv41_index_walk32_gfx950",
    "prefill32_enabled",
    "walk32_segments",
]

_HEADS = gl.constexpr(32)
_PACKED = gl.constexpr(64)  # bytes of E2M1 codes a head (query) or a key row
_SCALES = gl.constexpr(4)  # E8M0 scales a head or a key row (one per 32 dims)
_PAGE = gl.constexpr(64)  # rows of an index-cache page
_TILE = gl.constexpr(64)  # keys a workgroup scores per step: one page, 32 a wave
_WARPS = 2
# Tiles of 64 keys a segment covers at most: the grid is (request groups,
# segments) with segments = capacity tiles / _SEG_TILES, sized by the static
# capacity so a CUDA graph serves every step; a request's history is split
# evenly over its segments, the segments past it exit at once. 64 (4,096 keys)
# timed best of 16-512 at the served DEP8 decode step.
_SEG_TILES = 64
# Few-request calls: segment columns over all requests at most, and pages a
# segment at least (walk32_segments).
_SEG_GRID = 1024
_SEG_MIN_TILES = 8
# Rows a workgroup scores: 3 of a request's 6 (two workgroups a request, each
# key read twice, mostly from L2) leave 119 VGPRs and 4 waves a SIMD, against
# 194 and 2 for all 6; 3 timed best of 2, 3 and 6.
_ROWS = 3
# Rows a row-order program ranks when the walk launch also writes the
# two-level select's row order (``order``).
_ORDER_BLOCK = 16


@gluon.constexpr_function
def _walk32_layouts(NUM_WARPS: gl.constexpr):
    mfma = gl.amd.cdna4.AMDMFMALayout(
        version=4,
        instr_shape=[32, 32, 64],
        transposed=False,
        warps_per_cta=[1, NUM_WARPS],
    )
    dot_a = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=16)
    dot_b = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=16)
    a_scale = gl.amd.cdna4.get_mfma_scale_layout(dot_a, [_HEADS, _SCALES])
    b_scale = gl.amd.cdna4.get_mfma_scale_layout(dot_b, [32 * NUM_WARPS, _SCALES])
    return mfma, dot_a, dot_b, a_scale, b_scale


@gluon.jit
def _walk32_query(
    q,
    q_scales,
    weights,
    row,
    mfma_layout: gl.constexpr,
    dot_a_layout: gl.constexpr,
    a_scale_layout: gl.constexpr,
):
    """Row ``row``'s 32 heads: E2M1 codes [32, 64], E8M0 scales [32, 4] and
    the FP32 head weights [32] (packed by ``_pack_index_q``)."""
    heads = gl.arange(0, _HEADS, layout=gl.SliceLayout(1, dot_a_layout))[:, None]
    dims = gl.arange(0, _PACKED, layout=gl.SliceLayout(0, dot_a_layout))[None, :]
    codes = gl.amd.cdna4.buffer_load(
        ptr=q, offsets=(row * (_HEADS * _PACKED) + heads * _PACKED + dims).to(gl.int32)
    )
    scale_heads = gl.arange(0, _HEADS, layout=gl.SliceLayout(1, a_scale_layout))[
        :, None
    ]
    groups = gl.arange(0, _SCALES, layout=gl.SliceLayout(0, a_scale_layout))[None, :]
    scales = gl.amd.cdna4.buffer_load(
        ptr=q_scales,
        offsets=(row * (_HEADS * _SCALES) + scale_heads * _SCALES + groups).to(
            gl.int32
        ),
    )
    weight_heads = gl.arange(0, _HEADS, layout=gl.SliceLayout(1, mfma_layout))
    head_weights = gl.amd.cdna4.buffer_load(
        ptr=weights, offsets=(row * _HEADS + weight_heads).to(gl.int32)
    )
    return codes, scales, head_weights


@gluon.jit
def _walk32_page(table_row, tile):
    """The page-table entry of logical page ``tile`` (raw: -1 or out of range
    marks no page, whose keys score -inf as the per-row scorer's do)."""
    return gl.load(table_row + tile)


@gluon.jit
def _walk32_page_ok(page, num_pages):
    return (page >= 0) & (page < num_pages)


@gluon.jit
def _walk32_keys(
    cache,
    page,
    page_stride_bytes,
    num_pages,
    dot_b_layout: gl.constexpr,
    b_scale_layout: gl.constexpr,
):
    """The 64 keys of page-table entry ``page`` (no page: page 0, scored
    -inf by the caller): codes [64, 64] (dims x keys) and scales [64 keys, 4]."""
    page = gl.where((page >= 0) & (page < num_pages), page, 0).to(gl.int64)
    base = cache + page * page_stride_bytes
    dims = gl.arange(0, _PACKED, layout=gl.SliceLayout(1, dot_b_layout))[:, None]
    keys = gl.arange(0, _TILE, layout=gl.SliceLayout(0, dot_b_layout))[None, :]
    codes = gl.amd.cdna4.buffer_load(ptr=base, offsets=(keys * _PACKED + dims))
    scale_keys = gl.arange(0, _TILE, layout=gl.SliceLayout(1, b_scale_layout))[:, None]
    groups = gl.arange(0, _SCALES, layout=gl.SliceLayout(0, b_scale_layout))[None, :]
    scales = gl.amd.cdna4.buffer_load(
        ptr=base, offsets=(_PAGE * _PACKED + scale_keys * _SCALES + groups)
    )
    return codes, scales


@gluon.jit
def _max_nan(a, b):
    return gl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@gluon.jit
def walk32_logits(
    codes, scales, query, query_scales, head_weights, mfma_layout: gl.constexpr
):
    """sum_h w_h relu(q_h . k) of one row's 32 heads (``query``: [32, 64]
    E2M1 codes, ``query_scales`` E8M0, ``head_weights`` [32] FP32) with a
    tile's keys (``codes`` [64, N], ``scales`` [N, 4]): [N] FP32 in
    SliceLayout(0, mfma_layout). Every kernel that scores a key for the
    two-level selection calls this, so a key gets the same bits in the walk's
    block maxima and in the select's rescoring (the layout's warps only
    split N; a lane's 16 heads and the lane ^ 32 exchange do not change)."""
    zero = gl.zeros([_HEADS, codes.type.shape[1]], dtype=gl.float32, layout=mfma_layout)
    heads = gl.amd.cdna4.mfma_scaled(
        a=query,
        a_scale=query_scales,
        a_format="e2m1",
        b=codes,
        b_scale=scales,
        b_format="e2m1",
        acc=zero,
    )
    heads = gl.maximum(heads, 0.0, propagate_nan=tl.PropagateNan.ALL)
    return gl.sum(heads * head_weights[:, None], axis=0)


@gluon.jit
def _walk32_row(
    row_max,
    seen,
    page_ok,
    tile,
    store_mask,
    codes,
    scales,
    query,
    query_scales,
    head_weights,
    mfma_layout: gl.constexpr,
    PIN_NEWEST: gl.constexpr,
    tok_row,
    SHORT: gl.constexpr,
):
    """Score one tile for one row and buffer-store its 8 block maxima at
    ``row_max`` (the row's block_max row); with SHORT > 0 a row of at most
    SHORT visible keys also stores its keys' logits at ``tok_row``."""
    logits = walk32_logits(
        codes, scales, query, query_scales, head_weights, mfma_layout
    )
    columns = tile * _TILE + gl.arange(0, _TILE, layout=gl.SliceLayout(0, mfma_layout))
    logits = gl.where((columns < seen) & page_ok, logits, -float("inf"))
    if SHORT > 0:
        # The masked logits the maxima reduce (same bits): a short row's
        # select reads them instead of rescoring its blocks. A uniform
        # branch, so a long row's tiles run no store code.
        if seen <= SHORT:
            gl.amd.cdna4.buffer_store(
                stored_value=logits,
                ptr=tok_row,
                offsets=columns,
                mask=(columns < seen) & store_mask,
            )
    maxima = gl.reduce(gl.reshape(logits, [_TILE // 8, 8]), 1, _max_nan)
    block = tile * (_TILE // 8) + gl.arange(0, _TILE // 8, layout=maxima.type.layout)
    if PIN_NEWEST:
        # The candidate source keeps each row's newest block: +inf ranks it first.
        maxima = gl.where(block == (seen - 1) // 8, float("inf"), maxima)
    gl.amd.cdna4.buffer_store(
        stored_value=maxima,
        ptr=row_max,
        offsets=block,
        mask=(block < (seen + 7) // 8) & store_mask,
    )


@gluon.jit(
    do_not_specialize=(
        "rows",
        "table_stride",
        "block_stride",
        "num_pages",
        "table_width",
        "tok_stride",
    ),
)
def gluon_dsv41_index_walk32_gfx950(
    q,
    q_scales,
    weights,
    index_k_cache,
    visible,
    page_table,
    block_max,
    rows,
    table_stride,
    block_stride,
    page_stride_bytes,
    num_pages,
    table_width,
    NN: gl.constexpr,
    ROWS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    PIN_NEWEST: gl.constexpr,
    SEG_FIXED: gl.constexpr,
    tokens,
    tok_stride,
    order,
    SHORT: gl.constexpr,
    ORDER_BLOCK: gl.constexpr,
):
    """Block maxima of ``ROWS`` of a group of ``NN`` consecutive rows.

    Workgroup (g, s) scores rows group * NN + (g % groups) * ROWS + r,
    r < ROWS, of row group g // groups (groups = NN / ROWS), over segment s of
    the group's longest history. Keys are loaded once a workgroup through the
    page-table row of the group's first row (a decode request's rows share
    it); a row whose own page-table entry differs for a page (rows of other
    requests in the group) loads that page for itself, so any row grouping is
    exact. Block j of row q (keys [8 j, 8 j + 8)) gets the largest logit among
    its keys below ``visible[q]`` whose page-table entry is a page of the
    cache (-inf for none), for j < ceil(visible[q] / 8); later columns of
    ``block_max`` are untouched.

    SHORT > 0: a row of at most SHORT visible keys also writes the logit of
    each of its visible keys (the bits its block maxima reduce) at
    ``tokens[q, key]`` (row stride ``tok_stride``). ORDER_BLOCK > 0: the
    first row of programs along axis 1 writes the two-level select's row
    order (``_row_order_rank``, ORDER_BLOCK rows a program) into ``order``,
    so the order takes no launch of its own; the walk's segments are the
    rows after it. They are dispatched before every walking workgroup, so
    the walk's workgroups keep their placement on the CUs.
    """
    GROUPS: gl.constexpr = NN // ROWS
    capacity = table_width * _PAGE
    segment = gl.program_id(1)
    segments = gl.num_programs(1)
    if ORDER_BLOCK > 0:
        if segment == 0:
            if gl.program_id(0) < (rows + ORDER_BLOCK - 1) // ORDER_BLOCK:
                _row_order_rank(
                    visible,
                    order,
                    rows,
                    capacity,
                    gl.program_id(0),
                    ORDER_BLOCK,
                    NUM_WARPS,
                )
            return
        segment = segment - 1
        segments = segments - 1
        if gl.program_id(0) >= (rows + NN - 1) // NN * GROUPS:
            return
    request = gl.program_id(0) // GROUPS
    group = gl.program_id(0) % GROUPS
    head_row = request * NN
    first = head_row + group * ROWS
    end = 0
    seen = ()
    live = ()
    tables = ()
    outs = ()
    toks = ()
    # The segment split follows the group's longest row, as every workgroup's.
    for r in gl.static_range(NN):
        row = gl.minimum(head_row + r, rows - 1)
        count = gl.minimum(gl.maximum(gl.load(visible + row), 0), capacity)
        end = gl.maximum(end, gl.where(head_row + r < rows, count, 0))
    for r in gl.static_range(ROWS):
        row = gl.minimum(first + r, rows - 1)
        count = gl.minimum(gl.maximum(gl.load(visible + row), 0), capacity)
        count = gl.where(first + r < rows, count, 0)
        seen = seen + (count,)
        live = live + (first + r < rows,)
        tables = tables + (page_table + row.to(gl.int64) * table_stride,)
        outs = outs + (block_max + row.to(gl.int64) * block_stride,)
        toks = toks + (tokens + row.to(gl.int64) * tok_stride,)
    tiles = (end + _TILE - 1) // _TILE
    if SEG_FIXED > 0:
        # Segments of SEG_FIXED pages from the start (prefill windows): a
        # group with a short history takes few workgroups.
        t0 = segment * SEG_FIXED
        t1 = gl.minimum(tiles, t0 + SEG_FIXED)
    else:
        per_segment = (tiles + segments - 1) // segments
        t0 = segment * per_segment
        t1 = gl.minimum(tiles, t0 + per_segment)
    if t0 >= t1:
        return
    layouts: gl.constexpr = _walk32_layouts(NUM_WARPS)
    mfma_layout: gl.constexpr = layouts[0]
    dot_a_layout: gl.constexpr = layouts[1]
    dot_b_layout: gl.constexpr = layouts[2]
    a_scale_layout: gl.constexpr = layouts[3]
    b_scale_layout: gl.constexpr = layouts[4]
    queries = ()
    for r in gl.static_range(ROWS):
        queries = queries + (
            _walk32_query(
                q,
                q_scales,
                weights,
                gl.minimum(first + r, rows - 1),
                mfma_layout,
                dot_a_layout,
                a_scale_layout,
            ),
        )
    table_row = page_table + head_row.to(gl.int64) * table_stride
    # Page ids are read two pages ahead and keys one page ahead, so neither
    # lookup waits in front of the MFMAs; the first page's keys are in
    # flight while the rows' tables are compared.
    page = _walk32_page(table_row, t0)
    next_page = _walk32_page(table_row, gl.minimum(t0 + 1, t1 - 1))
    codes, scales = _walk32_keys(
        index_k_cache,
        page,
        page_stride_bytes,
        num_pages,
        dot_b_layout,
        b_scale_layout,
    )
    # Rows share the group's keys when their page-table entries over this
    # segment equal the first row's (a decode request's rows always do).
    L1: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    shared = 1
    for r in gl.static_range(ROWS):
        for c0 in range(t0, t1, 64):
            col = c0 + gl.arange(0, 64, layout=L1)
            a = gl.load(table_row + col, mask=col < t1, other=0)
            b = gl.load(tables[r] + col, mask=col < t1, other=0)
            shared = shared & gl.min((a == b).to(gl.int32), 0)
    if shared != 0:
        for tile in range(t0, t1):
            later_page = _walk32_page(table_row, gl.minimum(tile + 2, t1 - 1))
            next_codes, next_scales = _walk32_keys(
                index_k_cache,
                next_page,
                page_stride_bytes,
                num_pages,
                dot_b_layout,
                b_scale_layout,
            )
            page_ok = _walk32_page_ok(page, num_pages)
            for r in gl.static_range(ROWS):
                query, query_scales, head_weights = queries[r]
                _walk32_row(
                    outs[r],
                    seen[r],
                    page_ok,
                    tile,
                    live[r],
                    codes,
                    scales,
                    query,
                    query_scales,
                    head_weights,
                    mfma_layout,
                    PIN_NEWEST,
                    toks[r],
                    SHORT,
                )
            codes = next_codes
            scales = next_scales
            page = next_page
            next_page = later_page
    else:
        # Rows of other requests in the group: each row reads its own pages.
        for tile in range(t0, t1):
            for r in gl.static_range(ROWS):
                query, query_scales, head_weights = queries[r]
                own = _walk32_page(tables[r], tile)
                own_codes, own_scales = _walk32_keys(
                    index_k_cache,
                    own,
                    page_stride_bytes,
                    num_pages,
                    dot_b_layout,
                    b_scale_layout,
                )
                _walk32_row(
                    outs[r],
                    seen[r],
                    _walk32_page_ok(own, num_pages),
                    tile,
                    live[r],
                    own_codes,
                    own_scales,
                    query,
                    query_scales,
                    head_weights,
                    mfma_layout,
                    PIN_NEWEST,
                    toks[r],
                    SHORT,
                )


@gluon.jit
def _row_order_rank(
    visible,
    order,
    rows,
    capacity,
    g,
    BLOCK: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """``order``: the rows by visible length descending (equal lengths by
    row), written for rows g BLOCK .. g BLOCK + BLOCK - 1: row j goes to rank
    #{k: v_k > v_j} + #{k < j: v_k = v_j}. A step compares the block's rows
    with 256 others: the others lie along the lanes (4 consecutive a lane,
    one vector load), the rows along each lane's registers and the waves, and
    the counts stay in registers until one cross-lane sum at the end."""
    LT: gl.constexpr = gl.BlockedLayout(
        [BLOCK // NUM_WARPS, 4], [1, 64], [NUM_WARPS, 1], [1, 0]
    )
    LR: gl.constexpr = gl.SliceLayout(1, LT)
    LC: gl.constexpr = gl.SliceLayout(0, LT)
    j = g * BLOCK + gl.arange(0, BLOCK, layout=LR)
    v = gl.minimum(
        gl.maximum(gl.load(visible + j, mask=j < rows, other=0), 0), capacity
    )
    vj = gl.expand_dims(v, 1)
    jj = gl.expand_dims(j, 1)
    kk = gl.arange(0, 256, layout=LC)
    count = gl.zeros([BLOCK, 256], gl.int32, layout=LT)
    for c0 in range(0, rows, 256):
        k = c0 + kk
        other = gl.minimum(
            gl.maximum(gl.load(visible + k, mask=k < rows, other=0), 0), capacity
        )
        ok = gl.expand_dims(other, 0)
        kj = gl.expand_dims(k, 0)
        before = ((ok > vj) | ((ok == vj) & (kj < jj))) & (kj < rows)
        count += before.to(gl.int32)
    rank = gl.sum(count, axis=1)
    gl.store(order + rank, j, mask=j < rows)


def walk32_fp_fusion() -> bool:
    """Whether the kernels that score keys for the two-level selection (the
    walk, cand32, the fused select's rescoring) contract the head sum's
    multiply-adds into FMAs: all of them or none, so a key keeps the same
    bits in each (TOKENSPEED_WALK32_FMA=1; default off, the per-row
    scorer's unfused arithmetic)."""
    return os.environ.get("TOKENSPEED_WALK32_FMA", "0") == "1"


def walk32_segments(table_width: int, requests: int) -> int:
    """Segments a request's history is split into: by the page-table capacity
    (static under graph capture), at most _SEG_TILES pages a segment
    (TOKENSPEED_WALK32_SEG_TILES overrides it, for tuning). A call of few
    requests takes more, shorter segments, up to _SEG_GRID segment columns
    over all its requests and at least _SEG_MIN_TILES pages a segment (vLLM's
    kernel_scores sizes its segments the same way), so one request's long
    history is walked by more than one workgroup a CU."""
    override = os.environ.get("TOKENSPEED_WALK32_SEG_TILES")
    if override:
        return max(1, triton.cdiv(int(table_width), int(override)))
    base = max(1, triton.cdiv(int(table_width), _SEG_TILES))
    few = min(
        triton.cdiv(int(table_width), _SEG_MIN_TILES),
        _SEG_GRID // max(1, int(requests)),
    )
    return max(base, few)


def walk32_rows(next_n: int) -> int:
    """Rows a workgroup scores: _ROWS when it divides ``next_n``, else all of
    them (one key pass a request); TOKENSPEED_WALK32_ROWS (a divisor of
    next_n) overrides it, for tuning."""
    rows = int(os.environ.get("TOKENSPEED_WALK32_ROWS", 0)) or (
        _ROWS if next_n % _ROWS == 0 else next_n
    )
    if next_n % rows:
        raise ValueError("TOKENSPEED_WALK32_ROWS must divide next_n")
    return rows


def dsv41_index_walk32_gfx950(
    values,
    scales,
    w,
    cache_2d,
    table,
    visible,
    block_max,
    next_n,
    *,
    pin_newest=False,
    segments=None,
    seg_tiles=0,
    tokens=None,
    order=None,
    short_keys=0,
):
    """Write ``block_max`` [T, >= ceil(capacity / 8)] FP32 block maxima of the
    packed queries (``_pack_index_q``: values [T, 32, 64] u8, scales [T, 32]
    int32 E8M0 words, w [T, 32] FP32). Rows are walked in groups of
    ``next_n`` consecutive rows that read keys once through the group's first
    page-table row (a decode request's rows); any grouping is exact, a row
    whose page-table entries differ loads its own pages. ``seg_tiles`` > 0
    walks fixed segments of that many pages from the start (prefill windows,
    whose groups' histories grow with their rows) instead of splitting each
    group's history evenly over the capacity's segments.

    ``tokens`` [>= T, >= min(short_keys, the table's keys)] FP32: rows of at
    most ``short_keys`` visible keys also get every visible key's logit there
    (the bits their block maxima reduce); ``short_keys`` is a compile-time
    constant of the walk (one value a server), the buffer's width is not. ``order`` [T] int32: the same launch
    also writes the two-level select's row order (longest first,
    ``dsv41_index_two_level_select_gfx950``'s ``order``) from extra
    programs."""
    rows = values.shape[0]
    if cache_2d.shape[1] != 64 * 68:
        raise ValueError("walk32 reads 64-row pages of 68-byte MXFP4 rows")
    requests = triton.cdiv(rows, next_n)
    if segments is None:
        segments = (
            triton.cdiv(int(table.shape[1]), int(seg_tiles))
            if seg_tiles
            else walk32_segments(table.shape[1], requests)
        )
    per_group = walk32_rows(next_n)
    short = 0
    if tokens is not None:
        short = int(short_keys)
        if (
            tokens.dtype != torch.float32
            or tokens.stride(1) != 1
            or tokens.shape[0] < rows
            or short < 1
            or tokens.shape[1] < min(short, int(table.shape[1]) * 64)
        ):
            raise ValueError(
                "tokens must be FP32 [>= rows, >= min(short_keys, capacity)], unit inner stride"
            )
    walkers = requests * (next_n // per_group)
    grid = (walkers, int(segments))
    if order is not None:
        if order.dtype != torch.int32 or order.shape[0] != rows:
            raise ValueError("order must be int32 [rows]")
        # One more row of programs along axis 1, first: the row order.
        grid = (max(walkers, triton.cdiv(rows, _ORDER_BLOCK)), int(segments) + 1)
    gluon_dsv41_index_walk32_gfx950[grid](
        values,
        scales.view(torch.uint8),
        w,
        cache_2d,
        visible,
        table,
        block_max,
        rows,
        table.stride(0),
        block_max.stride(0),
        int(cache_2d.stride(0)),
        int(cache_2d.shape[0]),
        int(table.shape[1]),
        NN=int(next_n),
        ROWS=per_group,
        NUM_WARPS=_WARPS,
        PIN_NEWEST=bool(pin_newest),
        SEG_FIXED=int(seg_tiles),
        tokens=block_max if tokens is None else tokens,
        tok_stride=0 if tokens is None else tokens.stride(0),
        order=block_max if order is None else order,
        SHORT=short,
        ORDER_BLOCK=_ORDER_BLOCK if order is not None else 0,
        num_warps=_WARPS,
        enable_fp_fusion=walk32_fp_fusion(),
    )


# Candidate consumers: every row scores its own candidate blocks' keys, so no
# key is shared between rows; a workgroup scores one row's segment of
# _CAND_SEG_BLOCKS blocks with the walk's arithmetic and writes the logits.
_CAND_SEG_BLOCKS = 128


@gluon.jit
def _cand32_rows(
    candidates,
    page_table,
    row,
    first_block,
    cand_stride,
    table_stride,
    vis,
    num_pages,
    table_width,
    layout: gl.constexpr,
):
    """The tile's 64 keys (8 candidate blocks from ``first_block``) in
    ``layout`` (a 1-D slice): byte offset of each key's row in the cache, and
    whether it is live."""
    keys = gl.arange(0, _TILE, layout=layout)
    block = gl.load(
        candidates + row.to(gl.int64) * cand_stride + first_block + keys // 8
    )
    logical = block * 8 + keys % 8
    live = (block >= 0) & (logical < vis)
    page_col = gl.minimum(gl.maximum(logical // _PAGE, 0), table_width - 1)
    page = gl.load(
        page_table + row.to(gl.int64) * table_stride + page_col, mask=live, other=0
    )
    live = live & (page >= 0) & (page < num_pages)
    page = gl.where(live, page, 0).to(gl.int64)
    return page, logical % _PAGE, live


@gluon.jit
def _cand32_keys(
    cache,
    candidates,
    page_table,
    row,
    first_block,
    cand_stride,
    table_stride,
    vis,
    page_stride_bytes,
    num_pages,
    table_width,
    dot_b_layout: gl.constexpr,
    b_scale_layout: gl.constexpr,
):
    page, slot, live = _cand32_rows(
        candidates,
        page_table,
        row,
        first_block,
        cand_stride,
        table_stride,
        vis,
        num_pages,
        table_width,
        gl.SliceLayout(0, dot_b_layout),
    )
    dims = gl.arange(0, _PACKED, layout=gl.SliceLayout(1, dot_b_layout))[:, None]
    base = page * page_stride_bytes + slot * _PACKED
    codes = gl.load(cache + base[None, :] + dims, mask=live[None, :], other=0)
    page_s, slot_s, live_s = _cand32_rows(
        candidates,
        page_table,
        row,
        first_block,
        cand_stride,
        table_stride,
        vis,
        num_pages,
        table_width,
        gl.SliceLayout(1, b_scale_layout),
    )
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
def _cand32_staged_rows(blk_smem, pg_smem, t, vis, num_pages, layout: gl.constexpr):
    """Tile ``t``'s 64 keys (8 staged candidate blocks) in ``layout``: page,
    row in page and liveness, from the segment's block ids and pages in LDS
    (the same values ``_cand32_rows`` loads)."""
    keys = gl.arange(0, _TILE, layout=layout)
    slot = t * 8 + keys // 8
    block = blk_smem.gather(slot, axis=0)
    page = pg_smem.gather(slot, axis=0)
    logical = block * 8 + keys % 8
    live = (block >= 0) & (logical < vis) & (page >= 0) & (page < num_pages)
    return gl.where(live, page, 0).to(gl.int64), logical % _PAGE, live


@gluon.jit
def _cand32_staged_keys(
    cache,
    blk_smem,
    pg_smem,
    t,
    vis,
    page_stride_bytes,
    num_pages,
    dot_b_layout: gl.constexpr,
    b_scale_layout: gl.constexpr,
):
    page, slot, live = _cand32_staged_rows(
        blk_smem, pg_smem, t, vis, num_pages, gl.SliceLayout(0, dot_b_layout)
    )
    dims = gl.arange(0, _PACKED, layout=gl.SliceLayout(1, dot_b_layout))[:, None]
    codes = gl.load(
        cache + (page * page_stride_bytes + slot * _PACKED)[None, :] + dims,
        mask=live[None, :],
        other=0,
    )
    page_s, slot_s, live_s = _cand32_staged_rows(
        blk_smem, pg_smem, t, vis, num_pages, gl.SliceLayout(1, b_scale_layout)
    )
    groups = gl.arange(0, _SCALES, layout=gl.SliceLayout(0, b_scale_layout))[None, :]
    scales = gl.load(
        cache
        + (page_s * page_stride_bytes + _PAGE * _PACKED + slot_s * _SCALES)[:, None]
        + groups,
        mask=live_s[:, None],
        other=127,
    )
    return codes, scales


@gluon.jit(
    do_not_specialize=(
        "rows",
        "table_stride",
        "cand_stride",
        "logits_stride",
        "num_pages",
        "table_width",
    ),
)
def gluon_dsv41_index_cand32_gfx950(
    q,
    q_scales,
    weights,
    index_k_cache,
    visible,
    page_table: tl.const,
    candidates: tl.const,
    logits,
    rows,
    table_stride,
    cand_stride,
    logits_stride,
    page_stride_bytes,
    num_pages,
    table_width,
    SEG_BLOCKS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    STAGED: gl.constexpr,
):
    """Logits of row ``program_id(0)``'s candidate keys: column 8 b + i is key
    i of candidate block b (``candidates[row, b]``, -1 for none), -inf where it
    maps to no visible key; workgroup s writes blocks [s * SEG_BLOCKS, ...).

    STAGED: the segment's block ids and their pages are loaded once, up
    front, into LDS, so a tile's key loads wait on LDS instead of two
    dependent global loads (the candidate ids, then the page-table entries);
    the same keys, the same arithmetic, the same logits."""
    row = gl.program_id(0)
    segment = gl.program_id(1)
    capacity = table_width * _PAGE
    vis = gl.minimum(gl.maximum(gl.load(visible + row), 0), capacity)
    layouts: gl.constexpr = _walk32_layouts(NUM_WARPS)
    mfma_layout: gl.constexpr = layouts[0]
    dot_a_layout: gl.constexpr = layouts[1]
    dot_b_layout: gl.constexpr = layouts[2]
    a_scale_layout: gl.constexpr = layouts[3]
    b_scale_layout: gl.constexpr = layouts[4]
    query, query_scales, head_weights = _walk32_query(
        q, q_scales, weights, row, mfma_layout, dot_a_layout, a_scale_layout
    )
    b0 = segment * SEG_BLOCKS
    columns = gl.arange(0, _TILE, layout=gl.SliceLayout(0, mfma_layout))
    if STAGED:
        SL: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
        LS: gl.constexpr = gl.BlockedLayout(
            [max(1, SEG_BLOCKS // (64 * NUM_WARPS))], [64], [NUM_WARPS], [0]
        )
        jb = gl.arange(0, SEG_BLOCKS, layout=LS)
        cb = gl.load(candidates + row.to(gl.int64) * cand_stride + b0 + jb)
        pcol = gl.minimum(gl.maximum(cb // 8, 0), table_width - 1)
        pg = gl.load(
            page_table + row.to(gl.int64) * table_stride + pcol, mask=cb >= 0, other=-1
        )
        blk_smem = gl.allocate_shared_memory(gl.int32, [SEG_BLOCKS], SL)
        pg_smem = gl.allocate_shared_memory(gl.int32, [SEG_BLOCKS], SL)
        blk_smem.store(cb)
        pg_smem.store(pg)
        gl.barrier()
        codes, scales = _cand32_staged_keys(
            index_k_cache,
            blk_smem,
            pg_smem,
            0,
            vis,
            page_stride_bytes,
            num_pages,
            dot_b_layout,
            b_scale_layout,
        )
        for t in range(0, SEG_BLOCKS // 8):
            nxt = gl.minimum(t + 1, SEG_BLOCKS // 8 - 1)
            next_codes, next_scales = _cand32_staged_keys(
                index_k_cache,
                blk_smem,
                pg_smem,
                nxt,
                vis,
                page_stride_bytes,
                num_pages,
                dot_b_layout,
                b_scale_layout,
            )
            scores = walk32_logits(
                codes, scales, query, query_scales, head_weights, mfma_layout
            )
            page, slot, live = _cand32_staged_rows(
                blk_smem, pg_smem, t, vis, num_pages, gl.SliceLayout(0, mfma_layout)
            )
            gl.store(
                logits + row.to(gl.int64) * logits_stride + (b0 + t * 8) * 8 + columns,
                gl.where(live, scores, -float("inf")),
            )
            codes = next_codes
            scales = next_scales
        return
    codes, scales = _cand32_keys(
        index_k_cache,
        candidates,
        page_table,
        row,
        b0,
        cand_stride,
        table_stride,
        vis,
        page_stride_bytes,
        num_pages,
        table_width,
        dot_b_layout,
        b_scale_layout,
    )
    for t in range(0, SEG_BLOCKS // 8):
        nxt = gl.minimum(t + 1, SEG_BLOCKS // 8 - 1)
        next_codes, next_scales = _cand32_keys(
            index_k_cache,
            candidates,
            page_table,
            row,
            b0 + nxt * 8,
            cand_stride,
            table_stride,
            vis,
            page_stride_bytes,
            num_pages,
            table_width,
            dot_b_layout,
            b_scale_layout,
        )
        scores = walk32_logits(
            codes, scales, query, query_scales, head_weights, mfma_layout
        )
        # Liveness in the output layout: the same block lookups, cached.
        page, slot, live = _cand32_rows(
            candidates,
            page_table,
            row,
            b0 + t * 8,
            cand_stride,
            table_stride,
            vis,
            num_pages,
            table_width,
            gl.SliceLayout(0, mfma_layout),
        )
        gl.store(
            logits + row.to(gl.int64) * logits_stride + (b0 + t * 8) * 8 + columns,
            gl.where(live, scores, -float("inf")),
        )
        codes = next_codes
        scales = next_scales


def cand32_supports(blocks: int) -> bool:
    """Whether ``dsv41_index_cand32_gfx950`` scores ``blocks`` candidate blocks
    a row: whole segments of min(_CAND_SEG_BLOCKS, blocks) blocks, a multiple
    of 8 each (a multiple of 8 blocks up to 128, else of 128)."""
    blocks = int(blocks)
    seg = min(_CAND_SEG_BLOCKS, blocks)
    return blocks > 0 and seg % 8 == 0 and blocks % seg == 0


def dsv41_index_cand32_gfx950(
    values, scales, w, cache_2d, table, visible, candidates, logits
):
    """Score the candidate blocks' keys of every row into ``logits``
    [T, 8 * blocks] FP32 (the per-row scorer's candidate contract) with the
    walk's 32x32x64 heads-in-M arithmetic."""
    rows = values.shape[0]
    blocks = int(candidates.shape[1])
    if not cand32_supports(blocks):
        raise ValueError("cand32 needs a multiple of 8 candidate blocks per segment")
    seg = min(_CAND_SEG_BLOCKS, blocks)
    gluon_dsv41_index_cand32_gfx950[(rows, blocks // seg)](
        values,
        scales.view(torch.uint8),
        w,
        cache_2d,
        visible,
        table,
        candidates,
        logits,
        rows,
        table.stride(0),
        candidates.stride(0),
        logits.stride(0),
        int(cache_2d.stride(0)),
        int(cache_2d.shape[0]),
        int(table.shape[1]),
        SEG_BLOCKS=seg,
        NUM_WARPS=_WARPS,
        STAGED=cand32_staged(),
        num_warps=_WARPS,
        enable_fp_fusion=walk32_fp_fusion(),
    )


def cand32_staged() -> bool:
    """Whether cand32 stages each segment's candidate block ids and pages in
    LDS first (TOKENSPEED_CAND32_STAGED, default 1; 0 the per-tile lookups):
    the same logits either way."""
    return os.environ.get("TOKENSPEED_CAND32_STAGED", "1") != "0"


# Prefill windows (one request's rows sharing a page-table row): vLLM's prefill
# scorer arrangement, aiter's paged_mxfp4_mqa_logits (MIT): a workgroup scores
# _PREFILL_ROWS consecutive rows against a KV split of _PREFILL_SEG_TILES
# 64-key pages of their causal history, loading each page once for its rows,
# with the walk's 32x32x64 heads-in-M arithmetic, and writes FP32 logits.
_PREFILL_ROWS = 3
_PREFILL_SEG_TILES = 64


def prefill32_enabled() -> bool:
    """TOKENSPEED_DSV41_PREFILL_SCORER=prefill32 routes the gfx950 shared-table
    (prefill window) scorer to ``dsv41_index_prefill32_gfx950``; default the
    4-query ``gluon_dsv41_index_qtile_gfx950``."""
    return os.environ.get("TOKENSPEED_DSV41_PREFILL_SCORER", "qtile") == "prefill32"


@gluon.jit
def _prefill32_store(
    logits,
    row,
    logits_stride,
    tile,
    seen,
    limit,
    page_ok,
    live,
    scores,
    layout: gl.constexpr,
):
    """One row's 64 logits of ``tile``: the score below ``seen`` (-inf on a
    missing page), -inf up to the end of the last visible 8-key block (block
    selection reads blocks whole), nothing past it or past ``limit``."""
    columns = tile * _TILE + gl.arange(0, _TILE, layout=layout)
    gl.store(
        logits + row.to(gl.int64) * logits_stride + columns,
        gl.where(page_ok & (columns < seen), scores, -float("inf")),
        mask=live & (columns < (seen + 7) // 8 * 8) & (columns < limit),
    )


@gluon.jit(
    do_not_specialize=(
        "queries",
        "logits_stride",
        "num_pages",
        "table_width",
        "limit",
    ),
)
def gluon_dsv41_index_prefill32_gfx950(
    q,
    q_scales,
    weights,
    index_k_cache,
    visible,
    page_table: tl.const,
    logits,
    queries,
    logits_stride,
    page_stride_bytes,
    num_pages,
    table_width,
    limit,
    ROWS: gl.constexpr,
    SEG_TILES: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Logits of rows [ROWS g, ROWS g + ROWS) (g = program_id(0)) over pages
    [SEG_TILES s, SEG_TILES (s + 1)) (s = program_id(1)) of the one page-table
    row they share; a workgroup past its rows' longest visible history exits.
    Column c < visible[row] gets sum_h w_h relu(q_h . k_c) (``walk32_logits``,
    the same bits as the walk and cand32), -inf where its page is missing."""
    first = gl.program_id(0) * ROWS
    t0 = gl.program_id(1) * SEG_TILES
    capacity = gl.minimum(table_width * _PAGE, limit)
    end = 0
    seen = ()
    live = ()
    for r in gl.static_range(ROWS):
        row = gl.minimum(first + r, queries - 1)
        count = gl.minimum(gl.maximum(gl.load(visible + row), 0), capacity)
        count = gl.where(first + r < queries, count, 0)
        end = gl.maximum(end, count)
        seen = seen + (count,)
        live = live + (first + r < queries,)
    t1 = gl.minimum(t0 + SEG_TILES, (end + _TILE - 1) // _TILE)
    if t0 >= t1:
        return
    layouts: gl.constexpr = _walk32_layouts(NUM_WARPS)
    mfma_layout: gl.constexpr = layouts[0]
    dot_a_layout: gl.constexpr = layouts[1]
    dot_b_layout: gl.constexpr = layouts[2]
    a_scale_layout: gl.constexpr = layouts[3]
    b_scale_layout: gl.constexpr = layouts[4]
    out_layout: gl.constexpr = gl.SliceLayout(0, mfma_layout)
    queries_ = ()
    for r in gl.static_range(ROWS):
        queries_ = queries_ + (
            _walk32_query(
                q,
                q_scales,
                weights,
                gl.minimum(first + r, queries - 1),
                mfma_layout,
                dot_a_layout,
                a_scale_layout,
            ),
        )
    # Page ids two pages ahead, keys one page ahead (as the walk).
    page = _walk32_page(page_table, t0)
    next_page = _walk32_page(page_table, gl.minimum(t0 + 1, t1 - 1))
    codes, scales = _walk32_keys(
        index_k_cache,
        page,
        page_stride_bytes,
        num_pages,
        dot_b_layout,
        b_scale_layout,
    )
    for tile in range(t0, t1):
        later_page = _walk32_page(page_table, gl.minimum(tile + 2, t1 - 1))
        next_codes, next_scales = _walk32_keys(
            index_k_cache,
            next_page,
            page_stride_bytes,
            num_pages,
            dot_b_layout,
            b_scale_layout,
        )
        page_ok = _walk32_page_ok(page, num_pages)
        for r in gl.static_range(ROWS):
            query, query_scales, head_weights = queries_[r]
            scores = walk32_logits(
                codes, scales, query, query_scales, head_weights, mfma_layout
            )
            _prefill32_store(
                logits,
                gl.minimum(first + r, queries - 1),
                logits_stride,
                tile,
                seen[r],
                limit,
                page_ok,
                live[r],
                scores,
                out_layout,
            )
        codes = next_codes
        scales = next_scales
        page = next_page
        next_page = later_page


def prefill32_rows() -> int:
    """Rows a prefill32 workgroup scores (TOKENSPEED_DSV41_PREFILL32_ROWS
    overrides _PREFILL_ROWS, for tuning)."""
    return int(os.environ.get("TOKENSPEED_DSV41_PREFILL32_ROWS", _PREFILL_ROWS))


def prefill32_seg_tiles() -> int:
    """64-key pages a prefill32 workgroup walks at most
    (TOKENSPEED_DSV41_PREFILL32_SEG_TILES overrides _PREFILL_SEG_TILES)."""
    return int(
        os.environ.get("TOKENSPEED_DSV41_PREFILL32_SEG_TILES", _PREFILL_SEG_TILES)
    )


def dsv41_index_prefill32_gfx950(values, scales, w, cache_2d, table, visible, logits):
    """``dsv41_index_logits_gfx950``'s shared-table contract (every row reads
    page-table row 0 of ``table``; ``logits`` [T, width] FP32: every column
    below a row's visible count written, -inf on a missing page, -inf up to the
    end of its last 8-key block, nothing else) with the walk's arithmetic:
    grid (row groups, KV splits)."""
    queries, width = logits.shape
    if cache_2d.shape[1] != 64 * 68:
        raise ValueError("prefill32 reads 64-row pages of 68-byte MXFP4 rows")
    if not queries or not width:
        return
    rows = prefill32_rows()
    seg = prefill32_seg_tiles()
    tiles = triton.cdiv(min(int(table.shape[1]) * 64, width), 64)
    grid = (triton.cdiv(queries, rows), max(1, triton.cdiv(tiles, seg)))
    gluon_dsv41_index_prefill32_gfx950[grid](
        values,
        scales.view(torch.uint8),
        w,
        cache_2d,
        visible,
        table,
        logits,
        queries,
        logits.stride(0),
        int(cache_2d.stride(0)),
        int(cache_2d.shape[0]),
        int(table.shape[1]),
        width,
        ROWS=rows,
        SEG_TILES=seg,
        NUM_WARPS=_WARPS,
        num_warps=_WARPS,
        enable_fp_fusion=walk32_fp_fusion(),
    )
