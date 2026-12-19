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

"""Shared validation, query preparation, and CSA2 selection for AMD scorers."""

from __future__ import annotations

import os

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.attention.dsv41._inputs import PreparedIndexQuery
from tokenspeed_kernel.ops.attention.dsv41._metadata import (
    tiled_index_logit_bytes,
    tiled_index_logit_rows,
)
from tokenspeed_kernel.ops.attention.dsv41.triton import (
    _index_gather_heads,
    _index_topk_outputs,
    _mxfp4_index_rows,
    _ue8m0_word,
    write_global_slots,
)

_PAGE_SIZE = 64
# gfx1250 keeps the native paged scorer's transient score budget and 256-query
# API chunks; gfx950 sizes tiles by TOKENSPEED_PREFILL_INDEX_LOGITS_MB instead.
_LOGITS_BUDGET_BYTES = 32 << 20
_QUERY_CHUNK_CAP = 256
# TOKENSPEED_DSV41_INDEX_TWO_LEVEL=1 routes gfx950 calls with per-row page
# tables (decode and verify; prefill windows share one row) of at most this
# many rows to run_dsv41_csa2_index_topk_two_level, whatever their shape;
# TOKENSPEED_DSV41_INDEX_ROUTE=auto only the shapes where it was measured no
# slower than the one-level path (indexer_route.decode_two_level). Unset, both
# are off unless the caller's dsv41.index_route_defaults says otherwise (a V4.1
# server's backend: v41_index_route_defaults).
_TWO_LEVEL_MAX_ROWS = 4096
# TOKENSPEED_DSV41_PREFILL_TWO_LEVEL=1 routes the shared-table calls (prefill
# windows, one request's rows; at most V41_INDEXER_MAX_QUERY_CHUNK rows a call)
# there too: the walk reads each key once for three consecutive rows and the
# fused select reads block maxima instead of a [rows, history] logits row;
# TOKENSPEED_DSV41_PREFILL_ROUTE=auto only by shape
# (indexer_route.prefill_two_level). Unset, as INDEX_ROUTE.
_TWO_LEVEL_PREFILL_MAX_ROWS = 8192


def _two_level_route(
    page_table,
    index_cache,
    candidate_blocks,
    topk,
    process_group,
    launch_logits,
    candidate_topk=0,
) -> bool:
    """Whether the opt-in two-level path serves this call; every other shape
    keeps the one-level path (which also raises on invalid arguments):

    - gfx950 scoring of local heads into 64-row pages of 68-byte rows;
    - an int32 page table with at least one page;
    - either a row per query (decode and verify) with 1 to
      _TWO_LEVEL_MAX_ROWS rows and TOKENSPEED_DSV41_INDEX_TWO_LEVEL=1, or
      TOKENSPEED_DSV41_INDEX_ROUTE=auto and a shape
      ``indexer_route.decode_two_level`` takes; or one broadcast row (stride
      0: a prefill window) with 1 to _TWO_LEVEL_PREFILL_MAX_ROWS rows and
      TOKENSPEED_DSV41_PREFILL_TWO_LEVEL=1, or
      TOKENSPEED_DSV41_PREFILL_ROUTE=auto and a shape
      ``indexer_route.prefill_two_level`` takes (``candidate_topk`` > 0 marks
      the candidate source);
    - 1 <= topk <= 512 (the fused select's capacity);
    - consumers: a candidate width cand32 scores in whole segments
      (``cand32_supports``; the prefill warm-up's 65 blocks are not one);
    - per-row tables: scratch (Full: FP32 block maxima of every table block;
      consumers: FP32 logits of every candidate row, both for all rows at
      once) within the one-level path's peak, ``tiled_index_logit_bytes``, so
      long contexts take no more memory than the runtime reserves. Prefill
      windows' Full calls run in row tiles within that peak
      (``run_dsv41_csa2_index_topk_two_level``); their consumers are held to
      it like decode's.
    """
    if launch_logits is not launch_gfx950_logits or process_group is not None:
        return False
    if not (
        index_cache.ndim == 3
        and tuple(index_cache.shape[1:]) == (_PAGE_SIZE, 68)
        and page_table.ndim == 2
        and page_table.dtype == torch.int32
        and page_table.shape[1] > 0
        and 1 <= int(topk) <= 512
    ):
        return False
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import indexer_route

    rows = int(page_table.shape[0])
    shared = page_table.stride(0) == 0
    kind = indexer_route.layer_kind(candidate_blocks, candidate_topk)
    keys = int(page_table.shape[1]) * _PAGE_SIZE
    if shared:
        if not 0 < rows <= _TWO_LEVEL_PREFILL_MAX_ROWS:
            return False
        if not indexer_route.prefill_two_level_forced() and not (
            indexer_route.prefill_route_auto()
            and indexer_route.prefill_two_level(kind, rows, keys)
        ):
            return False
    else:
        if not 0 < rows <= _TWO_LEVEL_MAX_ROWS:
            return False
        if not indexer_route.index_two_level_forced() and not (
            indexer_route.index_route_auto()
            and indexer_route.decode_two_level(
                kind, rows, keys, tiled_index_logit_rows(keys)
            )
        ):
            return False
    if candidate_blocks is None:
        columns = int(page_table.shape[1]) * _PAGE_SIZE
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer_two_level import (
            two_level_short_keys,
        )

        # Block maxima and the short rows' token logits (two_level_short_keys).
        short = two_level_short_keys(kind == indexer_route.SOURCE)
        if shared and columns > short:
            short = 0  # a prefill window takes short rows only when all are short
        short = min(short, columns)
        scratch = rows * (columns // 8 + short) * 4
    else:
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer_walk32 import (
            cand32_supports,
        )

        if candidate_blocks.ndim != 2 or candidate_blocks.shape[0] != rows:
            return False
        blocks = int(candidate_blocks.shape[1])
        if not cand32_supports(blocks):
            return False
        columns = blocks * 8
        scratch = rows * columns * 4
    return (shared and candidate_blocks is None) or scratch <= tiled_index_logit_bytes(
        rows, columns
    )


def _score_query_tile(queries: int, width: int, budget: int | None = None) -> int:
    """Fit as many queries as possible in one bounded FP32 logits tile.

    Heads are packed once per call; only score/selection work is split at
    wider histories. ``budget`` defaults to tiled_index_logit_rows' budget
    (TOKENSPEED_PREFILL_INDEX_LOGITS_MB).
    """
    return min(queries, tiled_index_logit_rows(width, budget))


@triton.jit(
    do_not_specialize=["Q0", "Q1", "Q2", "W0", "W1"],
)
def _pack_index_queries_padded(
    Q,
    W,
    V,
    S,
    F,
    Z,
    Q0,
    Q1,
    Q2,
    W0,
    W1,
    HEADS: tl.constexpr,
    ZERO: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    first = tl.program_id(1) * BLOCK_H
    if ZERO:
        # Zero a per-token int32 output alongside the pack, saving a launch.
        if first == 0:
            tl.store(Z + token, 0)
    head = (first + tl.arange(0, BLOCK_H)).to(tl.int64)
    d = tl.arange(0, 128)
    live = head < HEADS
    # Inner-strided views can span more than int32 elements within one head.
    x = tl.load(
        Q + token * Q0 + head[:, None] * Q1 + d[None, :].to(tl.int64) * Q2,
        live[:, None],
        0.0,
    ).to(tl.float32)
    grouped = tl.reshape(x, (BLOCK_H, 4, 32))
    # Match cache_pack(index): multiplication by the rounded reciprocal of six.
    raw = tl.maximum(tl.max(tl.abs(grouped), 2), 6 * 2.0**-126) * (1.0 / 6.0)
    packed, exponent = _mxfp4_index_rows(grouped, raw, BLOCK_H)
    word = _ue8m0_word(exponent)
    row = token * 32 + head
    tl.store(
        V + row[:, None] * 64 + tl.arange(0, 64)[None, :],
        tl.where(live[:, None], packed, 0),
    )
    tl.store(S + row, tl.where(live, word, 0))
    weight = tl.load(W + token * W0 + head * W1, live, 0.0).to(tl.float32)
    tl.store(F + row, weight)


def _pack_index_q(q: torch.Tensor, weights: torch.Tensor, zero=None):
    """Write AMD's dense 32-head FP4 planes and FP32 weights without relayouts.

    ``zero`` is None or an int32 [tokens] tensor to fill with zeros.
    """
    tokens, heads, _ = q.shape
    if not 1 <= heads <= 32:
        raise ValueError("AMD CSA2 MXFP4 indexer supports 1..32 heads")
    values = torch.empty((tokens, 32, 64), dtype=torch.uint8, device=q.device)
    scales = torch.empty((tokens, 32), dtype=torch.int32, device=q.device)
    folded = torch.empty((tokens, 32), dtype=torch.float32, device=q.device)
    if tokens:
        _pack_index_queries_padded[(tokens, 8)](
            q,
            weights,
            values,
            scales,
            folded,
            folded if zero is None else zero,
            *q.stride(),
            *weights.stride(),
            heads,
            zero is not None,
            4,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return values, scales, folded


@triton.jit(do_not_specialize=["Q0", "Q1", "W0", "W1", "P0"])
def _rope_pack_index_queries(
    Q,
    POS,
    CS,
    W,
    V,
    S,
    F,
    Q0,
    Q1,
    W0,
    W1,
    P0,
    CS0,
    WEIGHT_SCALE,
    HEADS: tl.constexpr,
    ROTARY: tl.constexpr,
    MAX_POS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """RoPE then _pack_index_queries_padded of one token's BLOCK_H heads, bit
    for bit as the gfx950 in-place RoPE (gluon_dsv41_rope_inplace_gfx950:
    FP32 products rounded one by one, the sum, one BF16 rounding; positions
    past the table leave the row as it is) and the head weights' BF16 scaling
    write them for the pack to read."""
    token = tl.program_id(0).to(tl.int64)
    head = (tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.int64)
    live = head < HEADS
    d = tl.arange(0, 128)
    x = tl.load(Q + token * Q0 + head[:, None] * Q1 + d[None, :], live[:, None], 0.0)
    # Negative (padding) positions take row 0 of the table.
    position = tl.maximum(tl.load(POS + token * P0).to(tl.int64), 0)
    valid = position < MAX_POS
    FIRST: tl.constexpr = (128 - ROTARY) // 2
    pair = tl.arange(0, 64)
    rope = (pair >= FIRST) & valid
    j = tl.maximum(pair - FIRST, 0)
    cosine = tl.load(CS + position * CS0 + j, rope, 1.0)[None, :]
    sine = tl.load(CS + position * CS0 + ROTARY // 2 + j, rope, 0.0)[None, :]
    even, odd = tl.split(tl.reshape(x, (BLOCK_H, 64, 2)))
    e = even.to(tl.float32)
    o = odd.to(tl.float32)
    out_even = tl.where(rope[None, :], (e * cosine - o * sine).to(x.dtype), even)
    out_odd = tl.where(rope[None, :], (o * cosine + e * sine).to(x.dtype), odd)
    x = tl.reshape(tl.join(out_even, out_odd), (BLOCK_H, 128)).to(tl.float32)
    grouped = tl.reshape(x, (BLOCK_H, 4, 32))
    # Match cache_pack(index): multiplication by the rounded reciprocal of six.
    raw = tl.maximum(tl.max(tl.abs(grouped), 2), 6 * 2.0**-126) * (1.0 / 6.0)
    packed, exponent = _mxfp4_index_rows(grouped, raw, BLOCK_H)
    word = _ue8m0_word(exponent)
    row = token * 32 + head
    tl.store(
        V + row[:, None] * 64 + tl.arange(0, 64)[None, :],
        tl.where(live[:, None], packed, 0),
    )
    tl.store(S + row, tl.where(live, word, 0))
    weight = tl.load(W + token * W0 + head * W1, live, 0.0).to(tl.float32)
    weight = (weight * WEIGHT_SCALE).to(W.dtype.element_ty).to(tl.float32)
    tl.store(F + row, weight)


# Heads a program of the folded RoPE and pack (TOKENSPEED_DSV41_QPACK_HEADS).
_QPACK_HEADS = int(os.environ.get("TOKENSPEED_DSV41_QPACK_HEADS", "16"))


def rope_pack_index_q(q, positions, cos_sin_cache, weights, weight_scale):
    """The gfx950 scorer's packed index queries straight from the projections:
    ``rope_weights_inplace`` then ``_pack_index_q`` in one launch, bit for bit
    (PreparedIndexQuery of uint8 [T, 32, 64] codes and int32 [T, 32] scales;
    FP32 [T, 32] folded weights), q and weights left as they are.

    Args:
        q: BF16 [tokens, heads, 128] pre-RoPE queries, unit inner stride, 1..32
            heads; its last ``cos_sin_cache.shape[1]`` dims rotate (pairs
            interleaved).
        positions: Int32/int64 [tokens]; negative positions use row 0.
        cos_sin_cache: FP32 [max_positions, rotary_dim], cosine then sine.
        weights: BF16 [tokens, heads] unscaled head weights.
        weight_scale: The FP32 scale, applied before the BF16 rounding.
    """
    tokens, heads, dim = q.shape
    rotary = int(cos_sin_cache.shape[1])
    if (
        dim != 128
        or not 1 <= heads <= 32
        or q.stride(2) != 1
        or weights.shape != (tokens, heads)
        or cos_sin_cache.dtype != torch.float32
        or cos_sin_cache.stride(1) != 1
        or rotary % 2
        or not 0 < rotary <= 128
    ):
        raise ValueError("rope_pack_index_q needs [T, 1..32, 128] queries")
    values = torch.empty((tokens, 32, 64), dtype=torch.uint8, device=q.device)
    scales = torch.empty((tokens, 32), dtype=torch.int32, device=q.device)
    folded = torch.empty((tokens, 32), dtype=torch.float32, device=q.device)
    if tokens:
        block = min(32, _QPACK_HEADS)
        _rope_pack_index_queries[(tokens, triton.cdiv(32, block))](
            q,
            positions,
            cos_sin_cache,
            weights,
            values,
            scales,
            folded,
            q.stride(0),
            q.stride(1),
            *weights.stride(),
            positions.stride(0),
            cos_sin_cache.stride(0),
            float(weight_scale),
            heads,
            rotary,
            int(cos_sin_cache.shape[0]),
            block,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return PreparedIndexQuery(values, scales), folded


def _prepared_index_q(index_q, weights, zero=None):
    """The scorer's (values, scales, folded weights) of a PreparedIndexQuery
    (rope_pack_index_q's), or of BF16 queries packed here; ``zero`` as
    _pack_index_q's."""
    if not isinstance(index_q, PreparedIndexQuery):
        q, w, _shards = _index_gather_heads(index_q, weights, None)
        return _pack_index_q(q, w, zero)
    if zero is not None:
        zero.zero_()
    folded = weights if weights.dtype == torch.float32 else weights.float()
    return index_q.data, index_q.scales, folded.contiguous()


def _logical_from_scan(columns: torch.Tensor, candidate_blocks: torch.Tensor | None):
    if candidate_blocks is None:
        return columns
    block = candidate_blocks.gather(
        1, (columns // 8).clamp(max=candidate_blocks.shape[1] - 1)
    )
    logical = block.to(torch.int64) * 8 + columns % 8
    return torch.where(block >= 0, logical, torch.iinfo(torch.int64).max)


def select_rows_torch(logits, candidates, live_widths, topk, row_out, row_lens):
    """Write each row's top-``topk`` finite logits as position-sorted ids.

    Column c maps to logical row c, or ``candidates[q, c // 8] * 8 + c % 8``.
    ``live_widths`` (None or [Q]) bounds the columns a selector may read; the
    rest may be unwritten. This reference scans whole rows, so its callers
    fill the rest with -inf.
    Row q of ``row_out`` gets the ids ascending, then -1; ``row_lens`` the
    count. Equal-score boundary ties may pick any equivalent subset.
    """
    width = logits.shape[1]
    values_topk, columns = logits.topk(min(int(topk), width), dim=1, sorted=False)
    _write_selected_rows(values_topk, columns, candidates, row_out, row_lens)


def _write_selected_rows(values_topk, columns, candidates, row_out, row_lens):
    logical = _logical_from_scan(columns, candidates)
    packed = torch.where(
        values_topk > -torch.inf,
        logical,
        torch.iinfo(torch.int64).max,
    )
    ordered = packed.sort(dim=1).values
    ordered = ordered.masked_fill(ordered == torch.iinfo(torch.int64).max, -1)
    take = ordered.shape[1]
    row_out[:, :take].copy_(ordered.to(row_out.dtype))
    row_out[:, take:].fill_(-1)
    row_lens.copy_((values_topk > -torch.inf).sum(dim=1).to(row_lens.dtype))


def run_dsv41_csa2_index_topk(
    index_q,
    weights,
    index_cache,
    page_table,
    visible_lens,
    candidate_blocks,
    topk,
    candidate_topk,
    candidate_block_size,
    query_chunk_size,
    score_chunk_size,
    process_group,
    out,
    index_metadata,
    slots=None,
    *,
    launch_logits,
    select_rows,
    select_blocks,
    legacy_tiles,
):
    """Gather, score, and select CSA2 rows with shape-bounded, graph-safe scratch.

    ``launch_logits`` scores a tile of packed queries into FP32 logits and
    writes every column the selections read (-inf where nothing is scored);
    ``select_rows`` has the ``select_rows_torch`` contract and
    ``select_blocks`` the ``index_block_select`` contract. ``slots`` is a
    SelectionSlots for every query row, or None; its out receives the
    global_slots of the selected rows. ``legacy_tiles`` keeps the fixed 32MiB
    logits tiles and 256-query chunks instead of tiled_index_logit_rows.
    """
    if _two_level_route(
        page_table,
        index_cache,
        candidate_blocks,
        topk,
        process_group,
        launch_logits,
        candidate_topk,
    ):
        return run_dsv41_csa2_index_topk_two_level(
            index_q,
            weights,
            index_cache,
            page_table,
            visible_lens,
            candidate_blocks,
            topk,
            candidate_topk,
            candidate_block_size,
            query_chunk_size,
            score_chunk_size,
            process_group,
            out,
            index_metadata,
            slots,
        )
    del index_metadata
    out = _index_topk_outputs(
        index_q,
        weights,
        index_cache,
        page_table,
        visible_lens,
        candidate_blocks,
        topk,
        candidate_topk,
        candidate_block_size,
        query_chunk_size,
        score_chunk_size,
        process_group,
        out,
    )
    if index_cache.shape[2] != 68:
        raise ValueError("AMD Gluon CSA2 requires 68-byte MXFP4 index rows")
    if process_group is not None:
        raise ValueError("AMD Gluon CSA2 requires local or replicated index heads")
    # The shared contract requires eight-row candidate blocks.
    need = (
        int(candidate_blocks.shape[1]) * 8
        if candidate_blocks is not None
        else int(page_table.shape[1]) * _PAGE_SIZE
    )

    tokens = page_table.shape[0]
    row_out, row_lens, block_out, block_lens = out
    if not tokens or not page_table.shape[1] or need < 1:
        row_out.fill_(-1)
        row_lens.zero_()
        block_out.fill_(-1)
        block_lens.zero_()
        if slots is not None:
            slots.out.fill_(-1)
        return out

    # Arena pages have gaps between them but contiguous bytes within each page.
    # Flatten only the inner dimensions to preserve their storage and page stride.
    cache_2d = index_cache.flatten(1)
    if cache_2d.stride(1) != 1 or cache_2d.stride(0) % 16:
        # Flatten can retain a non-unit byte stride (for example [..., ::2]).
        # The scorers address adjacent page bytes, and the gfx1250 scorer
        # loads 16-byte row chunks, so normalize only those layouts. Runtime
        # arenas align index pages to 256 bytes and never take this copy.
        cache_2d = cache_2d.contiguous()
    query_chunk_size = int(query_chunk_size)
    budget = None
    if legacy_tiles:
        budget = _LOGITS_BUDGET_BYTES
        query_chunk_size = min(query_chunk_size, _QUERY_CHUNK_CAP)
    make_blocks = bool(candidate_topk)
    # Pack every query once (unless the query RoPE packed them); the pack
    # also zeroes unused block lengths.
    values, scales, folded = _prepared_index_q(
        index_q, weights, None if make_blocks else block_lens
    )
    # Every tile has the same width, so one logits buffer serves them all; a
    # short final tile scores into its leading rows.
    width = need
    score_query_tile = _score_query_tile(min(query_chunk_size, tokens), width, budget)
    # The scorers index a tile with int32 row offsets (query row times packed
    # query stride, and row times page-table width); keep both below 2**31.
    row_elems = max(values[0].numel(), int(page_table.shape[1]), 1)
    score_query_tile = max(1, min(score_query_tile, (2**31 - 1) // row_elems))
    logits_buffer = torch.empty(
        (score_query_tile, width), dtype=torch.float32, device=values.device
    )

    for start in range(0, tokens, query_chunk_size):
        end = min(start + query_chunk_size, tokens)
        table = page_table[start:end]
        if table.stride(0):
            table = table.contiguous()
        # Consumers bound raw int64 lengths before narrowing. A dense input
        # needs no launch here; preserve the previous strided-input support.
        visible = visible_lens[start:end].contiguous()
        candidates = (
            None
            if candidate_blocks is None
            else candidate_blocks[start:end].contiguous()
        )
        queries = end - start
        for query_begin in range(0, queries, score_query_tile):
            query_end = min(query_begin + score_query_tile, queries)
            output_begin = start + query_begin
            output_end = start + query_end
            tile_candidates = (
                None if candidates is None else candidates[query_begin:query_end]
            )
            tile_visible = visible[query_begin:query_end]
            logits = logits_buffer[: query_end - query_begin]
            launch_logits(
                values[output_begin:output_end],
                scales[output_begin:output_end],
                folded[output_begin:output_end],
                cache_2d,
                table[query_begin:query_end],
                tile_visible,
                tile_candidates,
                logits,
                score_chunk_size,
            )
            select_rows(
                logits,
                tile_candidates,
                # Full selection scores only each query's visible rows; the
                # rest of its page-table-capacity row is unwritten and must
                # not be read.
                tile_visible if tile_candidates is None else None,
                int(topk),
                row_out[output_begin:output_end],
                row_lens[output_begin:output_end],
            )
            if make_blocks:
                select_blocks(
                    logits,
                    tile_visible,
                    int(candidate_topk),
                    block_out[output_begin:output_end],
                    block_lens[output_begin:output_end],
                    visible_capacity=int(table.shape[1]) * _PAGE_SIZE,
                )
    if slots is not None:
        # One pass over every selected row writes the caller's slots directly.
        write_global_slots(
            row_out,
            slots.positions,
            slots.requests,
            slots.table,
            slots.ratio,
            slots.pages,
            slots.out,
        )
    return out


def launch_gfx950_logits(
    values, scales, w, cache_2d, table, visible, candidates, logits, score_chunk_size
):
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
        dsv41_index_logits_gfx950,
    )

    dsv41_index_logits_gfx950(
        values,
        scales,
        w,
        cache_2d,
        table,
        visible,
        candidates,
        logits,
        score_chunk_size,
    )


def launch_gfx1250_logits(
    values, scales, w, cache_2d, table, visible, candidates, logits, score_chunk_size
):
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsv41 import (
        dsv41_index_logits_gfx1250,
    )

    dsv41_index_logits_gfx1250(
        values,
        scales,
        w,
        cache_2d,
        table,
        visible,
        candidates,
        logits,
        score_chunk_size,
    )


def select_rows_gfx950(logits, candidates, live_widths, topk, row_out, row_lens):
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
        launch_gluon_dsv41_index_topk_select_gfx950,
    )

    launch_gluon_dsv41_index_topk_select_gfx950(
        logits, candidates, live_widths, topk, row_out, row_lens
    )


def select_blocks_gfx950(
    logits, visible, candidate_topk, block_out, block_lens, *, visible_capacity
):
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
        launch_gluon_dsv41_index_block_select_gfx950,
    )

    launch_gluon_dsv41_index_block_select_gfx950(
        logits, visible, candidate_topk, block_out, block_lens, visible_capacity
    )


def select_rows_gfx1250(logits, candidates, live_widths, topk, row_out, row_lens):
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsv41 import (
        launch_gluon_dsv41_index_topk_select_gfx1250,
    )

    launch_gluon_dsv41_index_topk_select_gfx1250(
        logits, candidates, live_widths, topk, row_out, row_lens
    )


def run_dsv41_csa2_index_topk_two_level(
    index_q,
    weights,
    index_cache,
    page_table,
    visible_lens,
    candidate_blocks,
    topk,
    candidate_topk,
    candidate_block_size,
    query_chunk_size,
    score_chunk_size,
    process_group,
    out,
    index_metadata,
    slots=None,
    *,
    next_n=6,
):
    """Two-level CSA2 selection on gfx950, vLLM's decode indexer mechanism.

    Full-scan and candidate-source layers: the walk32 walk
    (``dsv41_index_walk32_gfx950``: keys read once for ``next_n``
    consecutive rows, the 8-row block maxima of every row) then one fused
    select a row (``dsv41_index_two_level_select_gfx950``: a bucketed
    superset of the ``topk`` best blocks, the source's ``candidate_topk``
    candidate blocks, the kept blocks' rows rescored with the walk's
    arithmetic and the ``topk`` best selected exactly). A row's ``topk`` best
    rows lie in its ``topk`` best blocks, so the result is the exact top
    ``topk`` of the walk's logits (ties to the lower position); against the
    one-level scorer's logits only rows tied with the boundary within their
    rounding can differ. Consumers (``candidate_blocks`` given) score their
    candidate blocks' rows with the walk's arithmetic
    (``dsv41_index_cand32_gfx950``) and select with the one-level selector.
    Any row order is exact; decode
    rows (``next_n`` a request, request-major) read each key once per
    request.
    """
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer_two_level import (
        dsv41_index_two_level_select_gfx950,
        two_level_short_keys,
        walk_writes_order,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer_walk32 import (
        dsv41_index_cand32_gfx950,
        dsv41_index_walk32_gfx950,
    )

    del index_metadata
    out = _index_topk_outputs(
        index_q,
        weights,
        index_cache,
        page_table,
        visible_lens,
        candidate_blocks,
        topk,
        candidate_topk,
        candidate_block_size,
        query_chunk_size,
        score_chunk_size,
        process_group,
        out,
    )
    if index_cache.shape[2] != 68:
        raise ValueError("AMD Gluon CSA2 requires 68-byte MXFP4 index rows")
    if process_group is not None:
        raise ValueError("AMD Gluon CSA2 requires local or replicated index heads")
    row_out, row_lens, block_out, block_lens = out
    tokens = page_table.shape[0]
    if not tokens or not page_table.shape[1]:
        row_out.fill_(-1)
        row_lens.zero_()
        block_out.fill_(-1)
        block_lens.zero_()
        if slots is not None:
            slots.out.fill_(-1)
        return out
    cache_2d = index_cache.flatten(1)
    if cache_2d.stride(1) != 1 or cache_2d.stride(0) % 16:
        cache_2d = cache_2d.contiguous()
    make_blocks = bool(candidate_topk)
    values, scales, folded = _prepared_index_q(
        index_q, weights, None if make_blocks else block_lens
    )
    visible = visible_lens.to(torch.int32).contiguous()
    table = page_table if page_table.stride(1) == 1 else page_table.contiguous()
    if candidate_blocks is not None:
        cand = candidate_blocks.to(torch.int32).contiguous()
        logits = torch.empty(
            (tokens, cand.shape[1] * 8), dtype=torch.float32, device=values.device
        )
        dsv41_index_cand32_gfx950(
            values, scales, folded, cache_2d, table, visible, cand, logits
        )
        select_rows_gfx950(logits, cand, None, int(topk), row_out, row_lens)
    else:
        columns = int(table.shape[1]) * _PAGE_SIZE
        blocks = columns // 8
        # Rows of few keys (two_level_short_keys): the walk also writes their
        # keys' logits and the select reads those instead of rescoring; the
        # buffer is as wide as a short row can be here.
        short = two_level_short_keys(make_blocks)
        if table.stride(0) == 0 and columns > short:
            # A prefill window (consecutive positions, its table as wide as
            # its last row's history) takes short rows only when all of them
            # are short: one whose first rows alone are short pays the token
            # buffer for them and gains less (the prefill route grid).
            short = 0
        width = min(short, columns)
        # Rows a tile: the FP32 block maxima (and short rows' logits) of a
        # tile's rows within the one-level path's peak scratch
        # (tiled_index_logit_bytes), whole groups of next_n rows. Decode
        # calls reach here only when all rows fit (_two_level_route); a long
        # prefill window runs in tiles.
        tile = tiled_index_logit_bytes(tokens, columns) // ((blocks + width) * 4)
        # All rows in one tile when they fit (the token logits can fill the
        # one-level peak to the row); else whole groups of next_n rows.
        tile = tokens if tile >= tokens else max(next_n, tile // next_n * next_n)
        block_max = torch.empty(
            (min(tile, tokens), blocks), dtype=torch.float32, device=values.device
        )
        shared = table.stride(0) == 0
        tokens_buf = (
            torch.empty(
                (min(tile, tokens), width), dtype=torch.float32, device=values.device
            )
            if short
            else None
        )
        for start in range(0, tokens, tile):
            end = min(start + tile, tokens)
            maxima = block_max[: end - start]
            order = (
                torch.empty((end - start,), dtype=torch.int32, device=values.device)
                if walk_writes_order(end - start, shared)
                else None
            )
            dsv41_index_walk32_gfx950(
                values[start:end],
                scales[start:end],
                folded[start:end],
                cache_2d,
                table[start:end],
                visible[start:end],
                maxima,
                next_n,
                # A prefill window (shared table): fixed 64-page segments.
                seg_tiles=64 if shared else 0,
                tokens=None if tokens_buf is None else tokens_buf[: end - start],
                order=order,
                short_keys=short,
            )
            dsv41_index_two_level_select_gfx950(
                values[start:end],
                scales[start:end],
                folded[start:end],
                cache_2d,
                table[start:end],
                visible[start:end],
                maxima,
                row_out[start:end, : int(topk)],
                row_lens[start:end],
                block_out[start:end] if make_blocks else None,
                block_lens[start:end] if make_blocks else None,
                min(int(candidate_topk), blocks),
                tokens=None if tokens_buf is None else tokens_buf[: end - start],
                order=order,
                short_keys=short,
            )
    if slots is not None:
        write_global_slots(
            row_out,
            slots.positions,
            slots.requests,
            slots.table,
            slots.ratio,
            slots.pages,
            slots.out,
        )
    return out
