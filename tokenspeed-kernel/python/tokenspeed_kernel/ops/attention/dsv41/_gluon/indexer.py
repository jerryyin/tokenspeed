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
from tokenspeed_kernel.ops.attention.dsv41.triton import (
    _index_gather_heads,
    _index_topk_outputs,
    _mxfp4_index_rows,
    _ue8m0_word,
)

_PAGE_SIZE = 64
# Transient FP32 logits budget of one score tile. Heads are gathered once per
# API chunk (at most 256 queries); only score/selection work is split at wider
# histories. The width is the page-table capacity, not the live history (no
# host read of device lengths), so a 32 MiB budget left 8-query tiles at a
# 1M-column decode table: an eager verify step (e.g. a mixed round's decode
# rows) ran its rows as dozens of launches, the row select one 1,024-thread
# workgroup per query on 256 CUs. 1 GiB keeps a 256-query chunk in one tile
# up to 1,048,576 columns (4 B x 256 x 1,048,576); wider tables still tile.
# The DeepSeek V4.1 KV recipe's workspace_bytes reserves this tile.
_LOGITS_BUDGET_BYTES = 1 << 30
# A captured step (a decode or verify graph) scores every row of its API chunk
# (at most 256) in one tile: at a 1M-column page-table capacity the 32 MiB
# budget leaves 8-query tiles that run one after another. The tile is a
# graph-pool allocation, so the startup CUDA-graph probe (cudagraph_memory)
# measures it and charges it against the KV pool: 4 B x rows x capacity, for
# example 805 MB at 192 rows x 1,048,576 columns. Ids and lengths equal the
# tiled path's: tiles only partition rows, and every row is scored and
# selected by the same kernels.
_GRAPH_LOGITS_BUDGET_BYTES = 1 << 30
_FP32_BYTES = 4
_BLOCK_ROWS = 8

# Two-level selection (scorers that provide block maxima, gfx950): a walk
# keeps each 8-row block's maximum logit instead of the [rows, columns]
# logits. A row's top-k rows lie in its top-k blocks
# (``select_rows_two_level_torch``), so the selector picks those blocks, the
# candidate scorer rescores their rows with the same arithmetic and the
# selector picks the rows exactly.
# The design follows amd_kernels' indexer_mxfp4_h32_d128_top512 (Apache-2.0).
# ``decode`` takes it for decode/verify Full calls (index metadata without
# prefill history runs), ``all`` for every Full call, ``off`` (default) never:
# served at DEP8 C=1024 its walk took 1,265 us against the 425 us expected
# and the step proxy read x0.978, so the campaign branch reverted it.
_TWO_LEVEL_MODES = ("decode", "all", "off")
_TWO_LEVEL_MODE = os.environ.get("TOKENSPEED_DSV41_INDEX_TWO_LEVEL", "off")
if _TWO_LEVEL_MODE not in _TWO_LEVEL_MODES:
    raise ValueError(
        f"TOKENSPEED_DSV41_INDEX_TWO_LEVEL must be one of {_TWO_LEVEL_MODES}, "
        f"got {_TWO_LEVEL_MODE!r}"
    )
# Rows of at most this many columns (page-table capacity) keep one level:
# rescoring a row's top-k blocks costs 8 x topk columns.
_TWO_LEVEL_MIN_COLUMNS = 32768


def _logits_budget_bytes() -> int:
    """The FP32 logits budget of this launch: wider while a graph is captured."""
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return max(_LOGITS_BUDGET_BYTES, _GRAPH_LOGITS_BUDGET_BYTES)
    return _LOGITS_BUDGET_BYTES


def _score_query_tile(queries: int, width: int, budget: int | None = None) -> int:
    """Fit as many queries as possible in one bounded FP32 logits tile."""
    budget = _LOGITS_BUDGET_BYTES if budget is None else int(budget)
    return min(
        queries,
        max(1, budget // (width * _FP32_BYTES)),
    )


def _own_history_hint(select_rows, candidates, table):
    """Keyword arguments telling ``select_rows`` its Full tile's rows each read
    their own request's history.

    A tile whose page table is one broadcast row (a prefill window: stride 0)
    or that selects candidate columns passes nothing, nor does a selector
    without the ``balances_own_history`` attribute; the hint only lets a
    selector choose how it splits rows of unequal live widths (the ids are
    the same).
    """
    if (
        candidates is not None
        or table.stride(0) == 0
        or not getattr(select_rows, "balances_own_history", False)
    ):
        return {}
    return {"own_history": True}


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


def block_maxima_torch(logits, live_widths):
    """Row q's 8-column block maxima over its first ``live_widths[q]`` columns.

    Returns FP32 [Q, width // 8] maxima (-inf for a block with no finite
    logit or past the live width) and int32 [Q] block counts
    ``min(ceil(live / 8), width // 8)``. The maximum is taken in the
    selector's order (``_order_keys``): -0.0 ranks below +0.0, NaN is
    unscored, so the maximum is one of the block's logits bit for bit.
    """
    queries, width = logits.shape
    blocks = width // _BLOCK_ROWS
    columns = torch.arange(blocks * _BLOCK_ROWS, device=logits.device)
    live = live_widths.to(torch.int64).clamp(0, blocks * _BLOCK_ROWS)
    values = logits[:, : blocks * _BLOCK_ROWS]
    values = values.masked_fill(
        (columns[None, :] >= live[:, None]) | ~(values > -torch.inf), -torch.inf
    )
    keys = _order_keys(values).view(queries, blocks, _BLOCK_ROWS).amax(dim=2)
    counts = ((live + _BLOCK_ROWS - 1) // _BLOCK_ROWS).clamp(max=blocks)
    return _order_values(keys), counts.to(torch.int32)


def _order_keys(values):
    # The selector's monotone FP32 -> integer map, in int64.
    bits = values.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    return torch.where(bits >= 1 << 31, bits ^ 0xFFFFFFFF, bits ^ (1 << 31))


def _order_values(keys):
    bits = torch.where(keys >= 1 << 31, keys ^ (1 << 31), keys ^ 0xFFFFFFFF)
    return (
        torch.where(bits >= 1 << 31, bits - (1 << 32), bits)
        .to(torch.int32)
        .view(torch.float32)
    )


def select_rows_ordered_torch(values, candidates, live_widths, topk, row_out, row_lens):
    """``select_rows_torch`` with the gfx950 selector's order: larger order
    key first, then the lower column (equal logits keep the lowest columns)."""
    queries, width = values.shape
    values = values.clone()
    if live_widths is not None:
        live = live_widths.to(torch.int64).clamp(0, width)
        columns = torch.arange(width, device=values.device)
        values.masked_fill_(columns[None, :] >= live[:, None], -torch.inf)
    values.masked_fill_(~(values > -torch.inf), -torch.inf)
    take = min(int(topk), width)
    order = torch.sort(_order_keys(values), dim=1, descending=True, stable=True)
    columns = order.indices[:, :take]
    _write_selected_rows(
        values.gather(1, columns), columns, candidates, row_out, row_lens
    )


def select_rows_two_level_torch(logits, live_widths, topk, row_out, row_lens):
    """The two-level chain over full logits; the same ids as one level.

    Selects each row's ``topk`` best 8-column blocks by block maximum, then
    its ``topk`` best columns among those blocks' columns, both with
    ``select_rows_ordered_torch``. Exact: order columns by (order key
    descending, column ascending). A block's best column is its first column
    of maximal key, so ordering blocks by (maximum descending, block
    ascending) orders their best columns. A column whose block is not among
    the top ``topk`` blocks has the ``topk`` better blocks' best columns
    ahead of it, so it is not among the top ``topk`` columns; every top
    column is rescored. Rows with fewer than ``topk`` finite blocks keep them
    all. The ids, their order, the boundary ties and the lengths equal
    ``select_rows_ordered_torch`` over the whole row.
    """
    queries = logits.shape[0]
    if live_widths is None:
        live_widths = torch.full((queries,), logits.shape[1], device=logits.device)
    block_max, counts = block_maxima_torch(logits, live_widths)
    keep = min(int(topk), block_max.shape[1])
    block_ids = torch.empty((queries, keep), dtype=torch.int32, device=logits.device)
    block_lens = torch.empty((queries,), dtype=torch.int32, device=logits.device)
    select_rows_ordered_torch(block_max, None, counts, keep, block_ids, block_lens)
    rescored = _candidate_logits_torch(logits, live_widths, block_ids)
    select_rows_ordered_torch(rescored, block_ids, None, topk, row_out, row_lens)


def _candidate_logits_torch(logits, live_widths, block_ids):
    # Column c of a row's candidates is logits column block_ids[c // 8] * 8 +
    # c % 8; -inf for a -1 block or a column past the live width, as the
    # candidate scorer writes it.
    lane = torch.arange(_BLOCK_ROWS, device=logits.device)
    columns = block_ids.to(torch.int64)[:, :, None] * _BLOCK_ROWS + lane
    columns = columns.flatten(1)
    values = logits.gather(1, columns.clamp(0, logits.shape[1] - 1))
    live = live_widths.to(torch.int64).clamp(0, logits.shape[1])
    return values.masked_fill(
        (block_ids.to(torch.int64).repeat_interleave(_BLOCK_ROWS, dim=1) < 0)
        | (columns >= live[:, None]),
        -torch.inf,
    )


def _two_level_applies(
    mode, candidate_blocks, need, topk, index_metadata, launch_block_scores
):
    """Whether a Full call selects its rows from block maxima (two levels)."""
    if launch_block_scores is None or mode == "off" or candidate_blocks is not None:
        return False
    if need < _TWO_LEVEL_MIN_COLUMNS or need % _BLOCK_ROWS or int(topk) > 512:
        return False
    if mode == "all":
        return True
    # Decode and verify windows carry index metadata whose rows may each
    # address their own history (no prefill history runs).
    return index_metadata is not None and (
        getattr(index_metadata, "history_rows", ()) is None
    )


def _select_two_level(
    values,
    scales,
    folded,
    cache_2d,
    table,
    visible,
    topk,
    candidate_topk,
    row_out,
    row_lens,
    block_out,
    block_lens,
    score_chunk_size,
    launch_block_scores,
    launch_logits,
    select_rows,
    select_blocks_from_maxima,
):
    """One query tile of the two-level chain (``select_rows_two_level_torch``).

    ``launch_block_scores`` writes the tile's 8-row block maxima and counts;
    ``select_rows`` picks each row's ``topk`` best blocks; ``launch_logits``
    rescores their rows as candidate columns and ``select_rows`` picks the
    rows. A candidate source then pins each row's newest block and selects
    ``candidate_topk`` blocks from the same maxima
    (``select_blocks_from_maxima``, the ``index_block_select`` contract).
    """
    queries = values.shape[0]
    device = values.device
    blocks = int(table.shape[1]) * _PAGE_SIZE // _BLOCK_ROWS
    keep = min(topk, blocks)
    block_max = torch.empty((queries, blocks), dtype=torch.float32, device=device)
    block_count = torch.empty((queries,), dtype=torch.int32, device=device)
    launch_block_scores(
        values, scales, folded, cache_2d, table, visible, block_max, block_count
    )
    block_ids = torch.empty((queries, keep), dtype=torch.int32, device=device)
    kept = torch.empty((queries,), dtype=torch.int32, device=device)
    select_rows(block_max, None, block_count, keep, block_ids, kept)
    logits = torch.empty(
        (queries, keep * _BLOCK_ROWS), dtype=torch.float32, device=device
    )
    launch_logits(
        values,
        scales,
        folded,
        cache_2d,
        table,
        visible,
        block_ids,
        logits,
        score_chunk_size,
    )
    select_rows(logits, block_ids, None, topk, row_out, row_lens)
    if candidate_topk:
        select_blocks_from_maxima(
            block_max,
            block_count,
            visible,
            candidate_topk,
            block_out,
            block_lens,
            visible_capacity=int(table.shape[1]) * _PAGE_SIZE,
        )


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
    launch_logits,
    select_rows,
    select_blocks,
    launch_block_scores=None,
    select_blocks_from_maxima=None,
):
    """Gather, score, and select CSA2 rows with shape-bounded, graph-safe scratch.

    ``launch_logits`` scores a tile of packed queries into FP32 logits and
    writes every column the selections read (-inf where nothing is scored);
    ``select_rows`` has the ``select_rows_torch`` contract and
    ``select_blocks`` the ``index_block_select`` contract.
    ``launch_block_scores`` (None: one level only) writes a tile's 8-row
    block maxima and counts (``block_maxima_torch`` of the logits
    ``launch_logits`` would write) and ``select_blocks_from_maxima`` selects
    candidate blocks from them; ``_two_level_applies`` picks the two-level
    chain (``_select_two_level``), which selects the same ids.
    """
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

    tokens = index_q.shape[0]
    row_out, row_lens, block_out, block_lens = out
    if not tokens or not page_table.shape[1] or need < 1:
        row_out.fill_(-1)
        row_lens.zero_()
        block_out.fill_(-1)
        block_lens.zero_()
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
    query_chunk_size = min(int(query_chunk_size), 256)
    make_blocks = bool(candidate_topk)
    # Pack every query once; the pack also zeroes unused block lengths.
    q, w, _shards = _index_gather_heads(index_q, weights, process_group)
    values, scales, folded = _pack_index_q(q, w, None if make_blocks else block_lens)
    budget = _logits_budget_bytes()
    two_level = _two_level_applies(
        _TWO_LEVEL_MODE,
        candidate_blocks,
        need,
        topk,
        index_metadata,
        launch_block_scores,
    )
    del index_metadata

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
        if two_level:
            # Scratch per row: block maxima plus the rescored candidate rows.
            tile_width = need // _BLOCK_ROWS + min(int(topk), need // _BLOCK_ROWS) * 8
            tile = _score_query_tile(queries, tile_width, budget)
            for begin in range(start, end, tile):
                stop = min(begin + tile, end)
                _select_two_level(
                    values[begin:stop],
                    scales[begin:stop],
                    folded[begin:stop],
                    cache_2d,
                    table[begin - start : stop - start],
                    visible[begin - start : stop - start],
                    int(topk),
                    int(candidate_topk),
                    row_out[begin:stop],
                    row_lens[begin:stop],
                    block_out[begin:stop],
                    block_lens[begin:stop],
                    score_chunk_size,
                    launch_block_scores,
                    launch_logits,
                    select_rows,
                    select_blocks_from_maxima,
                )
            continue
        width = need
        score_query_tile = _score_query_tile(queries, width, budget)
        for query_begin in range(0, queries, score_query_tile):
            query_end = min(query_begin + score_query_tile, queries)
            output_begin = start + query_begin
            output_end = start + query_end
            tile_candidates = (
                None if candidates is None else candidates[query_begin:query_end]
            )
            tile_visible = visible[query_begin:query_end]
            tile_queries = query_end - query_begin
            logits = torch.empty(
                (tile_queries, width), dtype=torch.float32, device=q.device
            )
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
                **_own_history_hint(select_rows, tile_candidates, table),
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


def launch_gfx950_block_scores(
    values, scales, w, cache_2d, table, visible, block_max, block_count
):
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
        dsv41_index_block_scores_gfx950,
    )

    dsv41_index_block_scores_gfx950(
        values, scales, w, cache_2d, table, visible, block_max, block_count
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


def select_rows_gfx950(
    logits, candidates, live_widths, topk, row_out, row_lens, *, own_history=False
):
    # Splits long rows over column slices when few rows would leave most
    # compute units idle (split_select_slices_gfx950); otherwise one launch.
    # Own-history rows (decode and verify) of unequal live widths take the
    # balanced slice count under TOKENSPEED_DSV41_INDEX_BALANCED_SELECT=1
    # (balanced_select_slices_gfx950). All give the same ids, order and lengths.
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
        launch_gluon_dsv41_index_topk_select_split_gfx950,
    )

    launch_gluon_dsv41_index_topk_select_split_gfx950(
        logits,
        candidates,
        live_widths,
        topk,
        row_out,
        row_lens,
        own_history=own_history,
    )


select_rows_gfx950.balances_own_history = True


def select_blocks_gfx950(
    logits, visible, candidate_topk, block_out, block_lens, *, visible_capacity
):
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
        launch_gluon_dsv41_index_block_select_gfx950,
    )

    launch_gluon_dsv41_index_block_select_gfx950(
        logits, visible, candidate_topk, block_out, block_lens, visible_capacity
    )


def select_blocks_maxima_gfx950(
    block_max,
    block_count,
    visible,
    candidate_topk,
    block_out,
    block_lens,
    *,
    visible_capacity,
):
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
        launch_gluon_dsv41_index_block_select_maxima_gfx950,
    )

    launch_gluon_dsv41_index_block_select_maxima_gfx950(
        block_max,
        block_count,
        visible,
        candidate_topk,
        block_out,
        block_lens,
        visible_capacity,
    )


def select_rows_gfx1250(logits, candidates, live_widths, topk, row_out, row_lens):
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsv41 import (
        launch_gluon_dsv41_index_topk_select_gfx1250,
    )

    launch_gluon_dsv41_index_topk_select_gfx1250(
        logits, candidates, live_widths, topk, row_out, row_lens
    )
