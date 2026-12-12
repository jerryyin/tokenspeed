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

"""Eight-wave DeepSeek V4.1 selected attention for GFX950 (opt-in).

The work decomposition follows the 64-head sparse MLA decode of the
Apache-2.0 amd-kernels package (``attention/sparse_mla_decode_fp8kv_h64_d512_rot64``,
``kernel_hg.py``, commit ``528ec21d5faf626ed3eef76f130d473b9a237875``, the
kernel vLLM's DeepSeek V4.1 ROCm backend calls): one workgroup serves all 64
heads of a query row in one pass over the row's selected keys, a row's slot
list is staged once in LDS, and 64-key tiles are gathered by global -> LDS
DMA (``global_load_lds``) into a ring of LDS slots two tiles ahead of the
tile being attended, so no wave waits on a key row it is about to use. No
code is taken from it: that kernel is FlyDSL over a per-tensor E4M3 cache
with FP8 queries and warp-specialized QK / PV waves; this one is Gluon over
TokenSpeed's page-planar caches and keeps the fused kernel's numerics.

What differs from ``selected.py``'s all-heads pass:

- Eight waves (two a SIMD) instead of four. Wave (g, k) owns heads
  16 g .. 16 g + 15 and, for QK, keys 32 k .. 32 k + 31 of each tile; for PV
  the pair (g, 0), (g, 1) splits the 512 value dims. The score MFMA layout is
  ``warps_per_cta=[4, 2]``; the row max and the P operand cross the pair
  through LDS. Each wave holds a quarter of a 16-head row's queries and
  accumulators less than the four-wave pass does, which keeps it at most 256
  registers.
- Raw cache bytes (E4M3 + E8M0 SWA rows, E2M1 + E4M3 global rows) land in
  LDS by DMA; the waves dequantize a tile from LDS into the BF16 tile all
  waves read, exactly as the four-wave pass dequantizes from registers.
  The dequantized values, the BF16 P, the FP32 online softmax with the sink,
  the inverse RoPE epilogue and the FP32 split partials are the four-wave
  pass's, so the unchanged reduce kernel merges splits.
- Every head is computed (no zero-query shortcut): the launcher selects this
  kernel only for 64-head blocks.
- A row with no selected key loads no query and no key and stores zeros.

GPU-unmeasured: ``launch_gluon_dsv41_selected_attention_gfx950`` takes it
only with ``waves=True`` or ``TOKENSPEED_DSV41_SELECTED_WAVES=1``.

With ``Q_ROPE`` (the RoPE width; the launcher's ``query_cos_sin``) the grid
kernel also rotates the queries' RoPE tail in its prologue, bit for bit as the
separate ``rope_inplace`` launch before it would (``rope_tail_bf16``), as
vLLM's decode does in a kernel that already touches the query. Only the
query prologue (``_quantize_queries_fp8``, ``_row_queries_rope``) changes; the
main loop and the epilogue do not.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon, tl
from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.rope import (
    rope_tail_cos_sin,
    rope_tail_rotate,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.selected import (
    _dequant_global_rows,
    _store_all_heads_chunk,
)

__all__ = [
    "gluon_dsv41_selected_attention_persistent_gfx950",
    "gluon_dsv41_selected_attention_waves_gfx950",
    "PERSISTENT_CTAS",
    "PERSISTENT_MAX_ROWS",
    "PERSISTENT_XCDS",
    "WAVES_NUM_WARPS",
]

# Two waves per SIMD; each must stay within 256 registers.
WAVES_NUM_WARPS = 8


@gluon.jit
def _stage_ids(
    slots, slot_row, bound, width, capacity, TILES: gl.constexpr, LAYOUT: gl.constexpr
):
    """The row's slot list in LDS as [TILES, 64] (one load, one store): the
    slot, or -1 past ``bound`` / ``width`` and for slots outside the cache."""
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    positions = gl.arange(0, TILES * 64, layout=LAYOUT)
    in_range = (positions < bound) & (positions < width)
    slot = gl.load(slots + slot_row + positions, mask=in_range, other=-1)
    valid = in_range & (slot >= 0) & (slot < capacity)
    ids = gl.allocate_shared_memory(gl.int32, [TILES * 64], flat)
    ids.store(gl.where(valid, slot, -1))
    return ids.reinterpret(gl.int32, [TILES, 64], flat)


@gluon.jit
def _load_ids(slots, slot_row, width, TILES: gl.constexpr, LAYOUT: gl.constexpr):
    """``_stage_ids``'s load alone (issued, not waited for): the row's slots
    at positions 0 .. TILES * 64 - 1. The load is not masked (positions are
    clamped into the row, width >= 1), so it needs no length and no branch
    splits it from the loads issued after it: a wait for it need not wait
    for them."""
    positions = gl.arange(0, TILES * 64, layout=LAYOUT)
    return gl.load(slots + slot_row + gl.minimum(positions, width - 1))


@gluon.jit
def _store_ids(
    slot, bound, width, capacity, TILES: gl.constexpr, LAYOUT: gl.constexpr
):
    """``_stage_ids``'s store of ``_load_ids``'s slots: [TILES, 64] in LDS,
    -1 past ``bound`` / ``width`` and for slots outside the cache."""
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    positions = gl.arange(0, TILES * 64, layout=LAYOUT)
    in_range = (positions < bound) & (positions < width)
    valid = in_range & (slot >= 0) & (slot < capacity)
    ids = gl.allocate_shared_memory(gl.int32, [TILES * 64], flat)
    ids.store(gl.where(valid, slot, -1))
    return ids.reinterpret(gl.int32, [TILES, 64], flat)


@gluon.jit
def _copy_tile(
    base,
    page_stride,
    ids_row,
    ring_values,
    ring_scales,
    ring_slot,
    ROW_BYTES: gl.constexpr,
    HALF_BYTES: gl.constexpr,
    SCALE_PLANE: gl.constexpr,
    SCALE_BYTES: gl.constexpr,
    VALUE_DMA: gl.constexpr,
    SCALE_DMA: gl.constexpr,
):
    """``_issue_tile``'s five copies a lane for one cache format (its row,
    half, scale-plane and scale sizes as constants), not committed."""
    row_layout: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, VALUE_DMA))
    scale_row_layout: gl.constexpr = gl.SliceLayout(1, SCALE_DMA)
    slot = gl.maximum(ids_row.load(row_layout), 0)
    halves = gl.arange(0, 2, layout=gl.SliceLayout(0, gl.SliceLayout(2, VALUE_DMA)))
    cols = gl.arange(0, 256, layout=gl.SliceLayout(0, gl.SliceLayout(1, VALUE_DMA)))
    row_base = (slot // 64).to(tl.int64) * page_stride + (slot % 64) * ROW_BYTES
    offsets = (
        row_base[:, None, None]
        + (halves * HALF_BYTES)[None, :, None]
        + cols[None, None, :]
    )
    gl.amd.cdna4.async_copy.global_load_to_shared(
        ring_values.index(ring_slot), base + offsets
    )
    s_slot = gl.maximum(ids_row.load(scale_row_layout), 0)
    s_cols = gl.arange(0, 32, layout=gl.SliceLayout(0, SCALE_DMA))
    s_base = (
        (s_slot // 64).to(tl.int64) * page_stride
        + SCALE_PLANE
        + (s_slot % 64) * SCALE_BYTES
    )
    gl.amd.cdna4.async_copy.global_load_to_shared(
        ring_scales.index(ring_slot),
        base + s_base[:, None] + (s_cols % SCALE_BYTES)[None, :],
    )


@gluon.jit
def _issue_tile(
    swa_cache,
    swa_page_stride,
    swa_ids,
    global_cache,
    global_page_stride,
    global_ids,
    tile,
    tiles,
    tile_begin,
    swa_tiles,
    ring_values,
    ring_scales,
    ring_slot,
    HAS_GLOBAL: gl.constexpr,
    SWA_TILES: gl.constexpr,
    GLOBAL_TILES: gl.constexpr,
    VALUE_DMA: gl.constexpr,
    SCALE_DMA: gl.constexpr,
    BRANCH: gl.constexpr = False,
):
    """DMA this split's tile ``tile`` into ring slot ``ring_slot`` and commit
    it as one group: values [64, 2, 256] (a row's two 256-byte halves) and
    scales [64, 32]. ``BRANCH``: the SWA / global choice (uniform: the tile
    index) as a branch, each side reading its own slot list once with its
    row sizes as constants (``_copy_tile``), instead of reading both slot
    lists and selecting a lane at a time; each side issues the same five
    copies a lane.

    SWA rows fill both halves (512 E4M3 bytes) and the first 16 scale bytes;
    global rows fill half 0 (256 E2M1 bytes) and 32 E4M3 scale bytes, and
    their half 1 and SWA's scale bytes 16..31 repeat what the row already
    loads. Every tile so issues the same five copies a lane, unmasked and
    without a branch (a row that is not selected copies slot 0, a tile past
    the split repeats its last tile): ``wait_group(1)`` then keeps the next
    tile in flight, since the wait count is per group of copies.
    """
    absolute = tile_begin + gl.minimum(tile, gl.maximum(tiles - 1, 0))
    is_swa = absolute < swa_tiles
    row_layout: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, VALUE_DMA))
    scale_row_layout: gl.constexpr = gl.SliceLayout(1, SCALE_DMA)
    if BRANCH:
        swa_copy = is_swa
        if not HAS_GLOBAL:
            swa_copy = True
        if swa_copy:
            _copy_tile(
                swa_cache,
                swa_page_stride,
                swa_ids.index(gl.minimum(absolute, SWA_TILES - 1)),
                ring_values,
                ring_scales,
                ring_slot,
                512,
                256,
                64 * 512,
                16,
                VALUE_DMA,
                SCALE_DMA,
            )
        else:
            _copy_tile(
                global_cache,
                global_page_stride,
                global_ids.index(
                    gl.minimum(gl.maximum(absolute - swa_tiles, 0), GLOBAL_TILES - 1)
                ),
                ring_values,
                ring_scales,
                ring_slot,
                256,
                0,
                64 * 256,
                32,
                VALUE_DMA,
                SCALE_DMA,
            )
        gl.amd.cdna4.async_copy.commit_group()
    else:
        swa_tile = gl.minimum(absolute, SWA_TILES - 1)
        slot = swa_ids.index(swa_tile).load(row_layout)
        s_slot = swa_ids.index(swa_tile).load(scale_row_layout)
        base = swa_cache
        page_stride = swa_page_stride
        row_bytes = 512
        half_bytes = 256
        scale_plane = 64 * 512
        scale_bytes = 16
        if HAS_GLOBAL:
            global_tile = gl.minimum(gl.maximum(absolute - swa_tiles, 0), GLOBAL_TILES - 1)
            slot = gl.where(is_swa, slot, global_ids.index(global_tile).load(row_layout))
            s_slot = gl.where(
                is_swa, s_slot, global_ids.index(global_tile).load(scale_row_layout)
            )
            base = gl.where(is_swa, swa_cache, global_cache)
            page_stride = gl.where(is_swa, swa_page_stride, global_page_stride)
            row_bytes = gl.where(is_swa, 512, 256)
            half_bytes = gl.where(is_swa, 256, 0)
            scale_plane = gl.where(is_swa, 64 * 512, 64 * 256)
            scale_bytes = gl.where(is_swa, 16, 32)
        slot = gl.maximum(slot, 0)
        halves = gl.arange(0, 2, layout=gl.SliceLayout(0, gl.SliceLayout(2, VALUE_DMA)))
        cols = gl.arange(0, 256, layout=gl.SliceLayout(0, gl.SliceLayout(1, VALUE_DMA)))
        row_base = (slot // 64).to(tl.int64) * page_stride + (slot % 64) * row_bytes
        offsets = (
            row_base[:, None, None]
            + (halves * half_bytes)[None, :, None]
            + cols[None, None, :]
        )
        gl.amd.cdna4.async_copy.global_load_to_shared(
            ring_values.index(ring_slot), base + offsets
        )
        s_slot = gl.maximum(s_slot, 0)
        s_cols = gl.arange(0, 32, layout=gl.SliceLayout(0, SCALE_DMA))
        s_base = (
            (s_slot // 64).to(tl.int64) * page_stride
            + scale_plane
            + (s_slot % 64) * scale_bytes
        )
        gl.amd.cdna4.async_copy.global_load_to_shared(
            ring_scales.index(ring_slot),
            base + s_base[:, None] + (s_cols % scale_bytes)[None, :],
        )
        gl.amd.cdna4.async_copy.commit_group()


@gluon.jit
def _dequant_tile(
    swa_ids,
    global_ids,
    absolute,
    swa_tiles,
    ring_values,
    ring_scales,
    ring_slot,
    kv_shared,
    HAS_GLOBAL: gl.constexpr,
    SWA_TILES: gl.constexpr,
    GLOBAL_TILES: gl.constexpr,
    RING_LINEAR3: gl.constexpr,
    RING_LINEAR4: gl.constexpr,
    RING_LINEAR5: gl.constexpr,
    SWA_RAW: gl.constexpr,
    GLOBAL_RAW: gl.constexpr,
    GLOBAL_RAW5: gl.constexpr,
):
    """Dequantize the ring slot's raw tile into the BF16 tile [64, 512].

    SWA: E4M3 times its E8M0 scale (one per 32 dims). Global: E2M1 times its
    E4M3 scale (one per 16 dims), as ``selected.py``'s readers. Rows that
    are not selected read as zero (their LDS bytes are stale).
    """
    values = ring_values.index(ring_slot)
    scales = ring_scales.index(ring_slot)
    if absolute < swa_tiles:
        row_layout: gl.constexpr = gl.SliceLayout(
            1, gl.SliceLayout(2, gl.SliceLayout(3, SWA_RAW))
        )
        scale_layout: gl.constexpr = gl.SliceLayout(2, gl.SliceLayout(3, SWA_RAW))
        valid = swa_ids.index(gl.minimum(absolute, SWA_TILES - 1)).load(row_layout) >= 0
        raw = values.reinterpret(gl.uint8, [64, 16, 2, 16], RING_LINEAR4).load(SWA_RAW)
        raw = gl.where(valid[:, None, None, None], raw, 0)
        scale = scales.slice(0, 16, dim=1).load(scale_layout)
        # E8M0 127 is 1.0: a stale byte could be the NaN code 255.
        scale = gl.where(valid[:, None], scale, 127)
        scale, raw = gl.broadcast(scale[:, :, None, None], raw)
        kv = gl.amd.cdna4.scaled_upcast(
            raw.to(gl.float8e4nv, bitcast=True), scale, gl.bfloat16
        )
        kv_shared.store(kv.reshape([64, 512]))
    else:
        if HAS_GLOBAL:
            row_layout_g: gl.constexpr = gl.SliceLayout(
                1, gl.SliceLayout(2, gl.SliceLayout(3, GLOBAL_RAW))
            )
            valid_g = (
                global_ids.index(
                    gl.minimum(absolute - swa_tiles, GLOBAL_TILES - 1)
                ).load(row_layout_g)
                >= 0
            )
            keep = gl.where(valid_g, -1, 0)
            words = (
                values.reinterpret(gl.int32, [64, 2, 16, 2, 2], RING_LINEAR5)
                .slice(0, 1, dim=1)
                .load(GLOBAL_RAW5)
            )
            words = gl.convert_layout(words.reshape([64, 16, 2, 2]), GLOBAL_RAW)
            scale_g = (
                scales.reinterpret(gl.uint8, [64, 16, 2], RING_LINEAR3)
                .load(gl.SliceLayout(3, GLOBAL_RAW))
                .to(gl.int32)
            )
            words = words & keep[:, None, None, None]
            scale_g = (scale_g & keep[:, None, None]).to(gl.uint8)
            kv_shared.store(_dequant_global_rows(words, scale_g))


@gluon.constexpr_function
def _pair_layout(row_layout):
    """[heads, 2] from a linear [heads] layout: both columns in every lane
    that holds the head (a wave pair's two per-wave values, replicated)."""
    return gl.DistributedLinearLayout(
        [[x[0], 0] for x in row_layout.reg_bases] + [[0, 1]],
        [[x[0], 0] for x in row_layout.lane_bases],
        [[x[0], 0] for x in row_layout.warp_bases],
        [],
        [row_layout.shape[0], 2],
    )


@gluon.jit
def _wave_key_maxima(x, BLOCK_M: gl.constexpr, TILE_K: gl.constexpr):
    """[BLOCK_M, 2]: the maxima of x over the keys each wave of a pair holds."""
    parts = gl.reshape(x, [BLOCK_M, TILE_K // 32, 2, 16])
    return gl.max(gl.max(parts, axis=3), axis=1)


@gluon.jit
def _wave_key_sums(x, BLOCK_M: gl.constexpr, TILE_K: gl.constexpr):
    """[BLOCK_M, 2]: the sums of x [BLOCK_M, TILE_K] over the keys each wave
    of a pair holds (key = 32 rep + 16 wave + lane column)."""
    parts = gl.reshape(x, [BLOCK_M, TILE_K // 32, 2, 16])
    return gl.sum(gl.sum(parts, axis=3), axis=1)


@gluon.jit
def _attend_bf16_tile(
    kv_shared,
    valid_rows,
    q0,
    q1,
    q2,
    q3,
    softmax_scale,
    max_value,
    denominator,
    acc0,
    acc1,
    acc2,
    acc3,
    max_shared,
    BLOCK_M: gl.constexpr,
    TILE_K: gl.constexpr,
    DIM_CHUNK: gl.constexpr,
    MFMA_LAYOUT: gl.constexpr,
    PAIR_LAYOUT: gl.constexpr,
):
    """Fold the BF16 tile in LDS into the online softmax of all 64 heads:
    the four-wave pass's ``_attend_tile_all_heads`` arithmetic, on eight
    waves (a pair per 16 heads: QK keys split, PV dims split)."""
    k_dot_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=MFMA_LAYOUT, k_width=8
    )
    p_dot_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=MFMA_LAYOUT, k_width=8
    )
    keys = kv_shared.permute([1, 0])
    scores = gl.zeros([BLOCK_M, TILE_K], dtype=gl.float32, layout=MFMA_LAYOUT)
    scores = gl.amd.cdna4.mfma(
        q0, keys.slice(0, DIM_CHUNK, dim=0).load(k_dot_layout), scores
    )
    scores = gl.amd.cdna4.mfma(
        q1, keys.slice(DIM_CHUNK, DIM_CHUNK, dim=0).load(k_dot_layout), scores
    )
    scores = gl.amd.cdna4.mfma(
        q2, keys.slice(2 * DIM_CHUNK, DIM_CHUNK, dim=0).load(k_dot_layout), scores
    )
    scores = gl.amd.cdna4.mfma(
        q3, keys.slice(3 * DIM_CHUNK, DIM_CHUNK, dim=0).load(k_dot_layout), scores
    )
    scores = scores * softmax_scale
    scores = gl.where(valid_rows[None, :], scores, -float("inf"))
    # The pair's maxima meet in LDS (one barrier); the pair's next write
    # comes after the tile loop's barriers.
    max_shared.store(_wave_key_maxima(scores, BLOCK_M, TILE_K))
    gl.barrier()
    tile_max = gl.convert_layout(
        gl.max(max_shared.load(PAIR_LAYOUT), axis=1), gl.SliceLayout(1, MFMA_LAYOUT)
    )
    next_max = gl.maximum(max_value, tile_max)
    safe_next_max = gl.where(next_max > -float("inf"), next_max, 0.0)
    previous_scale = gl.exp(max_value - safe_next_max)
    probabilities = gl.exp(scores - safe_next_max[:, None])
    # Each wave of a pair sums its own keys (key bit 4 is the wave bit of
    # the [4, 2]-warp 16x16 MFMA layout); the pair's sums add after the loop,
    # so no tile reduces the sum across waves.
    denominator = gl.convert_layout(
        previous_scale, gl.SliceLayout(1, denominator.type.layout)
    )[:, None] * denominator + _wave_key_sums(probabilities, BLOCK_M, TILE_K)
    p_dot = gl.convert_layout(probabilities.to(gl.bfloat16), p_dot_layout)
    acc0 = gl.amd.cdna4.mfma(
        p_dot,
        kv_shared.slice(0, DIM_CHUNK, dim=1).load(k_dot_layout),
        acc0 * previous_scale[:, None],
    )
    acc1 = gl.amd.cdna4.mfma(
        p_dot,
        kv_shared.slice(DIM_CHUNK, DIM_CHUNK, dim=1).load(k_dot_layout),
        acc1 * previous_scale[:, None],
    )
    acc2 = gl.amd.cdna4.mfma(
        p_dot,
        kv_shared.slice(2 * DIM_CHUNK, DIM_CHUNK, dim=1).load(k_dot_layout),
        acc2 * previous_scale[:, None],
    )
    acc3 = gl.amd.cdna4.mfma(
        p_dot,
        kv_shared.slice(3 * DIM_CHUNK, DIM_CHUNK, dim=1).load(k_dot_layout),
        acc3 * previous_scale[:, None],
    )
    return next_max, denominator, acc0, acc1, acc2, acc3


def _waves_metadata(grid, kernel, args):
    tokens = args["q"].shape[0]
    heads = args["num_heads"]
    splits = grid[1]
    swa_width = args["swa_width"]
    global_width = args["global_width"] if args["HAS_GLOBAL"] else 0
    output_bytes = heads * 512 * (2 if splits == 1 else 4 * splits)
    return {
        "name": kernel.name,
        "flops16": 4 * tokens * heads * (swa_width + global_width) * 512,
        "bytes": tokens
        * (
            swa_width * (528 + 4)
            + global_width * (288 + 4)
            + heads * 512 * 2
            + output_bytes
        ),
    }


# The row pass's layouts (eight waves; see _waves_row).
_MFMA = gl.constexpr(
    gl.amd.cdna4.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[4, 2]
    )
)
_IDS_LAYOUT = gl.constexpr(gl.BlockedLayout([1], [64], [8], [0]))
_OUT_LAYOUT = gl.constexpr(gl.BlockedLayout([1, 8], [4, 16], [8, 1], [1, 0]))


@gluon.jit
def _row_extent(
    swa_lens,
    global_lens,
    token_idx,
    split_idx,
    num_splits,
    swa_width,
    global_width,
    HAS_GLOBAL: gl.constexpr,
):
    """(swa_tiles, tile_begin, tiles, swa_bound, global_bound) of the
    ``split_idx``-th of ``num_splits`` shares of the row's selected tiles
    (SWA first, then global; the four-wave kernel's split rule)."""
    TILE_K: gl.constexpr = 64
    swa_len = gl.minimum(gl.maximum(gl.load(swa_lens + token_idx), 0), swa_width)
    swa_tiles = gl.cdiv(swa_len, TILE_K)
    if HAS_GLOBAL:
        global_len = gl.minimum(
            gl.maximum(gl.load(global_lens + token_idx), 0), global_width
        )
    else:
        global_len = 0
    total_tiles = swa_tiles + gl.cdiv(global_len, TILE_K)
    tile_begin = split_idx * total_tiles // num_splits
    tile_end = (split_idx + 1) * total_tiles // num_splits
    tiles = tile_end - tile_begin
    swa_stop = gl.minimum(tile_end, swa_tiles)
    swa_bound = gl.minimum(swa_len, swa_stop * TILE_K)
    global_stop = gl.maximum(tile_end, swa_tiles) - swa_tiles
    global_bound = gl.minimum(global_len, global_stop * TILE_K)
    return swa_tiles, tile_begin, tiles, swa_bound, global_bound


@gluon.jit
def _row_extent_of(
    swa_raw,
    global_raw,
    split_idx,
    num_splits,
    swa_width,
    global_width,
    HAS_GLOBAL: gl.constexpr,
):
    """``_row_extent`` of the row's loaded lengths (``global_raw`` is read
    only with ``HAS_GLOBAL``)."""
    TILE_K: gl.constexpr = 64
    if HAS_GLOBAL:
        global_len = gl.minimum(gl.maximum(global_raw, 0), global_width)
    else:
        global_len = 0
    swa_len = gl.minimum(gl.maximum(swa_raw, 0), swa_width)
    swa_tiles = gl.cdiv(swa_len, TILE_K)
    total_tiles = swa_tiles + gl.cdiv(global_len, TILE_K)
    tile_begin = split_idx * total_tiles // num_splits
    tile_end = (split_idx + 1) * total_tiles // num_splits
    tiles = tile_end - tile_begin
    swa_stop = gl.minimum(tile_end, swa_tiles)
    swa_bound = gl.minimum(swa_len, swa_stop * TILE_K)
    global_stop = gl.maximum(tile_end, swa_tiles) - swa_tiles
    global_bound = gl.minimum(global_len, global_stop * TILE_K)
    return swa_tiles, tile_begin, tiles, swa_bound, global_bound


@gluon.jit
def _row_queries(q, token_idx, stride_q_t, stride_q_h, head_base, num_heads, tiles):
    """The row's 64 queries from ``head_base`` as the QK MFMA's A operand, in
    four 128-dim chunks; a row without keys reads none."""
    q_dot_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=_MFMA, k_width=8
    )
    dot_heads = head_base + gl.arange(0, 64, layout=gl.SliceLayout(1, q_dot_layout))
    dot_dims = gl.arange(0, 128, layout=gl.SliceLayout(0, q_dot_layout))
    q_rows = (
        q
        + token_idx.to(tl.int64) * stride_q_t
        + dot_heads[:, None].to(tl.int64) * stride_q_h
        + dot_dims[None, :]
    )
    q_mask = ((dot_heads < num_heads) & (tiles > 0))[:, None]
    q0 = gl.load(q_rows, mask=q_mask, other=0.0)
    q1 = gl.load(q_rows + 128, mask=q_mask, other=0.0)
    q2 = gl.load(q_rows + 2 * 128, mask=q_mask, other=0.0)
    q3 = gl.load(q_rows + 3 * 128, mask=q_mask, other=0.0)
    return q0, q1, q2, q3


@gluon.jit
def _query_rope_cos_sin(
    q_rope_cos_sin, position, tiles, stride_rope, LAYOUT: gl.constexpr,
    Q_ROPE: gl.constexpr,
):  # fmt: skip
    """The cosines and sines of the row's query RoPE (``rope_tail_cos_sin``)
    for its last 128-dim chunk in LAYOUT, at ``position`` (loaded at the
    row's start, with its lengths; negative, a padding row: table row 0, as
    ``rope_inplace`` does). Issued before the slot staging, so the table
    row's load overlaps it; a row without tiles (graph padding) loads none."""
    row = gl.maximum(position, 0).to(tl.int64)
    return rope_tail_cos_sin(
        q_rope_cos_sin + row * stride_rope, tiles > 0, 64, 128, LAYOUT, 384, Q_ROPE
    )


@gluon.jit
def _row_queries_rope(
    q, token_idx, stride_q_t, stride_q_h, head_base, num_heads, tiles, q_cos, q_sin,
    Q_ROPE: gl.constexpr,
):  # fmt: skip
    """``_row_queries`` with the last chunk's RoPE tail rotated by
    ``_query_rope_cos_sin``'s ``q_cos`` and ``q_sin`` (``_OUT_LAYOUT``) on its
    way to the A operand."""
    q0, q1, q2, q3 = _row_queries(
        q, token_idx, stride_q_t, stride_q_h, head_base, num_heads, tiles
    )
    rotated = rope_tail_rotate(
        gl.convert_layout(q3, _OUT_LAYOUT), q_cos, q_sin, 384, Q_ROPE
    )
    return q0, q1, q2, gl.convert_layout(rotated, q3.type.layout)


@gluon.jit
def _row_state(sink, single):
    """The online softmax's start: (max, per-wave sums, 4 accumulators); one
    split starts at the sink (max) and its weight 1 (first wave's sum)."""
    max_value = gl.where(single, sink, -float("inf"))
    denominator = _wave_key_sums(
        gl.zeros([64, 64], dtype=gl.float32, layout=_MFMA), 64, 64
    )
    first_wave = gl.arange(0, 2, layout=gl.SliceLayout(0, denominator.type.layout)) == 0
    denominator += gl.where(single & first_wave, 1.0, 0.0)[None, :]
    acc0 = gl.zeros([64, 128], dtype=gl.float32, layout=_MFMA)
    acc1 = gl.zeros([64, 128], dtype=gl.float32, layout=_MFMA)
    acc2 = gl.zeros([64, 128], dtype=gl.float32, layout=_MFMA)
    acc3 = gl.zeros([64, 128], dtype=gl.float32, layout=_MFMA)
    return max_value, denominator, acc0, acc1, acc2, acc3


@gluon.jit
def _row_first_tiles(
    swa_cache,
    swa_page_stride,
    swa_ids,
    global_cache,
    global_page_stride,
    global_ids,
    tiles,
    tile_begin,
    swa_tiles,
    ring_values,
    ring_scales,
    HAS_GLOBAL: gl.constexpr,
    SWA_TILES: gl.constexpr,
    GLOBAL_TILES: gl.constexpr,
    BRANCH: gl.constexpr = False,
):
    """The DMAs of the share's first two tiles into ring slots 0 and 1
    (``BRANCH``: ``_issue_tile``'s)."""
    value_dma: gl.constexpr = gl.BlockedLayout(
        [1, 1, 16], [2, 2, 16], [8, 1, 1], [2, 1, 0]
    )
    scale_dma: gl.constexpr = gl.BlockedLayout([1, 4], [8, 8], [8, 1], [1, 0])
    _issue_tile(
        swa_cache,
        swa_page_stride,
        swa_ids,
        global_cache,
        global_page_stride,
        global_ids,
        0,
        tiles,
        tile_begin,
        swa_tiles,
        ring_values,
        ring_scales,
        0,
        HAS_GLOBAL,
        SWA_TILES,
        GLOBAL_TILES,
        value_dma,
        scale_dma,
        BRANCH,
    )
    _issue_tile(
        swa_cache,
        swa_page_stride,
        swa_ids,
        global_cache,
        global_page_stride,
        global_ids,
        1,
        tiles,
        tile_begin,
        swa_tiles,
        ring_values,
        ring_scales,
        1,
        HAS_GLOBAL,
        SWA_TILES,
        GLOBAL_TILES,
        value_dma,
        scale_dma,
        BRANCH,
    )


@gluon.jit
def _row_tiles(
    swa_cache,
    swa_page_stride,
    swa_ids,
    global_cache,
    global_page_stride,
    global_ids,
    tiles,
    tile_begin,
    swa_tiles,
    ring_values,
    ring_scales,
    kv_shared,
    max_shared,
    q0,
    q1,
    q2,
    q3,
    softmax_scale,
    max_value,
    denominator,
    acc0,
    acc1,
    acc2,
    acc3,
    HAS_GLOBAL: gl.constexpr,
    SWA_TILES: gl.constexpr,
    GLOBAL_TILES: gl.constexpr,
):
    """The tile loop over the share's ``tiles`` (its first two already in
    flight): wait for a tile, dequantize it, issue the tile two ahead,
    attend; then wait for every copy."""
    pair_layout: gl.constexpr = _pair_layout(
        gl.to_linear_layout(gl.SliceLayout(1, _MFMA), [64])
    )
    score_row_layout: gl.constexpr = gl.SliceLayout(0, _MFMA)
    value_dma: gl.constexpr = gl.BlockedLayout(
        [1, 1, 16], [2, 2, 16], [8, 1, 1], [2, 1, 0]
    )
    scale_dma: gl.constexpr = gl.BlockedLayout([1, 4], [8, 8], [8, 1], [1, 0])
    # Dequant reads: SWA [row, scale group, half, byte]; global
    # [row, 16-byte chunk, 16-dim scale group, word] (selected.py's layout).
    swa_raw: gl.constexpr = gl.BlockedLayout(
        [1, 1, 1, 16], [2, 16, 2, 1], [8, 1, 1, 1], [3, 2, 1, 0]
    )
    global_raw: gl.constexpr = gl.BlockedLayout(
        [1, 1, 2, 2], [4, 16, 1, 1], [8, 1, 1, 1], [3, 2, 1, 0]
    )
    # The same, with the row's two 256-byte halves (half 0 is read).
    global_raw5: gl.constexpr = gl.BlockedLayout(
        [1, 1, 1, 2, 2], [4, 1, 16, 1, 1], [8, 1, 1, 1, 1], [4, 3, 2, 1, 0]
    )
    ring_linear3: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[2, 1, 0])
    ring_linear4: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[3, 2, 1, 0])
    ring_linear5: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[4, 3, 2, 1, 0])
    for tile in range(0, tiles):
        ring_slot = tile % 2
        absolute = tile_begin + tile
        # This thread's copies of `tile` are done (the next tile's may be in
        # flight); the barrier makes every thread's visible and ends the
        # previous tile's reads of the BF16 tile.
        gl.amd.cdna4.async_copy.wait_group(1)
        gl.barrier()
        _dequant_tile(
            swa_ids,
            global_ids,
            absolute,
            swa_tiles,
            ring_values,
            ring_scales,
            ring_slot,
            kv_shared,
            HAS_GLOBAL,
            SWA_TILES,
            GLOBAL_TILES,
            ring_linear3,
            ring_linear4,
            ring_linear5,
            swa_raw,
            global_raw,
            global_raw5,
        )
        # The BF16 tile is complete and the ring slot is free again.
        gl.barrier()
        _issue_tile(
            swa_cache,
            swa_page_stride,
            swa_ids,
            global_cache,
            global_page_stride,
            global_ids,
            tile + 2,
            tiles,
            tile_begin,
            swa_tiles,
            ring_values,
            ring_scales,
            ring_slot,
            HAS_GLOBAL,
            SWA_TILES,
            GLOBAL_TILES,
            value_dma,
            scale_dma,
        )
        if absolute < swa_tiles:
            ids_row = swa_ids.index(gl.minimum(absolute, SWA_TILES - 1)).load(
                score_row_layout
            )
        else:
            ids_row = global_ids.index(
                gl.minimum(absolute - swa_tiles, GLOBAL_TILES - 1)
            ).load(score_row_layout)
        max_value, denominator, acc0, acc1, acc2, acc3 = _attend_bf16_tile(
            kv_shared,
            ids_row >= 0,
            q0,
            q1,
            q2,
            q3,
            softmax_scale,
            max_value,
            denominator,
            acc0,
            acc1,
            acc2,
            acc3,
            max_shared,
            64,
            64,
            128,
            _MFMA,
            pair_layout,
        )
    gl.amd.cdna4.async_copy.wait_group(0)
    return max_value, denominator, acc0, acc1, acc2, acc3


@gluon.jit
def _row_store(
    out,
    part_stats,
    part_acc,
    active_flag,
    token_idx,
    split_idx,
    single,
    part_row,
    head_base,
    max_value,
    denominator,
    acc0,
    acc1,
    acc2,
    acc3,
    stride_o_t,
    stride_o_h,
    num_heads,
    rope_positions,
    rope_cos_sin,
    stride_rope,
    ROPE_DIM: gl.constexpr,
    STORE_ACTIVE: gl.constexpr,
):
    """One split: O / sum (with the sink) in BF16, the RoPE tail rotated;
    otherwise the FP32 (max, sum) and accumulators of partial row
    ``part_row`` (and, with ``STORE_ACTIVE``, split 0 marks the row's 16-head
    groups active at ``active_flag``)."""
    head_layout: gl.constexpr = gl.SliceLayout(1, _MFMA)
    score_heads = head_base + gl.arange(0, 64, layout=head_layout)
    valid_heads = score_heads < num_heads
    rope_row = rope_cos_sin
    if ROPE_DIM > 0:
        rope_row += (
            gl.maximum(gl.load(rope_positions + token_idx), 0).to(tl.int64)
            * stride_rope
        )
    out_heads = head_base + gl.arange(0, 64, layout=gl.SliceLayout(1, _OUT_LAYOUT))
    out_base = out + token_idx.to(tl.int64) * stride_o_t
    denominator = gl.convert_layout(gl.sum(denominator, axis=1), head_layout)
    scale = gl.where(denominator > 0.0, 1.0 / denominator, 0.0)
    if not single:
        stats = part_stats + (part_row * num_heads + score_heads) * 2
        gl.store(stats, max_value, mask=valid_heads)
        gl.store(stats + 1, denominator, mask=valid_heads)
        if STORE_ACTIVE:
            if split_idx == 0:
                # Every 16-head group is computed: the reduce merges all four.
                gl.store(active_flag, 15)
    _store_all_heads_chunk(
        acc0,
        scale,
        0,
        out_base,
        stride_o_h,
        part_acc,
        part_row,
        out_heads,
        num_heads,
        single,
        rope_row,
        128,
        ROPE_DIM,
        _OUT_LAYOUT,
    )
    _store_all_heads_chunk(
        acc1,
        scale,
        128,
        out_base,
        stride_o_h,
        part_acc,
        part_row,
        out_heads,
        num_heads,
        single,
        rope_row,
        128,
        ROPE_DIM,
        _OUT_LAYOUT,
    )
    _store_all_heads_chunk(
        acc2,
        scale,
        2 * 128,
        out_base,
        stride_o_h,
        part_acc,
        part_row,
        out_heads,
        num_heads,
        single,
        rope_row,
        128,
        ROPE_DIM,
        _OUT_LAYOUT,
    )
    _store_all_heads_chunk(
        acc3,
        scale,
        3 * 128,
        out_base,
        stride_o_h,
        part_acc,
        part_row,
        out_heads,
        num_heads,
        single,
        rope_row,
        128,
        ROPE_DIM,
        _OUT_LAYOUT,
    )


@gluon.jit
def _waves_row(
    q,
    swa_cache,
    swa_slots,
    swa_lens,
    global_cache,
    global_slots,
    global_lens,
    attn_sink,
    out,
    part_stats,
    part_acc,
    active_flag,
    token_idx,
    split_idx,
    num_splits,
    part_row,
    head_base,
    stride_q_t,
    stride_q_h,
    swa_page_stride,
    swa_slot_stride,
    swa_width,
    global_page_stride,
    global_slot_stride,
    global_width,
    stride_o_t,
    stride_o_h,
    softmax_scale,
    swa_capacity,
    global_capacity,
    num_heads,
    rope_positions,
    rope_cos_sin,
    stride_rope,
    HAS_GLOBAL: gl.constexpr,
    SWA_TILES: gl.constexpr,
    GLOBAL_TILES: gl.constexpr,
    ROPE_DIM: gl.constexpr,
    STORE_ACTIVE: gl.constexpr,
    q_rope_cos_sin,
    Q_ROPE: gl.constexpr,
):
    """One work item: query row ``token_idx``, the ``split_idx``-th of
    ``num_splits`` shares of its selected tiles and the 64 heads from
    ``head_base``. One split adds the sink and writes the output; otherwise
    it writes the FP32 partials of partial row ``part_row`` that the reduce
    kernel merges (``_row_store``)."""
    ring_linear2: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
    ring_linear3: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[2, 1, 0])
    kv_shared_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[512, 16]], [64, 512], [1, 0]
    )
    q_position = 0
    if Q_ROPE > 0:
        q_position = gl.load(rope_positions + token_idx)

    single = num_splits == 1
    swa_tiles, tile_begin, tiles, swa_bound, global_bound = _row_extent(
        swa_lens,
        global_lens,
        token_idx,
        split_idx,
        num_splits,
        swa_width,
        global_width,
        HAS_GLOBAL,
    )
    q_cos = 0.0
    q_sin = 0.0
    if Q_ROPE > 0:
        q_cos, q_sin = _query_rope_cos_sin(
            q_rope_cos_sin, q_position, tiles, stride_rope, _OUT_LAYOUT, Q_ROPE
        )
    swa_row = token_idx.to(tl.int64) * swa_slot_stride
    if HAS_GLOBAL:
        global_row = token_idx.to(tl.int64) * global_slot_stride
    else:
        global_row = token_idx.to(tl.int64) * 0

    ring_values = gl.allocate_shared_memory(gl.uint8, [2, 64, 2, 256], ring_linear3)
    ring_scales = gl.allocate_shared_memory(gl.uint8, [2, 64, 32], ring_linear2)
    kv_shared = gl.allocate_shared_memory(
        gl.bfloat16, [64, 512], layout=kv_shared_layout
    )
    max_shared = gl.allocate_shared_memory(
        gl.float32, [64, 2], gl.SwizzledSharedLayout(1, 1, 1, order=[0, 1])
    )
    swa_ids = _stage_ids(
        swa_slots, swa_row, swa_bound, swa_width, swa_capacity, SWA_TILES, _IDS_LAYOUT
    )
    if HAS_GLOBAL:
        global_ids = _stage_ids(
            global_slots,
            global_row,
            global_bound,
            global_width,
            global_capacity,
            GLOBAL_TILES,
            _IDS_LAYOUT,
        )
    else:
        global_ids = swa_ids
    gl.barrier()

    score_heads = head_base + gl.arange(0, 64, layout=gl.SliceLayout(1, _MFMA))
    # The sinks load before the queries, so their first use does not wait
    # for the queries.
    sink = gl.load(attn_sink + score_heads, mask=score_heads < num_heads, other=0.0).to(
        gl.float32
    )
    if Q_ROPE > 0:
        q0, q1, q2, q3 = _row_queries_rope(
            q, token_idx, stride_q_t, stride_q_h, head_base, num_heads, tiles,
            q_cos, q_sin, Q_ROPE,
        )  # fmt: skip
    else:
        q0, q1, q2, q3 = _row_queries(
            q, token_idx, stride_q_t, stride_q_h, head_base, num_heads, tiles
        )
    max_value, denominator, acc0, acc1, acc2, acc3 = _row_state(sink, single)

    # A row without selected keys (a padded graph row) issues no copy.
    if tiles > 0:
        # The first two tiles' DMAs, after the queries and sinks load (a VMEM
        # load issued after them would make its first use wait for them too).
        _row_first_tiles(
            swa_cache,
            swa_page_stride,
            swa_ids,
            global_cache,
            global_page_stride,
            global_ids,
            tiles,
            tile_begin,
            swa_tiles,
            ring_values,
            ring_scales,
            HAS_GLOBAL,
            SWA_TILES,
            GLOBAL_TILES,
        )
        max_value, denominator, acc0, acc1, acc2, acc3 = _row_tiles(
            swa_cache,
            swa_page_stride,
            swa_ids,
            global_cache,
            global_page_stride,
            global_ids,
            tiles,
            tile_begin,
            swa_tiles,
            ring_values,
            ring_scales,
            kv_shared,
            max_shared,
            q0,
            q1,
            q2,
            q3,
            softmax_scale,
            max_value,
            denominator,
            acc0,
            acc1,
            acc2,
            acc3,
            HAS_GLOBAL,
            SWA_TILES,
            GLOBAL_TILES,
        )

    _row_store(
        out,
        part_stats,
        part_acc,
        active_flag,
        token_idx,
        split_idx,
        single,
        part_row,
        head_base,
        max_value,
        denominator,
        acc0,
        acc1,
        acc2,
        acc3,
        stride_o_t,
        stride_o_h,
        num_heads,
        rope_positions,
        rope_cos_sin,
        stride_rope,
        ROPE_DIM,
        STORE_ACTIVE,
    )


# ---------------------------------------------------------------------------
# FP8 operand mode of the eight-wave row pass (opt-in: FP8=1).
#
# The operands are those of vLLM's ROCm sparse MLA decode
# (amd-kernels ``sparse_mla_decode_fp8kv_h64_d512_rot64/kernel_hg.py``, the
# kernel vLLM's DeepSeek V4.1 backend calls), which keeps its cache as
# per-tensor E4M3 with unit scale: E4M3 queries with an E8M0 scale a 32-dim
# group (MXFP8, quantized here in the prologue, so the caller is unchanged),
# QK on the scaled 16x16x128 FP8 MFMA, the keys and values of a tile as one
# E4M3 tile at unit scale, and P as E4M3 on the scaled 32x32x64 FP8 MFMA. No
# code is taken from it.
#
# TokenSpeed's cache keeps per-row block scales, so each tile is converted
# once in LDS from the DMA ring into that E4M3 tile (replacing the BF16
# dequant, at half its bytes):
# - SWA rows (E4M3 x E8M0 a 32-dim group): E4M3 x 2^(e-127) re-rounded to
#   E4M3 at unit scale; exact while the value stays in E4M3's normal range
#   [2^-6, 448], rounded below it (subnormals down to 2^-9).
# - Global rows (E2M1 x E4M3 a 16-dim group): the product, exact in FP32,
#   rounded once to E4M3 (relative error at most 2^-4: the product of a
#   1-bit and a 3-bit mantissa needs up to 5 bits).
# Like vLLM's cache this needs |K|, |V| <= 448 (E4M3's largest finite value).
# P is exp2(score - max + FP8_P_SHIFT) <= 2^8 rounded to E4M3 (relative error
# at most 2^-4); the denominator sums the unrounded P. The running max and
# the stored partial max are shifted by FP8_P_SHIFT so the reduce kernel and
# the sink see the eight-wave kernel's (max, sum) convention.
# ---------------------------------------------------------------------------

LOG2E = gl.constexpr(1.4426950408889634)
LN2 = gl.constexpr(0.6931471805599453)
# P <= 2^FP8_P_SHIFT: 256 <= 448, E4M3's largest finite value.
FP8_P_SHIFT = gl.constexpr(8.0)

_QK8 = gl.constexpr(
    gl.amd.cdna4.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 128], transposed=True, warps_per_cta=[4, 2]
    )
)
_PV8 = gl.constexpr(
    gl.amd.cdna4.AMDMFMALayout(
        version=4, instr_shape=[32, 32, 64], transposed=True, warps_per_cta=[2, 4]
    )
)
# The E4M3 tile [64 keys, 512 dims] in LDS: 32-byte runs of dims, then rows
# 1, 2, 4, dims 32 .. 256, rows 16, 8, 32, with 32 bytes of padding a KiB
# (AITER's bank-conflict-free order for the K ds_read_b128 and the V
# transposed ds_read_b64_tr_b8 passes, as dense_prefill_fp8 uses it).
_TILE8 = gl.constexpr(
    gl.PaddedSharedLayout(
        [[1024, 32]],
        [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [1, 0],
            [2, 0],
            [4, 0],
            [0, 32],
            [0, 64],
            [0, 128],
            [0, 256],
            [16, 0],
            [8, 0],
            [32, 0],
        ],
        [],
        [64, 512],
    )
)
_P8 = gl.constexpr(gl.PaddedSharedLayout.with_identity_for([[64, 16]], [64, 64], [1, 0]))
# The FP8 prologue's BF16 query chunks [64, 128].
_Q8_LOAD_LAYOUT = gl.constexpr(gl.BlockedLayout([1, 16], [8, 8], [8, 1], [1, 0]))


@gluon.jit
def _q_chunk_fp8(x, Q_OP: gl.constexpr, SCALE_LAYOUT: gl.constexpr):
    """One 128-dim chunk of BF16 queries [64, 128] as MXFP8: E4M3 values in
    the QK MFMA's A layout and their E8M0 scale a 32-dim group [64, 4]. The
    scale 2^e puts each group's largest |q| in [128, 256)."""
    x = x.to(gl.float32)
    groups = gl.reshape(x, [64, 4, 32])
    amax = gl.max(gl.abs(groups), axis=2)
    exponent = ((amax.to(gl.int32, bitcast=True) >> 23) & 255) - 127 - 7
    exponent = gl.where(amax > 0.0, gl.maximum(exponent, -127), 0)
    inverse = ((127 - exponent) << 23).to(gl.float32, bitcast=True)
    scaled = gl.reshape(groups * inverse[:, :, None], [64, 128])
    q8 = gl.convert_layout(scaled.to(gl.float8e4nv), Q_OP)
    scale = gl.convert_layout((exponent + 127).to(gl.uint8), SCALE_LAYOUT)
    return q8, scale


@gluon.jit
def _row_query_loads_fp8(
    q,
    token_idx,
    stride_q_t,
    stride_q_h,
    head_base,
    num_heads,
    tiles,
    MASKED: gl.constexpr = True,
):
    """The row's 64 BF16 queries as four 128-dim chunks in the quantization's
    load layout (issued, not waited for); a row without keys reads none.
    ``MASKED`` False: unmasked loads (no branch; the caller has whole 64-head
    blocks and ignores the queries of a row without keys), every row's
    queries read."""
    load_layout: gl.constexpr = _Q8_LOAD_LAYOUT
    heads = head_base + gl.arange(0, 64, layout=gl.SliceLayout(1, load_layout))
    dims = gl.arange(0, 128, layout=gl.SliceLayout(0, load_layout))
    rows = (
        q
        + token_idx.to(tl.int64) * stride_q_t
        + heads[:, None].to(tl.int64) * stride_q_h
        + dims[None, :]
    )
    if MASKED:
        mask = ((heads < num_heads) & (tiles > 0))[:, None]
        x0 = gl.load(rows, mask=mask, other=0.0)
        x1 = gl.load(rows + 128, mask=mask, other=0.0)
        x2 = gl.load(rows + 2 * 128, mask=mask, other=0.0)
        x3 = gl.load(rows + 3 * 128, mask=mask, other=0.0)
    else:
        x0 = gl.load(rows)
        x1 = gl.load(rows + 128)
        x2 = gl.load(rows + 2 * 128)
        x3 = gl.load(rows + 3 * 128)
    return x0, x1, x2, x3


@gluon.jit
def _quantize_queries_fp8(x0, x1, x2, x3, q_cos, q_sin, Q_ROPE: gl.constexpr):
    """Four BF16 128-dim query chunks (``_Q8_LOAD_LAYOUT``) as MXFP8 (values,
    scales). With Q_ROPE the last chunk's RoPE tail is first rotated by
    ``_query_rope_cos_sin``'s ``q_cos`` and ``q_sin``."""
    if Q_ROPE > 0:
        x3 = rope_tail_rotate(x3, q_cos, q_sin, 384, Q_ROPE)
    q_op: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=_QK8, k_width=16)
    scale_layout: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(q_op, [64, 4])
    q0, s0 = _q_chunk_fp8(x0, q_op, scale_layout)
    q1, s1 = _q_chunk_fp8(x1, q_op, scale_layout)
    q2, s2 = _q_chunk_fp8(x2, q_op, scale_layout)
    q3, s3 = _q_chunk_fp8(x3, q_op, scale_layout)
    return q0, q1, q2, q3, s0, s1, s2, s3


@gluon.jit
def _row_queries_fp8(
    q, token_idx, stride_q_t, stride_q_h, head_base, num_heads, tiles, q_cos, q_sin,
    Q_ROPE: gl.constexpr,
):  # fmt: skip
    """The row's 64 queries as four MXFP8 128-dim chunks (values, scales); a
    row without keys reads none. With Q_ROPE the last chunk's RoPE tail is
    first rotated by ``_query_rope_cos_sin``'s ``q_cos`` and ``q_sin``
    (``_Q8_LOAD_LAYOUT``)."""
    x0, x1, x2, x3 = _row_query_loads_fp8(
        q, token_idx, stride_q_t, stride_q_h, head_base, num_heads, tiles
    )
    return _quantize_queries_fp8(x0, x1, x2, x3, q_cos, q_sin, Q_ROPE)


@gluon.jit
def _e2m1_pair_fp8(pair, scale):
    """One byte's two E2M1 values (an FP32 pair in an int64) times their E4M3
    scale, exact in FP32, rounded once to E4M3 (as bytes)."""
    low = (pair & 0xFFFFFFFF).to(gl.int32).to(gl.float32, bitcast=True) * scale
    high = (pair >> 32).to(gl.int32).to(gl.float32, bitcast=True) * scale
    return (
        low.to(gl.float8e4nv).to(gl.uint8, bitcast=True),
        high.to(gl.float8e4nv).to(gl.uint8, bitcast=True),
    )


@gluon.jit
def _global_rows_fp8(values, scales):
    """E2M1 (even dim in the low nibble) times E4M3 into E4M3 bytes [64, 512]:
    ``selected.py``'s ``_dequant_global_rows`` with one E4M3 rounding of the
    FP32 product instead of one BF16 rounding."""
    scale = scales.to(tl.float8e4nv, bitcast=True).to(gl.float32)
    values, scale = gl.broadcast(values, scale[:, :, :, None])
    byte0, byte1, byte2, byte3 = gl.inline_asm_elementwise(
        "v_cvt_scalef32_pk_f32_fp4 $0, $4, 1.0\n"
        "v_cvt_scalef32_pk_f32_fp4 $1, $4, 1.0 op_sel:[1,0,0]\n"
        "v_cvt_scalef32_pk_f32_fp4 $2, $4, 1.0 op_sel:[0,1,0]\n"
        "v_cvt_scalef32_pk_f32_fp4 $3, $4, 1.0 op_sel:[1,1,0]",
        "=&v,=&v,=&v,=&v,v",
        [values],
        dtype=(gl.int64, gl.int64, gl.int64, gl.int64),
        is_pure=True,
        pack=1,
    )
    low0, high0 = _e2m1_pair_fp8(byte0, scale)
    low1, high1 = _e2m1_pair_fp8(byte1, scale)
    low2, high2 = _e2m1_pair_fp8(byte2, scale)
    low3, high3 = _e2m1_pair_fp8(byte3, scale)
    low = gl.join(gl.join(low0, low2), gl.join(low1, low3))
    high = gl.join(gl.join(high0, high2), gl.join(high1, high3))
    kv = gl.join(low, high)
    return kv.reshape([kv.shape[0], 512])


@gluon.jit
def _swa_word_bytes(pair):
    """An FP32 pair (an int64) as two E4M3 bytes."""
    low = (pair & 0xFFFFFFFF).to(gl.int32).to(gl.float32, bitcast=True)
    high = (pair >> 32).to(gl.int32).to(gl.float32, bitcast=True)
    return (
        low.to(gl.float8e4nv).to(gl.uint8, bitcast=True),
        high.to(gl.float8e4nv).to(gl.uint8, bitcast=True),
    )


@gluon.jit
def _swa_words_fp8(words, factor):
    """Words of four E4M3 bytes times their power-of-two factor, rounded back
    to E4M3 bytes [..., 16 bytes a lane's 4 words]: each
    v_cvt_scalef32_pk_f32_fp8 upcasts two bytes (op_sel picks the word's
    half) with the factor folded in (exact: a power of two)."""
    pair0, pair1 = gl.inline_asm_elementwise(
        "v_cvt_scalef32_pk_f32_fp8 $0, $2, $3\n"
        "v_cvt_scalef32_pk_f32_fp8 $1, $2, $3 op_sel:[1,0,0]",
        "=&v,=&v,v,v",
        [words, factor],
        dtype=(gl.int64, gl.int64),
        is_pure=True,
        pack=1,
    )
    byte0, byte1 = _swa_word_bytes(pair0)
    byte2, byte3 = _swa_word_bytes(pair1)
    # join appends its new axis last, so [.., inner, outer] flattens as
    # (inner 0: byte0, byte1), (inner 1: byte2, byte3) in this order.
    kv = gl.join(gl.join(byte0, byte2), gl.join(byte1, byte3))
    return kv.reshape([kv.shape[0], kv.shape[1], kv.shape[2], 16])


@gluon.jit
def _convert_tile_fp8(
    swa_ids,
    global_ids,
    absolute,
    swa_tiles,
    ring_values,
    ring_scales,
    ring_slot,
    tile8,
    HAS_GLOBAL: gl.constexpr,
    SWA_TILES: gl.constexpr,
    GLOBAL_TILES: gl.constexpr,
    RING_LINEAR3: gl.constexpr,
    RING_LINEAR4: gl.constexpr,
    RING_LINEAR5: gl.constexpr,
    SWA_RAW: gl.constexpr,
    GLOBAL_RAW: gl.constexpr,
    GLOBAL_RAW5: gl.constexpr,
):
    """The ring slot's raw tile as the E4M3 tile [64, 512] at unit scale
    (``_dequant_tile``'s reads; rows that are not selected are zero)."""
    values = ring_values.index(ring_slot)
    scales = ring_scales.index(ring_slot)
    if absolute < swa_tiles:
        row_layout: gl.constexpr = gl.SliceLayout(
            1, gl.SliceLayout(2, gl.SliceLayout(3, SWA_RAW))
        )
        scale_layout: gl.constexpr = gl.SliceLayout(2, gl.SliceLayout(3, SWA_RAW))
        valid = swa_ids.index(gl.minimum(absolute, SWA_TILES - 1)).load(row_layout) >= 0
        # [row, scale group, half, word]: a lane's 16 bytes as 4 words.
        swa_words = values.reinterpret(gl.int32, [64, 16, 2, 4], RING_LINEAR4).load(
            SWA_RAW
        )
        swa_words = swa_words & gl.where(valid, -1, 0)[:, None, None, None]
        scale = scales.slice(0, 16, dim=1).load(scale_layout)
        # E8M0 127 is 1.0: a stale byte could be the NaN code 255.
        scale = gl.where(valid[:, None], scale, 127)
        # 2^(e - 127) as FP32 bits (E8M0 0, 2^-127, reads as 0).
        factor = (scale.to(gl.int32) << 23).to(gl.float32, bitcast=True)
        factor, swa_words = gl.broadcast(factor[:, :, None, None], swa_words)
        tile8.store(_swa_words_fp8(swa_words, factor).reshape([64, 512]))
    else:
        if HAS_GLOBAL:
            row_layout_g: gl.constexpr = gl.SliceLayout(
                1, gl.SliceLayout(2, gl.SliceLayout(3, GLOBAL_RAW))
            )
            valid_g = (
                global_ids.index(
                    gl.minimum(absolute - swa_tiles, GLOBAL_TILES - 1)
                ).load(row_layout_g)
                >= 0
            )
            keep = gl.where(valid_g, -1, 0)
            words = (
                values.reinterpret(gl.int32, [64, 2, 16, 2, 2], RING_LINEAR5)
                .slice(0, 1, dim=1)
                .load(GLOBAL_RAW5)
            )
            words = gl.convert_layout(words.reshape([64, 16, 2, 2]), GLOBAL_RAW)
            scale_g = (
                scales.reinterpret(gl.uint8, [64, 16, 2], RING_LINEAR3)
                .load(gl.SliceLayout(3, GLOBAL_RAW))
                .to(gl.int32)
            )
            words = words & keep[:, None, None, None]
            scale_g = (scale_g & keep[:, None, None]).to(gl.uint8)
            tile8.store(_global_rows_fp8(words, scale_g))


@gluon.jit
def _attend_fp8_tile(
    tile8,
    p_shared,
    alpha_shared,
    max_shared,
    valid_rows,
    q0,
    q1,
    q2,
    q3,
    s0,
    s1,
    s2,
    s3,
    score_scale,
    max_value,
    denominator,
    acc0,
    acc1,
    acc2,
    acc3,
    PAIR_LAYOUT: gl.constexpr,
):
    """Fold the E4M3 tile into the online softmax of all 64 heads (log2
    units): S = Q K^T on the scaled 16x16x128 MFMA (wave (g, k): heads
    16 g.., keys 32 k..), the pair's maxima through LDS, P as E4M3 and the
    rescale factors through LDS, then O += P V on the scaled 32x32x64 MFMA
    (wave (h, d): heads 32 h.., dims 32 d.. of each 128-dim chunk)."""
    k_op: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=_QK8, k_width=16)
    p_op: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=_PV8, k_width=16)
    v_op: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=_PV8, k_width=16)
    keys = tile8.permute([1, 0])
    scores = gl.zeros([64, 64], dtype=gl.float32, layout=_QK8)
    scores = gl.amd.cdna4.mfma_scaled(
        q0,
        s0,
        "e4m3",
        keys.slice(0, 128, dim=0).load(k_op).to(gl.float8e4nv, bitcast=True),
        None,
        "e4m3",
        scores,
    )
    scores = gl.amd.cdna4.mfma_scaled(
        q1,
        s1,
        "e4m3",
        keys.slice(128, 128, dim=0).load(k_op).to(gl.float8e4nv, bitcast=True),
        None,
        "e4m3",
        scores,
    )
    scores = gl.amd.cdna4.mfma_scaled(
        q2,
        s2,
        "e4m3",
        keys.slice(256, 128, dim=0).load(k_op).to(gl.float8e4nv, bitcast=True),
        None,
        "e4m3",
        scores,
    )
    scores = gl.amd.cdna4.mfma_scaled(
        q3,
        s3,
        "e4m3",
        keys.slice(384, 128, dim=0).load(k_op).to(gl.float8e4nv, bitcast=True),
        None,
        "e4m3",
        scores,
    )
    scores = scores * score_scale
    scores = gl.where(valid_rows[None, :], scores, -float("inf"))
    max_shared.store(_wave_key_maxima(scores, 64, 64))
    gl.barrier()
    tile_max = gl.convert_layout(
        gl.max(max_shared.load(PAIR_LAYOUT), axis=1), gl.SliceLayout(1, _QK8)
    )
    next_max = gl.maximum(max_value, tile_max)
    safe_next_max = gl.where(next_max > -float("inf"), next_max, 0.0)
    previous_scale = gl.exp2(max_value - safe_next_max)
    probabilities = gl.exp2(scores - (safe_next_max - FP8_P_SHIFT)[:, None])
    denominator = gl.convert_layout(
        previous_scale, gl.SliceLayout(1, denominator.type.layout)
    )[:, None] * denominator + _wave_key_sums(probabilities, 64, 64)
    p_shared.store(probabilities.to(gl.float8e4nv).to(gl.uint8, bitcast=True))
    alpha_shared.store(previous_scale)
    # P and the rescale factors are complete (the pair's next writes come
    # after the tile loop's barriers).
    gl.barrier()
    alpha = alpha_shared.load(gl.SliceLayout(1, _PV8))
    p8 = p_shared.load(p_op).to(gl.float8e4nv, bitcast=True)
    acc0 = gl.amd.cdna4.mfma_scaled(
        p8,
        None,
        "e4m3",
        tile8.slice(0, 128, dim=1).load(v_op).to(gl.float8e4nv, bitcast=True),
        None,
        "e4m3",
        acc0 * alpha[:, None],
    )
    acc1 = gl.amd.cdna4.mfma_scaled(
        p8,
        None,
        "e4m3",
        tile8.slice(128, 128, dim=1).load(v_op).to(gl.float8e4nv, bitcast=True),
        None,
        "e4m3",
        acc1 * alpha[:, None],
    )
    acc2 = gl.amd.cdna4.mfma_scaled(
        p8,
        None,
        "e4m3",
        tile8.slice(256, 128, dim=1).load(v_op).to(gl.float8e4nv, bitcast=True),
        None,
        "e4m3",
        acc2 * alpha[:, None],
    )
    acc3 = gl.amd.cdna4.mfma_scaled(
        p8,
        None,
        "e4m3",
        tile8.slice(384, 128, dim=1).load(v_op).to(gl.float8e4nv, bitcast=True),
        None,
        "e4m3",
        acc3 * alpha[:, None],
    )
    return next_max, denominator, acc0, acc1, acc2, acc3


@gluon.jit
def _row_state_fp8(sink, single):
    """The FP8 pass's start (log2 units): one split starts at the sink, whose
    weight relative to max - FP8_P_SHIFT is 2^FP8_P_SHIFT = 256."""
    max_value = gl.where(single, sink * LOG2E, -float("inf"))
    denominator = _wave_key_sums(
        gl.zeros([64, 64], dtype=gl.float32, layout=_QK8), 64, 64
    )
    first_wave = gl.arange(0, 2, layout=gl.SliceLayout(0, denominator.type.layout)) == 0
    denominator += gl.where(single & first_wave, 256.0, 0.0)[None, :]
    acc0 = gl.zeros([64, 128], dtype=gl.float32, layout=_PV8)
    acc1 = gl.zeros([64, 128], dtype=gl.float32, layout=_PV8)
    acc2 = gl.zeros([64, 128], dtype=gl.float32, layout=_PV8)
    acc3 = gl.zeros([64, 128], dtype=gl.float32, layout=_PV8)
    return max_value, denominator, acc0, acc1, acc2, acc3


@gluon.jit
def _row_tiles_fp8(
    swa_cache,
    swa_page_stride,
    swa_ids,
    global_cache,
    global_page_stride,
    global_ids,
    tiles,
    tile_begin,
    swa_tiles,
    ring_values,
    ring_scales,
    tile8,
    p_shared,
    alpha_shared,
    max_shared,
    q0,
    q1,
    q2,
    q3,
    s0,
    s1,
    s2,
    s3,
    score_scale,
    max_value,
    denominator,
    acc0,
    acc1,
    acc2,
    acc3,
    HAS_GLOBAL: gl.constexpr,
    SWA_TILES: gl.constexpr,
    GLOBAL_TILES: gl.constexpr,
    BRANCH: gl.constexpr = False,
):
    """``_row_tiles`` with the E4M3 tile: wait for a tile, convert it, issue
    the tile two ahead (``BRANCH``: ``_issue_tile``'s), attend; then wait
    for every copy."""
    pair_layout: gl.constexpr = _pair_layout(
        gl.to_linear_layout(gl.SliceLayout(1, _QK8), [64])
    )
    score_row_layout: gl.constexpr = gl.SliceLayout(0, _QK8)
    value_dma: gl.constexpr = gl.BlockedLayout(
        [1, 1, 16], [2, 2, 16], [8, 1, 1], [2, 1, 0]
    )
    scale_dma: gl.constexpr = gl.BlockedLayout([1, 4], [8, 8], [8, 1], [1, 0])
    # SWA words [row, scale group, half, word]: a lane's 16 bytes.
    swa_raw: gl.constexpr = gl.BlockedLayout(
        [1, 1, 1, 4], [2, 16, 2, 1], [8, 1, 1, 1], [3, 2, 1, 0]
    )
    global_raw: gl.constexpr = gl.BlockedLayout(
        [1, 1, 2, 2], [4, 16, 1, 1], [8, 1, 1, 1], [3, 2, 1, 0]
    )
    global_raw5: gl.constexpr = gl.BlockedLayout(
        [1, 1, 1, 2, 2], [4, 1, 16, 1, 1], [8, 1, 1, 1, 1], [4, 3, 2, 1, 0]
    )
    ring_linear3: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[2, 1, 0])
    ring_linear4: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[3, 2, 1, 0])
    ring_linear5: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[4, 3, 2, 1, 0])
    for tile in range(0, tiles):
        ring_slot = tile % 2
        absolute = tile_begin + tile
        # This thread's copies of `tile` are done; the barrier makes every
        # thread's visible and ends the previous tile's reads of the E4M3 tile.
        gl.amd.cdna4.async_copy.wait_group(1)
        gl.barrier()
        _convert_tile_fp8(
            swa_ids,
            global_ids,
            absolute,
            swa_tiles,
            ring_values,
            ring_scales,
            ring_slot,
            tile8,
            HAS_GLOBAL,
            SWA_TILES,
            GLOBAL_TILES,
            ring_linear3,
            ring_linear4,
            ring_linear5,
            swa_raw,
            global_raw,
            global_raw5,
        )
        # The E4M3 tile is complete and the ring slot is free again.
        gl.barrier()
        _issue_tile(
            swa_cache,
            swa_page_stride,
            swa_ids,
            global_cache,
            global_page_stride,
            global_ids,
            tile + 2,
            tiles,
            tile_begin,
            swa_tiles,
            ring_values,
            ring_scales,
            ring_slot,
            HAS_GLOBAL,
            SWA_TILES,
            GLOBAL_TILES,
            value_dma,
            scale_dma,
            BRANCH,
        )
        if absolute < swa_tiles:
            ids_row = swa_ids.index(gl.minimum(absolute, SWA_TILES - 1)).load(
                score_row_layout
            )
        else:
            ids_row = global_ids.index(
                gl.minimum(absolute - swa_tiles, GLOBAL_TILES - 1)
            ).load(score_row_layout)
        max_value, denominator, acc0, acc1, acc2, acc3 = _attend_fp8_tile(
            tile8,
            p_shared,
            alpha_shared,
            max_shared,
            ids_row >= 0,
            q0,
            q1,
            q2,
            q3,
            s0,
            s1,
            s2,
            s3,
            score_scale,
            max_value,
            denominator,
            acc0,
            acc1,
            acc2,
            acc3,
            pair_layout,
        )
    gl.amd.cdna4.async_copy.wait_group(0)
    return max_value, denominator, acc0, acc1, acc2, acc3


# ---------------------------------------------------------------------------
# E4M3 cache rows (opt-in, TOKENSPEED_DSV41_KV_E4M3=1): both caches hold 512
# E4M3 codes a row at unit scale, no scale bytes (vLLM's per-tensor FP8 rows,
# written by the cache inserts with a saturating round to nearest even). The
# FP8 mode then DMAs the rows straight into the MFMA tile's LDS order (the
# _TILE8 image) and attends them in place: no raw ring, no conversion, and
# one barrier a tile fewer. The ring holds E4M3_SLOTS tiles, E4M3_SLOTS - 1
# of them in flight while one is attended.
# ---------------------------------------------------------------------------

# The tile DMA's register image of [64 rows, 512 bytes]: a lane's 16-byte
# runs (dims 0..15 of a 128-dim chunk, then the chunks 128 and 256 apart),
# rows and 16-byte columns across the lanes, rows 8, 16, 32 across the eight
# waves (dense_prefill_fp8.py's gather order at eight waves): four 16-byte
# copies a lane a tile, each landing on _TILE8's offsets.
_E4M3_DMA = gl.constexpr(
    gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 128], [0, 256]],
        lane_bases=[[0, 16], [1, 0], [2, 0], [4, 0], [0, 32], [0, 64]],
        warp_bases=[[16, 0], [8, 0], [32, 0]],
        block_bases=[],
        shape=[64, 512],
    )
)


@gluon.jit
def _copy_tile_e4m3(base, page_stride, ids_row, dst):
    """One tile's 64 E4M3 rows (512 bytes, unit scale) DMA'd into ``dst`` in
    _TILE8's order: four 16-byte copies a lane, not committed. A row that is
    not selected copies slot 0: the cache holds finite codes only (its
    writers saturate, fresh pages are zero), so its zero weight in P keeps it
    out of the output, and its score is masked."""
    slot = gl.maximum(ids_row.load(gl.SliceLayout(1, _E4M3_DMA)), 0)
    cols = gl.arange(0, 512, layout=gl.SliceLayout(0, _E4M3_DMA))
    row_base = (slot // 64).to(tl.int64) * page_stride + (slot % 64) * 512
    gl.amd.cdna4.async_copy.global_load_to_shared(
        dst, base + row_base[:, None] + cols[None, :]
    )


@gluon.jit
def _issue_tile_e4m3(
    swa_cache,
    swa_page_stride,
    swa_ids,
    global_cache,
    global_page_stride,
    global_ids,
    tile,
    tiles,
    tile_begin,
    swa_tiles,
    dst,
    HAS_GLOBAL: gl.constexpr,
    SWA_TILES: gl.constexpr,
    GLOBAL_TILES: gl.constexpr,
):
    """DMA this split's tile ``tile`` (a tile past the split repeats its
    last tile, so every call issues the same copies) into ``dst`` and commit
    it as one group; the SWA / global choice is a branch (uniform)."""
    absolute = tile_begin + gl.minimum(tile, gl.maximum(tiles - 1, 0))
    swa_copy = absolute < swa_tiles
    if not HAS_GLOBAL:
        swa_copy = True
    if swa_copy:
        _copy_tile_e4m3(
            swa_cache,
            swa_page_stride,
            swa_ids.index(gl.minimum(absolute, SWA_TILES - 1)),
            dst,
        )
    else:
        _copy_tile_e4m3(
            global_cache,
            global_page_stride,
            global_ids.index(
                gl.minimum(gl.maximum(absolute - swa_tiles, 0), GLOBAL_TILES - 1)
            ),
            dst,
        )
    gl.amd.cdna4.async_copy.commit_group()


@gluon.jit
def _row_first_tiles_e4m3(
    swa_cache,
    swa_page_stride,
    swa_ids,
    global_cache,
    global_page_stride,
    global_ids,
    tiles,
    tile_begin,
    swa_tiles,
    ring8,
    HAS_GLOBAL: gl.constexpr,
    SWA_TILES: gl.constexpr,
    GLOBAL_TILES: gl.constexpr,
    SLOTS: gl.constexpr,
):
    """The DMAs of the share's first SLOTS - 1 tiles into ring slots 0 ..
    SLOTS - 2."""
    for tile in gl.static_range(SLOTS - 1):
        _issue_tile_e4m3(
            swa_cache,
            swa_page_stride,
            swa_ids,
            global_cache,
            global_page_stride,
            global_ids,
            tile,
            tiles,
            tile_begin,
            swa_tiles,
            ring8.index(tile),
            HAS_GLOBAL,
            SWA_TILES,
            GLOBAL_TILES,
        )


@gluon.jit
def _row_tiles_e4m3(
    swa_cache,
    swa_page_stride,
    swa_ids,
    global_cache,
    global_page_stride,
    global_ids,
    tiles,
    tile_begin,
    swa_tiles,
    ring8,
    p_shared,
    alpha_shared,
    max_shared,
    q0,
    q1,
    q2,
    q3,
    s0,
    s1,
    s2,
    s3,
    score_scale,
    max_value,
    denominator,
    acc0,
    acc1,
    acc2,
    acc3,
    HAS_GLOBAL: gl.constexpr,
    SWA_TILES: gl.constexpr,
    GLOBAL_TILES: gl.constexpr,
    SLOTS: gl.constexpr,
):
    """``_row_tiles_fp8`` over E4M3 cache rows: wait for a tile, issue the
    tile SLOTS - 1 ahead into the slot the previous tile freed, attend the
    tile in its ring slot; then wait for every copy."""
    pair_layout: gl.constexpr = _pair_layout(
        gl.to_linear_layout(gl.SliceLayout(1, _QK8), [64])
    )
    score_row_layout: gl.constexpr = gl.SliceLayout(0, _QK8)
    for tile in range(0, tiles):
        absolute = tile_begin + tile
        # This thread's copies of `tile` are done; the barrier makes every
        # thread's visible and ends the previous tile's reads of its slot.
        gl.amd.cdna4.async_copy.wait_group(SLOTS - 2)
        gl.barrier()
        _issue_tile_e4m3(
            swa_cache,
            swa_page_stride,
            swa_ids,
            global_cache,
            global_page_stride,
            global_ids,
            tile + SLOTS - 1,
            tiles,
            tile_begin,
            swa_tiles,
            ring8.index((tile + SLOTS - 1) % SLOTS),
            HAS_GLOBAL,
            SWA_TILES,
            GLOBAL_TILES,
        )
        if absolute < swa_tiles:
            ids_row = swa_ids.index(gl.minimum(absolute, SWA_TILES - 1)).load(
                score_row_layout
            )
        else:
            ids_row = global_ids.index(
                gl.minimum(absolute - swa_tiles, GLOBAL_TILES - 1)
            ).load(score_row_layout)
        max_value, denominator, acc0, acc1, acc2, acc3 = _attend_fp8_tile(
            ring8.index(tile % SLOTS),
            p_shared,
            alpha_shared,
            max_shared,
            ids_row >= 0,
            q0,
            q1,
            q2,
            q3,
            s0,
            s1,
            s2,
            s3,
            score_scale,
            max_value,
            denominator,
            acc0,
            acc1,
            acc2,
            acc3,
            pair_layout,
        )
    gl.amd.cdna4.async_copy.wait_group(0)
    return max_value, denominator, acc0, acc1, acc2, acc3


@gluon.jit
def _row_store_fp8(
    out,
    part_stats,
    part_acc,
    active_flag,
    token_idx,
    split_idx,
    single,
    part_row,
    head_base,
    max_value,
    denominator,
    acc0,
    acc1,
    acc2,
    acc3,
    stride_o_t,
    stride_o_h,
    num_heads,
    rope_positions,
    rope_cos_sin,
    stride_rope,
    ROPE_DIM: gl.constexpr,
):
    """``_row_store`` for the FP8 pass: the stored partial max is the natural
    log of the reference P is relative to (max - FP8_P_SHIFT, log2 units)."""
    head_layout: gl.constexpr = gl.SliceLayout(1, _QK8)
    score_heads = head_base + gl.arange(0, 64, layout=head_layout)
    valid_heads = score_heads < num_heads
    rope_row = rope_cos_sin
    if ROPE_DIM > 0:
        rope_row += (
            gl.maximum(gl.load(rope_positions + token_idx), 0).to(tl.int64)
            * stride_rope
        )
    out_heads = head_base + gl.arange(0, 64, layout=gl.SliceLayout(1, _OUT_LAYOUT))
    out_base = out + token_idx.to(tl.int64) * stride_o_t
    denominator = gl.convert_layout(gl.sum(denominator, axis=1), head_layout)
    scale = gl.convert_layout(
        gl.where(denominator > 0.0, 1.0 / denominator, 0.0), gl.SliceLayout(1, _PV8)
    )
    if not single:
        stats = part_stats + (part_row * num_heads + score_heads) * 2
        gl.store(stats, (max_value - FP8_P_SHIFT) * LN2, mask=valid_heads)
        gl.store(stats + 1, denominator, mask=valid_heads)
        if split_idx == 0:
            # Every 16-head group is computed: the reduce merges all four.
            gl.store(active_flag, 15)
    _store_all_heads_chunk(
        acc0,
        scale,
        0,
        out_base,
        stride_o_h,
        part_acc,
        part_row,
        out_heads,
        num_heads,
        single,
        rope_row,
        128,
        ROPE_DIM,
        _OUT_LAYOUT,
    )
    _store_all_heads_chunk(
        acc1,
        scale,
        128,
        out_base,
        stride_o_h,
        part_acc,
        part_row,
        out_heads,
        num_heads,
        single,
        rope_row,
        128,
        ROPE_DIM,
        _OUT_LAYOUT,
    )
    _store_all_heads_chunk(
        acc2,
        scale,
        2 * 128,
        out_base,
        stride_o_h,
        part_acc,
        part_row,
        out_heads,
        num_heads,
        single,
        rope_row,
        128,
        ROPE_DIM,
        _OUT_LAYOUT,
    )
    _store_all_heads_chunk(
        acc3,
        scale,
        3 * 128,
        out_base,
        stride_o_h,
        part_acc,
        part_row,
        out_heads,
        num_heads,
        single,
        rope_row,
        128,
        ROPE_DIM,
        _OUT_LAYOUT,
    )


@gluon.jit
def _waves_row_fp8(
    q,
    swa_cache,
    swa_slots,
    swa_lens,
    global_cache,
    global_slots,
    global_lens,
    attn_sink,
    out,
    part_stats,
    part_acc,
    active_flag,
    token_idx,
    split_idx,
    num_splits,
    part_row,
    head_base,
    stride_q_t,
    stride_q_h,
    swa_page_stride,
    swa_slot_stride,
    swa_width,
    global_page_stride,
    global_slot_stride,
    global_width,
    stride_o_t,
    stride_o_h,
    softmax_scale,
    swa_capacity,
    global_capacity,
    num_heads,
    rope_positions,
    rope_cos_sin,
    stride_rope,
    HAS_GLOBAL: gl.constexpr,
    SWA_TILES: gl.constexpr,
    GLOBAL_TILES: gl.constexpr,
    ROPE_DIM: gl.constexpr,
    q_rope_cos_sin,
    Q_ROPE: gl.constexpr,
    EARLY_LOADS: gl.constexpr = False,
    BRANCH_DMA: gl.constexpr = False,
    E4M3_SLOTS: gl.constexpr = 0,
):
    """``_waves_row`` with FP8 operands (see the section comment).

    ``EARLY_LOADS`` reorders the row's start (the arithmetic is unchanged):
    without it the lengths, the slot lists, the sinks and the queries are
    each loaded and waited for in turn, the queries quantized, and only then
    the first two tiles' DMAs issued. With it every load of the start
    (lengths, slot lists, sinks, queries; unmasked, so no branch splits
    them) is issued before any is waited for, the queries last; loads
    complete in order, so storing the slot lists waits for the lengths and
    slots only. The first two tiles' DMAs then issue right after the slot
    lists, and the queries are quantized while those DMAs are in flight.
    ``BRANCH_DMA``: the tile DMAs choose the SWA or global cache by a branch
    (``_issue_tile``'s ``BRANCH``). ``E4M3_SLOTS`` (2 or 4): the caches hold
    E4M3 rows at unit scale, DMA'd into a ring of that many E4M3 tiles and
    attended in place (``_row_tiles_e4m3``; ``BRANCH_DMA`` does not apply)."""
    ring_linear2: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
    ring_linear3: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[2, 1, 0])
    q_position = 0
    if Q_ROPE > 0:
        q_position = gl.load(rope_positions + token_idx)

    single = num_splits == 1
    if EARLY_LOADS:
        swa_row = token_idx.to(tl.int64) * swa_slot_stride
        if HAS_GLOBAL:
            global_row = token_idx.to(tl.int64) * global_slot_stride
        else:
            global_row = token_idx.to(tl.int64) * 0
        swa_raw = gl.load(swa_lens + token_idx)
        global_raw = swa_raw
        if HAS_GLOBAL:
            global_raw = gl.load(global_lens + token_idx)
        swa_slot = _load_ids(swa_slots, swa_row, swa_width, SWA_TILES, _IDS_LAYOUT)
        if HAS_GLOBAL:
            global_slot = _load_ids(
                global_slots, global_row, global_width, GLOBAL_TILES, _IDS_LAYOUT
            )
        score_heads = head_base + gl.arange(0, 64, layout=gl.SliceLayout(1, _QK8))
        sink = gl.load(attn_sink + gl.minimum(score_heads, num_heads - 1)).to(
            gl.float32
        )
        # The queries last (the scheduler would interleave them).
        gl.amd.hint.sched_barrier()
        x0, x1, x2, x3 = _row_query_loads_fp8(
            q,
            token_idx,
            stride_q_t,
            stride_q_h,
            head_base,
            num_heads,
            0,
            False,
        )
        gl.amd.hint.sched_barrier()
        swa_tiles, tile_begin, tiles, swa_bound, global_bound = _row_extent_of(
            swa_raw,
            global_raw,
            split_idx,
            num_splits,
            swa_width,
            global_width,
            HAS_GLOBAL,
        )
    else:
        swa_tiles, tile_begin, tiles, swa_bound, global_bound = _row_extent(
            swa_lens,
            global_lens,
            token_idx,
            split_idx,
            num_splits,
            swa_width,
            global_width,
            HAS_GLOBAL,
        )
        swa_row = token_idx.to(tl.int64) * swa_slot_stride
        if HAS_GLOBAL:
            global_row = token_idx.to(tl.int64) * global_slot_stride
        else:
            global_row = token_idx.to(tl.int64) * 0
    # The query RoPE table row (the position was loaded first): after either
    # order's extent, before the slot lists are stored.
    q_cos = 0.0
    q_sin = 0.0
    if Q_ROPE > 0:
        q_cos, q_sin = _query_rope_cos_sin(
            q_rope_cos_sin, q_position, tiles, stride_rope, _Q8_LOAD_LAYOUT, Q_ROPE
        )

    if E4M3_SLOTS:
        ring8 = gl.allocate_shared_memory(
            gl.uint8, [E4M3_SLOTS, 64, 512], _TILE8
        )
    else:
        ring_values = gl.allocate_shared_memory(
            gl.uint8, [2, 64, 2, 256], ring_linear3
        )
        ring_scales = gl.allocate_shared_memory(gl.uint8, [2, 64, 32], ring_linear2)
        tile8 = gl.allocate_shared_memory(gl.uint8, [64, 512], _TILE8)
    p_shared = gl.allocate_shared_memory(gl.uint8, [64, 64], _P8)
    alpha_shared = gl.allocate_shared_memory(
        gl.float32, [64], gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    )
    max_shared = gl.allocate_shared_memory(
        gl.float32, [64, 2], gl.SwizzledSharedLayout(1, 1, 1, order=[0, 1])
    )
    if EARLY_LOADS:
        swa_ids = _store_ids(
            swa_slot, swa_bound, swa_width, swa_capacity, SWA_TILES, _IDS_LAYOUT
        )
        if HAS_GLOBAL:
            global_ids = _store_ids(
                global_slot,
                global_bound,
                global_width,
                global_capacity,
                GLOBAL_TILES,
                _IDS_LAYOUT,
            )
        else:
            global_ids = swa_ids
    else:
        swa_ids = _stage_ids(
            swa_slots,
            swa_row,
            swa_bound,
            swa_width,
            swa_capacity,
            SWA_TILES,
            _IDS_LAYOUT,
        )
        if HAS_GLOBAL:
            global_ids = _stage_ids(
                global_slots,
                global_row,
                global_bound,
                global_width,
                global_capacity,
                GLOBAL_TILES,
                _IDS_LAYOUT,
            )
        else:
            global_ids = swa_ids
    gl.barrier()

    if not EARLY_LOADS:
        score_heads = head_base + gl.arange(0, 64, layout=gl.SliceLayout(1, _QK8))
        sink = gl.load(
            attn_sink + score_heads, mask=score_heads < num_heads, other=0.0
        ).to(gl.float32)
        q0, q1, q2, q3, s0, s1, s2, s3 = _row_queries_fp8(
            q, token_idx, stride_q_t, stride_q_h, head_base, num_heads, tiles,
            q_cos, q_sin, Q_ROPE,
        )  # fmt: skip
    max_value, denominator, acc0, acc1, acc2, acc3 = _row_state_fp8(sink, single)

    if E4M3_SLOTS:
        if tiles > 0:
            _row_first_tiles_e4m3(
                swa_cache,
                swa_page_stride,
                swa_ids,
                global_cache,
                global_page_stride,
                global_ids,
                tiles,
                tile_begin,
                swa_tiles,
                ring8,
                HAS_GLOBAL,
                SWA_TILES,
                GLOBAL_TILES,
                E4M3_SLOTS,
            )
            if EARLY_LOADS:
                gl.amd.hint.sched_barrier()
                q0, q1, q2, q3, s0, s1, s2, s3 = _quantize_queries_fp8(
                    x0, x1, x2, x3, q_cos, q_sin, Q_ROPE
                )
            max_value, denominator, acc0, acc1, acc2, acc3 = _row_tiles_e4m3(
                swa_cache,
                swa_page_stride,
                swa_ids,
                global_cache,
                global_page_stride,
                global_ids,
                tiles,
                tile_begin,
                swa_tiles,
                ring8,
                p_shared,
                alpha_shared,
                max_shared,
                q0,
                q1,
                q2,
                q3,
                s0,
                s1,
                s2,
                s3,
                softmax_scale * LOG2E,
                max_value,
                denominator,
                acc0,
                acc1,
                acc2,
                acc3,
                HAS_GLOBAL,
                SWA_TILES,
                GLOBAL_TILES,
                E4M3_SLOTS,
            )
    else:
        if tiles > 0:
            _row_first_tiles(
                swa_cache,
                swa_page_stride,
                swa_ids,
                global_cache,
                global_page_stride,
                global_ids,
                tiles,
                tile_begin,
                swa_tiles,
                ring_values,
                ring_scales,
                HAS_GLOBAL,
                SWA_TILES,
                GLOBAL_TILES,
                BRANCH_DMA,
            )
            if EARLY_LOADS:
                # Keep the first tiles' DMAs ahead of the quantization's waits
                # for the queries (the scheduler would hoist them above).
                gl.amd.hint.sched_barrier()
                q0, q1, q2, q3, s0, s1, s2, s3 = _quantize_queries_fp8(
                    x0, x1, x2, x3, q_cos, q_sin, Q_ROPE
                )
            max_value, denominator, acc0, acc1, acc2, acc3 = _row_tiles_fp8(
                swa_cache,
                swa_page_stride,
                swa_ids,
                global_cache,
                global_page_stride,
                global_ids,
                tiles,
                tile_begin,
                swa_tiles,
                ring_values,
                ring_scales,
                tile8,
                p_shared,
                alpha_shared,
                max_shared,
                q0,
                q1,
                q2,
                q3,
                s0,
                s1,
                s2,
                s3,
                softmax_scale * LOG2E,
                max_value,
                denominator,
                acc0,
                acc1,
                acc2,
                acc3,
                HAS_GLOBAL,
                SWA_TILES,
                GLOBAL_TILES,
                BRANCH_DMA,
            )

    _row_store_fp8(
        out,
        part_stats,
        part_acc,
        active_flag,
        token_idx,
        split_idx,
        single,
        part_row,
        head_base,
        max_value,
        denominator,
        acc0,
        acc1,
        acc2,
        acc3,
        stride_o_t,
        stride_o_h,
        num_heads,
        rope_positions,
        rope_cos_sin,
        stride_rope,
        ROPE_DIM,
    )


@gluon.jit(launch_metadata=_waves_metadata)
def gluon_dsv41_selected_attention_waves_gfx950(
    q,
    swa_cache,
    swa_slots,
    swa_lens,
    global_cache,
    global_slots,
    global_lens,
    attn_sink,
    out,
    part_stats,
    part_acc,
    part_active,
    stride_q_t: tl.int64,
    stride_q_h: tl.int64,
    swa_page_stride: tl.int64,
    swa_slot_stride: tl.int64,
    swa_width,
    global_page_stride: tl.int64,
    global_slot_stride: tl.int64,
    global_width,
    stride_o_t: tl.int64,
    stride_o_h: tl.int64,
    softmax_scale: tl.float32,
    swa_capacity,
    global_capacity,
    num_heads,
    rope_positions,
    rope_cos_sin,
    stride_rope: tl.int64,
    HAS_GLOBAL: gl.constexpr,
    SWA_TILES: gl.constexpr,
    GLOBAL_TILES: gl.constexpr,
    ROPE_DIM: gl.constexpr,
    FP8: gl.constexpr = 0,
    # With FP8: the row pass issues every load of its start before any wait.
    FP8_EARLY_LOADS: gl.constexpr = False,
    # With FP8: the tile DMAs choose the SWA or global cache by a branch.
    FP8_BRANCH_DMA: gl.constexpr = False,
    q_rope_cos_sin=None,
    Q_ROPE: gl.constexpr = 0,
    # With FP8: E4M3 cache rows at unit scale, read in place through a ring
    # of this many E4M3 tiles (0: the raw rows, converted a tile at a time).
    FP8_E4M3_SLOTS: gl.constexpr = 0,
):
    # Program (t, s, b): query row t, the s-th share of its selected tiles
    # (SWA first, then global; the four-wave kernel's split rule) and the
    # 64-head block b. One split adds the sink and writes the output;
    # otherwise it writes the FP32 partials the reduce kernel merges.
    token_idx = gl.program_id(axis=0)
    split_idx = gl.program_id(axis=1)
    num_splits = gl.num_programs(axis=1)
    if FP8:
        _waves_row_fp8(
            q,
            swa_cache,
            swa_slots,
            swa_lens,
            global_cache,
            global_slots,
            global_lens,
            attn_sink,
            out,
            part_stats,
            part_acc,
            part_active + token_idx * gl.num_programs(axis=2) + gl.program_id(axis=2),
            token_idx,
            split_idx,
            num_splits,
            (token_idx * num_splits + split_idx).to(tl.int64),
            gl.program_id(axis=2) * 64,
            stride_q_t,
            stride_q_h,
            swa_page_stride,
            swa_slot_stride,
            swa_width,
            global_page_stride,
            global_slot_stride,
            global_width,
            stride_o_t,
            stride_o_h,
            softmax_scale,
            swa_capacity,
            global_capacity,
            num_heads,
            rope_positions,
            rope_cos_sin,
            stride_rope,
            HAS_GLOBAL,
            SWA_TILES,
            GLOBAL_TILES,
            ROPE_DIM,
            q_rope_cos_sin,
            Q_ROPE,
            FP8_EARLY_LOADS,
            FP8_BRANCH_DMA,
            FP8_E4M3_SLOTS,
        )
    else:
        _waves_row(
            q,
            swa_cache,
            swa_slots,
            swa_lens,
            global_cache,
            global_slots,
            global_lens,
            attn_sink,
            out,
            part_stats,
            part_acc,
            part_active + token_idx * gl.num_programs(axis=2) + gl.program_id(axis=2),
            token_idx,
            split_idx,
            num_splits,
            (token_idx * num_splits + split_idx).to(tl.int64),
            gl.program_id(axis=2) * 64,
            stride_q_t,
            stride_q_h,
            swa_page_stride,
            swa_slot_stride,
            swa_width,
            global_page_stride,
            global_slot_stride,
            global_width,
            stride_o_t,
            stride_o_h,
            softmax_scale,
            swa_capacity,
            global_capacity,
            num_heads,
            rope_positions,
            rope_cos_sin,
            stride_rope,
            HAS_GLOBAL,
            SWA_TILES,
            GLOBAL_TILES,
            ROPE_DIM,
            True,
            q_rope_cos_sin,
            Q_ROPE,
        )


# The persistent work-list mode (opt-in): PERSISTENT_CTAS workgroups over
# PERSISTENT_XCDS chiplets (32 CUs each on MI355X); one eight-wave
# workgroup fills a CU (LDS-bound), so the grid is one wave of the GPU.
PERSISTENT_XCDS = 8
PERSISTENT_CTAS = 256
# Rows of the live-row prefix count staged in LDS, 512 at a time.
PERSISTENT_MAX_ROWS = 2048


@gluon.jit
def _live_rows(
    swa_lens,
    global_lens,
    rows,
    tokens,
    swa_width,
    global_width,
    HAS_GLOBAL: gl.constexpr,
):
    """1 for each row of ``rows`` (< ``tokens``) with a selected key, else 0:
    exactly the rows ``_waves_row`` attends (more than zero tiles)."""
    in_range = rows < tokens
    swa_len = gl.load(swa_lens + rows, mask=in_range, other=0)
    live = gl.minimum(gl.maximum(swa_len, 0), swa_width) > 0
    if HAS_GLOBAL:
        global_len = gl.load(global_lens + rows, mask=in_range, other=0)
        live = live | (gl.minimum(gl.maximum(global_len, 0), global_width) > 0)
    return (live & in_range).to(gl.int32)


@gluon.jit
def _stage_into(ids, slots, slot_row, bound, width, capacity, TILES: gl.constexpr):
    """``_stage_ids`` into an existing flat LDS list of ``TILES`` x 64."""
    positions = gl.arange(0, TILES * 64, layout=_IDS_LAYOUT)
    in_range = (positions < bound) & (positions < width)
    slot = gl.load(slots + slot_row + positions, mask=in_range, other=-1)
    valid = in_range & (slot >= 0) & (slot < capacity)
    ids.store(gl.where(valid, slot, -1))


@gluon.jit
def _persistent_item(item, full_rounds, pieces, per_xcd, j):
    """(rank within the XCD's live ranks, piece, pieces) of a workgroup's
    item: whole rows r W + j for the full rounds, then piece j % k of row
    full_rounds W + j // k."""
    tail = item == full_rounds
    rank = gl.where(tail, full_rounds * per_xcd + j // pieces, item * per_xcd + j)
    return rank, gl.where(tail, j % pieces, 0), gl.where(tail, pieces, 1)


def _persistent_metadata(grid, kernel, args):
    tokens = args["tokens"]
    heads = args["num_heads"]
    swa_width = args["swa_width"]
    global_width = args["global_width"] if args["HAS_GLOBAL"] else 0
    return {
        "name": kernel.name,
        "flops16": 4 * tokens * heads * (swa_width + global_width) * 512,
        "bytes": tokens
        * (swa_width * (528 + 4) + global_width * (288 + 4) + heads * 512 * 4),
    }


@gluon.jit(
    launch_metadata=_persistent_metadata, do_not_specialize=["tokens", "max_pieces"]
)
def gluon_dsv41_selected_attention_persistent_gfx950(
    q,
    swa_cache,
    swa_slots,
    swa_lens,
    global_cache,
    global_slots,
    global_lens,
    attn_sink,
    out,
    part_stats,
    part_acc,
    tail_entries,
    tokens,
    max_pieces,
    stride_q_t: tl.int64,
    stride_q_h: tl.int64,
    swa_page_stride: tl.int64,
    swa_slot_stride: tl.int64,
    swa_width,
    global_page_stride: tl.int64,
    global_slot_stride: tl.int64,
    global_width,
    stride_o_t: tl.int64,
    stride_o_h: tl.int64,
    softmax_scale: tl.float32,
    swa_capacity,
    global_capacity,
    num_heads,
    rope_positions,
    rope_cos_sin,
    stride_rope: tl.int64,
    HAS_GLOBAL: gl.constexpr,
    SWA_TILES: gl.constexpr,
    GLOBAL_TILES: gl.constexpr,
    ROPE_DIM: gl.constexpr,
    XCDS: gl.constexpr,
    MAX_ROWS: gl.constexpr,
):
    """The eight-wave row pass on a persistent grid over the live rows only.

    The grid is fixed by the launcher (XCDS x W workgroups, W per XCD), so a
    captured graph replays it whatever rows are live. Every workgroup counts
    the live rows (rows with a selected key) from the lengths on the device,
    and keeps their running count in LDS to map a live rank to its row.

    As the amd-kernels persistent decode (``host.plan_wgs``) does, workgroup
    b runs on XCD x = b % XCDS as its j = b // XCDS-th, and XCD x owns the
    contiguous live ranks [x U, x U + n_x) with U = cdiv(live, XCDS), so
    consecutive rows (one request's draft rows, which share most keys) share
    one L2. Within an XCD the W workgroups take whole rows round by round
    (rank x U + r W + j); the last round's T rows split into
    k = min(W // T, max_pieces) key ranges each (the split rule of the
    row pass), so a round of few rows uses the XCD's idle CUs. The k pieces
    of a split row write FP32 partials at rows x W + j (one a workgroup) and
    its first piece records (row, first partial row, k) in ``tail_entries``
    slot x (W / 2) + t; every other slot is written (-1, 0, 0) each launch.
    ``gluon_dsv41_selected_attention_tail_reduce_gfx950`` merges them. Rows
    with no key are written as zeros, as the row pass does.
    """
    # Every row's live flag in one load a lane (MAX_ROWS / 512 rows each).
    rows_layout: gl.constexpr = gl.BlockedLayout([MAX_ROWS // 512], [64], [8], [0])
    out_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [8, 1], [1, 0])
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    block = gl.program_id(axis=0)
    per_xcd = gl.num_programs(axis=0) // XCDS
    xcd = block % XCDS
    j = block // XCDS

    # The running live-row count, row by row (rows past `tokens` never count).
    all_rows = gl.arange(0, MAX_ROWS, layout=rows_layout)
    live = _live_rows(
        swa_lens, global_lens, all_rows, tokens, swa_width, global_width, HAS_GLOBAL
    )
    counts = gl.allocate_shared_memory(gl.int32, [MAX_ROWS], flat)
    counts.store(gl.where(all_rows < tokens, gl.cumsum(live, axis=0), 2147483647))
    live_total = gl.sum(live, axis=0)
    gl.barrier()

    units = gl.cdiv(live_total, XCDS)
    first = xcd * units
    mine = gl.minimum(gl.maximum(live_total - first, 0), units)
    full_rounds = gl.maximum(mine - 1, 0) // per_xcd
    tail_rows = mine - full_rounds * per_xcd
    pieces = gl.minimum(per_xcd // gl.maximum(tail_rows, 1), max_pieces)
    pieces = gl.maximum(pieces, 1)
    tail_items = tail_rows * pieces
    items = full_rounds + (j < tail_items).to(gl.int32)
    slots = per_xcd // 2
    entry_base = tail_entries + (xcd * slots) * 4
    if j < slots:
        if (pieces == 1) | (j >= tail_rows):
            gl.store(entry_base + j * 4, -1)
            gl.store(entry_base + j * 4 + 1, 0)
            gl.store(entry_base + j * 4 + 2, 0)
    part_row = (xcd * per_xcd + j).to(tl.int64)

    # The ring (it holds the next item's first tiles while an item stores)
    # is kept for every item.
    flat2: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
    flat3: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[2, 1, 0])
    kv_shared_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[512, 16]], [64, 512], [1, 0]
    )
    ring_values = gl.allocate_shared_memory(gl.uint8, [2, 64, 2, 256], flat3)
    ring_scales = gl.allocate_shared_memory(gl.uint8, [2, 64, 32], flat2)
    # Two slot-list buffers: an item's lists while the next item's load.
    swa_lists = gl.allocate_shared_memory(gl.int32, [2, SWA_TILES * 64], flat)
    if HAS_GLOBAL:
        global_lists = gl.allocate_shared_memory(gl.int32, [2, GLOBAL_TILES * 64], flat)
    else:
        global_lists = swa_lists
    sink = gl.load(attn_sink + gl.arange(0, 64, layout=gl.SliceLayout(1, _MFMA))).to(
        gl.float32
    )

    # Item 0's row, slot lists, queries and first two tiles.
    rank, piece, num_pieces = _persistent_item(0, full_rounds, pieces, per_xcd, j)
    row = gl.minimum(
        gl.sum((counts.load(rows_layout) <= first + rank).to(gl.int32), axis=0),
        tokens - 1,
    )
    swa_tiles, tile_begin, tiles, swa_bound, global_bound = _row_extent(
        swa_lens,
        global_lens,
        row,
        piece,
        num_pieces,
        swa_width,
        global_width,
        HAS_GLOBAL,
    )
    tiles = gl.where(items > 0, tiles, 0)
    _stage_into(
        swa_lists.index(0),
        swa_slots,
        row.to(tl.int64) * swa_slot_stride,
        gl.where(items > 0, swa_bound, 0),
        swa_width,
        swa_capacity,
        SWA_TILES,
    )
    if HAS_GLOBAL:
        _stage_into(
            global_lists.index(0),
            global_slots,
            row.to(tl.int64) * global_slot_stride,
            gl.where(items > 0, global_bound, 0),
            global_width,
            global_capacity,
            GLOBAL_TILES,
        )
    # Head 0, as a value of the item (rows are never negative): the compiler
    # then computes the row pass's lane offsets per item instead of keeping
    # them live from before the item loop.
    q0, q1, q2, q3 = _row_queries(
        q, row, stride_q_t, stride_q_h, gl.minimum(row, 0), num_heads, tiles
    )
    gl.barrier()
    if tiles > 0:
        _row_first_tiles(
            swa_cache,
            swa_page_stride,
            swa_lists.index(0).reinterpret(gl.int32, [SWA_TILES, 64], flat),
            global_cache,
            global_page_stride,
            global_lists.index(0).reinterpret(gl.int32, [GLOBAL_TILES, 64], flat),
            tiles,
            tile_begin,
            swa_tiles,
            ring_values,
            ring_scales,
            HAS_GLOBAL,
            SWA_TILES,
            GLOBAL_TILES,
        )

    for item in range(0, items):
        rank, piece, num_pieces = _persistent_item(
            item, full_rounds, pieces, per_xcd, j
        )
        single = num_pieces == 1
        parity = item % 2
        swa_ids = swa_lists.index(parity).reinterpret(gl.int32, [SWA_TILES, 64], flat)
        global_ids = global_lists.index(parity).reinterpret(
            gl.int32, [GLOBAL_TILES, 64], flat
        )
        # The BF16 tile and the max exchange, per item: the stores' layout
        # conversions reuse their LDS after the tile loop.
        kv_shared = gl.allocate_shared_memory(
            gl.bfloat16, [64, 512], layout=kv_shared_layout
        )
        max_shared = gl.allocate_shared_memory(
            gl.float32, [64, 2], gl.SwizzledSharedLayout(1, 1, 1, order=[0, 1])
        )
        if (num_pieces > 1) & (piece == 0):
            slot = entry_base + (j // pieces) * 4
            gl.store(slot, row)
            gl.store(slot + 1, part_row.to(gl.int32))
            gl.store(slot + 2, pieces)
        # The next item's row, lengths and slot lists, into the other
        # buffers before this item's tile loop: their waits come while this
        # item's first two tiles load, which the tile loop waits for anyway,
        # and before this item's stores.
        has_next = item + 1 < items
        next_rank, next_piece, next_pieces = _persistent_item(
            item + 1, full_rounds, pieces, per_xcd, j
        )
        next_row = gl.minimum(
            gl.sum(
                (counts.load(rows_layout) <= first + next_rank).to(gl.int32), axis=0
            ),
            tokens - 1,
        )
        next_swa_tiles, next_begin, next_tiles, swa_bound, global_bound = _row_extent(
            swa_lens,
            global_lens,
            next_row,
            next_piece,
            next_pieces,
            swa_width,
            global_width,
            HAS_GLOBAL,
        )
        next_tiles = gl.where(has_next, next_tiles, 0)
        _stage_into(
            swa_lists.index(1 - parity),
            swa_slots,
            next_row.to(tl.int64) * swa_slot_stride,
            gl.where(has_next, swa_bound, 0),
            swa_width,
            swa_capacity,
            SWA_TILES,
        )
        if HAS_GLOBAL:
            _stage_into(
                global_lists.index(1 - parity),
                global_slots,
                next_row.to(tl.int64) * global_slot_stride,
                gl.where(has_next, global_bound, 0),
                global_width,
                global_capacity,
                GLOBAL_TILES,
            )
        max_value, denominator, acc0, acc1, acc2, acc3 = _row_state(sink, single)
        if tiles > 0:
            max_value, denominator, acc0, acc1, acc2, acc3 = _row_tiles(
                swa_cache,
                swa_page_stride,
                swa_ids,
                global_cache,
                global_page_stride,
                global_ids,
                tiles,
                tile_begin,
                swa_tiles,
                ring_values,
                ring_scales,
                kv_shared,
                max_shared,
                q0,
                q1,
                q2,
                q3,
                softmax_scale,
                max_value,
                denominator,
                acc0,
                acc1,
                acc2,
                acc3,
                HAS_GLOBAL,
                SWA_TILES,
                GLOBAL_TILES,
            )
        # The next queries load while this item stores; the next slot lists
        # were stored before the tile loop's barriers, and every wave's ring
        # reads ended at the last tile's barrier, so the next item's first
        # two tiles follow the stores without another barrier.
        q0, q1, q2, q3 = _row_queries(
            q,
            next_row,
            stride_q_t,
            stride_q_h,
            gl.minimum(next_row, 0),
            num_heads,
            next_tiles,
        )
        _row_store(
            out,
            part_stats,
            part_acc,
            tail_entries,
            row,
            piece,
            single,
            part_row,
            gl.minimum(row, 0),
            max_value,
            denominator,
            acc0,
            acc1,
            acc2,
            acc3,
            stride_o_t,
            stride_o_h,
            num_heads,
            rope_positions,
            rope_cos_sin,
            stride_rope,
            ROPE_DIM,
            False,
        )
        if next_tiles > 0:
            _row_first_tiles(
                swa_cache,
                swa_page_stride,
                swa_lists.index(1 - parity).reinterpret(
                    gl.int32, [SWA_TILES, 64], flat
                ),
                global_cache,
                global_page_stride,
                global_lists.index(1 - parity).reinterpret(
                    gl.int32, [GLOBAL_TILES, 64], flat
                ),
                next_tiles,
                next_begin,
                next_swa_tiles,
                ring_values,
                ring_scales,
                HAS_GLOBAL,
                SWA_TILES,
                GLOBAL_TILES,
            )
        row = next_row
        tiles = next_tiles
        tile_begin = next_begin
        swa_tiles = next_swa_tiles

    # Rows with no selected key get zeros (the row pass's output for them):
    # this workgroup's rows block + i * grid, their lengths in one load.
    ZERO_ROWS: gl.constexpr = MAX_ROWS // 256
    zero_layout: gl.constexpr = gl.BlockedLayout([ZERO_ROWS], [64], [8], [0])
    mine_rows = block + gl.arange(0, ZERO_ROWS, layout=zero_layout) * gl.num_programs(
        axis=0
    )
    dead = (
        _live_rows(
            swa_lens,
            global_lens,
            mine_rows,
            tokens,
            swa_width,
            global_width,
            HAS_GLOBAL,
        )
        == 0
    ) & (mine_rows < tokens)
    heads = gl.arange(0, 64, layout=gl.SliceLayout(1, out_layout))
    dims = gl.arange(0, 128, layout=gl.SliceLayout(0, out_layout))
    zeros = gl.zeros([64, 128], dtype=gl.bfloat16, layout=out_layout)
    for i in gl.static_range(ZERO_ROWS):
        t = block + i * gl.num_programs(axis=0)
        if (
            gl.sum(
                gl.where(gl.arange(0, ZERO_ROWS, layout=zero_layout) == i, dead, 0).to(
                    gl.int32
                ),
                axis=0,
            )
            > 0
        ):
            base = (
                out
                + t.to(tl.int64) * stride_o_t
                + heads[:, None].to(tl.int64) * stride_o_h
                + dims[None, :]
            )
            mask = (heads < num_heads)[:, None]
            gl.store(base, zeros, mask=mask)
            gl.store(base + 128, zeros, mask=mask)
            gl.store(base + 256, zeros, mask=mask)
            gl.store(base + 384, zeros, mask=mask)
