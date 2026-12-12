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

"""Fused two-reader DeepSeek V4.1 selected attention for GFX950.

Reads page-planar SWA (E4M3/E8M0, 528B) and global (E2M1/E4M3, 288B) caches
directly. One online softmax includes both segments and a single sink. This
replaces the portable gather-then-``dsv41_dense_prefill`` path.

A workgroup owns one query row, up to 64 heads and a contiguous share of the
row's selected tiles. When all four 16-head groups of a 64-head block have a
nonzero query (every head is real, e.g. 64 local heads), each selected tile is
loaded, dequantized and stored to LDS once and feeds all 64 heads: each wave
owns 16 heads. Otherwise each selected row is loaded and dequantized once per
16-head group that needs it. Head groups whose queries are all zero (the
64/128-head padding of the decode layout) skip the score MFMAs: their scores
are exactly zero, so their output is the V row sum scaled per head by the
sink, computed once for all such groups. Small batches split the selected
tiles over workgroups and merge the partial softmax states in a reduce kernel.
See the "DeepSeek V4.1 selected attention" section of ``ops/README.md``.
"""

from __future__ import annotations

import contextlib
import math
import os

import torch
import torch.nn.functional as F
from tokenspeed_kernel_amd._triton import gl, gluon, tl, triton
from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
    dense_prefill_fp8,
    dense_prefill_sparse,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.rope import (
    launch_gluon_dsv41_rope_inplace_gfx950,
)


def rope_inplace(values, positions, cache):
    """The separate in-place RoPE launch (``dsv41_rope_inplace`` on gfx950)."""
    return launch_gluon_dsv41_rope_inplace_gfx950(values, positions, cache, None, 1.0)

__all__ = [
    "launch_gluon_dsv41_selected_attention_gfx950",
    "selected_waves_plan",
    "use_selected_fp8",
    "use_selected_fp8_branch_dma",
    "use_selected_fp8_early_loads",
    "use_selected_persistent",
    "use_selected_waves",
]

_SWA_ROW_BYTES = 528
_GLOBAL_ROW_BYTES = 288
# E4M3 rows at unit scale (the opt-in cache format TOKENSPEED_DSV41_KV_E4M3=1
# selects; both caches): the FP8 mode reads them in place.
_E4M3_ROW_BYTES = 512
# The FP8 mode's ring of E4M3 tiles over such rows: one tile attended while
# the other slots - 1 are in flight; 2 (default), 3 or 4 by
# TOKENSPEED_DSV41_SELECTED_E4M3_SLOTS at import (a tuning switch: the same
# arithmetic and output bits, more tiles in flight for 33 KiB of LDS a slot).
_E4M3_SLOTS_ENV = "TOKENSPEED_DSV41_SELECTED_E4M3_SLOTS"
_E4M3_SLOTS = int(os.environ.get(_E4M3_SLOTS_ENV, "2"))
if _E4M3_SLOTS not in (2, 3, 4):
    raise ValueError(f"{_E4M3_SLOTS_ENV} must be 2, 3 or 4, got {_E4M3_SLOTS}")
_PAGE_ROWS = 64
_HEAD_DIM = 512
_BLOCK_H = 16
_TILE_K = 64
# The main kernel keeps one workgroup per CU (VGPR-bound occupancy), so rows
# are split over workgroups only while the grid still fits the 256 CUs once.
_TARGET_CTAS = 256
_MAX_SPLITS = 16
# The reduce splits head dims over workgroups too: one workgroup per token and
# 16-head group alone is too few to stream a small batch's partials.
_REDUCE_DIM_BLOCK = 64
# The persistent mode's tail reduce: 256 dims a program (2 a 16-head group).
_TAIL_DIM_BLOCK = 256
# One workgroup covers at most 64 query heads (four 16-head groups).
_HEAD_GROUPS_PER_CTA = 4
# The opt-in eight-wave kernel (selected_waves.py) stages a row's slot list in
# LDS: at most 256 SWA and 1024 global slots a row.
_WAVES_ENV = "TOKENSPEED_DSV41_SELECTED_WAVES"
_WAVES_MAX_SWA_TILES = 4
_WAVES_MAX_GLOBAL_TILES = 16
_waves_default = os.environ.get(_WAVES_ENV, "0") == "1"
# The eight-wave kernel's opt-in persistent mode (selected_waves.py,
# gluon_dsv41_selected_attention_persistent_gfx950): a fixed grid over the
# live rows, the last round's rows split into at most this many key ranges.
_PERSISTENT_ENV = "TOKENSPEED_DSV41_SELECTED_PERSISTENT"
_PERSISTENT_MAX_PIECES = 16
_persistent_default = os.environ.get(_PERSISTENT_ENV, "0") == "1"
_persistent_pieces = _PERSISTENT_MAX_PIECES
# The eight-wave kernel's opt-in FP8 operand mode (selected_waves.py,
# _waves_row_fp8): E4M3 queries, keys, values and P on the scaled FP8 MFMAs.
_FP8_ENV = "TOKENSPEED_DSV41_SELECTED_FP8"
_fp8_default = os.environ.get(_FP8_ENV, "0") == "1"
# The FP8 mode's opt-in early loads (selected_waves.py, _waves_row_fp8's
# EARLY_LOADS): every load of a row's start issued before any is waited for,
# the first tiles' DMAs ahead of the query quantization. Same arithmetic.
_FP8_EARLY_LOADS_ENV = "TOKENSPEED_DSV41_SELECTED_FP8_EARLY_LOADS"
_fp8_early_loads_default = os.environ.get(_FP8_EARLY_LOADS_ENV, "0") == "1"
# The FP8 mode's opt-in branch-chosen tile DMAs (selected_waves.py,
# _issue_tile's BRANCH): the SWA / global choice of a tile (uniform) by a
# branch, one slot list read a tile, the row sizes constant. Same copies.
_FP8_BRANCH_DMA_ENV = "TOKENSPEED_DSV41_SELECTED_FP8_BRANCH_DMA"
_fp8_branch_dma_default = os.environ.get(_FP8_BRANCH_DMA_ENV, "0") == "1"


def selected_waves_plan(heads, swa_width, global_width):
    """The eight-wave kernel's (SWA_TILES, GLOBAL_TILES) LDS slot-list tiles
    (powers of two) for these shapes, or None when it does not apply: it
    needs whole 64-head blocks and at most 256 SWA / 1024 global slots."""
    if heads < 64 or heads % 64 != 0 or swa_width < 1 or global_width < 0:
        return None
    swa_tiles = triton.next_power_of_2(triton.cdiv(swa_width, _TILE_K))
    global_tiles = triton.next_power_of_2(max(1, triton.cdiv(global_width, _TILE_K)))
    if swa_tiles > _WAVES_MAX_SWA_TILES or global_tiles > _WAVES_MAX_GLOBAL_TILES:
        return None
    return swa_tiles, global_tiles


@contextlib.contextmanager
def use_selected_persistent(enabled, max_pieces=None):
    """Make eight-wave launches that pass no ``persistent`` run (or not) in
    the persistent work-list mode inside the block, with the last round's
    rows split into at most ``max_pieces`` key ranges (default 16); the
    default is ``TOKENSPEED_DSV41_SELECTED_PERSISTENT`` at import (off unless
    "1"). It applies only where the eight-wave kernel runs."""
    global _persistent_default, _persistent_pieces
    if max_pieces is not None and not 1 <= max_pieces <= _MAX_SPLITS:
        raise ValueError(f"max_pieces must be in [1, {_MAX_SPLITS}]")
    saved = _persistent_default, _persistent_pieces
    _persistent_default = bool(enabled)
    _persistent_pieces = _PERSISTENT_MAX_PIECES if max_pieces is None else max_pieces
    try:
        yield
    finally:
        _persistent_default, _persistent_pieces = saved


@contextlib.contextmanager
def use_selected_fp8(enabled):
    """Make eight-wave launches that pass no ``fp8`` run (or not) the FP8
    operand mode inside the block; the default is
    ``TOKENSPEED_DSV41_SELECTED_FP8`` at import (off unless "1"). It applies
    only where the eight-wave grid kernel runs (not the persistent mode)."""
    global _fp8_default
    saved, _fp8_default = _fp8_default, bool(enabled)
    try:
        yield
    finally:
        _fp8_default = saved


@contextlib.contextmanager
def use_selected_fp8_early_loads(enabled):
    """Make FP8-mode launches that pass no ``fp8_early_loads`` issue (or not)
    every load of a row's start before any wait inside the block; the
    default is ``TOKENSPEED_DSV41_SELECTED_FP8_EARLY_LOADS`` at import (off
    unless "1"). It applies only where the FP8 mode runs."""
    global _fp8_early_loads_default
    saved, _fp8_early_loads_default = _fp8_early_loads_default, bool(enabled)
    try:
        yield
    finally:
        _fp8_early_loads_default = saved


@contextlib.contextmanager
def use_selected_fp8_branch_dma(enabled):
    """Make FP8-mode launches that pass no ``fp8_branch_dma`` choose (or
    not) each tile DMA's cache by a branch inside the block; the default is
    ``TOKENSPEED_DSV41_SELECTED_FP8_BRANCH_DMA`` at import (off unless "1").
    It applies only where the FP8 mode runs."""
    global _fp8_branch_dma_default
    saved, _fp8_branch_dma_default = _fp8_branch_dma_default, bool(enabled)
    try:
        yield
    finally:
        _fp8_branch_dma_default = saved


@contextlib.contextmanager
def use_selected_waves(enabled):
    """Make launches that pass no ``waves`` take (or not) the eight-wave
    kernel inside the block; the default is ``TOKENSPEED_DSV41_SELECTED_WAVES``
    at import (off unless "1")."""
    global _waves_default
    saved, _waves_default = _waves_default, bool(enabled)
    try:
        yield
    finally:
        _waves_default = saved


@gluon.jit
def _tile_slots(slots, slot_row, tile_idx, length, width, capacity, TILE_K, LAYOUT):
    """Return (clamped slot, valid) for one tile of a query row's selections."""
    positions = tile_idx * TILE_K + gl.arange(0, TILE_K, layout=LAYOUT)
    in_range = (positions < length) & (positions < width)
    slot = gl.amd.cdna4.buffer_load(
        slots + slot_row, positions, mask=in_range, other=-1
    )
    valid = in_range & (slot >= 0) & (slot < capacity)
    return gl.where(valid, slot, 0), valid


@gluon.jit
def _load_swa_rows(cache, slot, valid, page_stride, RAW_LAYOUT: gl.constexpr):
    """Load SWA rows: E4M3 bytes [TILE_K, 32, 16] and E8M0 scales [TILE_K, 32].

    A lane owns 16 contiguous value bytes of a row (one dwordx4). Chunk ``c``
    covers dims ``16c..16c+15``, whose E8M0 scale is byte ``c // 2``. Invalid
    rows (clamped to slot 0) load zero values.
    """
    scale_layout: gl.constexpr = gl.SliceLayout(2, RAW_LAYOUT)
    page_base = (slot // 64).to(tl.int64) * page_stride
    row = slot % 64
    chunks = gl.arange(0, 32, layout=gl.SliceLayout(0, scale_layout))
    lanes = gl.arange(0, 16, layout=gl.SliceLayout(0, gl.SliceLayout(1, RAW_LAYOUT)))
    value_offsets = (
        (page_base + row * 512)[:, None, None]
        + (chunks * 16)[None, :, None]
        + lanes[None, None, :]
    )
    scale_offsets = (page_base + 64 * 512 + row * 16)[:, None] + (chunks // 2)[None, :]
    values = gl.load(cache + value_offsets, mask=valid[:, None, None], other=0)
    return values, gl.load(cache + scale_offsets)


@gluon.jit
def _dequant_swa_rows(values, scales):
    """E4M3 times E8M0 scale into BF16 [TILE_K, 512]."""
    scales, values = gl.broadcast(scales[:, :, None], values)
    kv = gl.amd.cdna4.scaled_upcast(
        values.to(gl.float8e4nv, bitcast=True), scales, gl.bfloat16
    )
    return kv.reshape([kv.shape[0], 512])


@gluon.jit
def _load_global_rows(cache, slot, valid, page_stride, RAW_LAYOUT: gl.constexpr):
    """Load global rows: E2M1 words [TILE_K, 16, 2, 2], E4M3 scales [TILE_K, 16, 2].

    A lane owns 16 contiguous packed bytes (32 dims) of a row: chunk ``c``,
    scale group ``g`` of 16 dims (scale byte ``2c + g``), and word ``w``.
    Invalid rows (clamped to slot 0) get zero words and zero scales.
    """
    scale_layout: gl.constexpr = gl.SliceLayout(3, RAW_LAYOUT)
    chunk_layout: gl.constexpr = gl.SliceLayout(0, scale_layout)
    page_base = (slot // 64).to(tl.int64) * page_stride
    row = slot % 64
    chunks = gl.arange(0, 16, layout=gl.SliceLayout(1, chunk_layout))
    groups = gl.arange(0, 2, layout=gl.SliceLayout(0, chunk_layout))
    scale_idx = chunks[:, None] * 2 + groups[None, :]
    words = gl.arange(
        0,
        2,
        layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, RAW_LAYOUT))),
    )
    word_offsets = (
        ((page_base + row * 256) // 4)[:, None, None, None]
        + (scale_idx * 2)[None, :, :, None]
        + words[None, None, None, :]
    )
    scale_offsets = (page_base + 64 * 256 + row * 32)[:, None, None] + scale_idx[
        None, :, :
    ]
    keep = gl.where(valid, -1, 0)
    values = gl.load(cache.to(gl.pointer_type(gl.int32)) + word_offsets)
    scales = gl.load(cache + scale_offsets).to(gl.int32)
    return values & keep[:, None, None, None], (scales & keep[:, None, None]).to(
        gl.uint8
    )


@gluon.jit
def _e2m1_pair_scaled(pair, scale):
    """Scale one byte's two E2M1 values (FP32 pair in an int64) into BF16."""
    low = (pair & 0xFFFFFFFF).to(gl.int32).to(gl.float32, bitcast=True) * scale
    high = (pair >> 32).to(gl.int32).to(gl.float32, bitcast=True) * scale
    return low.to(gl.bfloat16), high.to(gl.bfloat16)


@gluon.jit
def _dequant_global_rows(values, scales):
    """E2M1 (even dim in the low nibble) times E4M3 into BF16 [TILE_K, 512].

    Both factors convert exactly to FP32, so their product is exact before the
    single BF16 rounding.
    """
    scale = scales.to(tl.float8e4nv, bitcast=True).to(gl.float32)
    values, scale = gl.broadcast(values, scale[:, :, :, None])
    # Each v_cvt_scalef32_pk_f32_fp4 turns one byte (op_sel picks it from the
    # word) into an FP32 pair, returned as an int64, at unit scale. Inline asm
    # because Gluon has no FP4 dtype and its scaled upcast yields only
    # BF16/FP16, which would need unpacking to FP32 for the E4M3 multiply.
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
    low0, high0 = _e2m1_pair_scaled(byte0, scale)
    low1, high1 = _e2m1_pair_scaled(byte1, scale)
    low2, high2 = _e2m1_pair_scaled(byte2, scale)
    low3, high3 = _e2m1_pair_scaled(byte3, scale)
    low = gl.join(gl.join(low0, low2), gl.join(low1, low3))
    high = gl.join(gl.join(high0, high2), gl.join(high1, high3))
    kv = gl.join(low, high)
    return kv.reshape([kv.shape[0], 512])


@gluon.jit
def _attend_tile(
    kv,
    kv_shared,
    valid_rows,
    q_dot,
    valid_heads,
    softmax_scale,
    max_value,
    denominator,
    accumulator,
    row_sum,
    row_count,
    active,
    with_row_sum,
    BLOCK_H: gl.constexpr,
    TILE_K: gl.constexpr,
    MFMA_LAYOUT: gl.constexpr,
):
    """Fold one dequantized BF16 tile [TILE_K, 512] into the softmax."""
    k_dot_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=MFMA_LAYOUT, k_width=8
    )
    p_dot_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=MFMA_LAYOUT, k_width=8
    )
    kv_shared.store(kv)
    v_dot = kv_shared.load(k_dot_layout)
    if active:
        k_dot = kv_shared.permute([1, 0]).load(k_dot_layout)
        scores = gl.zeros([BLOCK_H, TILE_K], dtype=gl.float32, layout=MFMA_LAYOUT)
        scores = gl.amd.cdna4.mfma(q_dot, k_dot, scores) * softmax_scale
        scores = gl.where(
            valid_heads[:, None] & valid_rows[None, :], scores, -float("inf")
        )
        tile_max = gl.max(scores, axis=1)
        next_max = gl.maximum(max_value, tile_max)
        safe_next_max = gl.where(next_max > -float("inf"), next_max, 0.0)
        previous_scale = gl.exp(max_value - safe_next_max)
        probabilities = gl.exp(scores - safe_next_max[:, None])
        denominator = previous_scale * denominator + gl.sum(probabilities, axis=1)
        accumulator *= previous_scale[:, None]
        p_dot = gl.convert_layout(probabilities.to(gl.bfloat16), p_dot_layout)
        accumulator = gl.amd.cdna4.mfma(p_dot, v_dot, accumulator)
        max_value = next_max
    if with_row_sum:
        # Invalid rows dequantize to zero, so all-one weights give the V row sum.
        ones = gl.full([BLOCK_H, TILE_K], 1.0, dtype=gl.bfloat16, layout=p_dot_layout)
        row_sum = gl.amd.cdna4.mfma(ones, v_dot, row_sum)
        row_count += gl.sum(valid_rows.to(gl.int32), axis=0)
    return max_value, denominator, accumulator, row_sum, row_count


@gluon.jit
def _attend_tile_all_heads(
    kv,
    kv_shared,
    valid_rows,
    q0,
    q1,
    q2,
    q3,
    valid_heads,
    softmax_scale,
    max_value,
    denominator,
    acc0,
    acc1,
    acc2,
    acc3,
    BLOCK_M: gl.constexpr,
    TILE_K: gl.constexpr,
    DIM_CHUNK: gl.constexpr,
    MFMA_LAYOUT: gl.constexpr,
):
    """Fold one dequantized BF16 tile [TILE_K, 512] into the softmax of all
    BLOCK_M heads.

    The tile is stored to LDS once. Each wave owns 16 heads: it reads the
    whole tile back as the transposed K operand and as V, in 128-dim chunks
    (q0..q3 and acc0..acc3 hold dims 0-127 .. 384-511), so its softmax rows
    stay within the wave.
    """
    k_dot_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=MFMA_LAYOUT, k_width=8
    )
    p_dot_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=MFMA_LAYOUT, k_width=8
    )
    kv_shared.store(kv)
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
    scores = gl.where(valid_heads[:, None] & valid_rows[None, :], scores, -float("inf"))
    tile_max = gl.max(scores, axis=1)
    next_max = gl.maximum(max_value, tile_max)
    safe_next_max = gl.where(next_max > -float("inf"), next_max, 0.0)
    previous_scale = gl.exp(max_value - safe_next_max)
    probabilities = gl.exp(scores - safe_next_max[:, None])
    denominator = previous_scale * denominator + gl.sum(probabilities, axis=1)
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


@gluon.jit
def _store_all_heads_chunk(
    acc,
    scale,
    dim_base: gl.constexpr,
    out_base,
    stride_o_h,
    part_acc,
    part_row,
    heads,
    num_heads,
    single,
    rope_row,
    DIM_CHUNK: gl.constexpr,
    ROPE_DIM: gl.constexpr,
    OUT_LAYOUT: gl.constexpr,
):
    """Store one 128-dim chunk of the all-heads accumulator.

    One split writes BF16 acc * scale (inverse RoPE on the tail chunk);
    otherwise the FP32 partial accumulator.
    """
    dims = dim_base + gl.arange(0, DIM_CHUNK, layout=gl.SliceLayout(0, OUT_LAYOUT))
    valid = (heads < num_heads)[:, None]
    if single:
        result = gl.convert_layout((acc * scale[:, None]).to(gl.bfloat16), OUT_LAYOUT)
        if ROPE_DIM > 0:
            if dim_base + DIM_CHUNK > 512 - ROPE_DIM:
                result = _inverse_rope(
                    result, dims, heads, rope_row, dim_base, ROPE_DIM
                )
        gl.store(
            out_base + heads[:, None].to(tl.int64) * stride_o_h + dims[None, :],
            result,
            mask=valid,
        )
    else:
        gl.store(
            part_acc + (part_row * num_heads + heads[:, None]) * 512 + dims[None, :],
            gl.convert_layout(acc, OUT_LAYOUT),
            mask=valid,
        )


@gluon.jit
def _inverse_rope(values, dims, rows, rope_row, dim_base, ROPE_DIM: gl.constexpr):
    """Rotate the interleaved RoPE tail of BF16 [rows, dims] output tiles.

    dims are absolute head dims; dim_base localizes the gather to the tile.
    Only the last ROPE_DIM of 512 rotate. rope_row points at the token's
    inverse cos/sin table row.
    """
    start: gl.constexpr = 512 - ROPE_DIM
    rope = dims >= start
    pair = gl.where(rope, (dims - start) // 2, 0)
    cosine = gl.load(rope_row + pair, mask=rope, other=1.0)
    sine = gl.load(rope_row + ROPE_DIM // 2 + pair, mask=rope, other=0.0)
    value = values.to(gl.float32)
    partner = gl.gather(
        value, ((dims - dim_base) ^ 1)[None, :] + rows[:, None] * 0, axis=1
    )
    first = value * cosine[None, :]
    second = partner * sine[None, :]
    rotated = gl.where(((dims & 1) != 0)[None, :], first + second, first - second)
    return gl.where(rope[None, :], rotated, value).to(gl.bfloat16)


@gluon.jit
def _all_heads_pass(
    q,
    swa_cache,
    swa_slots,
    global_cache,
    global_slots,
    attn_sink,
    out,
    part_stats,
    part_acc,
    stride_q_t,
    stride_q_h,
    swa_page_stride,
    swa_width,
    global_page_stride,
    global_width,
    stride_o_t,
    stride_o_h,
    softmax_scale,
    swa_capacity,
    global_capacity,
    num_heads,
    stride_rope,
    token_idx,
    head_base,
    single,
    swa_row,
    swa_first,
    swa_stop,
    swa_bound,
    global_row,
    global_first,
    global_stop,
    global_bound,
    part_row,
    rope_row,
    kv_shared,
    HAS_GLOBAL: gl.constexpr,
    BLOCK_M: gl.constexpr,
    TILE_K: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    ROPE_DIM: gl.constexpr,
):
    """One pass over this split's selected tiles for all BLOCK_M heads.

    Each tile's slots and rows are loaded, dequantized and stored to LDS once
    (not once per 16-head group); the four waves each own 16 heads for QK,
    softmax and PV. Same software pipeline, softmax and outputs as the
    per-group passes: slots two tiles ahead, rows one tile ahead.
    """
    # Four 128-dim chunks: one K chunk per score MFMA, one accumulator each.
    DIM_CHUNK: gl.constexpr = 128
    mfma: gl.constexpr = gl.amd.cdna4.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[4, 1],
    )
    swa_raw_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1, 16], [2, 32, 1], [4, 1, 1], [2, 1, 0]
    )
    global_raw_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1, 2, 2], [4, 16, 1, 1], [4, 1, 1, 1], [3, 2, 1, 0]
    )
    swa_row_layout: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, swa_raw_layout))
    global_row_layout: gl.constexpr = gl.SliceLayout(
        1, gl.SliceLayout(2, gl.SliceLayout(3, global_raw_layout))
    )
    score_row_layout: gl.constexpr = gl.SliceLayout(0, mfma)
    head_layout: gl.constexpr = gl.SliceLayout(1, mfma)
    q_dot_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma, k_width=8
    )
    out_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [4, 1], [1, 0])

    dot_heads = head_base + gl.arange(
        0, BLOCK_M, layout=gl.SliceLayout(1, q_dot_layout)
    )
    dot_dims = gl.arange(0, DIM_CHUNK, layout=gl.SliceLayout(0, q_dot_layout))
    q_rows = (
        q
        + token_idx.to(tl.int64) * stride_q_t
        + dot_heads[:, None].to(tl.int64) * stride_q_h
        + dot_dims[None, :]
    )
    q_mask = (dot_heads < num_heads)[:, None]
    q0 = gl.load(q_rows, mask=q_mask, other=0.0)
    q1 = gl.load(q_rows + DIM_CHUNK, mask=q_mask, other=0.0)
    q2 = gl.load(q_rows + 2 * DIM_CHUNK, mask=q_mask, other=0.0)
    q3 = gl.load(q_rows + 3 * DIM_CHUNK, mask=q_mask, other=0.0)
    score_heads = head_base + gl.arange(0, BLOCK_M, layout=head_layout)
    valid_heads = score_heads < num_heads
    # One split starts from the sink (logit sink, weight 1); split partials
    # start empty and the reduce kernel adds the sink once.
    sink = gl.load(attn_sink + score_heads, mask=valid_heads, other=0.0).to(gl.float32)
    max_value = gl.where(single, sink, -float("inf"))
    denominator = gl.where(single, 1.0, 0.0) + gl.zeros(
        [BLOCK_M], dtype=gl.float32, layout=head_layout
    )
    acc0 = gl.zeros([BLOCK_M, DIM_CHUNK], dtype=gl.float32, layout=mfma)
    acc1 = gl.zeros([BLOCK_M, DIM_CHUNK], dtype=gl.float32, layout=mfma)
    acc2 = gl.zeros([BLOCK_M, DIM_CHUNK], dtype=gl.float32, layout=mfma)
    acc3 = gl.zeros([BLOCK_M, DIM_CHUNK], dtype=gl.float32, layout=mfma)

    if HAS_GLOBAL:
        g_slot, g_valid = _tile_slots(
            global_slots,
            global_row,
            global_first,
            global_bound,
            global_width,
            global_capacity,
            TILE_K,
            global_row_layout,
        )
        _, g_score = _tile_slots(
            global_slots,
            global_row,
            global_first,
            global_bound,
            global_width,
            global_capacity,
            TILE_K,
            score_row_layout,
        )
        g_values, g_scales = _load_global_rows(
            global_cache, g_slot, g_valid, global_page_stride, global_raw_layout
        )
    s_slot, s_valid = _tile_slots(
        swa_slots,
        swa_row,
        swa_first,
        swa_bound,
        swa_width,
        swa_capacity,
        TILE_K,
        swa_row_layout,
    )
    _, s_score = _tile_slots(
        swa_slots,
        swa_row,
        swa_first,
        swa_bound,
        swa_width,
        swa_capacity,
        TILE_K,
        score_row_layout,
    )
    s_values, s_scales = _load_swa_rows(
        swa_cache, s_slot, s_valid, swa_page_stride, swa_raw_layout
    )
    n_slot, n_valid = _tile_slots(
        swa_slots,
        swa_row,
        swa_first + 1,
        swa_bound,
        swa_width,
        swa_capacity,
        TILE_K,
        swa_row_layout,
    )
    _, n_score = _tile_slots(
        swa_slots,
        swa_row,
        swa_first + 1,
        swa_bound,
        swa_width,
        swa_capacity,
        TILE_K,
        score_row_layout,
    )
    for tile in range(swa_first, swa_stop):
        nn_slot, nn_valid = _tile_slots(
            swa_slots,
            swa_row,
            tile + 2,
            swa_bound,
            swa_width,
            swa_capacity,
            TILE_K,
            swa_row_layout,
        )
        _, nn_score = _tile_slots(
            swa_slots,
            swa_row,
            tile + 2,
            swa_bound,
            swa_width,
            swa_capacity,
            TILE_K,
            score_row_layout,
        )
        n_values, n_scales = _load_swa_rows(
            swa_cache, n_slot, n_valid, swa_page_stride, swa_raw_layout
        )
        kv = _dequant_swa_rows(s_values, s_scales)
        max_value, denominator, acc0, acc1, acc2, acc3 = _attend_tile_all_heads(
            kv,
            kv_shared,
            s_score,
            q0,
            q1,
            q2,
            q3,
            valid_heads,
            softmax_scale,
            max_value,
            denominator,
            acc0,
            acc1,
            acc2,
            acc3,
            BLOCK_M,
            TILE_K,
            DIM_CHUNK,
            mfma,
        )
        s_values, s_scales, s_score = n_values, n_scales, n_score
        n_slot, n_valid, n_score = nn_slot, nn_valid, nn_score
    if HAS_GLOBAL:
        n_slot, n_valid = _tile_slots(
            global_slots,
            global_row,
            global_first + 1,
            global_bound,
            global_width,
            global_capacity,
            TILE_K,
            global_row_layout,
        )
        _, n_score = _tile_slots(
            global_slots,
            global_row,
            global_first + 1,
            global_bound,
            global_width,
            global_capacity,
            TILE_K,
            score_row_layout,
        )
        for tile in range(global_first, global_stop):
            nn_slot, nn_valid = _tile_slots(
                global_slots,
                global_row,
                tile + 2,
                global_bound,
                global_width,
                global_capacity,
                TILE_K,
                global_row_layout,
            )
            _, nn_score = _tile_slots(
                global_slots,
                global_row,
                tile + 2,
                global_bound,
                global_width,
                global_capacity,
                TILE_K,
                score_row_layout,
            )
            n_values, n_scales = _load_global_rows(
                global_cache,
                n_slot,
                n_valid,
                global_page_stride,
                global_raw_layout,
            )
            kv = _dequant_global_rows(g_values, g_scales)
            max_value, denominator, acc0, acc1, acc2, acc3 = _attend_tile_all_heads(
                kv,
                kv_shared,
                g_score,
                q0,
                q1,
                q2,
                q3,
                valid_heads,
                softmax_scale,
                max_value,
                denominator,
                acc0,
                acc1,
                acc2,
                acc3,
                BLOCK_M,
                TILE_K,
                DIM_CHUNK,
                mfma,
            )
            g_values, g_scales, g_score = n_values, n_scales, n_score
            n_slot, n_valid, n_score = nn_slot, nn_valid, nn_score

    out_heads = head_base + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, out_layout))
    out_base = out + token_idx.to(tl.int64) * stride_o_t
    scale = gl.where(denominator > 0.0, 1.0 / denominator, 0.0)
    if not single:
        stats = part_stats + (part_row * num_heads + score_heads) * 2
        gl.store(stats, max_value, mask=valid_heads)
        gl.store(stats + 1, denominator, mask=valid_heads)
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
        DIM_CHUNK,
        ROPE_DIM,
        out_layout,
    )
    _store_all_heads_chunk(
        acc1,
        scale,
        DIM_CHUNK,
        out_base,
        stride_o_h,
        part_acc,
        part_row,
        out_heads,
        num_heads,
        single,
        rope_row,
        DIM_CHUNK,
        ROPE_DIM,
        out_layout,
    )
    _store_all_heads_chunk(
        acc2,
        scale,
        2 * DIM_CHUNK,
        out_base,
        stride_o_h,
        part_acc,
        part_row,
        out_heads,
        num_heads,
        single,
        rope_row,
        DIM_CHUNK,
        ROPE_DIM,
        out_layout,
    )
    _store_all_heads_chunk(
        acc3,
        scale,
        3 * DIM_CHUNK,
        out_base,
        stride_o_h,
        part_acc,
        part_row,
        out_heads,
        num_heads,
        single,
        rope_row,
        DIM_CHUNK,
        ROPE_DIM,
        out_layout,
    )


def _selected_attention_metadata(grid, kernel, args):
    # Capacity bound without reading device lengths: every selected slot is
    # valid and every head is computed. Split partials are FP32 [heads, 512].
    tokens = args["q"].shape[0]
    heads = args["num_heads"]
    splits = grid[1]
    swa_width = args["swa_width"]
    global_width = args["global_width"] if args["HAS_GLOBAL"] else 0
    output_bytes = heads * _HEAD_DIM * (2 if splits == 1 else 4 * splits)
    return {
        "name": kernel.name,
        "flops16": 4 * tokens * heads * (swa_width + global_width) * _HEAD_DIM,
        "bytes": tokens
        * (
            swa_width * (_SWA_ROW_BYTES + 4)
            + global_width * (_GLOBAL_ROW_BYTES + 4)
            + heads * _HEAD_DIM * 2
            + output_bytes
        ),
    }


def _selected_attention_reduce_metadata(grid, kernel, args):
    tokens, heads = grid[0], args["num_heads"]
    return {
        "name": kernel.name,
        "bytes": tokens * heads * _HEAD_DIM * (4 * args["num_splits"] + 2),
    }


@gluon.jit(launch_metadata=_selected_attention_metadata)
def gluon_dsv41_selected_attention_gfx950(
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
    part_row_sum,
    part_count,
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
    HEAD_GROUPS: gl.constexpr,
    BLOCK_H: gl.constexpr,
    TILE_K: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    ROPE_DIM: gl.constexpr,
):
    # Program (t, s, b) covers query row t, the s-th contiguous share of its
    # selected tiles (SWA tiles first, then global tiles) and head block b.
    # With one split it adds the sink and writes the output; otherwise it
    # writes partial softmax state for the reduce kernel. Four waves split a
    # tile's rows for QK and the head dims for PV.
    mfma: gl.constexpr = gl.amd.cdna4.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    q_layout: gl.constexpr = gl.BlockedLayout([1, 8], [1, 64], [4, 1], [1, 0])
    q_block_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1, 8], [1, 1, 64], [1, 4, 1], [2, 1, 0]
    )
    swa_raw_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1, 16], [2, 32, 1], [4, 1, 1], [2, 1, 0]
    )
    global_raw_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1, 2, 2], [4, 16, 1, 1], [4, 1, 1, 1], [3, 2, 1, 0]
    )
    swa_row_layout: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, swa_raw_layout))
    global_row_layout: gl.constexpr = gl.SliceLayout(
        1, gl.SliceLayout(2, gl.SliceLayout(3, global_raw_layout))
    )
    score_row_layout: gl.constexpr = gl.SliceLayout(0, mfma)
    head_layout: gl.constexpr = gl.SliceLayout(1, mfma)
    kv_shared_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[512, 16]], [TILE_K, HEAD_DIM], [1, 0]
    )
    q_dot_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma, k_width=8
    )

    token_idx = gl.program_id(axis=0)
    split_idx = gl.program_id(axis=1)
    num_splits = gl.num_programs(axis=1)
    head_block = gl.program_id(axis=2)
    head_base = head_block * (HEAD_GROUPS * BLOCK_H)
    single = num_splits == 1
    swa_len = gl.minimum(gl.maximum(gl.load(swa_lens + token_idx), 0), swa_width)
    swa_tiles = gl.cdiv(swa_len, TILE_K)
    swa_row = token_idx.to(tl.int64) * swa_slot_stride
    if HAS_GLOBAL:
        global_len = gl.minimum(
            gl.maximum(gl.load(global_lens + token_idx), 0), global_width
        )
        global_row = token_idx.to(tl.int64) * global_slot_stride
    else:
        global_len = 0
        global_row = token_idx.to(tl.int64) * 0
    total_tiles = swa_tiles + gl.cdiv(global_len, TILE_K)
    tile_begin = split_idx * total_tiles // num_splits
    tile_end = (split_idx + 1) * total_tiles // num_splits
    # This split's SWA tiles [swa_first, swa_stop) and global tiles
    # [global_first, global_stop); rows past its share read as invalid.
    swa_first = gl.minimum(tile_begin, swa_tiles)
    swa_stop = gl.minimum(tile_end, swa_tiles)
    swa_bound = gl.minimum(swa_len, swa_stop * TILE_K)
    global_first = gl.maximum(tile_begin, swa_tiles) - swa_tiles
    global_stop = gl.maximum(tile_end, swa_tiles) - swa_tiles
    global_bound = gl.minimum(global_len, global_stop * TILE_K)

    # Bit g of active_groups marks a head group with a nonzero query, which
    # needs its own pass over the selected rows.
    block_groups = gl.arange(
        0, HEAD_GROUPS, layout=gl.SliceLayout(1, gl.SliceLayout(2, q_block_layout))
    )
    block_heads = (
        head_base
        + block_groups[:, None] * BLOCK_H
        + gl.arange(
            0, BLOCK_H, layout=gl.SliceLayout(0, gl.SliceLayout(2, q_block_layout))
        )[None, :]
    )
    block_dims = gl.arange(
        0, HEAD_DIM, layout=gl.SliceLayout(0, gl.SliceLayout(1, q_block_layout))
    )
    q_block = gl.load(
        q
        + token_idx.to(tl.int64) * stride_q_t
        + block_heads[:, :, None].to(tl.int64) * stride_q_h
        + block_dims[None, None, :],
        mask=(block_heads < num_heads)[:, :, None],
        other=0.0,
    )
    nonzero = gl.sum(gl.sum((q_block != 0.0).to(gl.int32), axis=2), axis=1)
    active_groups = gl.sum(gl.where(nonzero > 0, 1 << block_groups, 0), axis=0)
    need_row_sum = active_groups != (1 << HEAD_GROUPS) - 1
    kv_shared = gl.allocate_shared_memory(
        gl.bfloat16, [TILE_K, HEAD_DIM], layout=kv_shared_layout
    )

    q_heads = gl.arange(0, BLOCK_H, layout=gl.SliceLayout(1, q_layout))
    q_dims = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, q_layout))
    out_base = out + token_idx.to(tl.int64) * stride_o_t + q_dims[None, :]
    # With ROPE_DIM > 0 the single-split epilogue applies the inverse RoPE.
    rope_row = rope_cos_sin
    if ROPE_DIM > 0:
        rope_row += (
            gl.maximum(gl.load(rope_positions + token_idx), 0).to(tl.int64)
            * stride_rope
        )
    # Partial rows are [token, split, head] ([token, split] for row sums).
    part_row = (token_idx * num_splits + split_idx).to(tl.int64)
    # All four head groups real: one pass over the tiles serves all 64 heads.
    # Otherwise each active group (and group 0 for the row sum) takes a pass.
    one_pass = (active_groups == (1 << HEAD_GROUPS) - 1) & (HEAD_GROUPS == 4)
    if one_pass:
        _all_heads_pass(
            q,
            swa_cache,
            swa_slots,
            global_cache,
            global_slots,
            attn_sink,
            out,
            part_stats,
            part_acc,
            stride_q_t,
            stride_q_h,
            swa_page_stride,
            swa_width,
            global_page_stride,
            global_width,
            stride_o_t,
            stride_o_h,
            softmax_scale,
            swa_capacity,
            global_capacity,
            num_heads,
            stride_rope,
            token_idx,
            head_base,
            single,
            swa_row,
            swa_first,
            swa_stop,
            swa_bound,
            global_row,
            global_first,
            global_stop,
            global_bound,
            part_row,
            rope_row,
            kv_shared,
            HAS_GLOBAL,
            HEAD_GROUPS * BLOCK_H,
            TILE_K,
            HEAD_DIM,
            ROPE_DIM,
        )
    else:
        row_sum = gl.zeros([BLOCK_H, HEAD_DIM], dtype=gl.float32, layout=mfma)
        row_count = 0

        for group in range(HEAD_GROUPS):
            active = ((active_groups >> group) & 1) != 0
            if active or group == 0:
                with_row_sum = need_row_sum and group == 0
                heads = head_base + group * BLOCK_H + q_heads
                dot_heads = (
                    head_base
                    + group * BLOCK_H
                    + gl.arange(0, BLOCK_H, layout=gl.SliceLayout(1, q_dot_layout))
                )
                dot_dims = gl.arange(
                    0, HEAD_DIM, layout=gl.SliceLayout(0, q_dot_layout)
                )
                q_dot = gl.load(
                    q
                    + token_idx.to(tl.int64) * stride_q_t
                    + dot_heads[:, None].to(tl.int64) * stride_q_h
                    + dot_dims[None, :],
                    mask=(dot_heads < num_heads)[:, None],
                    other=0.0,
                )
                score_heads = (
                    head_base
                    + group * BLOCK_H
                    + gl.arange(0, BLOCK_H, layout=head_layout)
                )
                valid_heads = score_heads < num_heads
                # One split starts from the sink (logit sink, weight 1); split
                # partials start empty and the reduce kernel adds the sink once.
                sink = gl.load(attn_sink + score_heads, mask=valid_heads, other=0.0).to(
                    gl.float32
                )
                max_value = gl.where(single, sink, -float("inf"))
                denominator = gl.where(single, 1.0, 0.0) + gl.zeros(
                    [BLOCK_H], dtype=gl.float32, layout=head_layout
                )
                accumulator = gl.zeros(
                    [BLOCK_H, HEAD_DIM], dtype=gl.float32, layout=mfma
                )

                # Software pipeline: slots are fetched two tiles ahead and rows one
                # tile ahead of the tile being dequantized and attended. Both
                # segments' first tiles are issued before the SWA loop.
                if HAS_GLOBAL:
                    g_slot, g_valid = _tile_slots(
                        global_slots,
                        global_row,
                        global_first,
                        global_bound,
                        global_width,
                        global_capacity,
                        TILE_K,
                        global_row_layout,
                    )
                    _, g_score = _tile_slots(
                        global_slots,
                        global_row,
                        global_first,
                        global_bound,
                        global_width,
                        global_capacity,
                        TILE_K,
                        score_row_layout,
                    )
                    g_values, g_scales = _load_global_rows(
                        global_cache,
                        g_slot,
                        g_valid,
                        global_page_stride,
                        global_raw_layout,
                    )
                s_slot, s_valid = _tile_slots(
                    swa_slots,
                    swa_row,
                    swa_first,
                    swa_bound,
                    swa_width,
                    swa_capacity,
                    TILE_K,
                    swa_row_layout,
                )
                _, s_score = _tile_slots(
                    swa_slots,
                    swa_row,
                    swa_first,
                    swa_bound,
                    swa_width,
                    swa_capacity,
                    TILE_K,
                    score_row_layout,
                )
                s_values, s_scales = _load_swa_rows(
                    swa_cache, s_slot, s_valid, swa_page_stride, swa_raw_layout
                )
                n_slot, n_valid = _tile_slots(
                    swa_slots,
                    swa_row,
                    swa_first + 1,
                    swa_bound,
                    swa_width,
                    swa_capacity,
                    TILE_K,
                    swa_row_layout,
                )
                _, n_score = _tile_slots(
                    swa_slots,
                    swa_row,
                    swa_first + 1,
                    swa_bound,
                    swa_width,
                    swa_capacity,
                    TILE_K,
                    score_row_layout,
                )
                for tile in range(swa_first, swa_stop):
                    nn_slot, nn_valid = _tile_slots(
                        swa_slots,
                        swa_row,
                        tile + 2,
                        swa_bound,
                        swa_width,
                        swa_capacity,
                        TILE_K,
                        swa_row_layout,
                    )
                    _, nn_score = _tile_slots(
                        swa_slots,
                        swa_row,
                        tile + 2,
                        swa_bound,
                        swa_width,
                        swa_capacity,
                        TILE_K,
                        score_row_layout,
                    )
                    n_values, n_scales = _load_swa_rows(
                        swa_cache, n_slot, n_valid, swa_page_stride, swa_raw_layout
                    )
                    kv = _dequant_swa_rows(s_values, s_scales)
                    max_value, denominator, accumulator, row_sum, row_count = (
                        _attend_tile(
                            kv,
                            kv_shared,
                            s_score,
                            q_dot,
                            valid_heads,
                            softmax_scale,
                            max_value,
                            denominator,
                            accumulator,
                            row_sum,
                            row_count,
                            active,
                            with_row_sum,
                            BLOCK_H,
                            TILE_K,
                            mfma,
                        )
                    )
                    s_values, s_scales, s_score = n_values, n_scales, n_score
                    n_slot, n_valid, n_score = nn_slot, nn_valid, nn_score
                if HAS_GLOBAL:
                    n_slot, n_valid = _tile_slots(
                        global_slots,
                        global_row,
                        global_first + 1,
                        global_bound,
                        global_width,
                        global_capacity,
                        TILE_K,
                        global_row_layout,
                    )
                    _, n_score = _tile_slots(
                        global_slots,
                        global_row,
                        global_first + 1,
                        global_bound,
                        global_width,
                        global_capacity,
                        TILE_K,
                        score_row_layout,
                    )
                    for tile in range(global_first, global_stop):
                        nn_slot, nn_valid = _tile_slots(
                            global_slots,
                            global_row,
                            tile + 2,
                            global_bound,
                            global_width,
                            global_capacity,
                            TILE_K,
                            global_row_layout,
                        )
                        _, nn_score = _tile_slots(
                            global_slots,
                            global_row,
                            tile + 2,
                            global_bound,
                            global_width,
                            global_capacity,
                            TILE_K,
                            score_row_layout,
                        )
                        n_values, n_scales = _load_global_rows(
                            global_cache,
                            n_slot,
                            n_valid,
                            global_page_stride,
                            global_raw_layout,
                        )
                        kv = _dequant_global_rows(g_values, g_scales)
                        max_value, denominator, accumulator, row_sum, row_count = (
                            _attend_tile(
                                kv,
                                kv_shared,
                                g_score,
                                q_dot,
                                valid_heads,
                                softmax_scale,
                                max_value,
                                denominator,
                                accumulator,
                                row_sum,
                                row_count,
                                active,
                                with_row_sum,
                                BLOCK_H,
                                TILE_K,
                                mfma,
                            )
                        )
                        g_values, g_scales, g_score = n_values, n_scales, n_score
                        n_slot, n_valid, n_score = nn_slot, nn_valid, nn_score

                if active:
                    if single:
                        scale = gl.where(denominator > 0.0, 1.0 / denominator, 0.0)
                        result = gl.convert_layout(
                            (accumulator * scale[:, None]).to(gl.bfloat16), q_layout
                        )
                        if ROPE_DIM > 0:
                            result = _inverse_rope(
                                result, q_dims, heads, rope_row, 0, ROPE_DIM
                            )
                        gl.store(
                            out_base + heads[:, None].to(tl.int64) * stride_o_h,
                            result,
                            mask=(heads < num_heads)[:, None],
                        )
                    else:
                        stats = part_stats + (part_row * num_heads + score_heads) * 2
                        gl.store(stats, max_value, mask=valid_heads)
                        gl.store(stats + 1, denominator, mask=valid_heads)
                        gl.store(
                            part_acc
                            + (part_row * num_heads + heads[:, None]) * HEAD_DIM
                            + q_dims[None, :],
                            gl.convert_layout(accumulator, q_layout),
                            mask=(heads < num_heads)[:, None],
                        )

        if need_row_sum:
            if single:
                # A zero query scores exactly zero on every valid row, so its output
                # is row_sum * e^-m / (count * e^-m + e^(sink - m)), m = max(sink, 0).
                count = row_count.to(gl.float32)
                for group in range(HEAD_GROUPS):
                    if ((active_groups >> group) & 1) == 0:
                        score_heads = (
                            head_base
                            + group * BLOCK_H
                            + gl.arange(0, BLOCK_H, layout=head_layout)
                        )
                        sink = gl.load(
                            attn_sink + score_heads,
                            mask=score_heads < num_heads,
                            other=0.0,
                        ).to(gl.float32)
                        frame = gl.maximum(sink, 0.0)
                        weight = gl.exp(-frame)
                        total = count * weight + gl.exp(sink - frame)
                        coefficient = gl.where(total > 0.0, weight / total, 0.0)
                        heads = head_base + group * BLOCK_H + q_heads
                        result = gl.convert_layout(
                            (row_sum * coefficient[:, None]).to(gl.bfloat16), q_layout
                        )
                        if ROPE_DIM > 0:
                            result = _inverse_rope(
                                result, q_dims, heads, rope_row, 0, ROPE_DIM
                            )
                        gl.store(
                            out_base + heads[:, None].to(tl.int64) * stride_o_h,
                            result,
                            mask=(heads < num_heads)[:, None],
                        )
            else:
                # Every row of row_sum holds the same sum; head row 0 is stored.
                gl.store(
                    part_row_sum
                    + part_row * HEAD_DIM
                    + q_dims[None, :]
                    + q_heads[:, None] * 0,
                    gl.convert_layout(row_sum, q_layout),
                    mask=(q_heads == 0)[:, None],
                )
                gl.store(part_count + part_row, row_count)
    if not single:
        if split_idx == 0:
            gl.store(
                part_active + token_idx * gl.num_programs(axis=2) + head_block,
                active_groups,
            )


@gluon.jit
def _split_state(part_stats, part_count, rows, heads, num_heads, mask, active):
    """Per-split (max, sum) [splits, heads]; zero-query heads use frame 0, count."""
    if active:
        stats = (
            part_stats + (rows[:, None].to(tl.int64) * num_heads + heads[None, :]) * 2
        )
        split_max = gl.load(stats, mask=mask, other=-float("inf"))
        split_sum = gl.load(stats + 1, mask=mask, other=0.0)
    else:
        count = gl.load(
            part_count + rows[:, None] + heads[None, :] * 0, mask=mask, other=0
        )
        split_max = gl.where(count > 0, 0.0, -float("inf"))
        split_sum = count.to(gl.float32)
    return split_max, split_sum


@gluon.jit
def _reduce_splits(
    part_stats,
    part_acc,
    part_row_sum,
    part_count,
    attn_sink,
    out,
    token_idx,
    row_base,
    num_splits,
    active,
    stride_o_t,
    stride_o_h,
    num_heads,
    rope_positions,
    rope_cos_sin,
    stride_rope,
    BLOCK_H: gl.constexpr,
    MAX_SPLITS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    DIM_BLOCK: gl.constexpr,
    ROPE_DIM: gl.constexpr,
):
    """Merge token ``token_idx``'s ``num_splits`` partial rows from
    ``row_base`` for this program's 16 heads and ``DIM_BLOCK`` dims, adding
    the sink once.

    Zero-query heads (not ``active``) use frame 0, weight ``count`` and value
    ``row_sum`` for every split, which is exactly their all-zero-score softmax
    state. Splits are merged four at a time so their loads are in flight
    together.
    """
    CHUNK: gl.constexpr = 4
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 1, 4], [1, 64 // (DIM_BLOCK // 4), DIM_BLOCK // 4], [1, 4, 1], [2, 1, 0]
    )
    stat_layout: gl.constexpr = gl.SliceLayout(2, layout)
    out_layout: gl.constexpr = gl.SliceLayout(0, layout)
    group_idx = gl.program_id(axis=1)
    dim_base = gl.program_id(axis=2) * DIM_BLOCK
    heads = group_idx * BLOCK_H + gl.arange(
        0, BLOCK_H, layout=gl.SliceLayout(0, stat_layout)
    )
    valid_head = heads < num_heads
    sink = gl.load(attn_sink + heads, mask=valid_head, other=0.0).to(gl.float32)
    splits = gl.arange(0, MAX_SPLITS, layout=gl.SliceLayout(1, stat_layout))
    split_max, _ = _split_state(
        part_stats,
        part_count,
        row_base + splits,
        heads,
        num_heads,
        (splits < num_splits)[:, None] & valid_head[None, :],
        active,
    )
    frame = gl.maximum(gl.max(split_max, axis=0), sink)
    frame = gl.where(frame > -float("inf"), frame, 0.0)
    total = gl.exp(sink - frame)
    merged = gl.zeros([BLOCK_H, DIM_BLOCK], dtype=gl.float32, layout=out_layout)
    out_heads = group_idx * BLOCK_H + gl.arange(
        0, BLOCK_H, layout=gl.SliceLayout(1, out_layout)
    )
    dims = dim_base + gl.arange(0, DIM_BLOCK, layout=gl.SliceLayout(0, out_layout))
    chunk = gl.arange(0, CHUNK, layout=gl.SliceLayout(1, stat_layout))
    chunk_dims = dim_base + gl.arange(
        0, DIM_BLOCK, layout=gl.SliceLayout(0, gl.SliceLayout(1, layout))
    )
    for start in gl.static_range(0, MAX_SPLITS, CHUNK):
        if start < num_splits:
            split = start + chunk
            valid = (split < num_splits)[:, None] & valid_head[None, :]
            rows = row_base + split
            chunk_max, chunk_sum = _split_state(
                part_stats, part_count, rows, heads, num_heads, valid, active
            )
            weight = gl.exp(chunk_max - frame[None, :])
            total += gl.sum(chunk_sum * weight, axis=0)
            if active:
                values = gl.load(
                    part_acc
                    + (
                        rows[:, None, None].to(tl.int64) * num_heads
                        + heads[None, :, None]
                    )
                    * HEAD_DIM
                    + chunk_dims[None, None, :],
                    mask=valid[:, :, None],
                    other=0.0,
                )
            else:
                values = gl.load(
                    part_row_sum
                    + rows[:, None, None].to(tl.int64) * HEAD_DIM
                    + chunk_dims[None, None, :]
                    + heads[None, :, None] * 0,
                    mask=valid[:, :, None],
                    other=0.0,
                )
            merged += gl.sum(values * weight[:, :, None], axis=0)
    scale = gl.convert_layout(
        gl.where(total > 0.0, 1.0 / total, 0.0), gl.SliceLayout(1, out_layout)
    )
    result = (merged * scale[:, None]).to(gl.bfloat16)
    if ROPE_DIM > 0:
        if dim_base + DIM_BLOCK > HEAD_DIM - ROPE_DIM:
            rope_row = (
                rope_cos_sin
                + gl.maximum(gl.load(rope_positions + token_idx), 0).to(tl.int64)
                * stride_rope
            )
            result = _inverse_rope(
                result, dims, out_heads, rope_row, dim_base, ROPE_DIM
            )
    gl.store(
        out
        + token_idx.to(tl.int64) * stride_o_t
        + out_heads[:, None].to(tl.int64) * stride_o_h
        + dims[None, :],
        result,
        mask=(out_heads < num_heads)[:, None],
    )


@gluon.jit(launch_metadata=_selected_attention_reduce_metadata)
def gluon_dsv41_selected_attention_reduce_gfx950(
    part_stats,
    part_acc,
    part_row_sum,
    part_count,
    part_active,
    attn_sink,
    out,
    stride_o_t: tl.int64,
    stride_o_h: tl.int64,
    num_heads,
    num_splits,
    head_blocks,
    rope_positions,
    rope_cos_sin,
    stride_rope: tl.int64,
    BLOCK_H: gl.constexpr,
    HEAD_GROUPS: gl.constexpr,
    MAX_SPLITS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    DIM_BLOCK: gl.constexpr,
    ROPE_DIM: gl.constexpr,
):
    """Merge one token's split partials (rows token * num_splits + split)
    for 16 heads and ``DIM_BLOCK`` dims (``_reduce_splits``)."""
    token_idx = gl.program_id(axis=0)
    group_idx = gl.program_id(axis=1)
    active_bits = gl.load(
        part_active + token_idx * head_blocks + group_idx // HEAD_GROUPS
    )
    active = ((active_bits >> (group_idx % HEAD_GROUPS)) & 1) != 0
    _reduce_splits(
        part_stats,
        part_acc,
        part_row_sum,
        part_count,
        attn_sink,
        out,
        token_idx,
        token_idx * num_splits,
        num_splits,
        active,
        stride_o_t,
        stride_o_h,
        num_heads,
        rope_positions,
        rope_cos_sin,
        stride_rope,
        BLOCK_H,
        MAX_SPLITS,
        HEAD_DIM,
        DIM_BLOCK,
        ROPE_DIM,
    )


def _selected_attention_tail_reduce_metadata(grid, kernel, args):
    return {
        "name": kernel.name,
        "bytes": grid[0] * args["num_heads"] * _HEAD_DIM * 6,
    }


@gluon.jit(launch_metadata=_selected_attention_tail_reduce_metadata)
def gluon_dsv41_selected_attention_tail_reduce_gfx950(
    part_stats,
    part_acc,
    tail_entries,
    attn_sink,
    out,
    stride_o_t: tl.int64,
    stride_o_h: tl.int64,
    num_heads,
    rope_positions,
    rope_cos_sin,
    stride_rope: tl.int64,
    BLOCK_H: gl.constexpr,
    MAX_SPLITS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    DIM_BLOCK: gl.constexpr,
    ROPE_DIM: gl.constexpr,
):
    """The persistent eight-wave mode's split rows: program (e, g, d) merges
    the row of ``tail_entries`` slot e, (row, first partial row, pieces), or
    does nothing for a slot of row -1 (``_reduce_splits``; every head of an
    eight-wave partial is computed)."""
    entry = tail_entries + gl.program_id(axis=0) * 4
    token_idx = gl.load(entry)
    if token_idx >= 0:
        _reduce_splits(
            part_stats,
            part_acc,
            part_stats,
            tail_entries,
            attn_sink,
            out,
            token_idx,
            gl.load(entry + 1),
            gl.load(entry + 2),
            True,
            stride_o_t,
            stride_o_h,
            num_heads,
            rope_positions,
            rope_cos_sin,
            stride_rope,
            BLOCK_H,
            MAX_SPLITS,
            HEAD_DIM,
            DIM_BLOCK,
            ROPE_DIM,
        )


def _output(out, shape, dtype, device):
    if out is None:
        return torch.empty(shape, dtype=dtype, device=device)
    if (
        out.shape != shape
        or out.dtype != dtype
        or out.device != device
        or not out.is_contiguous()
    ):
        raise ValueError(
            "out must have the specified shape, dtype, device and be contiguous"
        )
    return out


def _cache(cache, row_bytes, name):
    if (
        cache.dtype != torch.uint8
        or cache.ndim != 3
        or cache.shape[1:] != (64, row_bytes)
    ):
        raise ValueError(f"{name} cache must be uint8 [pages, 64, {row_bytes}]")
    # Native reads need contiguous page bytes and 16-byte aligned pages.
    if (
        cache.stride(2) != 1
        or cache.stride(1) != row_bytes
        or cache.stride(0) % 16 != 0
        or cache.data_ptr() % 16 != 0
    ):
        raise ValueError(f"{name} cache pages must be contiguous and 16-byte aligned")


def _integers(x, shape, name):
    if x.shape != shape or x.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name} must be int32/int64 with shape {shape}")


def launch_gluon_dsv41_selected_attention_gfx950(
    q,
    swa_cache,
    swa_slots,
    swa_lens,
    global_cache,
    global_slots,
    global_lens,
    attn_sink,
    softmax_scale,
    out,
    query_chunk_size,
    schedule,
    prefill_kv,
    prefill_indices,
    rope_positions=None,
    rope_cos_sin=None,
    *,
    waves=None,
    persistent=None,
    fp8=None,
    fp8_early_loads=None,
    fp8_branch_dma=None,
    query_cos_sin=None,
):
    """Fused SWA+global selected attention over V4.1 page-planar caches.

    With ``rope_positions`` [tokens] and an FP32 ``rope_cos_sin`` table
    [positions, rope_dim] (inverse signs), the output tail is also rotated, as
    ``rope_inplace`` would do afterwards.

    With ``rope_positions`` and an FP32 ``query_cos_sin`` table (the forward
    RoPE), ``q`` is taken before its RoPE: the attention uses
    ``rope_inplace(q, rope_positions, query_cos_sin)``. The eight-wave grid
    kernel (both operand modes) and the E4M3 prefill kernel rotate it in
    their prologue and leave ``q`` unchanged; every other kernel gets it
    rotated in place by ``rope_inplace`` first. For a prefill workspace the
    output RoPE is likewise the E4M3 kernel's epilogue, or ``rope_inplace``
    after the others. With both tables, ``rope_cos_sin`` must be
    ``query_cos_sin``'s inverse (the same cosines, the negated sines): the
    E4M3 kernel rotates its output back by the query table.

    ``waves=True`` (or ``None`` with ``TOKENSPEED_DSV41_SELECTED_WAVES=1`` /
    ``use_selected_waves(True)``) runs the eight-wave DMA-ring kernel of
    ``selected_waves.py`` where ``selected_waves_plan`` allows it; it uses the
    same split rule and reduce kernel. ``persistent=True`` (or ``None`` with
    ``TOKENSPEED_DSV41_SELECTED_PERSISTENT=1`` / ``use_selected_persistent``)
    runs that kernel's persistent work-list mode where
    ``selected_persistent_applies`` allows it. ``fp8=True`` (or ``None`` with
    ``TOKENSPEED_DSV41_SELECTED_FP8=1`` / ``use_selected_fp8(True)``) runs the
    eight-wave grid kernel with FP8 operands (selected_waves.py's FP8 mode:
    E4M3 queries, keys, values and P; it needs |K|, |V| <= 448, as vLLM's
    per-tensor E4M3 cache does) where it runs and the persistent mode does
    not. ``fp8_early_loads=True`` (or ``None`` with
    ``TOKENSPEED_DSV41_SELECTED_FP8_EARLY_LOADS=1`` /
    ``use_selected_fp8_early_loads(True)``) makes that mode issue every load
    of a row's start before any wait (same arithmetic, same output bits).
    ``fp8_branch_dma=True`` (or ``None`` with
    ``TOKENSPEED_DSV41_SELECTED_FP8_BRANCH_DMA=1`` /
    ``use_selected_fp8_branch_dma(True)``) makes it choose each tile DMA's
    cache by a branch (the same copies, the same output bits).
    """
    attn_sink = attn_sink[: q.shape[1]]
    for table in (rope_cos_sin, query_cos_sin):
        if table is not None and (
            table.ndim != 2
            or table.dtype != torch.float32
            or table.stride(1) != 1
            or table.shape[1] not in (2, 4, 8, 16, 32, 64)
        ):
            raise ValueError("RoPE tables must be FP32 [positions, rope_dim]")
    if query_cos_sin is not None:
        if rope_positions is None:
            raise ValueError("query_cos_sin requires rope_positions")
        _integers(rope_positions, (q.shape[0],), "rope_positions")
        if rope_cos_sin is not None and (
            rope_cos_sin.stride(0) != query_cos_sin.stride(0)
            or rope_cos_sin.shape[1] != query_cos_sin.shape[1]
        ):
            raise ValueError("the query and output RoPE tables must share a layout")
    if prefill_kv is not None:
        if prefill_indices is None:
            raise ValueError("prefill_kv requires prefill_indices")
        if (
            rope_cos_sin is not None or query_cos_sin is not None
        ) and prefill_kv.dtype != torch.float8_e4m3fn:
            # Only the E4M3 kernel rotates in place of the separate launches.
            if query_cos_sin is not None:
                rope_inplace(q, rope_positions, query_cos_sin)
            out = launch_gluon_dsv41_selected_attention_gfx950(
                q, swa_cache, swa_slots, swa_lens, global_cache, global_slots,
                global_lens, attn_sink, softmax_scale, out, query_chunk_size,
                schedule, prefill_kv, prefill_indices,
            )  # fmt: skip
            if rope_cos_sin is not None:
                rope_inplace(out, rope_positions, rope_cos_sin)
            return out
        if rope_cos_sin is not None and query_cos_sin is None:
            raise ValueError("output RoPE of a prefill workspace needs query_cos_sin")
        from tokenspeed_kernel.ops.attention.dsv41 import dense_prefill

        out = _output(out, q.shape, q.dtype, q.device)
        lengths = torch.full(
            (q.shape[0],),
            prefill_indices.shape[-1],
            dtype=torch.int32,
            device=q.device,
        )
        width = prefill_indices.shape[-1]
        if prefill_kv.dtype == torch.float8_e4m3fn:
            # The opt-in E4M3 workspace: FP8 dots at any width (holes and the
            # last tile's overhang are masked in the kernel).
            return dense_prefill_fp8.gluon_dsv41_dense_prefill_fp8_gfx950(
                q=q,
                kv=prefill_kv,
                indices=prefill_indices,
                lens=lengths,
                attn_sink=attn_sink,
                softmax_scale=softmax_scale,
                out=out,
                positions=rope_positions,
                cos_sin=query_cos_sin,
                rotate_query=query_cos_sin is not None,
                rotate_output=rope_cos_sin is not None,
            )
        if q.shape[1] in (64, 128) and width > 128 and width % 32 != 0:
            # The dense-workspace kernel needs whole 32-row tiles, so this width
            # (the DSpark window plus its block, 133) would take the portable
            # Triton kernel, one program per head. Pad to whole 64-row tiles
            # past the lengths and mask the selection's -1 rows instead.
            padded = triton.cdiv(width, 64) * 64
            return dense_prefill_sparse.gluon_dsv41_dense_prefill_sparse_gfx950(
                q=q.contiguous(),
                kv=prefill_kv,
                indices=F.pad(prefill_indices, (0, padded - width), value=-1),
                lens=lengths,
                attn_sink=attn_sink.contiguous(),
                softmax_scale=softmax_scale,
                out=out,
            )
        dense_prefill(
            q=q.contiguous(),
            kv=prefill_kv,
            indices=prefill_indices,
            lens=lengths,
            attn_sink=attn_sink.contiguous(),
            softmax_scale=softmax_scale,
            out=out,
            lse=None,
            override=None,
            solution=None,
        )
        return out
    if prefill_indices is not None:
        raise ValueError("prefill_indices requires prefill_kv")
    rope = rope_cos_sin is not None
    if rope:
        _integers(rope_positions, (q.shape[0],), "rope_positions")
    elif rope_positions is not None and query_cos_sin is None:
        raise ValueError("rope_positions requires rope_cos_sin")
    if q.ndim != 3 or q.shape[-1] != 512 or q.dtype != torch.bfloat16 or q.shape[1] < 1:
        raise ValueError("q must be BF16 [tokens, heads, 512]")
    if query_chunk_size < 1:
        raise ValueError("query_chunk_size must be positive")
    extras = (
        swa_cache,
        swa_slots,
        swa_lens,
        global_cache,
        global_slots,
        global_lens,
        attn_sink,
        out,
    )
    if not q.is_cuda or any(t.device != q.device for t in extras if t is not None):
        raise ValueError("all tensors must share a CUDA/ROCm device")
    if attn_sink.shape != (q.shape[1],) or attn_sink.dtype != torch.float32:
        raise ValueError("attn_sink must be FP32 [heads]")
    # E4M3 rows (512 bytes, unit scale) in both caches, or the V4.1 rows.
    e4m3 = swa_cache is not None and swa_cache.ndim == 3 and (
        swa_cache.shape[2] == _E4M3_ROW_BYTES
    )
    swa_row_bytes = _E4M3_ROW_BYTES if e4m3 else _SWA_ROW_BYTES
    global_row_bytes = _E4M3_ROW_BYTES if e4m3 else _GLOBAL_ROW_BYTES
    _cache(swa_cache, swa_row_bytes, "swa")
    if swa_slots.ndim != 2 or swa_slots.shape[0] != q.shape[0]:
        raise ValueError("slots must have one row per query")
    _integers(swa_slots, swa_slots.shape, "slots")
    _integers(swa_lens, (q.shape[0],), "lens")
    has_global = global_cache is not None
    if not has_global:
        if global_slots is not None or global_lens is not None:
            raise ValueError(
                "absent global cache requires None global slots and lengths"
            )
    else:
        if global_slots is None or global_lens is None:
            raise ValueError("global cache requires global slots and lengths")
        _cache(global_cache, global_row_bytes, "global")
        if global_slots.ndim != 2 or global_slots.shape[0] != q.shape[0]:
            raise ValueError("slots must have one row per query")
        _integers(global_slots, global_slots.shape, "slots")
        _integers(global_lens, (q.shape[0],), "lens")
    out = _output(out, q.shape, q.dtype, q.device)
    width = swa_slots.shape[1] + (global_slots.shape[1] if has_global else 0)
    if q.shape[0] == 0 or width == 0:
        return out.zero_()

    scale = float(softmax_scale)
    if not math.isfinite(scale):
        raise ValueError("softmax_scale must be finite")

    q = q.contiguous()
    sink = attn_sink.contiguous()
    swa_slots_i = swa_slots.to(torch.int32).contiguous()
    swa_lens_i = swa_lens.to(torch.int32).contiguous()
    if has_global:
        global_slots_i = global_slots.to(torch.int32).contiguous()
        global_lens_i = global_lens.to(torch.int32).contiguous()
        global_cache_u8 = global_cache
        global_width = global_slots_i.shape[1]
        global_capacity = global_cache.shape[0] * _PAGE_ROWS
        global_page_stride = global_cache.stride(0)
        global_slot_stride = global_slots_i.stride(0)
    else:
        global_slots_i = swa_slots_i
        global_lens_i = swa_lens_i
        global_cache_u8 = swa_cache
        global_width = 0
        global_capacity = 0
        global_page_stride = 0
        global_slot_stride = 0

    if e4m3:
        # Only the FP8 mode reads E4M3 rows in place: it runs wherever the
        # eight-wave plan allows unless the call asks for another kernel;
        # every other shape takes the portable gather and dense attention.
        plan = None
        if (True if waves is None else waves) and (True if fp8 is None else fp8):
            plan = selected_waves_plan(
                q.shape[1], swa_slots_i.shape[1], global_width
            )
        if plan is None:
            if query_cos_sin is not None:
                # Only the eight-wave grid kernel rotates the queries in its
                # prologue.
                rope_inplace(q, rope_positions, query_cos_sin)
            return _e4m3_portable(
                q,
                swa_cache,
                swa_slots,
                swa_lens,
                global_cache if has_global else None,
                global_slots if has_global else None,
                global_lens if has_global else None,
                sink,
                scale,
                out,
                query_chunk_size,
                rope_positions,
                rope_cos_sin,
            )
        return _launch_waves(
            q,
            swa_cache,
            swa_slots_i,
            swa_lens_i,
            global_cache_u8,
            global_slots_i,
            global_lens_i,
            global_width,
            global_capacity,
            global_page_stride,
            global_slot_stride,
            has_global,
            sink,
            scale,
            out,
            rope,
            rope_positions,
            rope_cos_sin,
            plan,
            False,
            True,
            _fp8_early_loads_default if fp8_early_loads is None else fp8_early_loads,
            False,
            query_cos_sin=query_cos_sin,
            query_positions=rope_positions,
            e4m3_slots=_E4M3_SLOTS,
        )

    plan = None
    if _waves_default if waves is None else waves:
        plan = selected_waves_plan(q.shape[1], swa_slots_i.shape[1], global_width)
    persistent = _persistent_default if persistent is None else persistent
    if query_cos_sin is not None and (
        plan is None
        or (persistent and selected_persistent_applies(q.shape[0], q.shape[1]))
    ):
        # Only the eight-wave grid kernel rotates the queries in its prologue.
        rope_inplace(q, rope_positions, query_cos_sin)
        query_cos_sin = None
    if plan is not None:
        return _launch_waves(
            q,
            swa_cache,
            swa_slots_i,
            swa_lens_i,
            global_cache_u8,
            global_slots_i,
            global_lens_i,
            global_width,
            global_capacity,
            global_page_stride,
            global_slot_stride,
            has_global,
            sink,
            scale,
            out,
            rope,
            rope_positions,
            rope_cos_sin,
            plan,
            persistent,
            _fp8_default if fp8 is None else fp8,
            _fp8_early_loads_default if fp8_early_loads is None else fp8_early_loads,
            _fp8_branch_dma_default if fp8_branch_dma is None else fp8_branch_dma,
            query_cos_sin,
            rope_positions,
        )

    head_groups = min(_HEAD_GROUPS_PER_CTA, triton.cdiv(q.shape[1], _BLOCK_H))
    head_blocks = triton.cdiv(q.shape[1], head_groups * _BLOCK_H)
    tokens = q.shape[0]
    # Split each row's selected tiles over workgroups so small batches still
    # fill the GPU. The split count depends only on shapes, never on lengths.
    max_tiles = triton.cdiv(swa_slots_i.shape[1], _TILE_K) + triton.cdiv(
        global_width, _TILE_K
    )
    splits = _splits(tokens, head_blocks, max_tiles)
    if splits > 1:
        heads = q.shape[1]
        part_stats = torch.empty(
            (tokens, splits, heads, 2), dtype=torch.float32, device=q.device
        )
        part_acc = torch.empty(
            (tokens, splits, heads, _HEAD_DIM), dtype=torch.float32, device=q.device
        )
        part_row_sum = torch.empty(
            (tokens, splits, _HEAD_DIM), dtype=torch.float32, device=q.device
        )
        part_count = torch.empty((tokens, splits), dtype=torch.int32, device=q.device)
        part_active = torch.empty(
            (tokens, head_blocks), dtype=torch.int32, device=q.device
        )
    else:
        part_stats = part_acc = part_row_sum = sink
        part_count = part_active = swa_lens_i
    gluon_dsv41_selected_attention_gfx950[(tokens, splits, head_blocks)](
        q,
        swa_cache,
        swa_slots_i,
        swa_lens_i,
        global_cache_u8,
        global_slots_i,
        global_lens_i,
        sink,
        out,
        part_stats,
        part_acc,
        part_row_sum,
        part_count,
        part_active,
        q.stride(0),
        q.stride(1),
        swa_cache.stride(0),
        swa_slots_i.stride(0),
        swa_slots_i.shape[1],
        global_page_stride,
        global_slot_stride,
        global_width,
        out.stride(0),
        out.stride(1),
        scale,
        swa_cache.shape[0] * _PAGE_ROWS,
        global_capacity,
        q.shape[1],
        rope_positions if rope else swa_lens_i,
        rope_cos_sin if rope else sink,
        rope_cos_sin.stride(0) if rope else 0,
        HAS_GLOBAL=has_global,
        HEAD_GROUPS=head_groups,
        BLOCK_H=_BLOCK_H,
        TILE_K=_TILE_K,
        HEAD_DIM=_HEAD_DIM,
        ROPE_DIM=rope_cos_sin.shape[1] if rope else 0,
        num_warps=4,
        num_stages=1,
    )
    if splits > 1:
        gluon_dsv41_selected_attention_reduce_gfx950[
            (tokens, triton.cdiv(q.shape[1], _BLOCK_H), _HEAD_DIM // _REDUCE_DIM_BLOCK)
        ](
            part_stats,
            part_acc,
            part_row_sum,
            part_count,
            part_active,
            sink,
            out,
            out.stride(0),
            out.stride(1),
            q.shape[1],
            splits,
            head_blocks,
            rope_positions if rope else swa_lens_i,
            rope_cos_sin if rope else sink,
            rope_cos_sin.stride(0) if rope else 0,
            BLOCK_H=_BLOCK_H,
            HEAD_GROUPS=head_groups,
            MAX_SPLITS=_MAX_SPLITS,
            HEAD_DIM=_HEAD_DIM,
            DIM_BLOCK=_REDUCE_DIM_BLOCK,
            ROPE_DIM=rope_cos_sin.shape[1] if rope else 0,
            num_warps=4,
        )
    return out


def _e4m3_portable(
    q,
    swa_cache,
    swa_slots,
    swa_lens,
    global_cache,
    global_slots,
    global_lens,
    sink,
    scale,
    out,
    query_chunk_size,
    rope_positions,
    rope_cos_sin,
):
    """E4M3 cache rows outside the FP8 mode's shapes (heads that are not
    whole 64-head blocks, wider selections, or a call that asks for another
    kernel): the portable bounded gather into BF16 rows (exact: E4M3 codes
    at unit scale) and dense attention, then the output RoPE in place."""
    from tokenspeed_kernel.ops.attention.dsv41 import rope_inplace
    from tokenspeed_kernel.ops.attention.dsv41 import triton as portable

    out = portable._paged_selected_attention(
        q,
        swa_cache,
        swa_slots,
        swa_lens,
        global_cache,
        global_slots,
        global_lens,
        sink,
        scale,
        out,
        query_chunk_size,
        None,
        portable._triton_compact_attention,
    )
    if rope_cos_sin is not None:
        rope_inplace(out, rope_positions, rope_cos_sin, None)
    return out


def _splits(tokens, head_blocks, max_tiles):
    """Workgroups a row's selected tiles split over: enough to fill the 256
    CUs once, from shapes only (never lengths)."""
    return max(1, min(_MAX_SPLITS, max_tiles, _TARGET_CTAS // (tokens * head_blocks)))


def _launch_waves(
    q,
    swa_cache,
    swa_slots_i,
    swa_lens_i,
    global_cache_u8,
    global_slots_i,
    global_lens_i,
    global_width,
    global_capacity,
    global_page_stride,
    global_slot_stride,
    has_global,
    sink,
    scale,
    out,
    rope,
    rope_positions,
    rope_cos_sin,
    plan,
    persistent=False,
    fp8=False,
    fp8_early_loads=False,
    fp8_branch_dma=False,
    query_cos_sin=None,
    query_positions=None,
    e4m3_slots=0,
):
    """Launch the eight-wave kernel (and the reduce for split rows); ``fp8``:
    its FP8 operand mode (``fp8_early_loads``: with every load of a row's
    start issued before any wait; ``fp8_branch_dma``: each tile DMA's cache
    chosen by a branch); ``query_cos_sin``: its query RoPE prologue at
    ``query_positions`` (the grid kernel only; the caller rotates for the
    persistent mode); ``e4m3_slots``: E4M3 cache rows read in place through
    a ring of that many tiles)."""
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.selected_waves import (
        WAVES_NUM_WARPS,
        gluon_dsv41_selected_attention_waves_gfx950,
    )

    tokens, heads = q.shape[0], q.shape[1]
    head_blocks = heads // 64
    max_tiles = triton.cdiv(swa_slots_i.shape[1], _TILE_K) + triton.cdiv(
        global_width, _TILE_K
    )
    if persistent and selected_persistent_applies(tokens, heads):
        return _launch_persistent(
            q,
            swa_cache,
            swa_slots_i,
            swa_lens_i,
            global_cache_u8,
            global_slots_i,
            global_lens_i,
            global_width,
            global_capacity,
            global_page_stride,
            global_slot_stride,
            has_global,
            sink,
            scale,
            out,
            rope,
            rope_positions,
            rope_cos_sin,
            plan,
            min(_persistent_pieces, max_tiles),
        )
    splits = _splits(tokens, head_blocks, max_tiles)
    if splits > 1:
        part_stats = torch.empty(
            (tokens, splits, heads, 2), dtype=torch.float32, device=q.device
        )
        part_acc = torch.empty(
            (tokens, splits, heads, _HEAD_DIM), dtype=torch.float32, device=q.device
        )
        part_active = torch.empty(
            (tokens, head_blocks), dtype=torch.int32, device=q.device
        )
    else:
        part_stats = part_acc = sink
        part_active = swa_lens_i
    swa_tiles, global_tiles = plan
    gluon_dsv41_selected_attention_waves_gfx950[(tokens, splits, head_blocks)](
        q,
        swa_cache,
        swa_slots_i,
        swa_lens_i,
        global_cache_u8,
        global_slots_i,
        global_lens_i,
        sink,
        out,
        part_stats,
        part_acc,
        part_active,
        q.stride(0),
        q.stride(1),
        swa_cache.stride(0),
        swa_slots_i.stride(0),
        swa_slots_i.shape[1],
        global_page_stride,
        global_slot_stride,
        global_width,
        out.stride(0),
        out.stride(1),
        scale,
        swa_cache.shape[0] * _PAGE_ROWS,
        global_capacity,
        heads,
        query_positions
        if query_cos_sin is not None
        else rope_positions
        if rope
        else swa_lens_i,
        rope_cos_sin if rope else sink,
        (rope_cos_sin if rope else query_cos_sin).stride(0)
        if rope or query_cos_sin is not None
        else 0,
        HAS_GLOBAL=has_global,
        SWA_TILES=swa_tiles,
        GLOBAL_TILES=global_tiles,
        ROPE_DIM=rope_cos_sin.shape[1] if rope else 0,
        **({"FP8": 1} if fp8 else {}),
        **({"FP8_EARLY_LOADS": True} if fp8 and fp8_early_loads else {}),
        **({"FP8_BRANCH_DMA": True} if fp8 and fp8_branch_dma else {}),
        **(
            {"q_rope_cos_sin": query_cos_sin, "Q_ROPE": query_cos_sin.shape[1]}
            if query_cos_sin is not None
            else {}
        ),
        **({"FP8_E4M3_SLOTS": e4m3_slots} if fp8 and e4m3_slots else {}),
        num_warps=WAVES_NUM_WARPS,
        num_stages=1,
    )
    if splits > 1:
        # Every 16-head group is active, so the row-sum inputs are not read.
        gluon_dsv41_selected_attention_reduce_gfx950[
            (tokens, triton.cdiv(heads, _BLOCK_H), _HEAD_DIM // _REDUCE_DIM_BLOCK)
        ](
            part_stats,
            part_acc,
            sink,
            swa_lens_i,
            part_active,
            sink,
            out,
            out.stride(0),
            out.stride(1),
            heads,
            splits,
            head_blocks,
            rope_positions if rope else swa_lens_i,
            rope_cos_sin if rope else sink,
            rope_cos_sin.stride(0) if rope else 0,
            BLOCK_H=_BLOCK_H,
            HEAD_GROUPS=_HEAD_GROUPS_PER_CTA,
            MAX_SPLITS=_MAX_SPLITS,
            HEAD_DIM=_HEAD_DIM,
            DIM_BLOCK=_REDUCE_DIM_BLOCK,
            ROPE_DIM=rope_cos_sin.shape[1] if rope else 0,
            num_warps=4,
        )
    return out


def selected_persistent_applies(tokens, heads):
    """Whether the eight-wave kernel's persistent mode serves this launch: one
    64-head block and at most ``PERSISTENT_MAX_ROWS`` query rows (the live-row
    count it stages in LDS)."""
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.selected_waves import (
        PERSISTENT_MAX_ROWS,
    )

    return heads == 64 and 1 <= tokens <= PERSISTENT_MAX_ROWS


def _launch_persistent(
    q,
    swa_cache,
    swa_slots_i,
    swa_lens_i,
    global_cache_u8,
    global_slots_i,
    global_lens_i,
    global_width,
    global_capacity,
    global_page_stride,
    global_slot_stride,
    has_global,
    sink,
    scale,
    out,
    rope,
    rope_positions,
    rope_cos_sin,
    plan,
    max_pieces,
):
    """The eight-wave kernel's persistent mode: PERSISTENT_CTAS workgroups
    whatever the rows (graph-safe), then the reduce of the rows its last
    round split (``tail_entries`` slots; a slot of row -1 does nothing)."""
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.selected_waves import (
        PERSISTENT_CTAS,
        PERSISTENT_MAX_ROWS,
        PERSISTENT_XCDS,
        WAVES_NUM_WARPS,
        gluon_dsv41_selected_attention_persistent_gfx950,
    )

    tokens, heads = q.shape[0], q.shape[1]
    # One FP32 partial row a workgroup; a split row has at most half an XCD's
    # workgroups, so an XCD has at most per_xcd / 2 split rows.
    part_stats = torch.empty(
        (PERSISTENT_CTAS, heads, 2), dtype=torch.float32, device=q.device
    )
    part_acc = torch.empty(
        (PERSISTENT_CTAS, heads, _HEAD_DIM), dtype=torch.float32, device=q.device
    )
    tail_slots = PERSISTENT_CTAS // 2
    tail_entries = torch.empty((tail_slots, 4), dtype=torch.int32, device=q.device)
    swa_tiles, global_tiles = plan
    gluon_dsv41_selected_attention_persistent_gfx950[(PERSISTENT_CTAS,)](
        q,
        swa_cache,
        swa_slots_i,
        swa_lens_i,
        global_cache_u8,
        global_slots_i,
        global_lens_i,
        sink,
        out,
        part_stats,
        part_acc,
        tail_entries,
        tokens,
        max_pieces,
        q.stride(0),
        q.stride(1),
        swa_cache.stride(0),
        swa_slots_i.stride(0),
        swa_slots_i.shape[1],
        global_page_stride,
        global_slot_stride,
        global_width,
        out.stride(0),
        out.stride(1),
        scale,
        swa_cache.shape[0] * _PAGE_ROWS,
        global_capacity,
        heads,
        rope_positions if rope else swa_lens_i,
        rope_cos_sin if rope else sink,
        rope_cos_sin.stride(0) if rope else 0,
        HAS_GLOBAL=has_global,
        SWA_TILES=swa_tiles,
        GLOBAL_TILES=global_tiles,
        ROPE_DIM=rope_cos_sin.shape[1] if rope else 0,
        XCDS=PERSISTENT_XCDS,
        MAX_ROWS=PERSISTENT_MAX_ROWS,
        num_warps=WAVES_NUM_WARPS,
        num_stages=1,
    )
    # Few programs a slot: a launch with no split row is cheap.
    gluon_dsv41_selected_attention_tail_reduce_gfx950[
        (tail_slots, triton.cdiv(heads, _BLOCK_H), _HEAD_DIM // _TAIL_DIM_BLOCK)
    ](
        part_stats,
        part_acc,
        tail_entries,
        sink,
        out,
        out.stride(0),
        out.stride(1),
        heads,
        rope_positions if rope else swa_lens_i,
        rope_cos_sin if rope else sink,
        rope_cos_sin.stride(0) if rope else 0,
        BLOCK_H=_BLOCK_H,
        MAX_SPLITS=_MAX_SPLITS,
        HEAD_DIM=_HEAD_DIM,
        DIM_BLOCK=_TAIL_DIM_BLOCK,
        ROPE_DIM=rope_cos_sin.shape[1] if rope else 0,
        num_warps=4,
    )
    return out
