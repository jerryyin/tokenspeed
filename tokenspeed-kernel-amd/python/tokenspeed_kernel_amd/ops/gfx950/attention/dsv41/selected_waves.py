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

"""Eight-wave FP8 DeepSeek V4.1 selected attention over E4M3 rows for GFX950.

The decode attention of FP8 attention (E4M3 KV rows at unit scale, the
``v41_e4m3`` cache format): the launcher
(``launch_gluon_dsv41_selected_attention_gfx950``) takes it for every paged
call over 512-byte E4M3 rows that ``selected_waves_plan`` admits (whole
64-head blocks, at most 256 SWA and 1,024 global slots a row); main's
``selected.py`` kernel keeps the V4.1 rows.

The work decomposition follows the 64-head sparse MLA decode of the
Apache-2.0 amd-kernels package (``attention/sparse_mla_decode_fp8kv_h64_d512_rot64``,
``kernel_hg.py``, commit ``528ec21d5faf626ed3eef76f130d473b9a237875``, the
kernel vLLM's DeepSeek V4.1 ROCm backend calls): one workgroup serves all 64
heads of a query row in one pass over the row's selected keys, a row's slot
list is staged once in LDS, and 64-key tiles are gathered by global -> LDS
DMA (``global_load_lds``) into a ring of LDS slots ahead of the tile being
attended, so no wave waits on a key row it is about to use. No code is taken
from it: that kernel is FlyDSL over a per-tensor E4M3 cache with FP8 queries
and warp-specialized QK / PV waves; this one is Gluon over TokenSpeed's
page-planar caches.

- Eight waves (two a SIMD). Wave (g, k) owns heads 16 g .. 16 g + 15 and,
  for QK, keys 32 k .. 32 k + 31 of each tile; for PV the waves split heads
  and the 512 value dims. The row max and the P operand cross the waves
  through LDS, which keeps each wave within 256 registers.
- The E4M3 rows land in LDS by DMA and are attended in place: E4M3 queries
  with an E8M0 scale a 32-dim group, keys, values and P on the scaled FP8
  MFMAs (the section comment below), an FP32 online softmax with the sink,
  the inverse RoPE epilogue and FP32 split partials, which
  ``gluon_dsv41_selected_attention_waves_reduce_gfx950`` merges.
- Every head is computed (no zero-query shortcut): the launcher selects this
  kernel only for 64-head blocks.
- A row with no selected key loads no key and stores zeros.

With ``Q_ROPE`` (the RoPE width; the launcher's ``query_cos_sin``) the grid
kernel also rotates the queries' RoPE tail in its prologue, bit for bit as the
separate ``rope_inplace`` launch before it would (``rope_tail_bf16``), as
vLLM's decode does in a kernel that already touches the query. Only the
query prologue (``_quantize_queries_fp8``) changes; the main loop and the
epilogue do not.

With ``OUT_GROUP32`` (the launcher's ``out_scales``, one split only) the
epilogue writes wo_a's MXFP8 input in place of its BF16 rows: E4M3 codes in
``out`` and one UE8M0 byte a 32-dim group in ``out_scales``, the bytes
``quantize_fp8(granularity="token_group", group_size=32,
scale_encoding="ue8m0")`` writes for the BF16 rows the one-split store would
have written (``_store_chunk_group32``), as vLLM's sparse MLA decode hands
its grouped MXFP8 wo_a its input. Without it the kernel compiles to the
same instructions as before.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon, tl
from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.rope import (
    rope_tail_cos_sin,
    rope_tail_rotate,
)

__all__ = [
    "gluon_dsv41_selected_attention_waves_gfx950",
    "gluon_dsv41_selected_attention_waves_reduce_gfx950",
    "WAVES_NUM_WARPS",
]

# Two waves per SIMD; each must stay within 256 registers.
WAVES_NUM_WARPS = 8
_HEAD_DIM = 512


# The final build's selected.py helpers this kernel calls (its output store
# with the inverse RoPE epilogue): main's selected.py keeps its own kernel
# and helpers, so they live here.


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
def _load_ids(slots, slot_row, width, TILES: gl.constexpr, LAYOUT: gl.constexpr):
    """``_stage_ids``'s load alone (issued, not waited for): the row's slots
    at positions 0 .. TILES * 64 - 1. The load is not masked (positions are
    clamped into the row, width >= 1), so it needs no length and no branch
    splits it from the loads issued after it: a wait for it need not wait
    for them."""
    positions = gl.arange(0, TILES * 64, layout=LAYOUT)
    return gl.load(slots + slot_row + gl.minimum(positions, width - 1))


@gluon.jit
def _store_ids(slot, bound, width, capacity, TILES: gl.constexpr, LAYOUT: gl.constexpr):
    """``_stage_ids``'s store of ``_load_ids``'s slots: [TILES, 64] in LDS,
    -1 past ``bound`` / ``width`` and for slots outside the cache."""
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    positions = gl.arange(0, TILES * 64, layout=LAYOUT)
    in_range = (positions < bound) & (positions < width)
    valid = in_range & (slot >= 0) & (slot < capacity)
    ids = gl.allocate_shared_memory(gl.int32, [TILES * 64], flat)
    ids.store(gl.where(valid, slot, -1))
    return ids.reinterpret(gl.int32, [TILES, 64], flat)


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


def _waves_metadata(grid, kernel, args):
    tokens = args["q"].shape[0]
    heads = args["num_heads"]
    splits = grid[1]
    swa_width = args["swa_width"]
    global_width = args["global_width"] if args["HAS_GLOBAL"] else 0
    output_bytes = heads * 512 * (2 if splits == 1 else 4 * splits)
    if args.get("OUT_GROUP32"):
        # E4M3 codes and one UE8M0 byte a 32-dim group (one split).
        output_bytes = heads * (512 + 16)
    return {
        "name": kernel.name,
        "flops16": 4 * tokens * heads * (swa_width + global_width) * 512,
        "bytes": tokens
        * (
            swa_width * (512 + 4)
            + global_width * (512 + 4)
            + heads * 512 * 2
            + output_bytes
        ),
    }


# The row pass's layouts (eight waves; see _waves_row_fp8).
_IDS_LAYOUT = gl.constexpr(gl.BlockedLayout([1], [64], [8], [0]))
_OUT_LAYOUT = gl.constexpr(gl.BlockedLayout([1, 8], [4, 16], [8, 1], [1, 0]))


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
    """(swa_tiles, tile_begin, tiles, swa_bound, global_bound) of the
    ``split_idx``-th of ``num_splits`` shares of the row's selected tiles
    (SWA first, then global; the four-wave kernel's split rule), from the
    row's loaded lengths (``global_raw`` is read only with ``HAS_GLOBAL``)."""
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
def _query_rope_cos_sin(q_rope_cos_sin, position, tiles, stride_rope, LAYOUT: gl.constexpr, Q_ROPE: gl.constexpr,):  # fmt: skip
    """The cosines and sines of the row's query RoPE (``rope_tail_cos_sin``)
    for its last 128-dim chunk in LAYOUT, at ``position`` (loaded at the
    row's start, with its lengths; negative, a padding row: table row 0, as
    ``rope_inplace`` does). Issued before the slot staging, so the table
    row's load overlaps it; a row without tiles (graph padding) loads none."""
    row = gl.maximum(position, 0).to(tl.int64)
    return rope_tail_cos_sin(
        q_rope_cos_sin + row * stride_rope, tiles > 0, 64, 128, LAYOUT, 384, Q_ROPE
    )


# ---------------------------------------------------------------------------
# The eight-wave row pass's FP8 operands.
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
# The ``v41_e4m3`` cache rows are that E4M3 tile's rows (their writers
# saturate at +-448, E4M3's largest finite value), DMA'd into the ring and
# attended in place.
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
_P8 = gl.constexpr(
    gl.PaddedSharedLayout.with_identity_for([[64, 16]], [64, 64], [1, 0])
)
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
def _row_query_loads_fp8(q, token_idx, stride_q_t, stride_q_h, head_base):
    """The row's 64 BF16 queries as four 128-dim chunks in the quantization's
    load layout (issued, not waited for): unmasked loads (no branch; the
    caller has whole 64-head blocks and ignores the queries of a row without
    keys), every row's queries read."""
    load_layout: gl.constexpr = _Q8_LOAD_LAYOUT
    heads = head_base + gl.arange(0, 64, layout=gl.SliceLayout(1, load_layout))
    dims = gl.arange(0, 128, layout=gl.SliceLayout(0, load_layout))
    rows = (
        q
        + token_idx.to(tl.int64) * stride_q_t
        + heads[:, None].to(tl.int64) * stride_q_h
        + dims[None, :]
    )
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


# ---------------------------------------------------------------------------
# E4M3 cache rows (the v41_e4m3 format of FP8 attention): both caches hold
# 512 E4M3 codes a row at unit scale, no scale bytes (vLLM's per-tensor FP8
# rows, written by the cache inserts with a saturating round to nearest
# even). The row pass DMAs them straight into the MFMA tile's LDS order (the
# _TILE8 image) and attends them in place: no conversion. The ring holds
# _E4M3_SLOTS tiles, _E4M3_SLOTS - 1 of them in flight while one is attended.
# ---------------------------------------------------------------------------

# The ring of E4M3 tiles: one tile attended while the other _E4M3_SLOTS - 1
# are in flight (33 KiB of LDS a slot).
_E4M3_SLOTS = gl.constexpr(2)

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
    """The row share's tiles over E4M3 cache rows: wait for a tile, issue the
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
def _store_group32_e4m3(
    values,
    codes_ptr,
    scales_ptr,
    head_base,
    num_heads,
    stride_codes_h,
    DIM_BASE: gl.constexpr,
):
    """Store BF16 ``values`` [64 heads, 128 dims] (head dims DIM_BASE ..
    DIM_BASE + 127, in ``_OUT_LAYOUT``: eight adjacent dims a lane, four
    lanes a 32-dim group) as group-32 E4M3 codes at ``codes_ptr + h *
    stride_codes_h + d`` and UE8M0 bytes at ``scales_ptr + h * 16 + d / 32``,
    heads ``head_base`` on; heads at or past ``num_heads`` store nothing.

    The rule is ``gluon_quantize_fp8_group32_ue8m0_gfx950``'s (``quantize_fp8``
    with token groups of 32 and UE8M0 scales) on the BF16 values: the byte
    rounds ``max(amax, 1e-4) / 448`` up to a power of two by its FP32 bits,
    and each value is multiplied by that power's exact reciprocal, so codes
    and bytes equal that quantizer's on the BF16 rows (the DEP8 C=1024
    campaign's r3-woa-fuse store, ``group32.store_group32_e4m3``)."""
    layout: gl.constexpr = values.type.layout
    groups = gl.reshape(values.to(gl.float32), [64, 4, 32])
    amax = gl.maximum(gl.max(gl.abs(groups), 2), 1.0e-4)
    bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
    inverse = 1.0 / (exponent << 23).to(gl.float32, bitcast=True)
    codes = gl.reshape(
        (groups * gl.expand_dims(inverse, 2)).to(gl.float8e4nv), [64, 128]
    )
    codes = gl.convert_layout(codes, layout)
    heads = head_base + gl.arange(0, 64, layout=gl.SliceLayout(1, layout))
    dims = DIM_BASE + gl.arange(0, 128, layout=gl.SliceLayout(0, layout))
    gl.amd.cdna4.buffer_store(
        codes,
        codes_ptr,
        (heads[:, None] * stride_codes_h + dims[None, :]).to(gl.int32),
        mask=(heads < num_heads)[:, None],
    )
    scale_layout: gl.constexpr = gl.SliceLayout(2, groups.type.layout)
    scale_heads = head_base + gl.arange(0, 64, gl.SliceLayout(1, scale_layout))
    scale_groups = DIM_BASE // 32 + gl.arange(0, 4, gl.SliceLayout(0, scale_layout))
    gl.amd.cdna4.buffer_store(
        exponent.to(gl.uint8),
        scales_ptr,
        (scale_heads[:, None] * 16 + scale_groups[None, :]).to(gl.int32),
        mask=(scale_heads < num_heads)[:, None],
    )


@gluon.jit
def _store_chunk_group32(
    acc,
    scale,
    dim_base: gl.constexpr,
    codes_base,
    stride_o_h,
    scales_base,
    head_base,
    num_heads,
    rope_row,
    ROPE_DIM: gl.constexpr,
):
    """``_store_all_heads_chunk``'s one-split store of a 128-dim chunk (BF16
    acc * scale, the inverse RoPE on the tail chunk), written as the group-32
    E4M3 codes and UE8M0 bytes of those BF16 values."""
    result = gl.convert_layout((acc * scale[:, None]).to(gl.bfloat16), _OUT_LAYOUT)
    if ROPE_DIM > 0:
        if dim_base + 128 > 512 - ROPE_DIM:
            heads = head_base + gl.arange(0, 64, layout=gl.SliceLayout(1, _OUT_LAYOUT))
            dims = dim_base + gl.arange(0, 128, layout=gl.SliceLayout(0, _OUT_LAYOUT))
            result = _inverse_rope(result, dims, heads, rope_row, dim_base, ROPE_DIM)
    _store_group32_e4m3(
        result, codes_base, scales_base, head_base, num_heads, stride_o_h, dim_base
    )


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
    out_scales=None,
    STRIDE_OS_T: gl.constexpr = 0,
    OUT_GROUP32: gl.constexpr = False,
):
    """``_row_store`` for the FP8 pass: the stored partial max is the natural
    log of the reference P is relative to (max - FP8_P_SHIFT, log2 units).

    ``OUT_GROUP32`` (one split only): ``out`` holds E4M3 codes and
    ``out_scales`` the UE8M0 bytes (``STRIDE_OS_T`` a token, 16 a head) of
    the BF16 rows the one-split store would write."""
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
    if OUT_GROUP32:
        scales_base = out_scales + token_idx.to(tl.int64) * STRIDE_OS_T
        _store_chunk_group32(
            acc0, scale, 0, out_base, stride_o_h, scales_base, head_base,
            num_heads, rope_row, ROPE_DIM,
        )  # fmt: skip
        _store_chunk_group32(
            acc1, scale, 128, out_base, stride_o_h, scales_base, head_base,
            num_heads, rope_row, ROPE_DIM,
        )  # fmt: skip
        _store_chunk_group32(
            acc2, scale, 2 * 128, out_base, stride_o_h, scales_base, head_base,
            num_heads, rope_row, ROPE_DIM,
        )  # fmt: skip
        _store_chunk_group32(
            acc3, scale, 3 * 128, out_base, stride_o_h, scales_base, head_base,
            num_heads, rope_row, ROPE_DIM,
        )  # fmt: skip
    else:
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
    out_scales=None,
    STRIDE_OS_T: gl.constexpr = 0,
    OUT_GROUP32: gl.constexpr = False,
):
    """One row share of all 64 heads over E4M3 cache rows at unit scale,
    with FP8 operands (see the section comment).

    The row's start issues every load (lengths, slot lists, sinks, queries;
    unmasked, so no branch splits them) before any is waited for, the
    queries last; loads complete in order, so storing the slot lists waits
    for the lengths and slots only. The first tiles' DMAs then issue right
    after the slot lists, and the queries are quantized while those DMAs are
    in flight. The tiles are DMA'd into a ring of ``_E4M3_SLOTS`` E4M3 tiles
    and attended in place (``_row_tiles_e4m3``)."""
    q_position = 0
    if Q_ROPE > 0:
        q_position = gl.load(rope_positions + token_idx)

    single = num_splits == 1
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
    sink = gl.load(attn_sink + gl.minimum(score_heads, num_heads - 1)).to(gl.float32)
    # The queries last (the scheduler would interleave them).
    gl.amd.hint.sched_barrier()
    x0, x1, x2, x3 = _row_query_loads_fp8(
        q, token_idx, stride_q_t, stride_q_h, head_base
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
    # The query RoPE table row (the position was loaded first): after the
    # extent, before the slot lists are stored.
    q_cos = 0.0
    q_sin = 0.0
    if Q_ROPE > 0:
        q_cos, q_sin = _query_rope_cos_sin(
            q_rope_cos_sin, q_position, tiles, stride_rope, _Q8_LOAD_LAYOUT, Q_ROPE
        )

    ring8 = gl.allocate_shared_memory(gl.uint8, [_E4M3_SLOTS, 64, 512], _TILE8)
    p_shared = gl.allocate_shared_memory(gl.uint8, [64, 64], _P8)
    alpha_shared = gl.allocate_shared_memory(
        gl.float32, [64], gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    )
    max_shared = gl.allocate_shared_memory(
        gl.float32, [64, 2], gl.SwizzledSharedLayout(1, 1, 1, order=[0, 1])
    )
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
    gl.barrier()

    max_value, denominator, acc0, acc1, acc2, acc3 = _row_state_fp8(sink, single)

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
            _E4M3_SLOTS,
        )
        # Keep the first tiles' DMAs ahead of the quantization's waits for
        # the queries (the scheduler would hoist them above).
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
            _E4M3_SLOTS,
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
        out_scales,
        STRIDE_OS_T,
        OUT_GROUP32,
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
    q_rope_cos_sin=None,
    Q_ROPE: gl.constexpr = 0,
    # One split only: out holds E4M3 codes, out_scales the UE8M0 bytes of
    # each 32-dim group (STRIDE_OS_T a token, 16 a head), as quantize_fp8
    # (token groups of 32, UE8M0) writes them for the BF16 rows.
    out_scales=None,
    STRIDE_OS_T: gl.constexpr = 0,
    OUT_GROUP32: gl.constexpr = False,
):
    # Program (t, s, b): query row t, the s-th share of its selected tiles
    # (SWA first, then global; the four-wave kernel's split rule) and the
    # 64-head block b. One split adds the sink and writes the output;
    # otherwise it writes the FP32 partials the reduce kernel merges.
    token_idx = gl.program_id(axis=0)
    split_idx = gl.program_id(axis=1)
    num_splits = gl.num_programs(axis=1)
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
        out_scales,
        STRIDE_OS_T,
        OUT_GROUP32,
    )


# The reduce of split rows: the final build's selected.py reduce (FP32
# partials, natural-log maxima), named for this kernel since main's
# selected.py merges its own BF16 partials under the reduce's old name.


def _waves_reduce_metadata(grid, kernel, args):
    tokens, heads = grid[0], args["num_heads"]
    return {
        "name": kernel.name,
        "bytes": tokens * heads * _HEAD_DIM * (4 * args["num_splits"] + 2),
    }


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


@gluon.jit(launch_metadata=_waves_reduce_metadata)
def gluon_dsv41_selected_attention_waves_reduce_gfx950(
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
