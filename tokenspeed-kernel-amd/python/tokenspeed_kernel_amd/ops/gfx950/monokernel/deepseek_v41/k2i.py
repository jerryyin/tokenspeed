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

"""K2i: the indexer's score and selection of a DeepSeek V4.1 index source
layer (2, 8, 14, 20, 24, 28, 32, 36) as one persistent launch (build step 6).

TokenSpeed's regular gfx950 decode selects a source layer's compressed rows
with ``run_dsv41_csa2_index_topk`` (``tokenspeed_kernel/ops/attention/dsv41/
_gluon/indexer.py``): it packs the 32 index heads to MXFP4
(``_pack_index_q``), scores every visible row (Full: layers 2, 8, 14, 20) or
every candidate row (Reindex: 24-36) into FP32 logits
(``dsv41_index_logits_gfx950``), selects the top 512 in two launches
(``launch_gluon_dsv41_index_topk_select_split_gfx950``: column slices, then
their survivors) and, on the candidate source (20), the best 2048 8-row
blocks (``launch_gluon_dsv41_index_block_select_gfx950``: block maxima, then
a select). K2i runs all of it in one launch, as stages that hand over
through the mailbox (``mailbox.py``) instead of kernel boundaries:

* ``pack``, ``R`` tasks: row ``r``'s post-RoPE BF16 index query and head
  weights as the scorer reads them, with the regular pack's arithmetic
  (``_pack_index_queries_padded``: group-32 amax times the rounded
  reciprocal of six, UE8M0 ceil-log2 scale, correctly rounded division,
  E2M1 nearest with ties to the even code; FP32 weights), into the work
  buffer, then its ``k2i_pack`` flag (every score task of the row polls it).
* ``score``, ``R / G x T`` tasks: task ``(g, k)`` scores the 64-column
  tiles ``k, k + T, ..`` of row group ``g`` (``G`` rows of one request on a
  Full layer, sharing its page table, so a key tile is loaded once for all
  of them; one row on a Reindex layer) with the regular
  scorer's arithmetic (one ``mfma_scaled`` e2m1 16 x 64 x 128 tile a head
  group, ``max(., 0)``, times the head weight, summed over the 16 heads of a
  wave's columns, the two head groups added; launched with
  ``enable_fp_fusion=False`` as the regular scorer is), so every logit is
  the regular kernel's bits; it writes them through (``.wt``), ``-inf`` where
  no row is scored, up to the regular scorer's width (the last visible
  8-row block), and raises its ``k2i_score`` flag.
* ``select_part``, ``R x NS`` tasks: task ``(r, s)`` polls its group's
  ``T`` score flags and runs the regular select kernel's own body
  (``index_topk_select_program``) on slice ``s`` (``SPLIT``), as launch 1 of
  the split select does, keeping the slice's top 512 in column order.
* ``block_max`` (candidate source only), ``R x NS`` tasks: the maxima of the
  slice's visible 8-row blocks, the newest finite one forced to ``+inf``
  (``gluon_dsv41_index_block_max_gfx950``'s arithmetic).
* ``select_merge``, ``R`` tasks: polls the row's ``NS`` part flags and runs
  the select body over the survivors (``COL_MAP``, and the candidate map on
  a Reindex layer), as launch 2 of the split select does: the row's top-512
  logical ids, ascending, and their count.
* ``block_part``, ``block_merge`` (candidate source only): the same two
  selections over the block maxima (``take`` = the regular block select's,
  2048 slots).

The slices are the regular split select's (``split_select_slices_gfx950``
at the launch's rows and logits width; a Full row's live width cut into
256-column multiples on the device), and the select body is exact with the
regular tie rule (equal logits: the lowest columns), so the selection, its
order and its count equal the regular path's, and so do the logits. The
score tasks' tiles do not follow the select slices: they spread a group's
tiles over up to 256 CTAs, and each select task waits for its group's.

Placement: ``pack`` on the last ``R`` CTAs, ``score`` from CTA 0 (at most
256 tasks), ``select_part`` from CTA 0,
``block_max`` and ``block_part`` from CTA ``R x NS``, the merges after them;
every stage polls only earlier stages, so any placement is deadlock-free
with all 256 CTAs resident. K2i makes no peer traffic. Launch with
``num_warps=NUM_WARPS``, ``enable_fp_fusion=False`` and
``_extern.extern_compile_options()``.

Technique (the indexer's score and exact top-k as stages of one persistent
launch, slices reduced by their consumer): sgl-amd-mono
``sgl_amd_mono/deepseek_v41/`` ``gfx950/indexer/`` (K2i as its own launch)
at 36f580fcff7cc53087c24fb395e807cd68495f5f (Apache-2.0) and ATOM
``atom/models/deepseek_v41/mono/`` ``kernels/index_score_fp4.py``,
``kernels/topk.py`` at 380aeb8a094e6506ae08d31f6e0189af302420c5 (MIT), as
the design table cites; no code of either is used: the arithmetic and the
selection are TokenSpeed's own regular kernels'.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, tl, triton
from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer import (
    _SELECT_RADIX_BITS,
    index_topk_select_program,
    split_select_slices_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (
    CANDIDATE_BLOCK_ROWS,
    CANDIDATE_BLOCKS,
    INDEX_DIM,
    INDEX_HEADS,
    INDEX_TOPK,
    MAX_ROWS,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan, Stage

GRID = 256
NUM_WARPS = 4
PAGE_ROWS = 64  # index rows a page of the index plane
INDEX_ROW_BYTES = 68  # 64 B E2M1 + 4 UE8M0 scales a row (page-planar)
TILE = 16 * NUM_WARPS  # score columns a tile: one page, 16 a wave
SLICE_ALIGN = 256  # the split select's slice granularity (columns)
# The select body's shape at 4 waves: a lane loads VW = 16 columns a
# histogram step (4x the regular 16-wave kernel's, so a step moves as many
# bytes: the logits come past the caches, a memory round trip a step) and a
# wave scans SEGMENT = 512 columns a collect step (8 a lane, 2x); a wave
# collects into a REGION of LDS, and 4 x (REGION - SEGMENT) keys fit the
# row's 512 picks and the blocks' 2048, so the exact in-LDS selection
# serves both (the three-pass fallback stays for overflow). A 1024-column
# collect step (REGION 2048) spilled 200-800 SGPRs.
ROW_REGION, BLOCK_REGION, SEGMENT, VW = 1024, 1024, 512, 16

TILE_C = gl.constexpr(TILE)
HEADS = gl.constexpr(INDEX_HEADS)
PACKED = gl.constexpr(INDEX_DIM // 2)  # E2M1 bytes of an index row
SCALES = gl.constexpr(INDEX_DIM // 32)  # UE8M0 scales of an index row
PAGE = gl.constexpr(PAGE_ROWS)
BLOCK_ROWS = gl.constexpr(CANDIDATE_BLOCK_ROWS)
TOPK_C = gl.constexpr(INDEX_TOPK)
RADIX = gl.constexpr(_SELECT_RADIX_BITS)
ROW_REGION_C = gl.constexpr(ROW_REGION)
BLOCK_REGION_C = gl.constexpr(BLOCK_REGION)
SEGMENT_C = gl.constexpr(SEGMENT)
VW_C = gl.constexpr(VW)

REGIONS = ("k2i_pack", "k2i_score", "k2i_part", "k2i_bmax", "k2i_bpart")

assert INDEX_HEADS == 32 and INDEX_DIM == 128 and PAGE_ROWS % TILE == 0


def config(rows: int, width: int, candidates: bool, chain: int = 1) -> dict[str, int]:
    """The launch's split: ``NS`` select slices a row (the regular split
    select's for ``rows`` query rows of ``width`` logits columns, recomputed
    from the slice width as its launcher does) and the host slice width
    (used without live widths, i.e. on a Reindex row); ``G``, the rows a
    score task scores together (``chain`` on a Full row when it divides the
    rows: one request's tokens, which share the request's page table; 1 on
    a Reindex row, whose candidates are its own), and ``T``, the score tasks
    of a row group (up to ``GRID`` score tasks in all)."""
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"K2i serves 1..{MAX_ROWS} rows, got {rows}")
    if width < 1:
        raise ValueError("K2i needs a logits width of one column at least")
    slices = split_select_slices_gfx950(rows, width)
    slice_cols = triton.cdiv(triton.cdiv(width, slices), SLICE_ALIGN) * SLICE_ALIGN
    slices = triton.cdiv(width, slice_cols)
    group = chain if not candidates and chain >= 1 and rows % chain == 0 else 1
    tasks = max(1, GRID // (rows // group))
    return {"NS": slices, "slice_cols": slice_cols, "G": group, "T": tasks}


def k2i_plan(rows: int, slices: int, group: int, tasks: int, blocks: bool) -> Plan:
    """The K2i launch of ``rows`` query rows: ``pack`` (``rows``), ``score``
    (``rows / group x tasks``), ``select_part`` (``rows x slices``), ``select_merge`` (``rows``)
    and, with ``blocks`` (the candidate source), ``block_max``, ``block_part``
    and ``block_merge``."""
    if rows % group or (rows // group) * tasks > GRID:
        raise ValueError("K2i score tasks must fit one round of whole groups")
    parts = rows * slices
    second = parts % GRID
    stages = [
        Stage("pack", rows, (GRID - rows) % GRID, writes=("k2i_pack",)),
        Stage(
            "score",
            rows // group * tasks,
            0,
            reads=("k2i_pack",),
            writes=("k2i_score",),
        ),
        Stage("select_part", parts, 0, reads=("k2i_score",), writes=("k2i_part",)),
    ]
    if blocks:
        stages.append(
            Stage(
                "block_max",
                parts,
                second,
                reads=("k2i_score",),
                writes=("k2i_bmax",),
            )
        )
    stages.append(Stage("select_merge", rows, (2 * parts) % GRID, reads=("k2i_part",)))
    if blocks:
        stages += [
            Stage(
                "block_part",
                parts,
                second,
                reads=("k2i_bmax",),
                writes=("k2i_bpart",),
            ),
            Stage("block_merge", rows, (2 * parts + rows) % GRID, reads=("k2i_bpart",)),
        ]
    return Plan(
        grid=GRID,
        stages=tuple(stages),
        regions=(
            ("k2i_pack", 1),
            ("k2i_score", tasks),
            ("k2i_part", slices),
            ("k2i_bmax", slices),
            ("k2i_bpart", slices),
        ),
        rows=rows,
        chain=1,
    )


def scratch_pairs(rows: int = MAX_ROWS) -> int:
    """Mailbox pairs that serve every K2i plan of up to ``rows`` rows."""
    return max(
        k2i_plan(r, ns, 1, GRID // r, True).scratch_pairs
        for r in range(1, rows + 1)
        for ns in range(1, min(16, GRID // r) + 1)
    )


@aggregate
class K2iOperands:
    """The tensors of one K2i launch (``R`` rows; ``NS`` slices)."""

    q: gl.tensor  # BF16 [R, H, 128] post-RoPE index queries (unit inner stride)
    w: gl.tensor  # BF16 / FP32 [R, H]: their scaled head weights
    cache: gl.tensor  # u8 [pages, 64 * 68]: the owner's index plane
    table: gl.tensor  # int [R, table_stride]: index pages of each row
    visible: gl.tensor  # int [R]: visible index rows of each row
    candidates: gl.tensor  # int32 [R, 2048] block ids (Reindex), else any
    work: gl.tensor  # fp32 [work_words(..)]: the launch's scratch (``_parts``)
    row_out: gl.tensor  # int32 [R, 512]: the selected logical rows
    row_lens: gl.tensor  # int32 [R]
    block_out: gl.tensor  # int32 [R, block_topk]: the candidate blocks
    block_lens: gl.tensor  # int32 [R]


def _pad16(n):
    return (n + 15) // 16 * 16


def work_words(rows: int, slices: int, cap: int, block_topk: int) -> int:
    """FP32 words of a launch's work buffer (``_parts``' layout): the logits
    ``[R, cap]``, the row parts (values, columns ``[R NS, 512]``, counts),
    then on the candidate source the block maxima ``[R, cap / 8]``, the
    block counts and the block parts (``[R NS, block_topk]``), and the
    packed queries (E2M1 ``[R, 32, 64]`` bytes, UE8M0 words ``[R, 32]``,
    FP32 weights ``[R, 32]``), each from a 16-word boundary."""
    parts = rows * slices
    n = rows * cap + 2 * parts * INDEX_TOPK + _pad16(parts)
    n += _pad16(rows * (cap // 8)) + _pad16(rows)
    n += 2 * _pad16(parts * block_topk) + _pad16(parts)
    return n + rows * (INDEX_HEADS * INDEX_DIM // 8 + 2 * INDEX_HEADS)


def packed_offset(rows: int, slices: int, cap: int, block_topk: int) -> int:
    """The FP32 word where a work buffer's packed queries start (its last
    ``rows x 576`` words: E2M1 bytes ``[R, 32, 64]``, UE8M0 words ``[R, 32]``,
    FP32 weights ``[R, 32]``)."""
    return work_words(rows, slices, cap, block_topk) - rows * (
        INDEX_HEADS * INDEX_DIM // 8 + 2 * INDEX_HEADS
    )


@gluon.jit
def _pad(n):
    return (n + 15) // 16 * 16


@gluon.jit
def _parts(ops, cap, block_topk, R: gl.constexpr, NS: gl.constexpr):
    """The work buffer's arrays (``work_words``): logits, part values,
    part columns, part counts, block maxima, block counts, block part
    values, block part columns, block part counts."""
    P: gl.constexpr = R * NS
    words = ops.work.to(gl.pointer_type(gl.int32), bitcast=True)
    part_vals = R * cap
    part_cols = part_vals + P * TOPK_C
    part_lens = part_cols + P * TOPK_C
    bmax = part_lens + _pad(P)
    bcount = bmax + _pad(R * (cap // 8))
    bpart_vals = bcount + _pad(R)
    bpart_cols = bpart_vals + _pad(P * block_topk)
    bpart_lens = bpart_cols + _pad(P * block_topk)
    return (
        ops.work,
        gl.multiple_of(ops.work + part_vals, 16),
        gl.multiple_of(words + part_cols, 16),
        gl.multiple_of(words + part_lens, 16),
        gl.multiple_of(ops.work + bmax, 16),
        gl.multiple_of(words + bcount, 16),
        gl.multiple_of(ops.work + bpart_vals, 16),
        gl.multiple_of(words + bpart_cols, 16),
        gl.multiple_of(words + bpart_lens, 16),
    )


@gluon.jit
def _packed(ops, cap, block_topk, R: gl.constexpr, NS: gl.constexpr):
    """The work buffer's packed queries (``work_words``): E2M1 bytes
    ``[R, 32, 64]``, UE8M0 words ``[R, 32]`` (bytes ``[R, 32, 4]``) and FP32
    head weights ``[R, 32]``, after the part and block arrays."""
    P: gl.constexpr = R * NS
    base = R * cap + 2 * P * TOPK_C + _pad(P) + _pad(R * (cap // 8)) + _pad(R)
    base = base + 2 * _pad(P * block_topk) + _pad(P)
    VW: gl.constexpr = R * HEADS * PACKED // 4  # words of the E2M1 bytes
    return (
        gl.multiple_of(ops.work + base, 16).to(gl.pointer_type(gl.uint8), bitcast=True),
        gl.multiple_of(ops.work + base + VW, 16).to(
            gl.pointer_type(gl.int32), bitcast=True
        ),
        gl.multiple_of(ops.work + base + VW + R * HEADS, 16),
    )


@gluon.jit
def _e2m1_encode(x):
    """``_triton_mxfp4._e2m1_encode``: nearest E2M1 code, ties to the even
    code, the sign from the FP32 sign bit."""
    a = gl.minimum(gl.abs(x), 6.0)
    code = (
        (a > 0.25).to(gl.int32)
        + (a >= 0.75).to(gl.int32)
        + (a > 1.25).to(gl.int32)
        + (a >= 1.75).to(gl.int32)
        + (a > 2.5).to(gl.int32)
        + (a >= 3.5).to(gl.int32)
        + (a > 5.0).to(gl.int32)
    )
    return code | ((x.to(gl.int32, bitcast=True) >> 28) & 8)


@gluon.jit
def pack_stage(
    mb,
    row,
    ops,
    cap,
    block_topk,
    q_stride_t,
    q_stride_h,
    w_stride_t,
    w_stride_h,
    NS: gl.constexpr,
    HEADS_IN: gl.constexpr,
    BLOCKS: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Row ``row``'s index query as the scorer reads it: the regular
    ``_pack_index_queries_padded`` (``_gluon/indexer.py``) arithmetic, its
    ``HEADS_IN`` heads padded to 32 with zero codes, scales and weights:
    a 32-wide group's amax (at least ``6 * 2**-126``) times the rounded
    reciprocal of six, the UE8M0 exponent of its ceil(log2), each value
    divided by the scale (correctly rounded) and encoded to E2M1 (nearest,
    ties to the even code), even elements in the low nibble; the weights
    as FP32. Written through, then flag ``k2i_pack``; without ``BLOCKS``
    also the row's zero block count (the regular pack's ``Z``)."""
    mb.stamp(STAGE, trace.START)
    values, scales, weights = _packed(ops, cap, block_topk, schedule.rows(mb.plan), NS)
    NW: gl.constexpr = gl.num_warps()
    L4: gl.constexpr = gl.BlockedLayout(
        [1, 1, 8, 2], [8, 4, 2, 1], [NW, 1, 1, 1], [3, 2, 1, 0]
    )
    L3: gl.constexpr = gl.SliceLayout(3, L4)
    LH: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, L3))
    LG: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(2, L3))
    LP: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(1, L3))
    LE: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, L4)))
    h = gl.arange(0, HEADS, layout=LH)
    g = gl.arange(0, SCALES, layout=LG)
    pr = gl.arange(0, 16, layout=LP)
    e = gl.arange(0, 2, layout=LE)
    h4 = h[:, None, None, None]
    dims = g[None, :, None, None] * 32 + pr[None, None, :, None] * 2
    dims = dims + e[None, None, None, :]
    mb.stamp(STAGE, trace.READY)
    x = gl.load(
        ops.q + row * q_stride_t + h4 * q_stride_h + dims,
        mask=(h4 < HEADS_IN) & (dims >= 0),
        other=0.0,
    ).to(gl.float32)
    amax = gl.max(gl.max(gl.abs(x), axis=3), axis=2)
    raw = gl.maximum(amax, 6 * 2.0**-126) * (1.0 / 6.0)
    bits = raw.to(gl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
    scale = (exponent << 23).to(gl.float32, bitcast=True)
    codes = _e2m1_encode(gl.div_rn(x, scale[:, :, None, None]))
    packed = gl.sum(codes << (e[None, None, None, :] * 4), axis=3)
    h3 = h[:, None, None]
    live3 = h3 < HEADS_IN
    gl.store(
        values
        + row * (HEADS * PACKED)
        + h3 * PACKED
        + g[None, :, None] * 16
        + pr[None, None, :],
        gl.where(live3, packed, 0).to(gl.uint8),
        cache_modifier=".wt",
    )
    word = gl.sum(exponent.to(gl.uint32) << (g[None, :] * 8), axis=1).to(gl.int32)
    live = h < HEADS_IN
    gl.store(scales + row * HEADS + h, gl.where(live, word, 0), cache_modifier=".wt")
    weight = gl.load(ops.w + row * w_stride_t + h * w_stride_h, mask=live, other=0.0)
    gl.store(weights + row * HEADS + h, weight.to(gl.float32), cache_modifier=".wt")
    if not BLOCKS:
        gl.store(ops.block_lens + row, 0)
    mb.stamp(STAGE, trace.COMPUTED)
    mb.row(row).raise_flag("k2i_pack", 0)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _queries(
    values, scales, weights, row, head_base: gl.constexpr, mfma, dot_a, a_scale
):
    """``_load_query_group`` on the packed query of the work buffer, loaded
    past the caches (``pack`` wrote it in this launch)."""
    heads = gl.arange(0, 16, layout=gl.SliceLayout(1, dot_a))[:, None]
    dims = gl.arange(0, PACKED, layout=gl.SliceLayout(0, dot_a))[None, :]
    q = gl.amd.cdna4.buffer_load(
        ptr=values,
        offsets=(row * (HEADS * PACKED) + (head_base + heads) * PACKED + dims).to(
            gl.int32
        ),
        cache=".cv",
    )
    scale_heads = gl.arange(0, 16, layout=gl.SliceLayout(1, a_scale))[:, None]
    groups = gl.arange(0, SCALES, layout=gl.SliceLayout(0, a_scale))[None, :]
    q_scales = gl.amd.cdna4.buffer_load(
        ptr=scales.to(gl.pointer_type(gl.uint8), bitcast=True),
        offsets=(
            row * (HEADS * SCALES) + (head_base + scale_heads) * SCALES + groups
        ).to(gl.int32),
        cache=".cv",
    )
    weight_heads = gl.arange(0, 16, layout=gl.SliceLayout(1, mfma))
    head_weights = gl.amd.cdna4.buffer_load(
        ptr=weights,
        offsets=(row * HEADS + head_base + weight_heads).to(gl.int32),
        cache=".cv",
    )
    return q, q_scales, head_weights


@gluon.constexpr_function
def _layouts(num_warps):
    """The regular scorer's MFMA and operand layouts with ``num_warps`` waves
    side by side, 16 key columns a wave (``_indexer_mfma_layouts`` at two
    waves and 32 columns)."""
    mfma = gl.amd.cdna4.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 128],
        transposed=True,
        warps_per_cta=[1, num_warps],
    )
    dot_a = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=16)
    dot_b = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=16)
    a_scale = gl.amd.cdna4.get_mfma_scale_layout(dot_a, [16, INDEX_DIM // 32])
    b_scale = gl.amd.cdna4.get_mfma_scale_layout(
        dot_b, [16 * num_warps, INDEX_DIM // 32]
    )
    return mfma, dot_a, dot_b, a_scale, b_scale


@gluon.jit
def _flag_lanes(N: gl.constexpr):
    """``N`` flag indices, one a thread (``N`` <= 64 x waves)."""
    NW: gl.constexpr = gl.num_warps()
    return gl.arange(0, N, gl.BlockedLayout([1], [64], [NW], [0]))


@gluon.jit
def _page_of(
    table_row,
    tile_start,
    end,
    table_width,
    mfma: gl.constexpr,
    dot_b: gl.constexpr,
    b_scale: gl.constexpr,
):
    """The index page of a Full tile (its 64 rows are one page), loaded a
    column at a time in the three layouts that use it (keys, scales, live
    columns). Each column's address clamps to the scored end, so the
    compiler cannot prove it uniform: a uniform load would be moved to a
    scalar register at once, and that wait would drain every load in
    flight; a vector load is waited for by its consumers alone."""
    last = gl.maximum(end - 1, 0)
    key_cols = gl.arange(0, TILE_C, layout=gl.SliceLayout(0, dot_b))[None, :]
    scale_cols = gl.arange(0, TILE_C, layout=gl.SliceLayout(1, b_scale))[:, None]
    out_cols = gl.arange(0, TILE_C, layout=gl.SliceLayout(0, mfma))
    return (
        _column_page(table_row, tile_start + key_cols, last, table_width),
        _column_page(table_row, tile_start + scale_cols, last, table_width),
        _column_page(table_row, tile_start + out_cols, last, table_width),
    )


@gluon.jit
def _column_page(table_row, columns, last, table_width):
    page = gl.minimum(gl.minimum(columns, last) // PAGE, table_width - 1)
    return gl.load(table_row + page).to(gl.int64)


@gluon.jit
def _full_tile(
    ops,
    pages,
    tile_start,
    end,
    vis,
    page_stride,
    num_pages,
    mfma: gl.constexpr,
    dot_b: gl.constexpr,
    b_scale: gl.constexpr,
):
    """A Full tile's keys, scales and live columns from its page ids
    (``_page_of``): ``_qtile_load_keys``'s loads, 64 columns wide; columns
    at or past ``end`` load as zero."""
    key_page, scale_page, out_page = pages
    row0 = tile_start % PAGE
    dims = gl.arange(0, PACKED, layout=gl.SliceLayout(1, dot_b))[:, None]
    columns = gl.arange(0, TILE_C, layout=gl.SliceLayout(0, dot_b))[None, :]
    key_ok = (key_page >= 0) & (key_page < num_pages)
    key = gl.load(
        ops.cache
        + gl.where(key_ok, key_page, 0) * page_stride
        + ((row0 + columns) * PACKED + dims),
        mask=(tile_start + columns) < end,
        other=0,
    )
    scale_columns = gl.arange(0, TILE_C, layout=gl.SliceLayout(1, b_scale))[:, None]
    groups = gl.arange(0, SCALES, layout=gl.SliceLayout(0, b_scale))[None, :]
    scale_ok = (scale_page >= 0) & (scale_page < num_pages)
    key_scales = gl.load(
        ops.cache
        + gl.where(scale_ok, scale_page, 0) * page_stride
        + (PAGE * PACKED + (row0 + scale_columns) * SCALES + groups),
        mask=(tile_start + scale_columns) < end,
        other=127,
    )
    out_columns = tile_start + gl.arange(0, TILE_C, layout=gl.SliceLayout(0, mfma))
    page_ok = (out_page >= 0) & (out_page < num_pages)
    live = (out_columns < end) & (out_columns < vis) & page_ok
    return key, key_scales, live


@gluon.jit
def _cand_blocks(
    cand_row,
    tile_start,
    end,
    mfma: gl.constexpr,
    dot_b: gl.constexpr,
    b_scale: gl.constexpr,
):
    """A Reindex tile's candidate block ids, a column at a time in the three
    layouts that use them (keys, scales, live columns); ``-1`` past ``end``
    (``_csa2_page_rows``' first load)."""
    key_cols = (
        tile_start + gl.arange(0, TILE_C, layout=gl.SliceLayout(0, dot_b))[None, :]
    )
    scale_cols = (
        tile_start + gl.arange(0, TILE_C, layout=gl.SliceLayout(1, b_scale))[:, None]
    )
    out_cols = tile_start + gl.arange(0, TILE_C, layout=gl.SliceLayout(0, mfma))
    blocks = ()
    for cols in gl.static_range(3):
        if cols == 0:
            c = key_cols
        elif cols == 1:
            c = scale_cols
        else:
            c = out_cols
        blocks += (
            gl.amd.cdna4.buffer_load(
                ptr=cand_row,
                offsets=(c // 8).to(gl.int32),
                mask=c < end,
                other=-1,
            ).to(gl.int64),
        )
    return blocks


@gluon.jit
def _cand_pages(
    table_row,
    blocks,
    tile_start,
    end,
    vis,
    num_pages,
    table_width,
    mfma: gl.constexpr,
    dot_b: gl.constexpr,
    b_scale: gl.constexpr,
):
    """A Reindex tile's physical pages, rows within them and validity from
    its block ids (``_csa2_page_rows``' arithmetic and second load), in the
    keys', scales' and live columns' layouts."""
    key_cols = (
        tile_start + gl.arange(0, TILE_C, layout=gl.SliceLayout(0, dot_b))[None, :]
    )
    scale_cols = (
        tile_start + gl.arange(0, TILE_C, layout=gl.SliceLayout(1, b_scale))[:, None]
    )
    out_cols = tile_start + gl.arange(0, TILE_C, layout=gl.SliceLayout(0, mfma))
    out = ()
    for cols in gl.static_range(3):
        if cols == 0:
            c = key_cols
        elif cols == 1:
            c = scale_cols
        else:
            c = out_cols
        block = blocks[cols]
        logical = gl.where(block >= 0, block * 8 + c % 8, -1)
        valid = (c < end) & (logical >= 0) & (logical < vis)
        page = gl.minimum(gl.maximum(logical // PAGE, 0), table_width - 1)
        physical = gl.amd.cdna4.buffer_load(
            ptr=table_row,
            offsets=page.to(gl.int32),
            mask=valid,
            other=-1,
        ).to(gl.int64)
        valid = valid & (physical >= 0) & (physical < num_pages)
        out += ((gl.where(valid, physical, 0), logical % PAGE, valid),)
    return out


@gluon.jit
def _cand_keys(ops, pages, page_stride, dot_b: gl.constexpr, b_scale: gl.constexpr):
    """A Reindex tile's keys, scales and live columns from its pages
    (``_token_tile_keys``' candidate loads: zero codes and scale 127 where
    no row is valid). The loads are unmasked, invalid columns reading row 0
    of page 0 and the value replaced after: a masked load is a branch, and
    the wait at its join drains every load in flight."""
    key_pages, key_rows, key_valid = pages[0]
    scale_pages, scale_rows, scale_valid = pages[1]
    dims = gl.arange(0, PACKED, layout=gl.SliceLayout(1, dot_b))[:, None]
    groups = gl.arange(0, SCALES, layout=gl.SliceLayout(0, b_scale))[None, :]
    key_rows = gl.where(key_valid, key_rows, 0).to(gl.int64)
    scale_rows = gl.where(scale_valid, scale_rows, 0).to(gl.int64)
    key = gl.load(ops.cache + (key_pages * page_stride + key_rows * PACKED) + dims)
    key_scales = gl.load(
        ops.cache
        + (scale_pages * page_stride + PAGE * PACKED + scale_rows * SCALES)
        + groups
    )
    key = gl.where(key_valid, key, 0)
    key_scales = gl.where(scale_valid, key_scales, 127)
    return key, key_scales, pages[2][2]


@gluon.jit
def _score(q0, qs0, w0, q1, qs1, w1, key, key_scales, mfma: gl.constexpr):
    """``_qtile_score`` on a 64-column tile: per wave the same 16 x 16 x 128
    scaled MFMA, ``max(., 0)``, weight product and 16-head sum a column."""
    zero = gl.zeros([16, TILE_C], dtype=gl.float32, layout=mfma)
    heads_0 = gl.amd.cdna4.mfma_scaled(
        a=q0,
        a_scale=qs0,
        a_format="e2m1",
        b=key,
        b_scale=key_scales,
        b_format="e2m1",
        acc=zero,
    )
    heads_0 = gl.maximum(heads_0, 0.0, propagate_nan=tl.PropagateNan.ALL)
    scores = gl.sum(heads_0 * w0[:, None], axis=0)
    heads_1 = gl.amd.cdna4.mfma_scaled(
        a=q1,
        a_scale=qs1,
        a_format="e2m1",
        b=key,
        b_scale=key_scales,
        b_format="e2m1",
        acc=zero,
    )
    heads_1 = gl.maximum(heads_1, 0.0, propagate_nan=tl.PropagateNan.ALL)
    return scores + gl.sum(heads_1 * w1[:, None], axis=0)


@gluon.jit
def _score_store(
    out_row, tile_start, end, q0, qs0, w0, q1, qs1, w1, key, key_scales, live, mfma
):
    """One tile's logits (``_score``), written through; ``-inf`` where no
    row is scored, nothing at or past ``end``."""
    scores = _score(q0, qs0, w0, q1, qs1, w1, key, key_scales, mfma)
    positions = tile_start + gl.arange(0, TILE_C, layout=gl.SliceLayout(0, mfma))
    # A buffer store: a write-through global store is followed by a wait
    # for it (vmcnt 0), which would drain the key loads in flight.
    gl.amd.cdna4.buffer_store(
        gl.where(live, scores, -float("inf")),
        out_row,
        positions,
        mask=positions < end,
        cache=".wt",
    )


@gluon.jit
def _row_visible(ops, row, table_width):
    """Row ``row``'s visible index rows, clamped to the table's capacity
    before narrowing (as the regular scorer does)."""
    vis = gl.load(ops.visible + row).to(gl.int64)
    return gl.minimum(gl.maximum(vis, 0), table_width * PAGE).to(gl.int32)


@gluon.jit
def _slice_bounds(vis, s, cap, host_cols, NS: gl.constexpr, CANDIDATES: gl.constexpr):
    """Slice ``s``'s first column, its width and the row's scored end: the
    regular split select's slices (a Full row's live width cut on the
    device, the host width on a Reindex row) and the regular scorer's width
    (the last visible 8-row block; every candidate column)."""
    if CANDIDATES < 0:
        live = gl.minimum(vis, cap)
        cols = ((live + NS - 1) // NS + 255) // 256 * 256
        end = gl.minimum((vis + 7) // 8 * 8, cap)
    else:
        cols = host_cols
        end = gl.minimum(CANDIDATES * 8, cap)
    return s * cols, cols, end


@gluon.jit
def _group_store(
    logits,
    cap,
    r0,
    tile_start,
    ends,
    viss,
    queries,
    key,
    key_scales,
    page_ok,
    G: gl.constexpr,
    mfma: gl.constexpr,
):
    """One Full tile's logits for each row of a group (``_score_store``),
    the group's shared keys scored with each row's query, each row's live
    columns its own (below its visible rows, on a valid page)."""
    columns = tile_start + gl.arange(0, TILE_C, layout=gl.SliceLayout(0, mfma))
    for i in gl.static_range(G):
        q0, qs0, w0, q1, qs1, w1 = queries[i]
        live = (columns < ends[i]) & (columns < viss[i]) & page_ok
        _score_store(
            logits + (r0 + i) * cap,
            tile_start,
            ends[i],
            q0,
            qs0,
            w0,
            q1,
            qs1,
            w1,
            key,
            key_scales,
            live,
            mfma,
        )


@gluon.jit
def _group_tile(
    ops,
    pages,
    tile_start,
    end,
    page_stride,
    num_pages,
    mfma: gl.constexpr,
    dot_b: gl.constexpr,
    b_scale: gl.constexpr,
):
    """A Full tile's keys and scales for the whole group (``_full_tile``
    with the group's widest scored end) and its pages' validity."""
    key, key_scales, _ = _full_tile(
        ops,
        pages,
        tile_start,
        end,
        end,
        page_stride,
        num_pages,
        mfma,
        dot_b,
        b_scale,
    )
    out_page = pages[2]
    return key, key_scales, (out_page >= 0) & (out_page < num_pages)


@gluon.jit
def score_stage(
    mb,
    task,
    ops,
    table_stride,
    table_width,
    num_pages,
    page_stride,
    cap,
    host_cols,
    block_topk,
    NS: gl.constexpr,
    G: gl.constexpr,
    T: gl.constexpr,
    CANDIDATES: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Tiles ``k, k + T, ..`` (64 columns each) of row group ``g`` (task
    ``(g, k)``; rows ``g G .. g G + G - 1``, one request's tokens on a Full
    layer, which share its page table, so each key tile is loaded once for
    the group): the regular scorer's logits of every row, written through,
    then flag ``k`` of the group's first row's ``k2i_score``."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    (
        logits,
        part_vals,
        part_cols,
        part_lens,
        bmax,
        bcount,
        bpart_vals,
        bpart_cols,
        bpart_lens,
    ) = _parts(ops, cap, block_topk, R, NS)
    g = task // T
    k = task % T
    r0 = g * G
    layouts: gl.constexpr = _layouts(gl.num_warps())
    mfma: gl.constexpr = layouts[0]
    dot_a: gl.constexpr = layouts[1]
    dot_b: gl.constexpr = layouts[2]
    a_scale: gl.constexpr = layouts[3]
    b_scale: gl.constexpr = layouts[4]
    viss = ()
    ends = ()
    end = 0
    for i in gl.static_range(G):
        vis_i = _row_visible(ops, r0 + i, table_width)
        _, _, end_i = _slice_bounds(vis_i, 0, cap, host_cols, NS, CANDIDATES)
        viss += (vis_i,)
        ends += (end_i,)
        end = gl.maximum(end, end_i)
    lanes = _flag_lanes(64 * gl.num_warps())
    mb.row(r0).poll_flags(
        "k2i_pack", gl.minimum(lanes, G - 1) * schedule.row_pairs(mb.plan)
    )
    gl.barrier()
    values, scales, weights = _packed(ops, cap, block_topk, R, NS)
    queries = ()
    for i in gl.static_range(G):
        q0, qs0, w0 = _queries(values, scales, weights, r0 + i, 0, mfma, dot_a, a_scale)
        q1, qs1, w1 = _queries(
            values, scales, weights, r0 + i, 16, mfma, dot_a, a_scale
        )
        queries += ((q0, qs0, w0, q1, qs1, w1),)
    mb.stamp(STAGE, trace.READY)
    table_row = ops.table + r0 * table_stride
    first = k * TILE_C
    STEP: gl.constexpr = T * TILE_C
    if CANDIDATES < 0:
        # Three key tiles in flight behind the MFMAs, and the page ids two
        # tiles ahead of the key loads that need them: waiting for a page id
        # leaves the later tiles' key loads in flight (vmcnt counts in issue
        # order). The loop takes four tiles an iteration, so every carried
        # tile keeps its registers (no copy of a load still in flight).
        pa = _page_of(table_row, first, end, table_width, mfma, dot_b, b_scale)
        pb = _page_of(table_row, first + STEP, end, table_width, mfma, dot_b, b_scale)
        pc = _page_of(
            table_row, first + 2 * STEP, end, table_width, mfma, dot_b, b_scale
        )
        k0, s0, o0 = _group_tile(
            ops, pa, first, end, page_stride, num_pages, mfma, dot_b, b_scale
        )
        p3 = _page_of(
            table_row, first + 3 * STEP, end, table_width, mfma, dot_b, b_scale
        )
        k1, s1, o1 = _group_tile(
            ops, pb, first + STEP, end, page_stride, num_pages, mfma, dot_b, b_scale
        )
        p4 = _page_of(
            table_row, first + 4 * STEP, end, table_width, mfma, dot_b, b_scale
        )
        k2, s2, o2 = _group_tile(
            ops,
            pc,
            first + 2 * STEP,
            end,
            page_stride,
            num_pages,
            mfma,
            dot_b,
            b_scale,
        )
        for t in range(first, end, 4 * STEP):
            p5 = _page_of(
                table_row, t + 5 * STEP, end, table_width, mfma, dot_b, b_scale
            )
            k3, s3, o3 = _group_tile(
                ops,
                p3,
                t + 3 * STEP,
                end,
                page_stride,
                num_pages,
                mfma,
                dot_b,
                b_scale,
            )
            _group_store(logits, cap, r0, t, ends, viss, queries, k0, s0, o0, G, mfma)
            p6 = _page_of(
                table_row, t + 6 * STEP, end, table_width, mfma, dot_b, b_scale
            )
            k0, s0, o0 = _group_tile(
                ops,
                p4,
                t + 4 * STEP,
                end,
                page_stride,
                num_pages,
                mfma,
                dot_b,
                b_scale,
            )
            _group_store(
                logits, cap, r0, t + STEP, ends, viss, queries, k1, s1, o1, G, mfma
            )
            p7 = _page_of(
                table_row, t + 7 * STEP, end, table_width, mfma, dot_b, b_scale
            )
            k1, s1, o1 = _group_tile(
                ops,
                p5,
                t + 5 * STEP,
                end,
                page_stride,
                num_pages,
                mfma,
                dot_b,
                b_scale,
            )
            _group_store(
                logits,
                cap,
                r0,
                t + 2 * STEP,
                ends,
                viss,
                queries,
                k2,
                s2,
                o2,
                G,
                mfma,
            )
            p8 = _page_of(
                table_row, t + 8 * STEP, end, table_width, mfma, dot_b, b_scale
            )
            k2, s2, o2 = _group_tile(
                ops,
                p6,
                t + 6 * STEP,
                end,
                page_stride,
                num_pages,
                mfma,
                dot_b,
                b_scale,
            )
            _group_store(
                logits,
                cap,
                r0,
                t + 3 * STEP,
                ends,
                viss,
                queries,
                k3,
                s3,
                o3,
                G,
                mfma,
            )
            p3 = p7
            p4 = p8
    else:
        # A Reindex row (G = 1). A candidate tile's keys wait on its page
        # ids, which wait on its candidate block ids: the block ids go three
        # tiles ahead of the MFMAs, the page ids two and the keys one, two
        # tiles an iteration so no carried load is copied in flight.
        q0, qs0, w0, q1, qs1, w1 = queries[0]
        out_row = logits + r0 * cap
        vis = viss[0]
        cand_row = ops.candidates + r0 * CANDIDATES
        c0 = _cand_blocks(cand_row, first, end, mfma, dot_b, b_scale)
        c1 = _cand_blocks(cand_row, first + STEP, end, mfma, dot_b, b_scale)
        p0 = _cand_pages(
            table_row,
            c0,
            first,
            end,
            vis,
            num_pages,
            table_width,
            mfma,
            dot_b,
            b_scale,
        )
        c0 = _cand_blocks(cand_row, first + 2 * STEP, end, mfma, dot_b, b_scale)
        p1 = _cand_pages(
            table_row,
            c1,
            first + STEP,
            end,
            vis,
            num_pages,
            table_width,
            mfma,
            dot_b,
            b_scale,
        )
        k0 = _cand_keys(ops, p0, page_stride, dot_b, b_scale)
        for t in range(first, end, 2 * STEP):
            # entry: keys of t, pages of t + 1, block ids of t + 2 in flight
            c1 = _cand_blocks(cand_row, t + 3 * STEP, end, mfma, dot_b, b_scale)
            p0 = _cand_pages(
                table_row,
                c0,
                t + 2 * STEP,
                end,
                vis,
                num_pages,
                table_width,
                mfma,
                dot_b,
                b_scale,
            )
            k1 = _cand_keys(ops, p1, page_stride, dot_b, b_scale)
            _score_store(
                out_row,
                t,
                end,
                q0,
                qs0,
                w0,
                q1,
                qs1,
                w1,
                k0[0],
                k0[1],
                k0[2],
                mfma,
            )
            c0 = _cand_blocks(cand_row, t + 4 * STEP, end, mfma, dot_b, b_scale)
            p1 = _cand_pages(
                table_row,
                c1,
                t + 3 * STEP,
                end,
                vis,
                num_pages,
                table_width,
                mfma,
                dot_b,
                b_scale,
            )
            k0 = _cand_keys(ops, p0, page_stride, dot_b, b_scale)
            _score_store(
                out_row,
                t + STEP,
                end,
                q0,
                qs0,
                w0,
                q1,
                qs1,
                w1,
                k1[0],
                k1[1],
                k1[2],
                mfma,
            )
    mb.stamp(STAGE, trace.COMPUTED)
    mb.row(r0).raise_flag("k2i_score", k)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def select_part_stage(
    mb,
    task,
    ops,
    cap,
    host_cols,
    take,
    block_topk,
    NS: gl.constexpr,
    G: gl.constexpr,
    T: gl.constexpr,
    CANDIDATES: gl.constexpr,
    VEC: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Slice ``s`` of row ``r`` (task ``(r, s)``): launch 1 of the regular
    split select on the slice's logits once its score tasks are done."""
    mb.stamp(STAGE, trace.START)
    (
        logits,
        part_vals,
        part_cols,
        part_lens,
        bmax,
        bcount,
        bpart_vals,
        bpart_cols,
        bpart_lens,
    ) = _parts(ops, cap, block_topk, schedule.rows(mb.plan), NS)
    r = task // NS
    s = task % NS
    lanes = _flag_lanes(64 * gl.num_warps())
    mb.row(r // G * G).poll_flags("k2i_score", gl.minimum(lanes, T - 1))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    index_topk_select_program(
        r.to(gl.int64),
        s,
        NS,
        logits,
        logits,
        ops.visible,
        part_cols,
        part_lens,
        cap,
        0,
        TOPK_C,
        1,
        cap,
        TOPK_C,
        take,
        part_vals,
        logits,
        0,
        host_cols,
        TOPK_C,
        False,
        CANDIDATES < 0,
        True,
        False,
        RADIX,
        gl.num_warps(),
        ROW_REGION_C,
        SEGMENT_C,
        VEC,
        ".cv",
        ".wt",
        VW_C,
    )
    mb.stamp(STAGE, trace.COMPUTED)
    mb.row(r).raise_flag("k2i_part", s)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def select_merge_stage(
    mb,
    row,
    ops,
    cap,
    take,
    block_topk,
    NS: gl.constexpr,
    CANDIDATES: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Row ``row``'s top 512 among its slices' survivors: launch 2 of the
    regular split select (column map, then the candidate map on a Reindex
    row), the ids ascending, then ``-1``, and their count."""
    mb.stamp(STAGE, trace.START)
    (
        logits,
        part_vals,
        part_cols,
        part_lens,
        bmax,
        bcount,
        bpart_vals,
        bpart_cols,
        bpart_lens,
    ) = _parts(ops, cap, block_topk, schedule.rows(mb.plan), NS)
    lanes = _flag_lanes(64 * gl.num_warps())
    mb.row(row).poll_flags("k2i_part", gl.minimum(lanes, NS - 1))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    W: gl.constexpr = NS * TOPK_C
    index_topk_select_program(
        row.to(gl.int64),
        0,
        1,
        part_vals,
        ops.candidates,
        part_vals,
        ops.row_out,
        ops.row_lens,
        W,
        CANDIDATES if CANDIDATES >= 0 else 0,
        TOPK_C,
        0,
        W,
        TOPK_C,
        take,
        part_vals,
        part_cols,
        W,
        0,
        TOPK_C,
        CANDIDATES >= 0,
        False,
        False,
        True,
        RADIX,
        gl.num_warps(),
        ROW_REGION_C,
        SEGMENT_C,
        W % 4 == 0,
        ".cv",
        "",
        VW_C,
    )
    mb.stamp(STAGE, trace.END)


@gluon.jit
def block_max_stage(
    mb,
    task,
    ops,
    table_width,
    cap,
    block_topk,
    NS: gl.constexpr,
    G: gl.constexpr,
    T: gl.constexpr,
    STAGE: gl.constexpr,
):
    """The maxima of the visible 8-row blocks in slice ``s`` of row ``r``
    (task ``(r, s)``), the block of the newest visible row ``+inf`` when it
    has a finite score (``gluon_dsv41_index_block_max_gfx950``'s arithmetic);
    slice 0 also stores the row's block count."""
    mb.stamp(STAGE, trace.START)
    (
        logits,
        part_vals,
        part_cols,
        part_lens,
        bmax,
        bcount,
        bpart_vals,
        bpart_cols,
        bpart_lens,
    ) = _parts(ops, cap, block_topk, schedule.rows(mb.plan), NS)
    r = task // NS
    s = task % NS
    lanes = _flag_lanes(64 * gl.num_warps())
    mb.row(r // G * G).poll_flags("k2i_score", gl.minimum(lanes, T - 1))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    NW: gl.constexpr = gl.num_warps()
    LB: gl.constexpr = gl.BlockedLayout([1, 8], [64, 1], [NW, 1], [1, 0])
    LO: gl.constexpr = gl.SliceLayout(1, LB)
    BLOCKS: gl.constexpr = 64 * NW
    vis = _row_visible(ops, r, table_width)
    seen = gl.minimum(vis, cap)
    blocks = cap // 8
    n = gl.minimum(blocks, (seen + 7) // 8)
    latest = gl.where(seen > 0, (seen - 1) // 8, -1)
    col0, cols, _ = _slice_bounds(vis, s, cap, cap, NS, -1)
    if s == 0:
        gl.store(bcount + r, n, cache_modifier=".wt")
    row = logits + r * cap
    lane = gl.arange(0, 8, layout=gl.SliceLayout(0, LB))[None, :]
    last = gl.minimum(n, (col0 + cols) // 8)
    for j0 in range(col0 // 8, last, BLOCKS):
        block = j0 + gl.arange(0, BLOCKS, layout=LO)
        column = block[:, None] * 8 + lane
        x = gl.load(
            row + column,
            mask=block[:, None] < last,
            other=-float("inf"),
            cache_modifier=".cv",
        )
        x = gl.max(gl.where(column < seen, x, -float("inf")), axis=1)
        x = gl.where((block == latest) & (x > -float("inf")), float("inf"), x)
        gl.store(bmax + r * blocks + block, x, mask=block < last, cache_modifier=".wt")
    mb.stamp(STAGE, trace.COMPUTED)
    mb.row(r).raise_flag("k2i_bmax", s)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def block_part_stage(
    mb,
    task,
    ops,
    cap,
    block_topk,
    block_take,
    NS: gl.constexpr,
    TOPK_B: gl.constexpr,
    BVEC: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Slice ``s`` of row ``r``'s block maxima (task ``(r, s)``): launch 1
    of a split select over them (live width: the row's block count)."""
    mb.stamp(STAGE, trace.START)
    (
        logits,
        part_vals,
        part_cols,
        part_lens,
        bmax,
        bcount,
        bpart_vals,
        bpart_cols,
        bpart_lens,
    ) = _parts(ops, cap, block_topk, schedule.rows(mb.plan), NS)
    r = task // NS
    s = task % NS
    lanes = _flag_lanes(64 * gl.num_warps())
    mb.row(r).poll_flags("k2i_bmax", gl.minimum(lanes, NS - 1))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    blocks = cap // 8
    index_topk_select_program(
        r.to(gl.int64),
        s,
        NS,
        bmax,
        bmax,
        bcount,
        bpart_cols,
        bpart_lens,
        blocks,
        0,
        block_topk,
        1,
        blocks,
        block_topk,
        block_take,
        bpart_vals,
        bmax,
        0,
        0,
        TOPK_B,
        False,
        True,
        True,
        False,
        RADIX,
        gl.num_warps(),
        BLOCK_REGION_C,
        SEGMENT_C,
        BVEC,
        ".cv",
        ".wt",
        VW_C,
    )
    mb.stamp(STAGE, trace.COMPUTED)
    mb.row(r).raise_flag("k2i_bpart", s)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def block_merge_stage(
    mb,
    row,
    ops,
    cap,
    block_topk,
    block_take,
    NS: gl.constexpr,
    TOPK_B: gl.constexpr,
    MVEC: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Row ``row``'s best ``block_take`` blocks among its slices' survivors,
    ascending, then ``-1``, and their count (the regular block select's)."""
    mb.stamp(STAGE, trace.START)
    (
        logits,
        part_vals,
        part_cols,
        part_lens,
        bmax,
        bcount,
        bpart_vals,
        bpart_cols,
        bpart_lens,
    ) = _parts(ops, cap, block_topk, schedule.rows(mb.plan), NS)
    lanes = _flag_lanes(64 * gl.num_warps())
    mb.row(row).poll_flags("k2i_bpart", gl.minimum(lanes, NS - 1))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    W = NS * block_topk
    index_topk_select_program(
        row.to(gl.int64),
        0,
        1,
        bpart_vals,
        bpart_vals,
        bpart_vals,
        ops.block_out,
        ops.block_lens,
        W,
        0,
        block_topk,
        0,
        W,
        block_topk,
        block_take,
        bpart_vals,
        bpart_cols,
        W,
        0,
        TOPK_B,
        False,
        False,
        False,
        True,
        RADIX,
        gl.num_warps(),
        BLOCK_REGION_C,
        SEGMENT_C,
        MVEC,
        ".cv",
        "",
        VW_C,
    )
    mb.stamp(STAGE, trace.END)


@gluon.jit(
    do_not_specialize=(
        "table_stride",
        "table_width",
        "num_pages",
        "host_cols",
        "take",
        "block_topk",
        "block_take",
    )
)
def k2i_kernel(
    scratch,
    step,
    operands,
    table_stride,
    table_width,
    num_pages,
    page_stride: tl.int64,
    cap,
    host_cols,
    take,
    block_topk,
    block_take,
    q_stride_t,
    q_stride_h,
    w_stride_t,
    w_stride_h,
    trace_buf,
    PLAN: gl.constexpr,
    NS: gl.constexpr,
    G: gl.constexpr,
    T: gl.constexpr,
    CANDIDATES: gl.constexpr,
    BLOCKS: gl.constexpr,
    TOPK_B: gl.constexpr,
    VEC: gl.constexpr,
    BVEC: gl.constexpr,
    MVEC: gl.constexpr,
    HEADS_IN: gl.constexpr,
):
    """K2i of ``R`` rows (``K2iOperands``): score, select and, with
    ``BLOCKS`` (the candidate source), the candidate blocks. ``CANDIDATES``
    is -1 on a Full layer, else the candidate table's width (2048)."""
    table = trace.allocate(trace_buf)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, table)
    ops = K2iOperands(*operands)
    # Each stage runs when the plan has it (``Plan.only`` builds a subset).
    if schedule.has_stage(PLAN, "pack"):
        task, active = schedule.stage_task(PLAN, "pack")
        if active:
            pack_stage(
                mb,
                task,
                ops,
                cap,
                block_topk,
                q_stride_t,
                q_stride_h,
                w_stride_t,
                w_stride_h,
                NS,
                HEADS_IN,
                BLOCKS,
                "pack",
            )
    if schedule.has_stage(PLAN, "score"):
        task, active = schedule.stage_task(PLAN, "score")
        if active:
            score_stage(
                mb,
                task,
                ops,
                table_stride,
                table_width,
                num_pages,
                page_stride,
                cap,
                host_cols,
                block_topk,
                NS,
                G,
                T,
                CANDIDATES,
                "score",
            )
    if schedule.has_stage(PLAN, "select_part"):
        task, active = schedule.stage_task(PLAN, "select_part")
        if active:
            select_part_stage(
                mb,
                task,
                ops,
                cap,
                host_cols,
                take,
                block_topk,
                NS,
                G,
                T,
                CANDIDATES,
                VEC,
                "select_part",
            )
    if schedule.has_stage(PLAN, "block_max"):
        task, active = schedule.stage_task(PLAN, "block_max")
        if active:
            block_max_stage(
                mb, task, ops, table_width, cap, block_topk, NS, G, T, "block_max"
            )
    if schedule.has_stage(PLAN, "select_merge"):
        task, active = schedule.stage_task(PLAN, "select_merge")
        if active:
            select_merge_stage(
                mb, task, ops, cap, take, block_topk, NS, CANDIDATES, "select_merge"
            )
    if schedule.has_stage(PLAN, "block_part"):
        task, active = schedule.stage_task(PLAN, "block_part")
        if active:
            block_part_stage(
                mb,
                task,
                ops,
                cap,
                block_topk,
                block_take,
                NS,
                TOPK_B,
                BVEC,
                "block_part",
            )
    if schedule.has_stage(PLAN, "block_merge"):
        task, active = schedule.stage_task(PLAN, "block_merge")
        if active:
            block_merge_stage(
                mb,
                task,
                ops,
                cap,
                block_topk,
                block_take,
                NS,
                TOPK_B,
                MVEC,
                "block_merge",
            )
    trace.flush(table, trace_buf)


def block_topk_capacity(block_topk: int) -> int:
    """The select body's power-of-two pick capacity for ``block_topk``
    output slots (the regular launcher's ``TOPK``)."""
    return max(INDEX_TOPK, triton.next_power_of_2(int(block_topk)))


def launch_k2i(
    scratch,
    step,
    q,
    weights,
    cache_2d,
    table,
    visible,
    candidates,
    row_out,
    row_lens,
    block_out,
    block_lens,
    block_take,
    trace_buf=None,
    chain=1,
):
    """Pack, score and select ``R`` index queries in one K2i launch.

    Args:
        scratch: int64 mailbox scratch of ``scratch_pairs()`` pairs at least
            (zeros once; any launch tags after that).
        step: int32 [1] device step counter: the launch tag is
            ``step * 64 + 1``; a new value every launch on this scratch.
        q, weights: post-RoPE BF16 ``[R, H, 128]`` index queries (unit inner
            stride, H <= 32) and their scaled BF16 / FP32 ``[R, H]`` head
            weights, as ``run_dsv41_csa2_index_topk`` packs them.
        cache_2d: ``[pages, 64 * 68]`` u8 index plane (unit inner stride).
        table: int ``[R, pages]`` (rows may repeat) index page ids.
        visible: int ``[R]`` visible index rows.
        candidates: None (Full) or int32 ``[R, 2048]`` candidate blocks.
        row_out, row_lens: int32 ``[R, 512]`` and ``[R]`` destinations.
        block_out, block_lens: int32 ``[R, n]`` and ``[R]``: the candidate
            blocks when ``block_take`` > 0 (the candidate source); otherwise
            ``block_lens`` is zeroed, as the regular pack does.
        block_take: the regular block select's ``k`` (0: no blocks).
        chain: rows of one request a Full score task scores together
            (``config``'s ``G`` when it divides the rows): every ``chain``
            consecutive rows must have the same page-table row (one
            request's tokens, as ``dsv41.selection_table`` gives them).

    Returns:
        The work buffer, whose first ``R x width`` words are the logits
        (``[R, width]`` FP32), for tests.
    """
    import torch

    rows, heads = q.shape[0], q.shape[1]
    if not 1 <= heads <= INDEX_HEADS or q.shape[2] != INDEX_DIM or q.stride(2) != 1:
        raise ValueError("K2i takes [R, <= 32, 128] queries of unit inner stride")
    width = (
        int(candidates.shape[1]) * CANDIDATE_BLOCK_ROWS
        if candidates is not None
        else int(table.shape[1]) * PAGE_ROWS
    )
    if candidates is not None and candidates.shape[1] != CANDIDATE_BLOCKS:
        raise ValueError(f"K2i candidates are [{rows}, {CANDIDATE_BLOCKS}]")
    cfg = config(rows, width, candidates is not None, chain)
    ns, group, tasks = cfg["NS"], cfg["G"], cfg["T"]
    blocks = block_take > 0
    plan = k2i_plan(rows, ns, group, tasks, blocks)
    block_topk = int(block_out.shape[1]) if blocks else 0
    topk_b = block_topk_capacity(max(block_topk, 1))
    work = torch.empty(
        work_words(rows, ns, width, block_topk),
        dtype=torch.float32,
        device=q.device,
    )
    if table.stride(1) != 1:
        raise ValueError("K2i needs a unit inner page-table stride")
    operands = (
        q,
        weights,
        cache_2d,
        table,
        visible,
        work if candidates is None else candidates,
        work,
        row_out,
        row_lens,
        block_out if blocks else row_out,
        block_lens,
    )
    k2i_kernel[(plan.grid,)](
        scratch,
        step,
        operands,
        table.stride(0),
        int(table.shape[1]),
        int(cache_2d.shape[0]),
        int(cache_2d.stride(0)),
        width,
        cfg["slice_cols"],
        min(INDEX_TOPK, width),
        block_topk,
        int(block_take),
        q.stride(0),
        q.stride(1),
        weights.stride(0),
        weights.stride(1),
        trace_buf,
        plan.key,
        ns,
        group,
        tasks,
        -1 if candidates is None else CANDIDATE_BLOCKS,
        blocks,
        topk_b,
        width % 4 == 0,
        (width // 8) % 4 == 0,
        (ns * block_topk) % 4 == 0,
        heads,
        num_warps=NUM_WARPS,
        enable_fp_fusion=False,
        **_compile_options(),
    )
    return work


def _compile_options() -> dict:
    from tokenspeed_kernel_amd._extern import extern_compile_options

    return extern_compile_options()


__all__ = [
    "GRID",
    "K2iOperands",
    "NUM_WARPS",
    "REGIONS",
    "block_topk_capacity",
    "config",
    "k2i_kernel",
    "k2i_plan",
    "launch_k2i",
    "packed_offset",
    "scratch_pairs",
    "work_words",
]
