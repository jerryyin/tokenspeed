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

"""K2's selected sparse attention: ``attn_split`` and ``attn_combine``.

TokenSpeed's regular gfx950 decode runs the selected attention of
``DeepseekV41Attention`` (``selected_attention_rope``, inverse RoPE in the
epilogue) as two kernels of ``ops/gfx950/attention/dsv41/selected.py``:

* ``gluon_dsv41_selected_attention_gfx950`` over the grid
  ``(tokens, splits, head_blocks)``: program ``(t, s, b)`` reads the SWA
  window (E4M3 / UE8M0, 528 B records) and the global selection (E2M1 /
  E4M3, 288 B records) of row ``t`` from the paged caches, takes the ``s``-th
  contiguous share ``[s * tiles // splits, (s + 1) * tiles // splits)`` of
  the row's 64-row tiles (SWA tiles first), runs one online softmax over it
  for up to four 16-head groups (zero-query groups take the row-sum
  shortcut), and writes the split's partial state;
* ``gluon_dsv41_selected_attention_reduce_gfx950`` over
  ``(tokens, heads / 16, 512 / 64)``: merges the splits in split order, four
  at a time, adds the sink once, rotates the RoPE tail back and writes BF16.

The two stages here run exactly those programs: ``selected.py`` keeps each
kernel's body as a ``@gluon.jit`` function (``selected_split_program``,
``selected_reduce_program``) that its kernel calls with its program ids and
these stages call with their task's ids, so the arithmetic, the split
boundaries and the merge order are the regular kernels' by construction.
The split count and head grouping come from ``selected_attention_grid``,
the regular launcher's own formula, at the launch's row count.

* ``attn_split``, ``rows x splits x head_blocks`` tasks (at 64 heads and a
  128 + 512 selection ``min(10, 256 // rows)`` splits: 10 up to 25 rows, 5
  at 43-48; 2 on an SWA-only layer; one head block):
  task ``t`` is program ``(t // (S HB), (t // HB) % S, t % HB)``; the
  partials (``part_*``) are written through (``.wt``) and flag ``t`` of
  ``attn_part`` is raised.
* ``attn_combine``, ``rows x heads / 16 x 8`` tasks: polls the row's
  ``S x HB`` ``attn_part`` flags, then the reduce program reads the
  partials past the caches (``.cv``) and writes the output
  ``[R, heads, 512]`` through (``.wt``: K2's ``wo_a`` reads it on other
  CTAs of the same launch), then raises flag ``t`` of ``attn_out``
  (``wo_a`` polls the flags of its 16-head group). With one split (``R x head_blocks > 128``) the split
  program writes the output itself and the plan has no ``attn_combine``.

Cache modifiers do not change values. The query and the cache records come
from K1, the previous launch, so they are read as the regular kernel reads
them. Launch with ``num_warps=NUM_WARPS`` (the regular kernels' 4 waves,
whose layouts the programs assume).

Technique (flash-decoding on an engine's own KV records inside a
persistent launch, split partials merged by a consumer stage after a flag),
as the design table (``README.md``, stages 3a / 3b) attributes it: vLLM
``vllm/models/deepseek_v41/amd/mono/`` at
e719b41e2233db39041ba78a70ac8f425a7f03e1 (Apache-2.0) and ATOM
``atom/models/deepseek_v41/mono/kernels/attn_post.py`` at
380aeb8a094e6506ae08d31f6e0189af302420c5 (MIT). No code of either is used:
the stages call ``selected.py``'s programs.
"""

from __future__ import annotations

from tokenspeed_kernel_amd import _extern
from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, tl
from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.selected import (
    _BLOCK_H,
    _HEAD_DIM,
    _MAX_SPLITS,
    _REDUCE_DIM_BLOCK,
    _TARGET_CTAS,
    _TILE_K,
    _inverse_rope,
    selected_attention_grid,
    selected_reduce_program,
    selected_split_program,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (
    MAX_ROWS,
    ROPE_DIM,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

NUM_WARPS = 4  # the regular selected-attention kernels' waves
MAX_HEAD_BLOCKS = 2  # 128 padded heads; 64 (every TP of this model) is 1
# attn_combine merges a live 16-head group (one wo_a reads) in the regular
# reduce's 8 column tasks of 64 dims and a padded group (zero-query heads
# past the rank's real ones, which no wo_a task reads) in 4 of 128: the
# merge of a column does not depend on the block width (each thread sums
# its splits in registers in split order, and the inverse RoPE pairs dims
# 2i, 2i + 1 inside every even block), so the bits are the regular reduce
# program's. The live groups keep the regular 64 dims rather than 32-dim
# tasks (16 a group, ATOM's irq width), which were not faster.
LIVE_DIM_BLOCK = _REDUCE_DIM_BLOCK  # the regular reduce's: 8 tasks a group
LIVE_BLOCKS = _HEAD_DIM // LIVE_DIM_BLOCK
PAD_DIM_BLOCK = 128
PAD_BLOCKS = _HEAD_DIM // PAD_DIM_BLOCK
LIVE_DB = gl.constexpr(LIVE_DIM_BLOCK)
LIVE_B = gl.constexpr(LIVE_BLOCKS)
PAD_DB = gl.constexpr(PAD_DIM_BLOCK)
PAD_B = gl.constexpr(PAD_BLOCKS)
# The same and selected.py's constants, for the stages.
BLOCK_H = gl.constexpr(_BLOCK_H)
TILE_K = gl.constexpr(_TILE_K)
D = gl.constexpr(_HEAD_DIM)
SPLITS_CAP = gl.constexpr(_MAX_SPLITS)
ROPE = gl.constexpr(ROPE_DIM)
# One flag a split task, polled in row 0's copy.
# One flag a combine task (row, 16-head group, dim block), row 0's copy.
MAX_GROUPS16 = MAX_HEAD_BLOCKS * 4
REGIONS = (
    ("attn_part", MAX_ROWS * _MAX_SPLITS * MAX_HEAD_BLOCKS),
    ("attn_out", MAX_ROWS * MAX_GROUPS16 * LIVE_BLOCKS),
)


def grid(rows: int, heads: int, swa_width: int, global_width: int):
    """``(head_groups, head_blocks, splits)`` of the regular launch at
    ``rows`` rows (``selected.py`` ``selected_attention_grid``)."""
    head_groups, head_blocks, splits = selected_attention_grid(
        rows, heads, swa_width, global_width
    )
    if head_blocks > MAX_HEAD_BLOCKS or rows > MAX_ROWS:
        raise ValueError(f"unsupported attention shape: {rows} rows, {heads} heads")
    return head_groups, head_blocks, splits


def live_groups(heads: int, live_heads: int | None) -> int:
    """16-head groups ``attn_combine`` merges in the regular 64-dim column
    tasks: those holding the ``live_heads`` real heads (all ``heads`` when
    None); the others take 128-dim tasks."""
    groups = -(-heads // _BLOCK_H)
    if live_heads is None:
        return groups
    if not 0 < live_heads <= heads:
        raise ValueError(f"{live_heads} live heads of {heads}")
    return -(-live_heads // _BLOCK_H)


def combine_tasks(rows: int, heads: int, live_heads: int | None = None) -> int:
    """``attn_combine``'s tasks: group-major, the live groups' ``rows x 8``
    column tasks first, then the padded groups' ``rows x 4``."""
    groups = -(-heads // _BLOCK_H)
    live = live_groups(heads, live_heads)
    return rows * (live * LIVE_BLOCKS + (groups - live) * PAD_BLOCKS)


def stages(
    bases: dict[str, int],
    rows: int,
    heads: int,
    swa_width: int,
    global_width: int,
    live_heads: int | None = None,
) -> tuple[Stage, ...]:
    """``attn_split`` and, with more than one split, ``attn_combine`` at
    ``bases`` (``live_heads``: ``combine_tasks``)."""
    _, head_blocks, splits = grid(rows, heads, swa_width, global_width)
    first_split, first_combine = placement(bases, ("attn_split", "attn_combine"))
    split = Stage(
        "attn_split", rows * splits * head_blocks, first_split, writes=("attn_part",)
    )
    if splits == 1:
        return (split,)
    return (
        split,
        Stage(
            "attn_combine",
            combine_tasks(rows, heads, live_heads),
            first_combine,
            reads=("attn_part",),
            writes=("attn_out",),
        ),
    )


@aggregate
class AttnOperands:
    """The selected attention's tensors (``R`` rows, ``HQ`` padded heads)."""

    q: gl.tensor  # BF16 [R, HQ, 512]: K1's padded query
    swa_cache: gl.tensor  # uint8 [pages, 64, 528]: the layer's SWA pages
    swa_slots: gl.tensor  # int32 [R, swa_width]
    swa_lens: gl.tensor  # int32 [R]
    global_cache: gl.tensor  # uint8 [pages, 64, 288] (the SWA cache if absent)
    global_slots: gl.tensor  # int32 [R, global_width] (swa_slots if absent)
    global_lens: gl.tensor  # int32 [R] (swa_lens if absent)
    attn_sink: gl.tensor  # FP32 [HQ]: sinks, -inf on padded heads
    out: gl.tensor  # BF16 [R, HQ, 512]
    part_stats: gl.tensor  # FP32 [R, S, HQ, 2] (launch scratch)
    part_acc: gl.tensor  # FP32 [R, S, HQ, 512]
    part_row_sum: gl.tensor  # FP32 [R, S, 512]
    part_count: gl.tensor  # int32 [R, S]
    part_active: gl.tensor  # int32 [R, head_blocks]
    rope_positions: gl.tensor  # int [R]: the rows' positions
    rope_cos_sin: gl.tensor  # FP32 [positions, 64]: the inverse table


@aggregate
class AttnShape:
    """The regular kernel's runtime scalars, passed as it passes them."""

    stride_q_t: gl.tensor
    stride_q_h: gl.tensor
    swa_page_stride: gl.tensor
    swa_slot_stride: gl.tensor
    swa_width: gl.tensor
    global_page_stride: gl.tensor
    global_slot_stride: gl.tensor
    global_width: gl.tensor
    stride_o_t: gl.tensor
    stride_o_h: gl.tensor
    softmax_scale: gl.tensor
    swa_capacity: gl.tensor
    global_capacity: gl.tensor
    num_heads: gl.tensor
    stride_rope: gl.tensor


@gluon.jit
def attn_split_stage(
    mb,
    task,
    ops,
    shp,
    SPLITS: gl.constexpr,
    HEAD_BLOCKS: gl.constexpr,
    HEAD_GROUPS: gl.constexpr,
    HAS_GLOBAL: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Program ``(task // (S HB), (task // HB) % S, task % HB)`` of
    ``gluon_dsv41_selected_attention_gfx950``; raises flag ``task``."""
    mb.stamp(STAGE, trace.START)
    gl.static_assert(gl.num_warps() == 4)
    mb.stamp(STAGE, trace.READY)
    selected_split_program(
        task // (SPLITS * HEAD_BLOCKS),
        (task // HEAD_BLOCKS) % SPLITS,
        SPLITS,
        task % HEAD_BLOCKS,
        HEAD_BLOCKS,
        ops.q,
        ops.swa_cache,
        ops.swa_slots,
        ops.swa_lens,
        ops.global_cache,
        ops.global_slots,
        ops.global_lens,
        ops.attn_sink,
        ops.out,
        ops.part_stats,
        ops.part_acc,
        ops.part_row_sum,
        ops.part_count,
        ops.part_active,
        shp.stride_q_t,
        shp.stride_q_h,
        shp.swa_page_stride,
        shp.swa_slot_stride,
        shp.swa_width,
        shp.global_page_stride,
        shp.global_slot_stride,
        shp.global_width,
        shp.stride_o_t,
        shp.stride_o_h,
        shp.softmax_scale,
        shp.swa_capacity,
        shp.global_capacity,
        shp.num_heads,
        ops.rope_positions,
        ops.rope_cos_sin,
        shp.stride_rope,
        HAS_GLOBAL,
        HEAD_GROUPS,
        BLOCK_H,
        TILE_K,
        D,
        ROPE,
        ".wt",
    )
    mb.stamp(STAGE, trace.COMPUTED)
    mb.raise_flag("attn_part", task)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _combine_program(
    mb,
    token,
    group,
    block,
    ops,
    shp,
    SPLITS: gl.constexpr,
    HEAD_BLOCKS: gl.constexpr,
    HEAD_GROUPS: gl.constexpr,
    DB: gl.constexpr,
):
    selected_reduce_program(
        token,
        group,
        block,
        ops.part_stats,
        ops.part_acc,
        ops.part_row_sum,
        ops.part_count,
        ops.part_active,
        ops.attn_sink,
        ops.out,
        shp.stride_o_t,
        shp.stride_o_h,
        shp.num_heads,
        SPLITS,
        HEAD_BLOCKS,
        ops.rope_positions,
        ops.rope_cos_sin,
        shp.stride_rope,
        BLOCK_H,
        HEAD_GROUPS,
        SPLITS_CAP,
        D,
        DB,
        ROPE,
        ".cv",
        ".wt",
    )


@gluon.jit
def attn_combine_stage(
    mb,
    task,
    ops,
    shp,
    SPLITS: gl.constexpr,
    HEAD_BLOCKS: gl.constexpr,
    HEAD_GROUPS: gl.constexpr,
    GROUPS16: gl.constexpr,
    LIVE16: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Group-major task ``task`` (``combine_tasks``): live group ``g <
    LIVE16`` is ``gluon_dsv41_selected_attention_reduce_gfx950``'s merge of
    row ``r`` for 64-dim block ``b`` at task ``(g R + r) 8 + b``, a padded
    group's 128-dim blocks follow, after the row's split flags. Flag
    ``task`` of ``attn_out`` is raised (``wo_a`` polls the live ones)."""
    mb.stamp(STAGE, trace.START)
    NW: gl.constexpr = gl.num_warps()
    R: gl.constexpr = schedule.rows(mb.plan)
    LIVE_TASKS: gl.constexpr = R * LIVE16 * LIVE_B
    COUNT: gl.constexpr = SPLITS * HEAD_BLOCKS
    live = task < LIVE_TASKS
    pad = gl.maximum(task - LIVE_TASKS, 0)
    token = gl.where(live, (task // LIVE_B) % R, (pad // PAD_B) % R)
    flags: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    mb.poll_flags(
        "attn_part", token * COUNT + gl.minimum(gl.arange(0, 64, flags), COUNT - 1)
    )
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    if LIVE16 < GROUPS16:
        if live:
            _combine_program(
                mb,
                token,
                task // (R * LIVE_B),
                task % LIVE_B,
                ops,
                shp,
                SPLITS,
                HEAD_BLOCKS,
                HEAD_GROUPS,
                LIVE_DB,
            )
        else:
            _combine_program(
                mb,
                token,
                LIVE16 + pad // (R * PAD_B),
                pad % PAD_B,
                ops,
                shp,
                SPLITS,
                HEAD_BLOCKS,
                HEAD_GROUPS,
                PAD_DB,
            )
    else:
        _combine_program(
            mb,
            token,
            task // (R * LIVE_B),
            task % LIVE_B,
            ops,
            shp,
            SPLITS,
            HEAD_BLOCKS,
            HEAD_GROUPS,
            LIVE_DB,
        )
    mb.stamp(STAGE, trace.COMPUTED)
    mb.raise_flag("attn_out", task)
    mb.stamp(STAGE, trace.END)


# ---------------------------------------------------------------------------
# Decode-shaped variant (``fused``, default off): ``attn_split`` alone.
#
# The regular grid gives a task four 16-head groups (``HEAD_GROUPS`` 4) and
# pads the rank's heads to 64, so at TP4 (16 real heads) a task runs one
# live group plus the zero-query row-sum pass, and ``attn_combine`` (its own
# CTAs, polling every split flag of the row) merges the live groups and
# writes the padded groups no stage reads. The variant
#
# * gives a task one live 16-head group (``HEAD_GROUPS`` 1, ``HEAD_BLOCKS``
#   = live groups): no padded-group work and no row-sum pass while a group's
#   query is nonzero, and the splits fill the grid over live groups
#   (``fused_grid``: ``min(16, tiles, 256 // (rows x live groups))``, at
#   least 2);
# * merges a row in the split task that arrives last (a tagged arrival
#   count a row, ``attn_count``): no polling stage, no CTAs held for it.
#   That task merges the row's live groups in 64-dim blocks
#   (``_fused_merge``: ``selected_reduce_program``'s merge order, split
#   order, sink once, with every load of a block issued at once) and
#   raises the ``attn_out`` flags ``wo_a`` polls (``(g R + r) 8 + b`` for the
#   64-dim blocks ``b`` of live group ``g``).
#
# Padded heads' outputs are not written (no stage reads them). The partial
# arithmetic is the regular program's for the same split boundaries, so
# where ``fused_grid`` keeps the regular split count the output equals the
# regular kernel's; the tests hold it to an FP64 reference at a stated
# tolerance instead (``test_deepseek_v41_attn_fused_gfx950.py``).
# ---------------------------------------------------------------------------
FUSED_REGIONS = REGIONS + (("attn_count", MAX_ROWS),)


def fused_grid(
    rows: int,
    heads: int,
    swa_width: int,
    global_width: int,
    live_heads: int | None = None,
):
    """``(head_groups, head_blocks, splits)`` of the fused variant: one
    16-head group a task over the live groups, splits filling 256 tasks."""
    live = live_groups(heads, live_heads)
    if live > MAX_HEAD_BLOCKS * 4 or rows > MAX_ROWS:
        raise ValueError(f"unsupported attention shape: {rows} rows, {heads} heads")
    tiles = -(-swa_width // _TILE_K) + -(-global_width // _TILE_K)
    splits = max(2, min(_MAX_SPLITS, tiles, _TARGET_CTAS // (rows * live)))
    return 1, live, splits


def fused_stages(
    bases: dict[str, int],
    rows: int,
    heads: int,
    swa_width: int,
    global_width: int,
    live_heads: int | None = None,
) -> tuple[Stage, ...]:
    """The fused variant's one stage, ``attn_split`` (it polls nothing)."""
    _, head_blocks, splits = fused_grid(
        rows, heads, swa_width, global_width, live_heads
    )
    (first,) = placement(bases, ("attn_split",))
    return (
        Stage(
            "attn_split",
            rows * splits * head_blocks,
            first,
            writes=("attn_part", "attn_out", "attn_count"),
        ),
    )


@gluon.jit
def _arrive(mb, token):
    """Count this task's arrival in row ``token``'s ``attn_count`` pair
    ``(tag << 32) | count`` (a stale tag restarts at 1) and return the
    count including it. One compare-and-swap loop a task (scalar atomics
    run on one lane; the result is the CTA's)."""
    ptr = mb.scratch + mb._base("attn_count") + token
    tag = mb.tag.to(gl.int64)
    first = (tag << 32) | 1
    cur = gl.atomic_add(ptr, first * 0, sem="acquire", scope="gpu")
    same = ((cur >> 32) == tag).to(gl.int64)
    new = same * (cur + 1) + (1 - same) * first
    prev = gl.atomic_cas(ptr, cur, new, sem="acq_rel", scope="gpu")
    while prev != cur:
        cur = prev
        same = ((cur >> 32) == tag).to(gl.int64)
        new = same * (cur + 1) + (1 - same) * first
        prev = gl.atomic_cas(ptr, cur, new, sem="acq_rel", scope="gpu")
    return (new & 0xFFFFFFFF).to(gl.int32)


# The fused merge's dim block: the live groups' (LIVE_DB, the regular
# reduce's DIM_BLOCK: eight blocks a 16-head group). The merge issues every
# split's loads of a block at once, so its registers grow with the block's
# width times the splits: a block wider than the regular reduce's spills at
# the most splits (10: up to 25 rows with a global segment), which
# test_deepseek_v41_attn_compile.py's test_fused_attn_*_compiles refuse.
FUSED_DB = LIVE_DB


@gluon.jit
def _fused_merge(
    token,
    group,
    dim_block,
    ops,
    shp,
    SPLITS: gl.constexpr,
    HEAD_BLOCKS: gl.constexpr,
    DB: gl.constexpr,
):
    """``selected_reduce_program``'s merge of row ``token``, 16-head group
    ``group`` (``HEAD_GROUPS`` 1), dims ``[dim_block DB, (dim_block + 1)
    DB)``, in its order (frame over every split and the sink, splits summed
    four at a time in split order, sink once), so the same bits; branch-free:
    the live and zero-query states are both loaded and selected, so every
    load of the block issues at once instead of behind the ``part_active``
    load (the regular program's ``if active``)."""
    CHUNK: gl.constexpr = 4
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 1, 4], [1, 64 // (DB // 4), DB // 4], [1, 4, 1], [2, 1, 0]
    )
    stat_layout: gl.constexpr = gl.SliceLayout(2, layout)
    out_layout: gl.constexpr = gl.SliceLayout(0, layout)
    num_heads = shp.num_heads
    dim_base = dim_block * DB
    heads = group * BLOCK_H + gl.arange(
        0, BLOCK_H, layout=gl.SliceLayout(0, stat_layout)
    )
    valid_head = heads < num_heads
    active_bits = gl.load(
        ops.part_active + token * HEAD_BLOCKS + group, cache_modifier=".cv"
    )
    active = (active_bits & 1) != 0
    sink = gl.load(ops.attn_sink + heads, mask=valid_head, other=0.0).to(gl.float32)
    splits = gl.arange(0, SPLITS_CAP, layout=gl.SliceLayout(1, stat_layout))
    rows_all = token * SPLITS + splits
    mask_all = (splits < SPLITS)[:, None] & valid_head[None, :]
    stats_all = (
        ops.part_stats
        + (rows_all[:, None].to(tl.int64) * num_heads + heads[None, :]) * 2
    )
    live_max = gl.load(
        stats_all, mask=mask_all, other=-float("inf"), cache_modifier=".cv"
    )
    count_all = gl.load(
        ops.part_count + rows_all[:, None] + heads[None, :] * 0,
        mask=mask_all,
        other=0,
        cache_modifier=".cv",
    )
    split_max = gl.where(active, live_max, gl.where(count_all > 0, 0.0, -float("inf")))
    frame = gl.maximum(gl.max(split_max, axis=0), sink)
    frame = gl.where(frame > -float("inf"), frame, 0.0)
    total = gl.exp(sink - frame)
    merged = gl.zeros([BLOCK_H, DB], dtype=gl.float32, layout=out_layout)
    out_heads = group * BLOCK_H + gl.arange(
        0, BLOCK_H, layout=gl.SliceLayout(1, out_layout)
    )
    dims = dim_base + gl.arange(0, DB, layout=gl.SliceLayout(0, out_layout))
    chunk = gl.arange(0, CHUNK, layout=gl.SliceLayout(1, stat_layout))
    chunk_dims = dim_base + gl.arange(
        0, DB, layout=gl.SliceLayout(0, gl.SliceLayout(1, layout))
    )
    for start in gl.static_range(0, SPLITS_CAP, CHUNK):
        if start < SPLITS:
            split = start + chunk
            valid = (split < SPLITS)[:, None] & valid_head[None, :]
            rows = token * SPLITS + split
            stats = (
                ops.part_stats
                + (rows[:, None].to(tl.int64) * num_heads + heads[None, :]) * 2
            )
            s_max = gl.load(
                stats, mask=valid, other=-float("inf"), cache_modifier=".cv"
            )
            s_sum = gl.load(stats + 1, mask=valid, other=0.0, cache_modifier=".cv")
            count = gl.load(
                ops.part_count + rows[:, None] + heads[None, :] * 0,
                mask=valid,
                other=0,
                cache_modifier=".cv",
            )
            chunk_max = gl.where(active, s_max, gl.where(count > 0, 0.0, -float("inf")))
            chunk_sum = gl.where(active, s_sum, count.to(gl.float32))
            acc = gl.load(
                ops.part_acc
                + (rows[:, None, None].to(tl.int64) * num_heads + heads[None, :, None])
                * D
                + chunk_dims[None, None, :],
                mask=valid[:, :, None],
                other=0.0,
                cache_modifier=".cv",
            )
            row_sum = gl.load(
                ops.part_row_sum
                + rows[:, None, None].to(tl.int64) * D
                + chunk_dims[None, None, :]
                + heads[None, :, None] * 0,
                mask=valid[:, :, None],
                other=0.0,
                cache_modifier=".cv",
            )
            weight = gl.exp(chunk_max - frame[None, :])
            total += gl.sum(chunk_sum * weight, axis=0)
            values = gl.where(active, acc, row_sum)
            merged += gl.sum(values * weight[:, :, None], axis=0)
    scale = gl.convert_layout(
        gl.where(total > 0.0, 1.0 / total, 0.0), gl.SliceLayout(1, out_layout)
    )
    result = (merged * scale[:, None]).to(gl.bfloat16)
    if dim_block * DB + DB > D - ROPE:
        rope_row = (
            ops.rope_cos_sin
            + gl.maximum(gl.load(ops.rope_positions + token), 0).to(tl.int64)
            * shp.stride_rope
        )
        result = _inverse_rope(result, dims, out_heads, rope_row, dim_base, ROPE)
    gl.store(
        ops.out
        + token.to(tl.int64) * shp.stride_o_t
        + out_heads[:, None].to(tl.int64) * shp.stride_o_h
        + dims[None, :],
        result,
        mask=(out_heads < num_heads)[:, None],
        cache_modifier=".wt",
    )


@gluon.jit
def attn_split_fused_stage(
    mb,
    task,
    ops,
    shp,
    SPLITS: gl.constexpr,
    HEAD_BLOCKS: gl.constexpr,
    HAS_GLOBAL: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Program ``(task // (S HB), (task // HB) % S, task % HB)`` of the
    selected attention with one 16-head group a task (``fused_grid``); the
    row's last task to arrive merges the row and raises its ``attn_out``
    flags."""
    mb.stamp(STAGE, trace.START)
    gl.static_assert(gl.num_warps() == 4)
    gl.static_assert(SPLITS > 1, "the fused merge needs split partials")
    R: gl.constexpr = schedule.rows(mb.plan)
    mb.stamp(STAGE, trace.READY)
    token = task // (SPLITS * HEAD_BLOCKS)
    selected_split_program(
        token,
        (task // HEAD_BLOCKS) % SPLITS,
        SPLITS,
        task % HEAD_BLOCKS,
        HEAD_BLOCKS,
        ops.q,
        ops.swa_cache,
        ops.swa_slots,
        ops.swa_lens,
        ops.global_cache,
        ops.global_slots,
        ops.global_lens,
        ops.attn_sink,
        ops.out,
        ops.part_stats,
        ops.part_acc,
        ops.part_row_sum,
        ops.part_count,
        ops.part_active,
        shp.stride_q_t,
        shp.stride_q_h,
        shp.swa_page_stride,
        shp.swa_slot_stride,
        shp.swa_width,
        shp.global_page_stride,
        shp.global_slot_stride,
        shp.global_width,
        shp.stride_o_t,
        shp.stride_o_h,
        shp.softmax_scale,
        shp.swa_capacity,
        shp.global_capacity,
        shp.num_heads,
        ops.rope_positions,
        ops.rope_cos_sin,
        shp.stride_rope,
        HAS_GLOBAL,
        1,
        BLOCK_H,
        TILE_K,
        D,
        ROPE,
        ".wt",
    )
    mb.stamp(STAGE, trace.COMPUTED)
    # The partials land (write-through) before the arrival counts.
    _extern.release_wait_vmem()
    gl.barrier()
    arrived = _arrive(mb, token)
    if arrived == SPLITS * HEAD_BLOCKS:
        gl.barrier()
        for g in gl.static_range(HEAD_BLOCKS):
            for b in gl.static_range(D // FUSED_DB):
                _fused_merge(token, g, b, ops, shp, SPLITS, HEAD_BLOCKS, FUSED_DB)
        _extern.release_wait_vmem()
        gl.barrier()
        NW: gl.constexpr = gl.num_warps()
        lanes = gl.arange(0, 64 * NW, gl.BlockedLayout([1], [64], [NW], [0]))
        flag = ((lanes // LIVE_B) * R + token) * LIVE_B + lanes % LIVE_B
        mb.put(
            "attn_out",
            flag,
            gl.full(lanes.shape, 1, gl.int32, lanes.type.layout),
            lanes < HEAD_BLOCKS * LIVE_B,
        )
    mb.stamp(STAGE, trace.END)


__all__ = [
    "AttnOperands",
    "AttnShape",
    "FUSED_REGIONS",
    "LIVE_BLOCKS",
    "PAD_BLOCKS",
    "MAX_GROUPS16",
    "MAX_HEAD_BLOCKS",
    "NUM_WARPS",
    "REGIONS",
    "attn_combine_stage",
    "attn_split_fused_stage",
    "attn_split_stage",
    "combine_tasks",
    "fused_grid",
    "fused_stages",
    "grid",
    "live_groups",
    "stages",
]
