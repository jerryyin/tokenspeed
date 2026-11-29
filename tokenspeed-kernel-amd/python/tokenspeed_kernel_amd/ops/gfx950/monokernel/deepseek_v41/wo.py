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


"""K2's ``wo_a`` and ``wo_b`` stages: the attention output projection of a
rank.

``wo_a`` (``grouped_bf16_projection_quantize_fp8`` on the gfx950 decode path:
``gluon_mm_a16w16_medium_gfx950`` with ``GROUPS`` and ``QUANT_OUT``, launched
by ``launch_gluon_grouped_mm_a16w16_decode_gfx950``) projects each of the
rank's ``o_groups / tp`` groups of 8 heads (K 4096 BF16) to 1024 BF16
columns and stores the group-32 E4M3 codes and UE8M0 scales of the BF16
result, wo_b's input. Two stages run it, equal bit for bit:

* ``wo_a``, ``groups x tiles x splits`` tasks of a ``front.gemv_tile``
  tile: the regular kernel's chain, ``acc = mfma(a, b, acc)`` from zero over
  the split's K range one ``BLOCK_K`` tile at a time (the same
  ``cdna4.mfma`` call on the same tile depth, BF16 16x16x32 instructions),
  with the regular configuration's ``BLOCK_K`` and split count at the
  launch's row count (``wo_a_config``: 256 / 4 splits up to 16 rows, 512 / 4
  at 32, 512 / 2 at 48); the FP32 partial is written through and flag ``t``
  of ``wo_a_part`` raised.
* ``wo_a_quant``, one task a row: polls every ``wo_a`` flag, sums the row's
  partials in split order from split 0 (as the regular kernel's last split
  does), rounds to BF16 and quantizes each 32 columns as its ``QUANT_OUT``
  epilogue does; codes and scales are written through (``.wt``) and flag
  ``row`` of ``wo_a_row`` raised.

In the chained K2 launch (``k2.attn_wo_kernel``) a ``wo_a`` task first
polls the ``attn_out`` flags of every row's dim blocks of its 16-head group
(``attn_combine``'s output, written through), and a ``wo_b`` task polls
every row's ``wo_a_row`` flag after issuing its weights. Launched alone
(``ATTN_PER_ROW`` 0, ``POLL_ROWS`` false) the host supplies those inputs.

TokenSpeed's regular gfx950 decode runs ``wo_b`` (``DeepseekV41Attention``,
``models/deepseek_v41.py``) as ``gluon_mm_mxfp8_decode_gfx950``
(``gemm/mxfp8/decode.py``) on wo_a's group-32 E4M3 codes and UE8M0 scales
(``grouped_bf16_projection_quantize_fp8``): the rank's K share (``o_groups
/ tp x 1024``, 2048 at TP4) of the 5120 x K weight -> BF16 ``[R, 5120]``,
which the attention all-reduce then sums over the ranks.

Two stages run it, equal to that kernel bit for bit:

* ``wo_b``, ``tiles x splits`` tasks of a ``front.gemv_tile(rows)`` tile:
  the regular kernel's K order (``front._gemv_chain``: per 32-wide group
  one BF16 16x16x32 MFMA on the exactly upcast E4M3 values, then ``acc +=
  partial * (row scale * column scale)`` in group order from zero over the
  split's K range) with the regular kernel's split count at the launch's
  row count (``wo_b_splits``: 1 up to 32 rows, 2 at 48 at TP4). Unsplit,
  the task rounds to BF16 and stores the output; split, it stores its FP32
  partial (written through) and raises flag ``t`` of ``wo_b_part``.
* ``wo_b_sum`` (split launches only), ``SUM_BLOCKS`` (5) tasks a row,
  one per 1024-column block (``rows x 5``, 240 at 48 rows, on every CTA
  rather than one CTA a row): polls only the ``wo_b`` flags of its block's
  column tiles (every split), issues every split's partial load, then
  sums them in split order from split 0 (as the regular kernel's last
  split does) and rounds to BF16.

The weights are issued before anything is polled (``front.gemv_weights``),
as K1's front does.

The attention all-reduce (``WORLD`` > 1, chained K2 only): the producer of
a BF16 partial (a ``wo_b`` task unsplit, a ``wo_b_sum`` task split)
also puts it, as BF16 pairs in 32-bit words, to the same offset of every
rank's copy of the peer region ``attn_red`` (``[source rank][5120 / 2]``
words a row, write-through over the links) and raises flag ``RANK x 512 +
producer`` of every rank's ``attn_red_flag`` (a ``wo_b_sum`` task's
producer slot is ``block x 64 + row``, ``_sum_block_slot``). With ``wo_b``
unsplit (``packed_puts``: up to 32 rows at TP4) the puts are tagged pairs
instead (``Mailbox.store_pairs_peer``: each word in the low half of a pair
whose high half is the launch tag, vector stores, ``attn_red`` twice the
size): the producer neither drains its remote stores nor raises a flag, and
the consumer polls the pairs of its columns (``_poll_red_pairs``).
``attn_reduce``, 160 tasks of 32 columns, polls the flags (or pairs) of its
columns' producers on every rank, then sums the ranks' partials in FP32 in
the regular Iris all-reduce's order (``README.md``, In-kernel all-reduce) and rounds once to BF16:

* one-shot (``iris_pull_oneshot``, below the producer two-shot size):
  ``acc = x_RANK``, then ``acc += x_p`` for ``p = 0 .. W-1`` skipping
  ``RANK``;
* two-shot (``iris_pull_twoshot``, ``attn_reduce_two_shot``): ``gl.sum``
  over the ranks of a ``[W, words]`` tile in the two-shot's own reduce
  layout (``BlockedLayout([W, 1], [1, 64], [1, NW], [0, 1])``), the same
  in-thread reduction.

The sum is written through to ``reduced`` (BF16 ``[R, 5120]``) and flag
``task`` of ``attn_sum`` raised. With the FFN seam in the launch the reduce
is folded into its ``slice`` (``attn_reduce_tile``). Launch with ``num_warps=NUM_WARPS`` and
``_extern.extern_compile_options()``.

Technique (FP8 GEMV with the rows in the MFMA tile, split partials reduced
by their consumer): ATOM ``atom/models/deepseek_v41/mono/kernels/
attn_post.py`` at 380aeb8a094e6506ae08d31f6e0189af302420c5 (MIT), as the
design table cites it; no code of it is used, the arithmetic is TokenSpeed's
own regular kernel's.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import _choose_config
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import attn, front
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (
    HEAD_DIM,
    HIDDEN,
    MAX_ROWS,
    O_GROUPS,
    O_RANK,
    Q_HEADS,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

NUM_WARPS = front.NUM_WARPS
MAX_SPLITS = 2
N = gl.constexpr(HIDDEN)
GROUP = front.GROUP
SUM_BLOCK = gl.constexpr(1024)  # columns a wo_b_sum step covers
SUM_BLOCKS = HIDDEN // 1024  # wo_b_sum tasks a row (one a column block)
# wo_b_sum producer slots ``block x 64 + row`` fit a source rank's slots.
assert MAX_ROWS <= 64 and (SUM_BLOCKS - 1) * 64 + MAX_ROWS <= 512
WOA_N = O_RANK  # wo_a's output columns a group (o_lora_rank, 1024)
WOA_K = Q_HEADS // O_GROUPS * HEAD_DIM  # wo_a's K a group (8 heads x 512)
WN = gl.constexpr(WOA_N)  # the same, for the stages
WK = gl.constexpr(WOA_K)
WOA_MAX_GROUPS = 4  # TP2
WOA_MAX_SPLITS = 4
RED_TASKS = 160  # attn_reduce tasks: 32 columns each
RED_COLS = gl.constexpr(HIDDEN // RED_TASKS)
RED_WORDS = HIDDEN // 2  # BF16 pairs of a rank's row
RW = gl.constexpr(RED_WORDS)
PRODUCERS = 512  # flag slots a source rank (wo_b tasks or rows)
PROD = gl.constexpr(PRODUCERS)
MAX_WORLD = 8
# The producer path's two-shot thresholds (ops/communication/iris.py
# _PRODUCER_TWO_SHOT_MIN_BYTES); test_deepseek_v41_k2_gfx950.py checks
# attn_reduce_two_shot against _use_two_stage_producer_direct.
_TWO_SHOT_MIN_BYTES = {4: 160 << 10, 8: 96 << 10}
_PACKED_WORD_BYTES = 8
# One flag a split task (the most tasks: 16-column tiles).
REGIONS = (
    ("wo_b_part", HIDDEN // 16 * MAX_SPLITS),
    ("wo_a_part", WOA_MAX_GROUPS * WOA_N // 16 * WOA_MAX_SPLITS),
    ("wo_a_row", MAX_ROWS),  # one flag a row: wo_a_quant -> wo_b
    ("attn_sum", RED_TASKS),  # one flag an attn_reduce task
)


def peer_regions(world: int, packed: bool = False) -> tuple[tuple[str, int], ...]:
    """The all-reduce's peer regions at ``world`` ranks (per row; the plan
    keeps two copies). ``packed`` (``wo_b`` unsplit, ``packed_puts``):
    ``attn_red`` holds one tagged pair a 32-bit word instead of two words a
    pair, and its flags go unused."""
    return (
        ("attn_red", world * RED_WORDS // (1 if packed else 2)),
        ("attn_red_flag", world * PRODUCERS),
    )


def packed_puts(rows: int, k: int) -> bool:
    """Whether the attention all-reduce's puts are tagged pairs: when
    ``wo_b`` is unsplit (its tasks put their own tiles). The split launch
    (48 rows at TP4) keeps words under ``wo_b_sum``'s flags: there a
    consumer would poll a pair for each of 48 rows' words."""
    return wo_b_splits(rows, k) == 1


PEERS = ("attn_red", "attn_red_flag")
FLAGS = ("attn_red_flag",)


def attn_reduce_two_shot(rows: int, world: int) -> bool:
    """Whether the model's producer all-reduce of ``rows`` x 5120 BF16 takes
    Iris's two-shot at ``world`` ranks (``_use_two_stage_producer_direct``):
    at least the threshold bytes, in whole 8-byte words a rank."""
    numel = rows * HIDDEN
    min_bytes = _TWO_SHOT_MIN_BYTES.get(world)
    return (
        min_bytes is not None
        and numel * 2 >= min_bytes
        and numel % (world * (_PACKED_WORD_BYTES // 2)) == 0
    )


def reduce_stage_def(base: int, rows: int, k: int) -> Stage:
    """``attn_reduce`` from CTA ``base``, after the producers of
    ``stages(chained=True, world > 1)``."""
    (first,) = placement({"attn_reduce": base}, ("attn_reduce",))
    return Stage(
        "attn_reduce",
        RED_TASKS,
        first,
        reads=("attn_red", "attn_red_flag"),
        writes=("attn_sum",),
    )


assert HIDDEN % 1024 == 0


def wo_b_splits(rows: int, k: int) -> int:
    """K splits of the regular ``wo_b`` decode GEMM at ``rows`` rows and K
    ``k`` (``_choose_config``), checked to be whole 32-wide groups of whole
    GEMV chunks."""
    config = _choose_config(rows, HIDDEN, k)
    block_k, splits = config[2], config[6]
    tiles = -(-k // block_k)
    if (
        tiles % splits
        or (k // splits) % (32 * int(front.GEMV_CHUNK))
        or splits > MAX_SPLITS
    ):
        raise ValueError(f"unsupported wo_b split {splits} at {rows} rows, K {k}")
    return splits


def wo_a_config(rows: int, groups: int) -> tuple[int, int]:
    """``(BLOCK_K, splits)`` of the regular grouped decode GEMM of ``wo_a``
    at ``rows`` rows (``_choose_grouped_decode_config``)."""
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.mm import (
        _choose_grouped_decode_config,
    )

    config = _choose_grouped_decode_config(rows, groups, WOA_N, WOA_K)
    if config is None:
        raise ValueError(f"no regular wo_a config at {rows} rows")
    block_k, splits = config[2], config[6]
    if WOA_K % (splits * block_k) or splits < 2 or splits > WOA_MAX_SPLITS:
        raise ValueError(f"unsupported wo_a split {splits} x {block_k} at {rows}")
    return block_k, splits


def wo_a_tasks(rows: int, groups: int) -> int:
    return groups * WOA_N // front.gemv_tile(rows)[1] * wo_a_config(rows, groups)[1]


def wo_a_plan_stages(
    bases: dict[str, int], rows: int, groups: int, chained: bool = False
) -> tuple[Stage, ...]:
    """``wo_a`` and ``wo_a_quant`` at ``bases``; ``chained``: ``wo_a`` polls
    ``attn_combine``'s ``attn_out`` flags."""
    first, first_q = placement(bases, ("wo_a", "wo_a_quant"))
    return (
        Stage(
            "wo_a",
            wo_a_tasks(rows, groups),
            first,
            reads=("attn_out",) if chained else (),
            writes=("wo_a_part",),
        ),
        Stage(
            "wo_a_quant",
            rows,
            first_q,
            reads=("wo_a_part",),
            writes=("wo_a_row",),
        ),
    )


def wo_b_tasks(rows: int, k: int) -> int:
    return HIDDEN // front.gemv_tile(rows)[1] * wo_b_splits(rows, k)


def stages(
    bases: dict[str, int], rows: int, k: int, chained: bool = False, world: int = 1
) -> tuple[Stage, ...]:
    """``wo_b`` (and ``wo_b_sum`` when the regular GEMM splits K) at
    ``bases``; ``chained``: ``wo_b`` polls ``wo_a_quant``'s row flags;
    ``world`` > 1: the partial's producer puts it to every rank."""
    splits = wo_b_splits(rows, k)
    reads = ("wo_a_row",) if chained else ()
    push = PEERS if world > 1 else ()
    if splits == 1:
        (first,) = placement({"wo_b": bases["wo_b"]}, ("wo_b",))
        return (Stage("wo_b", wo_b_tasks(rows, k), first, reads=reads, writes=push),)
    first, first_sum = placement(bases, ("wo_b", "wo_b_sum"))
    return (
        Stage("wo_b", wo_b_tasks(rows, k), first, reads=reads, writes=("wo_b_part",)),
        Stage(
            "wo_b_sum",
            rows * SUM_BLOCKS,
            first_sum,
            reads=("wo_b_part",),
            writes=push,
        ),
    )


@aggregate
class WoOperands:
    """``wo_b``'s tensors (contiguous, row-major, ``R`` rows)."""

    codes: gl.tensor  # E4M3 [R, K]: wo_a's quantized output
    scales: gl.tensor  # UE8M0 [R, K / 32]
    w: gl.tensor  # E4M3 [5120, K]: the rank's wo_b columns
    w_scales: gl.tensor  # UE8M0 [5120, K / 32]
    partial: gl.tensor  # FP32 [splits, R, 5120] (launch scratch)
    out: gl.tensor  # BF16 [R, 5120]


@aggregate
class WoaOperands:
    """``wo_a``'s tensors (``R`` rows)."""

    x: gl.tensor  # BF16 [R, groups, 4096], row stride X_ROW, unit inner
    w: gl.tensor  # BF16 [groups, 1024, 4096] contiguous
    partial: gl.tensor  # FP32 [splits, R, groups x 1024] (launch scratch)
    codes: gl.tensor  # E4M3 [R, groups x 1024]: wo_b's input
    scales: gl.tensor  # UE8M0 [R, groups x 1024 / 32]


@gluon.jit
def wo_a_stage(
    mb,
    task,
    ops,
    GROUPS: gl.constexpr,
    X_ROW: gl.constexpr,
    BLOCK_K: gl.constexpr,
    SPLITS: gl.constexpr,
    ATTN_PER_ROW: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Split ``s`` of column tile ``tile`` of group ``g`` (``task = (s x
    GROUPS + g) x tiles + tile``) of ``wo_a`` for every row. With
    ``ATTN_PER_ROW`` > 0 (``attn_combine`` in the launch) the task first
    polls the ``attn_out`` flags of every row's 64-dim blocks of 16-head
    group ``g // 2`` (its 8 heads; ``attn.combine_tasks``' live tasks)."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RT: gl.constexpr = front._rt(R)
    CT: gl.constexpr = front._ct(R)
    TILES: gl.constexpr = WN // CT
    SPLIT_K: gl.constexpr = WK // SPLITS
    mfma: gl.constexpr = front._gemv_layouts(R)
    dot_a: gl.constexpr = gl.DotOperandLayout(0, mfma, 8)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mfma, 8)
    mb.stamp(STAGE, trace.READY)
    tile = task % TILES
    g = (task // TILES) % GROUPS
    split = task // (TILES * GROUPS)
    # Up to 32 rows (every step the runtime serves) the task's weights are
    # issued before it polls its activations; at 48 rows, where holding
    # every chunk's weights in registers was slower, each chunk loads with
    # its activations.
    EARLY: gl.constexpr = R <= 32
    kb = gl.arange(0, BLOCK_K, gl.SliceLayout(1, dot_b))
    nb = tile * CT + gl.arange(0, CT, gl.SliceLayout(0, dot_b))
    b_off = (g * WN + nb[None, :]) * WK + kb[:, None]
    w = ()
    if EARLY:
        for c in gl.static_range(SPLIT_K // BLOCK_K):
            w += (
                gl.amd.cdna4.buffer_load(ops.w, b_off + split * SPLIT_K + c * BLOCK_K),
            )
    if ATTN_PER_ROW > 0:
        # attn_combine's group-major live tasks: 16-head group g // 2, row r,
        # 64-dim block b is flag (g // 2 R + r) 8 + b.
        LANES: gl.constexpr = 512 if R * attn.LIVE_B <= 512 else 1024
        gl.static_assert(R * attn.LIVE_B <= LANES, "attn_out poll covers 1024 flags")
        NW: gl.constexpr = gl.num_warps()
        lanes = gl.arange(0, LANES, gl.BlockedLayout([1], [64], [NW], [0]))
        idx = gl.minimum(lanes, R * attn.LIVE_B - 1)
        mb.poll_flags("attn_out", (g // 2) * (R * attn.LIVE_B) + idx)
        gl.barrier()
    ra = gl.arange(0, RT, gl.SliceLayout(1, dot_a))
    ka = gl.arange(0, BLOCK_K, gl.SliceLayout(0, dot_a))
    a_off = gl.minimum(ra, R - 1)[:, None] * X_ROW + g * WK + ka[None, :]
    acc = gl.zeros([RT, CT], gl.float32, mfma)
    for c in gl.static_range(SPLIT_K // BLOCK_K):
        k0 = split * SPLIT_K + c * BLOCK_K
        a = gl.amd.cdna4.buffer_load(ops.x, a_off + k0, cache=".cv")
        if EARLY:
            acc = gl.amd.cdna4.mfma(a, w[c], acc)
        else:
            b = gl.amd.cdna4.buffer_load(ops.w, b_off + k0)
            acc = gl.amd.cdna4.mfma(a, b, acc)
    mb.stamp(STAGE, trace.COMPUTED)
    rows = gl.arange(0, RT, gl.SliceLayout(1, mfma))
    cols = g * WN + tile * CT + gl.arange(0, CT, gl.SliceLayout(0, mfma))
    gl.amd.cdna4.buffer_store(
        acc,
        ops.partial,
        (split * R + rows[:, None]) * (GROUPS * WN) + cols[None, :],
        mask=(rows < R)[:, None] & (cols >= 0)[None, :],
        cache=".wt",
    )
    mb.raise_flag("wo_a_part", task)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def wo_a_quant_stage(
    mb, row, ops, GROUPS: gl.constexpr, SPLITS: gl.constexpr, STAGE: gl.constexpr
):
    """Row ``row``'s codes and scales: the split partials summed in split
    order from split 0, rounded to BF16, then each 32 columns quantized as
    the regular ``QUANT_OUT`` epilogue does."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    COLS: gl.constexpr = GROUPS * WN
    TASKS: gl.constexpr = COLS // front._ct(R) * SPLITS
    flags: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    mb.poll_flags("wo_a_part", gl.minimum(gl.arange(0, 1024, flags), TASKS - 1))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    layout: gl.constexpr = gl.BlockedLayout([8], [64], [NW], [0])
    for b in gl.static_range(COLS // 2048):
        col = b * 2048 + gl.arange(0, 2048, layout)
        acc = gl.amd.cdna4.buffer_load(ops.partial, row * COLS + col, cache=".cv")
        for s in gl.static_range(1, SPLITS):
            acc += gl.amd.cdna4.buffer_load(
                ops.partial, (s * R + row) * COLS + col, cache=".cv"
            )
        values = gl.reshape(acc.to(gl.bfloat16).to(gl.float32), [64, 32])
        amax = gl.maximum(gl.max(gl.abs(values), 1), 1.0e-4)
        bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
        exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
        inverse = 1.0 / (exponent << 23).to(gl.float32, bitcast=True)
        codes = gl.reshape((values * inverse[:, None]).to(gl.float8e4nv), [2048])
        codes = gl.convert_layout(codes, layout)
        gl.amd.cdna4.buffer_store(codes, ops.codes, row * COLS + col, cache=".wt")
        grp = gl.arange(0, 64, gl.SliceLayout(1, values.type.layout))
        gl.amd.cdna4.buffer_store(
            exponent.to(gl.uint8),
            ops.scales,
            row * (COLS // 32) + b * 64 + grp,
            cache=".wt",
        )
    mb.stamp(STAGE, trace.COMPUTED)
    mb.raise_flag("wo_a_row", row)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def wo_a_stages(
    mb,
    ops,
    PLAN: gl.constexpr,
    GROUPS: gl.constexpr,
    X_ROW: gl.constexpr,
    BLOCK_K: gl.constexpr,
    SPLITS: gl.constexpr,
    ATTN_PER_ROW: gl.constexpr,
):
    """The ``wo_a`` rounds, then the row quantization (``ATTN_PER_ROW``:
    ``wo_a_stage``)."""
    G: gl.constexpr = schedule.grid(PLAN)
    first, rounds = schedule.stage_rounds(PLAN, "wo_a")
    for i in range(rounds):
        wo_a_stage(
            mb,
            first + i * G,
            ops,
            GROUPS,
            X_ROW,
            BLOCK_K,
            SPLITS,
            ATTN_PER_ROW,
            "wo_a",
        )
    task, active = schedule.stage_task(PLAN, "wo_a_quant")
    if active:
        wo_a_quant_stage(mb, task, ops, GROUPS, SPLITS, "wo_a_quant")


@gluon.jit
def wo_b_weights(task, ops, K: gl.constexpr, SPLITS: gl.constexpr, R: gl.constexpr):
    """Issue the weight loads of ``wo_b`` task ``task``."""
    GROUPS: gl.constexpr = K // GROUP // SPLITS
    TILES: gl.constexpr = N // front._ct(R)
    split = task // TILES
    cols = front._gemv_cols(task, N, R)
    return front.gemv_weights(ops.w, ops.w_scales, cols, split * GROUPS, GROUPS, K, R)


@gluon.jit
def _pair_words(lo, hi):
    """32-bit words of BF16 pairs: ``lo`` the low half, ``hi`` the high."""
    lo = lo.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF
    hi = hi.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) << 16
    return lo | hi


@gluon.jit
def _pack_pairs_2d(values, ROWS: gl.constexpr, COLS: gl.constexpr):
    """Words of the BF16-rounded column pairs ``(2 i, 2 i + 1)`` of FP32
    ``[ROWS, COLS]`` ``values`` (a blocked layout of whole pairs)."""
    lo, hi = gl.split(gl.reshape(values, [ROWS, COLS // 2, 2]))
    return _pair_words(lo, hi)


@gluon.jit
def _pack_pairs_1d(values, COLS: gl.constexpr):
    """``_pack_pairs_2d`` of one row."""
    lo, hi = gl.split(gl.reshape(values, [COLS // 2, 2]))
    return _pair_words(lo, hi)


@gluon.jit
def _push_tile(mb, acc, task, RANK: gl.constexpr, WORLD: gl.constexpr, R: gl.constexpr):
    """Put ``wo_b`` task ``task``'s BF16 tile (unsplit: the final partial)
    to every rank's ``attn_red`` as tagged pairs (``_poll_red_pairs``)."""
    NW: gl.constexpr = gl.num_warps()
    RT: gl.constexpr = front._rt(R)
    CT: gl.constexpr = front._ct(R)
    TILES: gl.constexpr = N // CT
    whole: gl.constexpr = gl.BlockedLayout([1, 16], [16, 4], [1, NW], [1, 0])
    words = _pack_pairs_2d(gl.convert_layout(acc, whole), RT, CT)
    wl: gl.constexpr = words.type.layout
    r = gl.arange(0, RT, gl.SliceLayout(1, wl))
    w = (task % TILES) * (CT // 2) + gl.arange(0, CT // 2, gl.SliceLayout(0, wl))
    mask = (r < R)[:, None] & (w >= 0)[None, :]
    # Tagged pairs (pair index = word index of the unpacked layout, rows
    # ``row_offset`` pairs apart): no drain, no flag.
    index = mb.row_offset(r)[:, None] + RANK * RW + w[None, :]
    for p in gl.static_range(WORLD):
        mb.store_pairs_peer("attn_red", p, index, words, mask=mask)


@gluon.jit
def wo_b_stage(
    mb,
    task,
    ops,
    weights,
    K: gl.constexpr,
    SPLITS: gl.constexpr,
    POLL_ROWS: gl.constexpr,
    RANK: gl.constexpr,
    WORLD: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Split ``task // tiles`` of column tile ``task % tiles`` of ``wo_b``
    for every row, on the ``weights`` ``wo_b_weights(task)`` issued; with
    ``POLL_ROWS`` after every row's ``wo_a_row`` flag."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    GROUPS: gl.constexpr = K // GROUP // SPLITS
    TILES: gl.constexpr = N // front._ct(R)
    if POLL_ROWS:
        NW: gl.constexpr = gl.num_warps()
        lanes = gl.arange(0, 64, gl.BlockedLayout([1], [64], [NW], [0]))
        mb.poll_flags("wo_a_row", gl.minimum(lanes, R - 1))
        gl.barrier()
    mb.stamp(STAGE, trace.READY)
    split = task // TILES
    mfma: gl.constexpr = front._gemv_layouts(R)
    cols = front._gemv_cols(task, N, R)
    acc = front._gemv_chain(
        ops.codes, ops.scales, weights, split * GROUPS, GROUPS, K, R
    )
    mb.stamp(STAGE, trace.COMPUTED)
    rows = gl.arange(0, front._rt(R), gl.SliceLayout(1, mfma))
    mask = (rows < R)[:, None] & (cols < N)[None, :]
    if SPLITS == 1:
        gl.amd.cdna4.buffer_store(
            acc.to(gl.bfloat16), ops.out, rows[:, None] * N + cols[None, :], mask=mask
        )
        if WORLD > 1:
            _push_tile(mb, acc, task, RANK, WORLD, R)
    else:
        gl.amd.cdna4.buffer_store(
            acc,
            ops.partial,
            (split * R + rows[:, None]) * N + cols[None, :],
            mask=mask,
            cache=".wt",
        )
        mb.raise_flag("wo_b_part", task)
    mb.stamp(STAGE, trace.END)


@gluon.constexpr_function
def _sum_tasks_per_row(plan):
    return plan.plan.stage("wo_b_sum").tasks // plan.plan.rows


@gluon.jit
def _sum_block_slot(PLAN: gl.constexpr, col):
    """First producer slot of the ``wo_b_sum`` tasks that sum column
    ``col``: slots are ``block x 64 + row`` (block-major), so a consumer
    polls its rows' slots as before (``row``) from this scalar offset; a
    vector ``row x 5 + block`` index spilled the 48-row launch without the
    seam."""
    NB: gl.constexpr = _sum_tasks_per_row(PLAN)
    return (col // (N // NB)) * 64


@gluon.jit
def wo_b_sum_stage(
    mb,
    task,
    ops,
    SPLITS: gl.constexpr,
    RANK: gl.constexpr,
    WORLD: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Block ``task % NB`` (``N / NB`` columns) of row ``task // NB``'s BF16
    output, ``NB`` the stage's tasks a row: the split partials summed in
    split order from split 0 (``acc = p_0; acc += p_s``), then rounded.
    Polls only the flags of the ``wo_b`` tiles of its columns (every
    split); at 5 tasks a row a task sums one block, so both splits' loads
    are in flight before the sum."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    NB: gl.constexpr = _sum_tasks_per_row(mb.plan)
    BLOCKS: gl.constexpr = N // SUM_BLOCK // NB  # SUM_BLOCKs a task
    TILES: gl.constexpr = N // front._ct(R)
    TPB: gl.constexpr = TILES // NB  # wo_b column tiles a task
    gl.static_assert(TILES % NB == 0 and (N // SUM_BLOCK) % NB == 0)
    row = task // NB
    blk = task % NB
    flags: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    # One flag a lane: a block's tiles (both splits) fit one lane each (64
    # at 48 rows); one task a row keeps the 1024 lanes it polled before.
    LANES: gl.constexpr = 1024 if NB == 1 else 64 * NW
    gl.static_assert(SPLITS * TPB <= LANES, "wo_b_sum poll covers its flags")
    j = gl.minimum(gl.arange(0, LANES, flags), SPLITS * TPB - 1)
    mb.poll_flags("wo_b_part", (j // TPB) * TILES + blk * TPB + j % TPB)
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    layout: gl.constexpr = gl.BlockedLayout([4], [64], [NW], [0])
    for b in gl.static_range(BLOCKS):
        col = (blk * BLOCKS + b) * SUM_BLOCK + gl.arange(0, SUM_BLOCK, layout)
        acc = gl.amd.cdna4.buffer_load(ops.partial, row * N + col, cache=".cv")
        for s in gl.static_range(1, SPLITS):
            acc += gl.amd.cdna4.buffer_load(
                ops.partial, (s * R + row) * N + col, cache=".cv"
            )
        gl.amd.cdna4.buffer_store(acc.to(gl.bfloat16), ops.out, row * N + col)
        if WORLD > 1:
            words = _pack_pairs_1d(acc, SUM_BLOCK)
            w = (blk * BLOCKS + b) * (SUM_BLOCK // 2) + gl.arange(
                0, SUM_BLOCK // 2, words.type.layout
            )
            for p in gl.static_range(WORLD):
                mb.store_words_peer(
                    "attn_red", p, 2 * mb.row_offset(row) + RANK * RW + w, words
                )
    if WORLD > 1:
        mb.raise_flag_peers("attn_red_flag", RANK * PROD + blk * 64 + row)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def wo_b_stages(
    mb,
    ops,
    PLAN: gl.constexpr,
    K: gl.constexpr,
    SPLITS: gl.constexpr,
    POLL_ROWS: gl.constexpr,
    RANK: gl.constexpr = 0,
    WORLD: gl.constexpr = 1,
):
    """Every round's weights first, then the rounds, then the split sum
    (``POLL_ROWS``: ``wo_b_stage``; ``WORLD`` > 1: the producers push)."""
    G: gl.constexpr = schedule.grid(PLAN)
    R: gl.constexpr = schedule.rows(PLAN)
    TASKS: gl.constexpr = schedule.stage_tasks(PLAN, "wo_b")
    ROUNDS: gl.constexpr = (TASKS + G - 1) // G
    first, rounds = schedule.stage_rounds(PLAN, "wo_b")
    w = ()
    for i in gl.static_range(ROUNDS):
        t = gl.minimum(first + i * G, TASKS - 1)
        w += (wo_b_weights(t, ops, K, SPLITS, R),)
    for i in gl.static_range(ROUNDS):
        if i < rounds:
            wo_b_stage(
                mb, first + i * G, ops, w[i], K, SPLITS, POLL_ROWS, RANK, WORLD, "wo_b"
            )
    if SPLITS > 1:
        task, active = schedule.stage_task(PLAN, "wo_b_sum")
        if active:
            wo_b_sum_stage(mb, task, ops, SPLITS, RANK, WORLD, "wo_b_sum")


@gluon.constexpr_function
def _pow2_rows(rows):
    return 1 << (int(rows) - 1).bit_length()


@gluon.jit
def _poll_red_pairs(mb, task, WORLD: gl.constexpr):
    """Wait for every rank's tagged pairs of ``attn_reduce`` task
    ``task``'s 32 columns (``_push_tile``) in every row, at most four pairs
    a thread a round trip, then meet at a barrier; the CTA then reads the
    payload words (``_red_stride``)."""
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    WT: gl.constexpr = RED_COLS // 2
    RP: gl.constexpr = _pow2_rows(R)
    TOTAL: gl.constexpr = WORLD * RP * WT
    CH: gl.constexpr = 4 * 64 * NW if TOTAL > 4 * 64 * NW else TOTAL
    lay: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    for k in gl.static_range(TOTAL // CH):
        n = k * CH + gl.arange(0, CH, lay)
        src = n // (RP * WT)
        r = (n // WT) % RP
        mb.poll_many(("attn_red",), (mb.row_offset(r) + src * RW + task * WT + n % WT,))
    gl.barrier()


@gluon.constexpr_function
def _red_stride(packed):
    """Words between two source ranks' copies of a row in ``attn_red``:
    tagged pairs keep each word in the low half of a pair."""
    return 2 * RED_WORDS if packed else RED_WORDS


@gluon.jit
def attn_reduce_stage(
    mb,
    task,
    reduced,
    SPLITS: gl.constexpr,
    RANK: gl.constexpr,
    WORLD: gl.constexpr,
    TWO_SHOT: gl.constexpr,
    STAGE: gl.constexpr,
    RED: gl.constexpr = "attn_red",
    FLAG: gl.constexpr = "attn_red_flag",
    SUM: gl.constexpr = "attn_sum",
    PER_ROW: gl.constexpr = False,
):
    """Columns ``32 task ..`` of every row: the ranks' ``wo_b`` partials
    summed in the regular Iris all-reduce's order, rounded to BF16 once.

    The MoE all-reduce runs the same stage on its own regions (``RED``,
    ``FLAG``, ``SUM``: ``experts.py``'s ``moe_red``, ``moe_red_flag``,
    ``moe_sum``) with ``PER_ROW`` producers (flag ``rank x 512 + row``, as
    the split ``wo_b_sum`` raises them)."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    fl: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    i = gl.arange(0, WORLD * 64, fl)
    # wo_b unsplit: the attention partials come as tagged pairs
    PACKED: gl.constexpr = SPLITS == 1 and not PER_ROW
    if PACKED:
        _poll_red_pairs(mb, task, WORLD)
    elif SPLITS > 1 and not PER_ROW:
        # the split wo_b_sum's slots of this task's column block
        producer = gl.minimum(i % 64, R - 1)
        mb.poll_flags(
            FLAG,
            (i // 64) * PROD + producer,
            _sum_block_slot(mb.plan, task * RED_COLS),
        )
        gl.barrier()
    else:
        producer = gl.minimum(i % 64, R - 1)
        mb.poll_flags(FLAG, (i // 64) * PROD + producer)
        gl.barrier()
    mb.stamp(STAGE, trace.READY)
    WT: gl.constexpr = RED_COLS // 2  # words a row
    RP: gl.constexpr = 64  # rows, padded (MAX_ROWS <= 64)
    NWORDS: gl.constexpr = RP * WT
    SRC: gl.constexpr = _red_stride(PACKED)
    words_ptr = mb._words(RED)
    if TWO_SHOT:
        lay: gl.constexpr = gl.BlockedLayout([WORLD, 1], [1, 64], [1, NW], [0, 1])
        n = gl.arange(0, NWORDS, gl.SliceLayout(0, lay))
        src = gl.arange(0, WORLD, gl.SliceLayout(1, lay))
        r = n // WT
        if PACKED:
            base = 2 * mb.row_offset(r) + 2 * (task * WT + n % WT)
        else:
            base = 2 * mb.row_offset(r) + task * WT + n % WT
        got = gl.amd.cdna4.buffer_load(
            words_ptr,
            src[:, None] * SRC + base[None, :],
            mask=(r < R)[None, :] & (src >= 0)[:, None],
            other=0,
            cache=".cv",
        )
        lo = gl.sum((got << 16).to(gl.float32, bitcast=True), axis=0)
        hi = gl.sum((got & -65536).to(gl.float32, bitcast=True), axis=0)
    else:
        lay1: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
        n = gl.arange(0, NWORDS, lay1)
        r = n // WT
        if PACKED:
            base = 2 * mb.row_offset(r) + 2 * (task * WT + n % WT)
        else:
            base = 2 * mb.row_offset(r) + task * WT + n % WT
        own = gl.amd.cdna4.buffer_load(
            words_ptr, RANK * SRC + base, mask=r < R, other=0, cache=".cv"
        )
        lo = (own << 16).to(gl.float32, bitcast=True)
        hi = (own & -65536).to(gl.float32, bitcast=True)
        for p in gl.static_range(WORLD):
            if p != RANK:
                got = gl.amd.cdna4.buffer_load(
                    words_ptr, p * SRC + base, mask=r < R, other=0, cache=".cv"
                )
                lo += (got << 16).to(gl.float32, bitcast=True)
                hi += (got & -65536).to(gl.float32, bitcast=True)
    mb.stamp(STAGE, trace.COMPUTED)
    col = r * N + task * RED_COLS + 2 * (n % WT)
    gl.amd.cdna4.buffer_store(lo.to(gl.bfloat16), reduced, col, mask=r < R, cache=".wt")
    gl.amd.cdna4.buffer_store(
        hi.to(gl.bfloat16), reduced, col + 1, mask=r < R, cache=".wt"
    )
    mb.raise_flag(SUM, task)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def attn_reduce_tile(
    mb,
    task,
    reduced,
    r,
    c,
    SPLITS: gl.constexpr,
    RANK: gl.constexpr,
    WORLD: gl.constexpr,
    TWO_SHOT: gl.constexpr,
    LAYOUT: gl.constexpr,
):
    """``attn_reduce_stage`` task ``task`` folded into its consumer: the
    same polls and the same rank-order sums (one-shot from this rank's
    partial, two-shot ``gl.sum`` over the ranks in registers), but for the
    rows ``r`` (``SliceLayout(1, LAYOUT)``) and columns ``c``
    (``SliceLayout(0, LAYOUT)``, inside ``32 task ..``) in the consumer's
    ``LAYOUT``. Writes ``reduced`` through (BF16) and returns the BF16 sum
    as FP32, the value ``slice`` loads from ``reduced`` otherwise, with no
    ``attn_sum`` flag and no reload."""
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    fl: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    i = gl.arange(0, WORLD * 64, fl)
    PACKED: gl.constexpr = SPLITS == 1
    if PACKED:
        # wo_b unsplit: the partials come as tagged pairs
        _poll_red_pairs(mb, task, WORLD)
    else:
        # the split wo_b_sum's slots of this task's column block
        producer = gl.minimum(i % 64, R - 1)
        mb.poll_flags(
            "attn_red_flag",
            (i // 64) * PROD + producer,
            _sum_block_slot(mb.plan, task * RED_COLS),
        )
        gl.barrier()
    SRC: gl.constexpr = _red_stride(PACKED)
    words_ptr = mb._words("attn_red")
    live = (r < R)[:, None] & (c >= 0)[None, :]
    if TWO_SHOT:
        L3: gl.constexpr = gl.BlockedLayout(
            [WORLD, 1, 8], [1, 16, 4], [1, NW, 1], [2, 1, 0]
        )
        r3 = gl.convert_layout(r, gl.SliceLayout(0, gl.SliceLayout(2, L3)))
        c3 = gl.convert_layout(c, gl.SliceLayout(0, gl.SliceLayout(1, L3)))
        src = gl.arange(0, WORLD, gl.SliceLayout(1, gl.SliceLayout(2, L3)))
        if PACKED:
            off = (
                src[:, None, None] * SRC
                + (2 * mb.row_offset(r3))[None, :, None]
                + (2 * (c3 // 2))[None, None, :]
            )
        else:
            off = (
                src[:, None, None] * SRC
                + (2 * mb.row_offset(r3))[None, :, None]
                + (c3 // 2)[None, None, :]
            )
        live3 = (
            (r3 < R)[None, :, None]
            & (c3 >= 0)[None, None, :]
            & (src >= 0)[:, None, None]
        )
        got = gl.amd.cdna4.buffer_load(words_ptr, off, mask=live3, other=0, cache=".cv")
        odd3 = (c3 % 2 == 1)[None, None, :]
        vals = gl.where(
            odd3,
            (got & -65536).to(gl.float32, bitcast=True),
            (got << 16).to(gl.float32, bitcast=True),
        )
        acc = gl.convert_layout(gl.sum(vals, axis=0), LAYOUT)
    else:
        if PACKED:
            base = (2 * mb.row_offset(r))[:, None] + (2 * (c // 2))[None, :]
        else:
            base = (2 * mb.row_offset(r))[:, None] + (c // 2)[None, :]
        odd = (c % 2 == 1)[None, :]
        own = gl.amd.cdna4.buffer_load(
            words_ptr, RANK * SRC + base, mask=live, other=0, cache=".cv"
        )
        acc = gl.where(
            odd,
            (own & -65536).to(gl.float32, bitcast=True),
            (own << 16).to(gl.float32, bitcast=True),
        )
        for p in gl.static_range(WORLD):
            if p != RANK:
                got = gl.amd.cdna4.buffer_load(
                    words_ptr, p * SRC + base, mask=live, other=0, cache=".cv"
                )
                acc += gl.where(
                    odd,
                    (got & -65536).to(gl.float32, bitcast=True),
                    (got << 16).to(gl.float32, bitcast=True),
                )
    x = acc.to(gl.bfloat16)
    gl.amd.cdna4.buffer_store(
        x, reduced, r[:, None] * N + c[None, :], mask=live, cache=".wt"
    )
    return x.to(gl.float32)


assert MAX_ROWS <= 64

__all__ = [
    "FLAGS",
    "MAX_SPLITS",
    "PEERS",
    "attn_reduce_stage",
    "attn_reduce_tile",
    "attn_reduce_two_shot",
    "peer_regions",
    "reduce_stage_def",
    "NUM_WARPS",
    "REGIONS",
    "WOA_K",
    "WOA_N",
    "WoOperands",
    "WoaOperands",
    "wo_a_config",
    "wo_a_plan_stages",
    "wo_a_quant_stage",
    "wo_a_stage",
    "wo_a_stages",
    "wo_a_tasks",
    "stages",
    "wo_b_splits",
    "wo_b_stage",
    "wo_b_stages",
    "wo_b_sum_stage",
    "wo_b_tasks",
    "wo_b_weights",
]
