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
* ``wo_b_sum`` (split launches only), one task a row: polls every
  ``wo_b`` flag, sums the row's partials in split order from split 0 (as
  the regular kernel's last split does) and rounds to BF16.

The weights are issued before anything is polled (``front.gemv_weights``),
as K1's front does. Launch with ``num_warps=NUM_WARPS`` and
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
    HIDDEN,
    MAX_ROWS,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

NUM_WARPS = front.NUM_WARPS
MAX_SPLITS = 2
N = gl.constexpr(HIDDEN)
GROUP = gl.constexpr(32)
SUM_BLOCK = gl.constexpr(1024)  # columns a wo_b_sum step covers
# One flag a split task (the most tasks: 16-column tiles).
WOA_N = 1024  # wo_a's output columns a group (o_lora_rank)
WOA_K = 4096  # wo_a's K a group (8 heads x 512)
WN = gl.constexpr(WOA_N)  # the same, for the stages
WK = gl.constexpr(WOA_K)
WOA_MAX_GROUPS = 4  # TP2
WOA_MAX_SPLITS = 4
REGIONS = (
    ("wo_b_part", HIDDEN // 16 * MAX_SPLITS),
    ("wo_a_part", WOA_MAX_GROUPS * WOA_N // 16 * WOA_MAX_SPLITS),
    ("wo_a_row", MAX_ROWS),  # one flag a row: wo_a_quant -> wo_b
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
    bases: dict[str, int], rows: int, k: int, chained: bool = False
) -> tuple[Stage, ...]:
    """``wo_b`` (and ``wo_b_sum`` when the regular GEMM splits K) at
    ``bases``; ``chained``: ``wo_b`` polls ``wo_a_quant``'s row flags."""
    splits = wo_b_splits(rows, k)
    reads = ("wo_a_row",) if chained else ()
    if splits == 1:
        (first,) = placement({"wo_b": bases["wo_b"]}, ("wo_b",))
        return (Stage("wo_b", wo_b_tasks(rows, k), first, reads=reads),)
    first, first_sum = placement(bases, ("wo_b", "wo_b_sum"))
    return (
        Stage("wo_b", wo_b_tasks(rows, k), first, reads=reads, writes=("wo_b_part",)),
        Stage("wo_b_sum", rows, first_sum, reads=("wo_b_part",)),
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
    ``ATTN_PER_ROW`` (``attn_combine``'s tasks a row) the task first polls
    the ``attn_out`` flags of every row's dim blocks of 16-head group
    ``g // 2`` (its 8 heads)."""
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
    if ATTN_PER_ROW > 0:
        gl.static_assert(R * attn.DIMB <= 512, "attn_out poll covers 512 flags")
        NW: gl.constexpr = gl.num_warps()
        lanes = gl.arange(0, 512, gl.BlockedLayout([1], [64], [NW], [0]))
        r = gl.minimum(lanes // attn.DIMB, R - 1)
        mb.poll_flags(
            "attn_out", r * ATTN_PER_ROW + (g // 2) * attn.DIMB + lanes % attn.DIMB
        )
        gl.barrier()
    ra = gl.arange(0, RT, gl.SliceLayout(1, dot_a))
    ka = gl.arange(0, BLOCK_K, gl.SliceLayout(0, dot_a))
    a_off = gl.minimum(ra, R - 1)[:, None] * X_ROW + g * WK + ka[None, :]
    kb = gl.arange(0, BLOCK_K, gl.SliceLayout(1, dot_b))
    nb = tile * CT + gl.arange(0, CT, gl.SliceLayout(0, dot_b))
    b_off = (g * WN + nb[None, :]) * WK + kb[:, None]
    acc = gl.zeros([RT, CT], gl.float32, mfma)
    for c in gl.static_range(SPLIT_K // BLOCK_K):
        k0 = split * SPLIT_K + c * BLOCK_K
        a = gl.amd.cdna4.buffer_load(ops.x, a_off + k0, cache=".cv")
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
def _cols(task, R: gl.constexpr):
    mfma: gl.constexpr = front._gemv_layouts(R)
    CT: gl.constexpr = front._ct(R)
    TILES: gl.constexpr = N // CT
    return (task % TILES) * CT + gl.arange(0, CT, gl.SliceLayout(0, mfma))


@gluon.jit
def wo_b_weights(task, ops, K: gl.constexpr, SPLITS: gl.constexpr, R: gl.constexpr):
    """Issue the weight loads of ``wo_b`` task ``task``."""
    GROUPS: gl.constexpr = K // GROUP // SPLITS
    TILES: gl.constexpr = N // front._ct(R)
    split = task // TILES
    cols = _cols(task, R)
    return front.gemv_weights(ops.w, ops.w_scales, cols, split * GROUPS, GROUPS, K, R)


@gluon.jit
def wo_b_stage(
    mb,
    task,
    ops,
    weights,
    K: gl.constexpr,
    SPLITS: gl.constexpr,
    POLL_ROWS: gl.constexpr,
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
    cols = _cols(task, R)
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


@gluon.jit
def wo_b_sum_stage(mb, row, ops, SPLITS: gl.constexpr, STAGE: gl.constexpr):
    """Row ``row``'s BF16 output: the split partials summed in split order
    from split 0 (``acc = p_0; acc += p_s``), then rounded."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    TASKS: gl.constexpr = N // front._ct(R) * SPLITS
    flags: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    mb.poll_flags("wo_b_part", gl.minimum(gl.arange(0, 1024, flags), TASKS - 1))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    layout: gl.constexpr = gl.BlockedLayout([4], [64], [NW], [0])
    for b in gl.static_range(N // SUM_BLOCK):
        col = b * SUM_BLOCK + gl.arange(0, SUM_BLOCK, layout)
        acc = gl.amd.cdna4.buffer_load(ops.partial, row * N + col, cache=".cv")
        for s in gl.static_range(1, SPLITS):
            acc += gl.amd.cdna4.buffer_load(
                ops.partial, (s * R + row) * N + col, cache=".cv"
            )
        gl.amd.cdna4.buffer_store(acc.to(gl.bfloat16), ops.out, row * N + col)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def wo_b_stages(
    mb,
    ops,
    PLAN: gl.constexpr,
    K: gl.constexpr,
    SPLITS: gl.constexpr,
    POLL_ROWS: gl.constexpr,
):
    """Every round's weights first, then the rounds, then the split sum
    (``POLL_ROWS``: ``wo_b_stage``)."""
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
            wo_b_stage(mb, first + i * G, ops, w[i], K, SPLITS, POLL_ROWS, "wo_b")
    if SPLITS > 1:
        task, active = schedule.stage_task(PLAN, "wo_b_sum")
        if active:
            wo_b_sum_stage(mb, task, ops, SPLITS, "wo_b_sum")


assert MAX_ROWS <= 64

__all__ = [
    "MAX_SPLITS",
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
