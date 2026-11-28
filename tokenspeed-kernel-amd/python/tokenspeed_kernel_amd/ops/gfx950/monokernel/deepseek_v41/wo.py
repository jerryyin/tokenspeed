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


"""K2's ``wo_b`` stage: the attention output projection of a rank.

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
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import front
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
REGIONS = (("wo_b_part", HIDDEN // 16 * MAX_SPLITS),)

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


def wo_b_tasks(rows: int, k: int) -> int:
    return HIDDEN // front.gemv_tile(rows)[1] * wo_b_splits(rows, k)


def stages(bases: dict[str, int], rows: int, k: int) -> tuple[Stage, ...]:
    """``wo_b`` (and ``wo_b_sum`` when the regular GEMM splits K) at
    ``bases``."""
    splits = wo_b_splits(rows, k)
    if splits == 1:
        (first,) = placement({"wo_b": bases["wo_b"]}, ("wo_b",))
        return (Stage("wo_b", wo_b_tasks(rows, k), first),)
    first, first_sum = placement(bases, ("wo_b", "wo_b_sum"))
    return (
        Stage("wo_b", wo_b_tasks(rows, k), first, writes=("wo_b_part",)),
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
    mb, task, ops, weights, K: gl.constexpr, SPLITS: gl.constexpr, STAGE: gl.constexpr
):
    """Split ``task // tiles`` of column tile ``task % tiles`` of ``wo_b``
    for every row, on the ``weights`` ``wo_b_weights(task)`` issued."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    GROUPS: gl.constexpr = K // GROUP // SPLITS
    TILES: gl.constexpr = N // front._ct(R)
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
def wo_b_stages(mb, ops, PLAN: gl.constexpr, K: gl.constexpr, SPLITS: gl.constexpr):
    """Every round's weights first, then the rounds, then the split sum."""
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
            wo_b_stage(mb, first + i * G, ops, w[i], K, SPLITS, "wo_b")
    if SPLITS > 1:
        task, active = schedule.stage_task(PLAN, "wo_b_sum")
        if active:
            wo_b_sum_stage(mb, task, ops, SPLITS, "wo_b_sum")


assert MAX_ROWS <= 64

__all__ = [
    "MAX_SPLITS",
    "NUM_WARPS",
    "REGIONS",
    "WoOperands",
    "stages",
    "wo_b_splits",
    "wo_b_stage",
    "wo_b_stages",
    "wo_b_sum_stage",
    "wo_b_tasks",
    "wo_b_weights",
]
