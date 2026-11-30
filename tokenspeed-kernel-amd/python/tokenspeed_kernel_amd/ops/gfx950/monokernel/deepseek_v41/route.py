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
"""K2's ``router`` and ``route`` stages: the MoE gate of a layer's rows.

TokenSpeed's regular gfx950 decode routes V4.1 tokens with
``gluon_router_sqrt_softplus_topk_gfx950`` (``tokenspeed_kernel/ops/moe/
gluon.py``): ``launch_gluon_router_sqrt_softplus_topk_gemv_gfx950``
(``ops/gfx950/moe/router_gemv.py``) writes FP32 split-K partials
``[HIDDEN / 512, R, 384]`` of ``x @ gate.T`` (BF16 x BF16, each partial one
``cdna4.mfma`` of a ``[16, 512] x [512, 16]`` tile from zero), then
``gluon_sqrt_softplus_topk_gfx950`` (``ops/gfx950/moe/sqrt_softplus_topk.py``)
sums the partials in split order and selects top-6 by sqrt(softplus) (+ the
correction bias, or the hash table), renormalized and scaled. Two stages
run it, equal bit for bit:

* ``router``, ``(384 / 64) x (HIDDEN / 512)`` tasks: task ``t`` takes
  experts ``64 (t % 6) ..`` and K split ``t // 6``; each of the 4 waves
  computes its 16 experts exactly as a regular program does (the same
  ``cdna4.mfma`` call on the same ``[16, 512]`` operands from zero, one
  16-row tile at a time), stores the FP32 partial through (``.wt``) and
  raises flag ``t`` of ``router_part``.
* ``route``, one task a row: polls every ``router`` flag, then runs the
  regular top-k kernel's own body (``sqrt_softplus_topk_program``) for the
  row, reading the partials past the caches (``.cv``) and writing the
  weights and ids through (``.wt``).

The input ``x`` (BF16 ``[R, HIDDEN]``) is the FFN seam's normalized output;
launched alone (``k2.router_kernel``) the host supplies it. Launch with
``num_warps=NUM_WARPS`` and ``_extern.extern_compile_options()``.

Technique (router GEMV as split tasks reduced by their consumer, exact
small-k selection in a persistent launch): vLLM
``vllm/models/deepseek_v41/amd/mono/`` ``stages/router.py`` at
e719b41e2233db39041ba78a70ac8f425a7f03e1 (Apache-2.0) and ATOM
``atom/mono/device/select.py`` at 380aeb8a094e6506ae08d31f6e0189af302420c5
(MIT), as the design table cites; no code of either is used: the
arithmetic is TokenSpeed's own regular kernels'.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.moe.sqrt_softplus_topk import (
    sqrt_softplus_topk_program,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (
    HIDDEN,
    MAX_ROWS,
    ROUTED,
    TOPK,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

NUM_WARPS = 4
BLOCK_K = 512  # the regular router GEMV's split (launcher default)
TILE_N = 16 * NUM_WARPS  # experts a task: 16 a wave
SPLITS = HIDDEN // BLOCK_K
TASKS = ROUTED // TILE_N * SPLITS
E = gl.constexpr(ROUTED)
EP = gl.constexpr(512)  # the regular launcher's padded experts at 384
K = gl.constexpr(HIDDEN)
BK = gl.constexpr(BLOCK_K)
TN = gl.constexpr(TILE_N)
NSPLIT = gl.constexpr(SPLITS)
TOPK_C = gl.constexpr(TOPK)
TKP = gl.constexpr(8)  # the regular launcher's padded top-k
NTASKS = gl.constexpr(TASKS)
REGIONS = (("router_part", TASKS),)
# One flag a row of the route's weights and ids, raised by ``route`` in the
# chained K2 (``stages(chained=True)``) for the expert stages that read them.
CHAIN_REGIONS = (("route_row", MAX_ROWS),)

assert HIDDEN % BLOCK_K == 0 and ROUTED % TILE_N == 0


def stages(
    bases: dict[str, int], rows: int, chained: bool = False
) -> tuple[Stage, ...]:
    """``router`` and ``route`` at ``bases``; ``chained`` (the chained K2):
    ``router`` polls the FFN seam's ``seam_in`` and ``route`` raises
    ``route_row`` (``CHAIN_REGIONS``)."""
    if rows > MAX_ROWS:
        raise ValueError(f"unsupported router rows {rows}")
    first, first_route = placement(bases, ("router", "route"))
    return (
        Stage(
            "router",
            TASKS,
            first,
            reads=("seam_in",) if chained else (),
            writes=("router_part",),
        ),
        Stage(
            "route",
            rows,
            first_route,
            reads=("router_part",),
            writes=("route_row",) if chained else (),
        ),
    )


@aggregate
class RouterOperands:
    """The router's tensors (``R`` rows, contiguous)."""

    x: gl.tensor  # BF16 [R, HIDDEN]: the FFN seam's normalized output
    w: gl.tensor  # BF16 [384, HIDDEN]: the gate
    partial: gl.tensor  # FP32 [HIDDEN / 512, R, 384] (launch scratch)
    bias: gl.tensor  # FP32 [384] correction bias (or any tensor without)
    hash_table: gl.tensor  # int [vocabulary, 6] (or any tensor without)
    input_ids: gl.tensor  # int [R] token ids (or any tensor without)
    weights: gl.tensor  # FP32 [R, 6]
    ids: gl.tensor  # int32 [R, 6]


@gluon.jit
def router_stage(mb, task, ops, STAGE: gl.constexpr, WAIT: gl.constexpr = False):
    """Experts ``64 (task % 6) ..`` of K split ``task // 6`` for every row.
    ``WAIT`` (the chained K2): the gate weights are issued first, then every
    row's ``seam_in`` flag is polled before ``x`` is read."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    M_TILES: gl.constexpr = (R + 15) // 16
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, gl.num_warps()],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    mb.stamp(STAGE, trace.READY)
    n0 = (task % (E // TN)) * TN
    k0 = (task // (E // TN)) * BK
    bk = gl.arange(0, BK, layout=gl.SliceLayout(1, dot_b))[:, None]
    bn = n0 + gl.arange(0, TN, layout=gl.SliceLayout(0, dot_b))[None, :]
    b = gl.amd.cdna4.buffer_load(ops.w, (bn * K + k0 + bk).to(gl.int32))
    if WAIT:
        NW: gl.constexpr = gl.num_warps()
        lanes = gl.arange(0, 64, gl.BlockedLayout([1], [64], [NW], [0]))
        mb.poll_flags("seam_in", gl.minimum(lanes, R - 1))
        gl.barrier()
    am = gl.arange(0, 16, layout=gl.SliceLayout(1, dot_a))[:, None]
    ak = gl.arange(0, BK, layout=gl.SliceLayout(0, dot_a))[None, :]
    cm = gl.arange(0, 16, layout=gl.SliceLayout(1, mfma))[:, None]
    cn = n0 + gl.arange(0, TN, layout=gl.SliceLayout(0, mfma))[None, :]
    split = task // (E // TN)
    for t in gl.static_range(M_TILES):
        rows = t * 16 + am
        a = gl.amd.cdna4.buffer_load(
            ops.x,
            (rows * K + k0 + ak).to(gl.int32),
            mask=(rows < R) & (ak < BK),
            other=0.0,
            cache=".cv",
        )
        acc = gl.amd.cdna4.mfma(a, b, gl.zeros([16, TN], gl.float32, mfma))
        out_rows = t * 16 + cm
        gl.amd.cdna4.buffer_store(
            acc,
            ops.partial,
            ((split * R + out_rows) * E + cn).to(gl.int32),
            mask=(out_rows < R) & (cn >= 0),
            cache=".wt",
        )
    mb.stamp(STAGE, trace.COMPUTED)
    mb.raise_flag("router_part", task)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def route_stage(
    mb,
    row,
    ops,
    HAS_BIAS: gl.constexpr,
    HASH_ROUTING: gl.constexpr,
    RENORMALIZE: gl.constexpr,
    SCALE: gl.constexpr,
    STAGE: gl.constexpr,
    PUBLISH: gl.constexpr = False,
):
    """Row ``row``'s top-6 experts and weights: the regular top-k kernel's
    body on the summed partials (split order). ``PUBLISH`` (the chained
    K2): flag ``row`` of ``route_row`` follows the written-through
    weights and ids."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    flags: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    mb.poll_flags("router_part", gl.minimum(gl.arange(0, 64, flags), NTASKS - 1))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    sqrt_softplus_topk_program(
        row,
        ops.partial,
        ops.bias,
        ops.hash_table,
        ops.input_ids,
        ops.weights,
        ops.ids,
        ops.partial,  # output_scores: not written (NEED_SCORES false)
        R * E,
        E,
        1,
        1,
        TOPK_C,
        1,
        TOPK_C,
        1,
        TOPK_C,
        1,
        E,
        1,
        E,
        EP,
        TOPK_C,
        TKP,
        HAS_BIAS,
        HASH_ROUTING,
        RENORMALIZE,
        False,
        SCALE,
        NSPLIT,
        ".cv",
        ".wt",
    )
    if PUBLISH:
        mb.raise_flag("route_row", row)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def router_stages(
    mb,
    ops,
    PLAN: gl.constexpr,
    HAS_BIAS: gl.constexpr,
    HASH_ROUTING: gl.constexpr,
    RENORMALIZE: gl.constexpr,
    SCALE: gl.constexpr,
):
    """The ``router`` rounds, then the row's ``route``."""
    G: gl.constexpr = schedule.grid(PLAN)
    first, rounds = schedule.stage_rounds(PLAN, "router")
    for i in range(rounds):
        router_stage(mb, first + i * G, ops, "router")
    task, active = schedule.stage_task(PLAN, "route")
    if active:
        route_stage(mb, task, ops, HAS_BIAS, HASH_ROUTING, RENORMALIZE, SCALE, "route")


assert TASKS <= 64  # the route poll covers 64 flags

__all__ = [
    "CHAIN_REGIONS",
    "NUM_WARPS",
    "REGIONS",
    "RouterOperands",
    "SPLITS",
    "TASKS",
    "route_stage",
    "router_stage",
    "router_stages",
    "stages",
]
