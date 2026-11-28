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

"""K2's shared-expert stages: the FFN's shared expert of a rank.

TokenSpeed's regular gfx950 decode runs it as ``_forward_shared_experts``
(``models/deepseek_v41_moe.py``) on the aux stream: ``GatedMLP``
(``layers/mlp.py``, no fused kernel) with the V4.1 FP8 linear method
(``models/deepseek_v41.py`` ``_ReferenceFp8LinearMethod``, no prepared
weight scales on gfx950):

* ``gate_up_proj``: ``v41_quantize_fp8`` of the FFN input (group-32 E4M3
  codes, UE8M0 scales; K1-style ``seam.norm_stage`` publishes exactly these
  in the K2 launch), then ``gluon_mm_mxfp8_decode_gfx950`` against the
  rank's ``[2 INTER, 5120]`` gate/up rows (gate rows, then up rows; ``INTER`` =
  ``moe_intermediate_size / tp``, 576 at TP4) -> BF16 ``[R, 2 INTER]``;
* ``down_proj.forward_with_activation`` -> ``apply_with_activation``:
  ``silu_and_mul_quantize_fp8_group32`` (``triton_silu_and_mul_fp8_group32_
  ue8m0``: ``silu(min(gate, 10)) * clamp(up, -10, 10)`` rounded to BF16,
  then group-32 E4M3 / UE8M0 with the 1e-4 amax floor), then
  ``gluon_mm_mxfp8_decode_gfx950`` against the rank's ``[5120, INTER]`` down
  columns -> the rank's BF16 partial ``[R, 5120]`` (``reduce_results=False``:
  it is added to the routed output, ``torch.add(routed, shared)`` in
  ``forward_normal``, before the MoE all-reduce).

Three stages run it, equal bit for bit:

* ``sh_gate_up``, ``tiles x splits`` tasks of a ``front.gemv_tile(rows)``
  tile: the regular GEMM's K order (``front._gemv_chain``) over the regular
  split count at the launch's row count (``gate_up_splits``: 5 at TP4); the
  FP32 partial is written through and flag ``t`` of ``sh_gu_part`` raised.
* ``sh_act``, one task a row: polls every ``sh_gu_part`` flag, sums the
  row's partials in split order from split 0 (as the regular split-K GEMM's
  last split does, ``wo.wo_b_sum_stage``), rounds to BF16, then the
  activation and its quantization exactly as
  ``_silu_and_mul_fp8_group32_ue8m0`` computes them (``tl.sigmoid`` is
  ``1 / (1 + exp(-x))``); codes and scales are written through and flag
  ``row`` of ``sh_act_row`` raised.
* ``sh_down``, one task a column tile (the regular down GEMM never splits K
  at decode): issues its weights, polls every row's ``sh_act_row`` flag,
  runs ``front._gemv_chain`` over the ``INTER / 32`` groups (with ``TAIL``: the
  regular GEMM's K-tail tile, 576 = 2 x 256 + 64 at TP4) and stores the BF16
  partial written through, raising flag ``t`` of ``sh_out`` for the stage
  that joins it with the routed experts' output.

With ``WAIT`` (the chained K2) ``sh_gate_up`` polls ``seam_in`` (the FFN
seam's ``norm``) after issuing its weights. Launched alone (``WAIT``
false) the host supplies the codes and scales.

Technique (shared expert as GEMV stages of the decode megakernel, beside
the routed experts): ATOM ``atom/models/deepseek_v41/mono/`` at
380aeb8a094e6506ae08d31f6e0189af302420c5 (MIT) and vLLM's DeepSeek V4
monokernel stages at e719b41e2233db39041ba78a70ac8f425a7f03e1
(Apache-2.0), by feature only; no code of either is used, the arithmetic
is TokenSpeed's own regular kernels'.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import _choose_config
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import front
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (
    HIDDEN,
    MAX_ROWS,
    MOE_INTER,
    SWIGLU_LIMIT,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

cdna4 = gl.amd.cdna4

NUM_WARPS = front.NUM_WARPS
H = gl.constexpr(HIDDEN)
GROUP = gl.constexpr(32)
MAX_GU_TASKS = 256  # flags of sh_gu_part (a row task polls them in one pass)
GU_FLAGS = gl.constexpr(MAX_GU_TASKS)
LIMIT = SWIGLU_LIMIT
REGIONS = (
    ("sh_gu_part", MAX_GU_TASKS),
    ("sh_act_row", MAX_ROWS),
    ("sh_out", HIDDEN // 32),  # one flag a down column tile (32 or 64 wide)
)


def inter(tp: int) -> int:
    """The rank's shared-expert intermediate size at tensor parallel ``tp``."""
    return MOE_INTER // tp


def gate_up_splits(rows: int, inter: int) -> int:
    """K splits of the regular gate/up decode GEMM (``_choose_config``),
    checked to be whole GEMV chunks a split."""
    splits = _choose_config(rows, 2 * inter, HIDDEN)[6]
    if (HIDDEN // 32 // splits) % int(front.GEMV_CHUNK) or HIDDEN // 32 % splits:
        raise ValueError(f"unsupported gate_up split {splits} at {rows} rows")
    return splits


def down_tail(rows: int, inter: int) -> bool:
    """Whether the down GEMV runs a K tail (``front._gemv_chain`` ``TAIL``):
    exactly when its groups do not fill whole chunks, which must then be a
    regular K-tail tile too (``K % BLOCK_K != 0``); the regular down GEMM
    must not split K."""
    config = _choose_config(rows, HIDDEN, inter)
    block_k, splits = config[2], config[6]
    groups = inter // 32
    tail = groups % int(front.GEMV_CHUNK) != 0
    if splits != 1 or (tail and inter % block_k == 0) or inter % 32:
        raise ValueError(f"unsupported down GEMM at {rows} rows, K {inter}")
    return tail


def gate_up_tasks(rows: int, inter: int) -> int:
    return 2 * inter // front.gemv_tile(rows)[1] * gate_up_splits(rows, inter)


def down_tasks(rows: int) -> int:
    return HIDDEN // front.gemv_tile(rows)[1]


def stages(
    bases: dict[str, int], rows: int, inter: int, wait: bool = False
) -> tuple[Stage, ...]:
    """``sh_gate_up``, ``sh_act`` and ``sh_down`` at ``bases``; ``wait``:
    ``sh_gate_up`` polls the FFN seam's ``seam_in``."""
    if 2 * inter % front.gemv_tile(rows)[1]:
        raise ValueError(f"gate/up width {2 * inter} is not whole tiles")
    if gate_up_tasks(rows, inter) > MAX_GU_TASKS:
        raise ValueError("more gate/up tasks than sh_gu_part flags")
    down_tail(rows, inter)
    first_gu, first_act, first_down = placement(
        bases, ("sh_gate_up", "sh_act", "sh_down")
    )
    return (
        Stage(
            "sh_gate_up",
            gate_up_tasks(rows, inter),
            first_gu,
            reads=("seam_in",) if wait else (),
            writes=("sh_gu_part",),
        ),
        Stage("sh_act", rows, first_act, reads=("sh_gu_part",), writes=("sh_act_row",)),
        Stage(
            "sh_down",
            down_tasks(rows),
            first_down,
            reads=("sh_act_row",),
            writes=("sh_out",),
        ),
    )


@aggregate
class SharedOperands:
    """The shared expert's tensors (contiguous, row-major, ``R`` rows; ``INTER``
    the rank's intermediate size)."""

    codes: gl.tensor  # E4M3 [R, 5120]: the FFN input's codes
    scales: gl.tensor  # UE8M0 [R, 160]
    w_gu: gl.tensor  # E4M3 [2 INTER, 5120]: the rank's gate rows, then up rows
    w_gu_scales: gl.tensor  # UE8M0 [2 INTER, 160]
    gu_partial: gl.tensor  # FP32 [splits, R, 2 INTER] (launch scratch)
    act_codes: gl.tensor  # E4M3 [R, INTER]: down's input
    act_scales: gl.tensor  # UE8M0 [R, INTER / 32]
    w_down: gl.tensor  # E4M3 [5120, INTER]: the rank's down columns
    w_down_scales: gl.tensor  # UE8M0 [5120, INTER / 32]
    out: gl.tensor  # BF16 [R, 5120]: the rank's shared-expert partial


@gluon.jit
def _gu_cols(task, INTER: gl.constexpr, R: gl.constexpr):
    mfma: gl.constexpr = front._gemv_layouts(R)
    CT: gl.constexpr = front._ct(R)
    TILES: gl.constexpr = 2 * INTER // CT
    return (task % TILES) * CT + gl.arange(0, CT, gl.SliceLayout(0, mfma))


@gluon.jit
def gate_up_weights(
    task, ops, INTER: gl.constexpr, SPLITS: gl.constexpr, R: gl.constexpr
):
    """Issue the weight loads of ``sh_gate_up`` task ``task``."""
    GROUPS: gl.constexpr = H // GROUP // SPLITS
    TILES: gl.constexpr = 2 * INTER // front._ct(R)
    split = task // TILES
    cols = _gu_cols(task, INTER, R)
    return front.gemv_weights(
        ops.w_gu, ops.w_gu_scales, cols, split * GROUPS, GROUPS, H, R
    )


@gluon.jit
def gate_up_stage(
    mb,
    task,
    ops,
    weights,
    INTER: gl.constexpr,
    SPLITS: gl.constexpr,
    WAIT: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Split ``task // tiles`` of gate/up column tile ``task % tiles`` for
    every row, on the ``weights`` ``gate_up_weights(task)`` issued."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    GROUPS: gl.constexpr = H // GROUP // SPLITS
    TILES: gl.constexpr = 2 * INTER // front._ct(R)
    if WAIT:
        NW: gl.constexpr = gl.num_warps()
        lanes = gl.arange(0, 64, gl.BlockedLayout([1], [64], [NW], [0]))
        mb.poll_flags("seam_in", gl.minimum(lanes, R - 1))
        gl.barrier()
    mb.stamp(STAGE, trace.READY)
    split = task // TILES
    mfma: gl.constexpr = front._gemv_layouts(R)
    cols = _gu_cols(task, INTER, R)
    acc = front._gemv_chain(
        ops.codes, ops.scales, weights, split * GROUPS, GROUPS, H, R
    )
    mb.stamp(STAGE, trace.COMPUTED)
    rows = gl.arange(0, front._rt(R), gl.SliceLayout(1, mfma))
    mask = (rows < R)[:, None] & (cols < 2 * INTER)[None, :]
    cdna4.buffer_store(
        acc,
        ops.gu_partial,
        (split * R + rows[:, None]) * (2 * INTER) + cols[None, :],
        mask=mask,
        cache=".wt",
    )
    mb.raise_flag("sh_gu_part", task)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def act_stage(
    mb,
    row,
    ops,
    INTER: gl.constexpr,
    SPLITS: gl.constexpr,
    LIMIT: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Row ``row``'s gate/up output (the split partials summed in split
    order from split 0, rounded to BF16), then SwiGLU and its group-32 FP8
    quantization as ``_silu_and_mul_fp8_group32_ue8m0`` computes them."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    TASKS: gl.constexpr = 2 * INTER // front._ct(R) * SPLITS
    gl.static_assert(TASKS <= GU_FLAGS)
    flags: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    mb.poll_flags("sh_gu_part", gl.minimum(gl.arange(0, GU_FLAGS, flags), TASKS - 1))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    IB: gl.constexpr = triton_next_pow2(INTER)
    gl.static_assert(IB >= 64 * NW)
    layout: gl.constexpr = gl.BlockedLayout([IB // (64 * NW)], [64], [NW], [0])
    col = gl.arange(0, IB, layout)
    live = col < INTER
    W: gl.constexpr = 2 * INTER
    gate = cdna4.buffer_load(
        ops.gu_partial, row * W + col, mask=live, other=0.0, cache=".cv"
    )
    up = cdna4.buffer_load(
        ops.gu_partial, row * W + INTER + col, mask=live, other=0.0, cache=".cv"
    )
    for s in gl.static_range(1, SPLITS):
        gate += cdna4.buffer_load(
            ops.gu_partial, (s * R + row) * W + col, mask=live, other=0.0, cache=".cv"
        )
        up += cdna4.buffer_load(
            ops.gu_partial,
            (s * R + row) * W + INTER + col,
            mask=live,
            other=0.0,
            cache=".cv",
        )
    # The regular GEMM's BF16 output, as the activation kernel loads it.
    gate = gate.to(gl.bfloat16).to(gl.float32)
    up = up.to(gl.bfloat16).to(gl.float32)
    gate = gl.minimum(gate, LIMIT)
    up = gl.minimum(gl.maximum(up, -LIMIT), LIMIT)
    values = (gate * (1.0 / (1.0 + gl.exp(-gate))) * up).to(gl.bfloat16)
    groups = gl.reshape(values.to(gl.float32), [IB // 32, 32])
    amax = gl.maximum(gl.max(gl.abs(groups), 1), 1.0e-4)
    bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
    inverse = 1.0 / (exponent << 23).to(gl.float32, bitcast=True)
    quantized = (groups * inverse[:, None]).to(gl.float8e4nv)
    quantized = gl.convert_layout(gl.reshape(quantized, [IB]), layout)
    group = gl.arange(0, IB // 32, layout=gl.SliceLayout(1, groups.type.layout))
    cdna4.buffer_store(
        quantized, ops.act_codes, row * INTER + col, mask=live, cache=".wt"
    )
    cdna4.buffer_store(
        exponent.to(gl.uint8),
        ops.act_scales,
        row * (INTER // 32) + group,
        mask=group < INTER // 32,
        cache=".wt",
    )
    mb.raise_flag("sh_act_row", row)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _down_cols(task, R: gl.constexpr):
    mfma: gl.constexpr = front._gemv_layouts(R)
    CT: gl.constexpr = front._ct(R)
    return task * CT + gl.arange(0, CT, gl.SliceLayout(0, mfma))


@gluon.jit
def down_weights(task, ops, INTER: gl.constexpr, TAIL: gl.constexpr, R: gl.constexpr):
    """Issue the weight loads of ``sh_down`` task ``task``."""
    return front.gemv_weights(
        ops.w_down,
        ops.w_down_scales,
        _down_cols(task, R),
        0,
        INTER // GROUP,
        INTER,
        R,
        TAIL,
    )


@gluon.jit
def down_stage(
    mb,
    task,
    ops,
    weights,
    INTER: gl.constexpr,
    TAIL: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Column tile ``task`` of the down projection for every row, after
    every row's ``sh_act_row`` flag, on the ``weights`` issued."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    lanes = gl.arange(0, 64, gl.BlockedLayout([1], [64], [NW], [0]))
    mb.poll_flags("sh_act_row", gl.minimum(lanes, R - 1))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    mfma: gl.constexpr = front._gemv_layouts(R)
    cols = _down_cols(task, R)
    acc = front._gemv_chain(
        ops.act_codes, ops.act_scales, weights, 0, INTER // GROUP, INTER, R, TAIL
    )
    mb.stamp(STAGE, trace.COMPUTED)
    rows = gl.arange(0, front._rt(R), gl.SliceLayout(1, mfma))
    mask = (rows < R)[:, None] & (cols < H)[None, :]
    cdna4.buffer_store(
        acc.to(gl.bfloat16),
        ops.out,
        rows[:, None] * H + cols[None, :],
        mask=mask,
        cache=".wt",
    )
    mb.raise_flag("sh_out", task)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def shared_stages(
    mb,
    ops,
    PLAN: gl.constexpr,
    INTER: gl.constexpr,
    SPLITS: gl.constexpr,
    TAIL: gl.constexpr,
    LIMIT: gl.constexpr,
    WAIT: gl.constexpr,
):
    """Every round's gate/up weights and the down weights first (they need
    nothing the launch computes), then the gate/up rounds, the activation
    rows and the down tiles."""
    G: gl.constexpr = schedule.grid(PLAN)
    R: gl.constexpr = schedule.rows(PLAN)
    GU_TASKS: gl.constexpr = schedule.stage_tasks(PLAN, "sh_gate_up")
    GU_ROUNDS: gl.constexpr = (GU_TASKS + G - 1) // G
    first, rounds = schedule.stage_rounds(PLAN, "sh_gate_up")
    w = ()
    for i in gl.static_range(GU_ROUNDS):
        t = gl.minimum(first + i * G, GU_TASKS - 1)
        w += (gate_up_weights(t, ops, INTER, SPLITS, R),)
    D_TASKS: gl.constexpr = schedule.stage_tasks(PLAN, "sh_down")
    gl.static_assert(D_TASKS <= G)
    d_task, d_active = schedule.stage_task(PLAN, "sh_down")
    d_first = gl.maximum(gl.minimum(d_task, D_TASKS - 1), 0)
    w_down = down_weights(d_first, ops, INTER, TAIL, R)
    for i in gl.static_range(GU_ROUNDS):
        if i < rounds:
            gate_up_stage(
                mb, first + i * G, ops, w[i], INTER, SPLITS, WAIT, "sh_gate_up"
            )
    task, active = schedule.stage_task(PLAN, "sh_act")
    if active:
        act_stage(mb, task, ops, INTER, SPLITS, LIMIT, "sh_act")
    if d_active:
        down_stage(mb, d_task, ops, w_down, INTER, TAIL, "sh_down")


@gluon.constexpr_function
def triton_next_pow2(n):
    return 1 << (int(n) - 1).bit_length()


__all__ = [
    "LIMIT",
    "NUM_WARPS",
    "REGIONS",
    "SharedOperands",
    "act_stage",
    "down_stage",
    "down_tail",
    "down_tasks",
    "down_weights",
    "gate_up_splits",
    "gate_up_stage",
    "gate_up_tasks",
    "gate_up_weights",
    "inter",
    "shared_stages",
    "stages",
]
