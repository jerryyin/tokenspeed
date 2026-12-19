# Copyright (c) 2026 LightSeek Foundation
# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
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

"""Four-wave 128x256 MXFP8 tile on the preshuffled weight (gfx950).

The prefill rows' large-tile kernel (``mm.py``) runs a 256x256 tile on eight
waves: its 137 KiB of LDS and 248 VGPRs a wave leave one workgroup a CU, so
at short K (DeepSeek V4.1's wq_b and the indexer's wq_b, K = 1,280: ten K
tiles) each tile's prologue (the first copies' latency) and epilogue (the
store) run with no other tile's MFMAs beside them. This tile takes 128 rows
by 256 columns on four waves, each wave all 128 rows of its 64 columns, with
B straight from the (16, 16)-preshuffled weight (``preshuffle.py``) into the
MFMA operand registers. Only A and the UE8M0 scales pass through LDS (about
53 KiB at three stages), and a wave needs at most 256 VGPRs, so two
workgroups share a CU (two waves a SIMD): one's prologue and epilogue run
beside the other's MFMAs, as aiter's ``flydsl_mxpsh_128x256x128`` tile does.

The arithmetic is the 256x256 tile's: the 32x32x64 scaled MFMA with
``k_width`` 16 operands, the K tiles in order into an FP32 accumulator
starting at zero, so every output element sees the same MFMA instructions on
the same operands in the same order and the BF16 result is bitwise the
served tile's (with the row-major or the preshuffled weight).

The contract is the 256x256 tile's at the shapes it is selected for: E4M3
``A [M, K]`` and preshuffled ``B [N, K]``, row-major UE8M0 ``[rows, K/32]``
scales with dword-aligned rows, BF16 or FP16 output, ``M >= 128``, ``N`` a
multiple of 256 and ``K`` a multiple of 256 (whole K tiles, no split). A
ragged last row tile is shifted back to end at row ``M`` (it recomputes
rows its neighbor also writes, with the same values).
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.preshuffle import (
    preshuffled_offsets,
)

cdna4 = gl.amd.cdna4
async_copy = cdna4.async_copy

PSH_BLOCK_M = 128
PSH_BLOCK_N = 256
PSH_BLOCK_K = 128
PSH_NUM_WARPS = 4
# Two workgroups a CU: two waves a SIMD, at most 256 VGPRs a wave.
PSH_WAVES_PER_EU = 2
# Stages of A and its scales in LDS; B's register ring holds the stages in
# flight (PSH_NUM_BUFFERS - 1 K tiles of a wave's B operand). The default
# launch; mm's selection names its own per shape (PshTileConfig).
PSH_NUM_BUFFERS = 3
PSH_NUM_XCDS = 8
PSH_GROUP_SIZE_M = 8
# The fewest stages the ring takes (two: one K tile of B in flight).
PSH_MIN_BUFFERS = 2


class PshTileConfig(NamedTuple):
    """A launch of the 128x256 tile: row tiles grouped over all column tiles
    (``GROUP_SIZE_M``) and LDS stages of A (``NUM_BUFFERS``; B's register
    ring holds ``num_buffers - 1`` K tiles). Neither changes the MFMAs, so
    every config's output is the same bits."""

    group_size_m: int = PSH_GROUP_SIZE_M
    num_buffers: int = PSH_NUM_BUFFERS


PSH_SCALE_GROUP = 32


def _psh_launch_metadata(grid, kernel, args):
    """Expose algorithmic FLOPs and tensor traffic to Proton."""
    m, n, k = args["M"], args["N"], args["K"]
    return {
        "name": kernel.name,
        "flops8": 2 * m * n * k,
        "bytes": m * k
        + n * k
        + (m + n) * (k // PSH_SCALE_GROUP)
        + m * n * args["c_ptr"].element_size(),
    }


@gluon.jit
def _psh_pids(
    pid,
    M,
    N,
    BM: gl.constexpr,
    BN: gl.constexpr,
    GRID_MN,
    NUM_XCDS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
):
    """Give each XCD a contiguous run of program ids, then group
    ``GROUP_SIZE_M`` row tiles over all column tiles (``mm.py``'s order)."""
    num_pid_m = gl.cdiv(M, BM)
    num_pid_n = gl.cdiv(N, BN)
    if NUM_XCDS != 1:
        pids_per_xcd = gl.cdiv(GRID_MN, NUM_XCDS)
        tall_xcds = GRID_MN % NUM_XCDS
        tall_xcds = NUM_XCDS if tall_xcds == 0 else tall_xcds
        xcd = pid % NUM_XCDS
        local_pid = pid // NUM_XCDS
        if xcd < tall_xcds:
            pid = xcd * pids_per_xcd + local_pid
        else:
            pid = (
                tall_xcds * pids_per_xcd
                + (xcd - tall_xcds) * (pids_per_xcd - 1)
                + local_pid
            )
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    return pid_m, pid_n


@gluon.jit
def _psh_issue(
    smem_a_top,
    smem_a_bot,
    smem_as_top,
    smem_as_bot,
    smem_bs,
    a_base,
    as_base,
    bs_base,
    a_off,
    as_off,
    bs_off,
    a_bot_delta,
    as_bot_delta,
    t,
    BLOCK_K: gl.constexpr,
    SCALE_GROUPS: gl.constexpr,
):
    """Copy K tile ``t`` of A (both 64-row halves) and both operands' scales
    into one LDS stage, as one commit group."""
    a_k = t * BLOCK_K
    s_k = t * SCALE_GROUPS
    async_copy.buffer_load_to_shared(smem_as_top, as_base + s_k, as_off)
    async_copy.buffer_load_to_shared(smem_bs, bs_base + s_k, bs_off)
    async_copy.buffer_load_to_shared(smem_a_top, a_base + a_k, a_off)
    async_copy.buffer_load_to_shared(smem_as_bot, as_base + as_bot_delta + s_k, as_off)
    async_copy.buffer_load_to_shared(smem_a_bot, a_base + a_bot_delta + a_k, a_off)
    async_copy.commit_group()


@gluon.jit
def _psh_load_b(b_base, b_off, t, BLOCK_K: gl.constexpr, B_KSTEP: gl.constexpr):
    """K tile ``t`` of the wave's B columns straight into the MFMA operand
    registers: a preshuffled K tile advances 16 bytes a K column
    (``B_KSTEP``), a row-major one 1."""
    return cdna4.buffer_load(b_base + t * (BLOCK_K * B_KSTEP), b_off)


@gluon.jit
def _psh_mma(
    buf_a_top,
    buf_a_bot,
    buf_as_top,
    buf_as_bot,
    buf_bs,
    b,
    acc_top,
    acc_bot,
    dot_a: gl.constexpr,
    scale_a: gl.constexpr,
    scale_b: gl.constexpr,
):
    """Accumulate one K tile into both 64-row halves (32x32x64 scaled MFMAs,
    K in order)."""
    b_s = buf_bs.load(scale_b)
    a_top = buf_a_top.load(dot_a)
    as_top = buf_as_top.load(scale_a)
    acc_top = cdna4.mfma_scaled(a_top, as_top, "e4m3", b, b_s, "e4m3", acc_top)
    a_bot = buf_a_bot.load(dot_a)
    as_bot = buf_as_bot.load(scale_a)
    acc_bot = cdna4.mfma_scaled(a_bot, as_bot, "e4m3", b, b_s, "e4m3", acc_bot)
    return acc_top, acc_bot


# Row-count-derived scalars skip Triton's divisibility specialization so every
# batch shares one binary per shape.
@gluon.jit(launch_metadata=_psh_launch_metadata, do_not_specialize=("M", "GRID_MN"))
def gluon_mm_mxfp8_psh_gfx950(
    a_ptr,
    b_ptr,
    a_scales_ptr,
    b_scales_ptr,
    c_ptr,
    M,
    N,
    K: gl.constexpr,
    stride_am,
    stride_bn,
    stride_asm,
    stride_bsn,
    stride_cm,
    GRID_MN,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
    B_PRESHUFFLED: gl.constexpr = True,
):
    """Four-wave 128x256 E4M3 x preshuffled-E4M3 scaled-MFMA GEMM.

    Waves split the 256 columns (``warps_per_cta`` [1, 4]); each wave reads
    all 128 rows of A from LDS and loads its own B columns into registers.
    K tile ``t``'s A halves and both scale tiles stage through LDS ring slot
    ``t % NUM_BUFFERS`` (async direct-to-LDS copies, one commit group a K
    tile); its B values sit in register ring slot ``t % (NUM_BUFFERS - 1)``,
    loaded ``NUM_BUFFERS - 1`` tiles ahead, straight after the MFMAs that
    read the slot's previous tile. The steady loop is unrolled by the ring
    so every slot keeps its registers.

    ``B_PRESHUFFLED`` False reads a row-major ``B`` the same way (each lane's
    16 K bytes of a row, the wave's loads half of each of 16 rows' 128-byte
    lines): the same MFMA operands, a measurement form.
    """
    WAVES: gl.constexpr = 4
    HALF_M: gl.constexpr = BLOCK_M // 2
    K_TILES: gl.constexpr = K // BLOCK_K
    SCALE_GROUPS: gl.constexpr = BLOCK_K // 32
    RING: gl.constexpr = NUM_BUFFERS - 1
    STEADY: gl.constexpr = K_TILES - RING
    gl.static_assert(BLOCK_M == 128 and BLOCK_N == 256 and BLOCK_K == 128)
    gl.static_assert(K % BLOCK_K == 0 and NUM_BUFFERS >= 2 and STEADY >= 0)

    pid = gl.program_id(axis=0)
    pid_m, pid_n = _psh_pids(
        pid, M, N, BLOCK_M, BLOCK_N, GRID_MN, NUM_XCDS, GROUP_SIZE_M
    )
    m_start = gl.minimum(pid_m * BLOCK_M, M - BLOCK_M)
    n_start = pid_n * BLOCK_N

    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[32, 32, 64],
        transposed=True,
        warps_per_cta=[1, WAVES],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(0, mfma, 16)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mfma, 16)
    scale_a: gl.constexpr = cdna4.get_mfma_scale_layout(dot_a, [HALF_M, SCALE_GROUPS])
    scale_b: gl.constexpr = cdna4.get_mfma_scale_layout(dot_b, [BLOCK_N, SCALE_GROUPS])

    # A half tile [64, 128] on four waves (mm.py's four-wave 128-row half):
    # each wave's direct-to-LDS copy fills one 1 KiB run, padded 16 bytes
    # every 1 KiB.
    gload_a: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [8, 0]],
        lane_bases=[[0, 16], [0, 32], [0, 64], [1, 0], [32, 0], [16, 0]],
        warp_bases=[[2, 0], [4, 0]],
        block_bases=[],
        shape=[HALF_M, BLOCK_K],
    )
    shared_a: gl.constexpr = gl.PaddedSharedLayout(
        [[1024, 16]],
        [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [0, 64],
            [1, 0],
            [32, 0],
            [16, 0],
            [2, 0],
            [4, 0],
            [8, 0],
        ],
        [],
        [HALF_M, BLOCK_K],
    )
    # One dword (four K32 groups of a row) a lane; the A half's 64 rows fill
    # one wave (the other waves' copies are predicated off), B's 256 rows
    # all four.
    gload_scale: gl.constexpr = gl.BlockedLayout([1, 4], [64, 1], [WAVES, 1], [1, 0])
    shared_scale: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])

    smem_a_top = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [NUM_BUFFERS, HALF_M, BLOCK_K], shared_a
    )
    smem_a_bot = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [NUM_BUFFERS, HALF_M, BLOCK_K], shared_a
    )
    smem_as_top = gl.allocate_shared_memory(
        a_scales_ptr.dtype.element_ty, [NUM_BUFFERS, HALF_M, SCALE_GROUPS], shared_scale
    )
    smem_as_bot = gl.allocate_shared_memory(
        a_scales_ptr.dtype.element_ty, [NUM_BUFFERS, HALF_M, SCALE_GROUPS], shared_scale
    )
    smem_bs = gl.allocate_shared_memory(
        b_scales_ptr.dtype.element_ty,
        [NUM_BUFFERS, BLOCK_N, SCALE_GROUPS],
        shared_scale,
    )

    # Copy offsets (the tile's first row and column folded into the bases).
    offs_am = gl.arange(0, HALF_M, gl.SliceLayout(1, gload_a))
    offs_ak = gl.arange(0, BLOCK_K, gl.SliceLayout(0, gload_a))
    a_off = offs_am[:, None] * stride_am + offs_ak[None, :]
    a_off = gl.max_contiguous(gl.multiple_of(a_off, [1, 16]), [1, 16])
    a_base = a_ptr + m_start * stride_am
    a_bot_delta = HALF_M * stride_am

    offs_sm = gl.arange(0, HALF_M, gl.SliceLayout(1, gload_scale))
    offs_sg = gl.arange(0, SCALE_GROUPS, gl.SliceLayout(0, gload_scale))
    as_off = gl.multiple_of(
        gl.multiple_of(offs_sm * stride_asm, 4)[:, None] + offs_sg[None, :], [1, 4]
    )
    # The launcher checks dword-aligned scale rows and bases.
    as_base = a_scales_ptr + gl.multiple_of(m_start * stride_asm, 4)
    as_bot_delta = HALF_M * stride_asm
    offs_sn = gl.arange(0, BLOCK_N, gl.SliceLayout(1, gload_scale))
    bs_off = gl.multiple_of(
        gl.multiple_of(offs_sn * stride_bsn, 4)[:, None] + offs_sg[None, :], [1, 4]
    )
    bs_base = b_scales_ptr + gl.multiple_of(n_start * stride_bsn, 4)

    # B in the MFMA operand layout: every 16 K bytes of a row are contiguous
    # in the preshuffled weight; n_start is a whole 16-row group, whose rows
    # start n_start * stride_bn bytes in.
    r_bn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, dot_b))
    r_bk = gl.arange(0, BLOCK_K, gl.SliceLayout(1, dot_b))
    if B_PRESHUFFLED:
        b_off = preshuffled_offsets(r_bn[None, :], r_bk[:, None], stride_bn)
    else:
        b_off = r_bn[None, :] * stride_bn + r_bk[:, None]
        b_off = gl.max_contiguous(gl.multiple_of(b_off, [16, 1]), [16, 1])
    B_KSTEP: gl.constexpr = 16 if B_PRESHUFFLED else 1
    b_base = b_ptr + n_start * stride_bn

    # Fill: RING stages of copies, their B tiles in the register ring.
    ring = ()
    for s in gl.static_range(RING):
        _psh_issue(
            smem_a_top.index(s),
            smem_a_bot.index(s),
            smem_as_top.index(s),
            smem_as_bot.index(s),
            smem_bs.index(s),
            a_base,
            as_base,
            bs_base,
            a_off,
            as_off,
            bs_off,
            a_bot_delta,
            as_bot_delta,
            s,
            BLOCK_K,
            SCALE_GROUPS,
        )
        ring = ring + (_psh_load_b(b_base, b_off, s, BLOCK_K, B_KSTEP),)

    acc_top = gl.zeros((HALF_M, BLOCK_N), gl.float32, mfma)
    acc_bot = gl.zeros((HALF_M, BLOCK_N), gl.float32, mfma)

    # Steady state: wait for tile t, issue tile t + RING, accumulate tile t,
    # then load tile t + RING's B into the slot tile t's MFMAs just read.
    STEADY_MAIN: gl.constexpr = STEADY - STEADY % RING
    for base in range(0, STEADY_MAIN, RING):
        for j in gl.static_range(RING):
            t = base + j
            async_copy.wait_group(NUM_BUFFERS - 2)
            nxt = t + RING
            _psh_issue(
                smem_a_top.index(nxt % NUM_BUFFERS),
                smem_a_bot.index(nxt % NUM_BUFFERS),
                smem_as_top.index(nxt % NUM_BUFFERS),
                smem_as_bot.index(nxt % NUM_BUFFERS),
                smem_bs.index(nxt % NUM_BUFFERS),
                a_base,
                as_base,
                bs_base,
                a_off,
                as_off,
                bs_off,
                a_bot_delta,
                as_bot_delta,
                nxt,
                BLOCK_K,
                SCALE_GROUPS,
            )
            acc_top, acc_bot = _psh_mma(
                smem_a_top.index(t % NUM_BUFFERS),
                smem_a_bot.index(t % NUM_BUFFERS),
                smem_as_top.index(t % NUM_BUFFERS),
                smem_as_bot.index(t % NUM_BUFFERS),
                smem_bs.index(t % NUM_BUFFERS),
                ring[j],
                acc_top,
                acc_bot,
                dot_a,
                scale_a,
                scale_b,
            )
            ring = (
                ring[:j]
                + (_psh_load_b(b_base, b_off, nxt, BLOCK_K, B_KSTEP),)
                + ring[j + 1 :]
            )
    for j in gl.static_range(STEADY % RING):
        t = STEADY_MAIN + j
        async_copy.wait_group(NUM_BUFFERS - 2)
        nxt = t + RING
        _psh_issue(
            smem_a_top.index(nxt % NUM_BUFFERS),
            smem_a_bot.index(nxt % NUM_BUFFERS),
            smem_as_top.index(nxt % NUM_BUFFERS),
            smem_as_bot.index(nxt % NUM_BUFFERS),
            smem_bs.index(nxt % NUM_BUFFERS),
            a_base,
            as_base,
            bs_base,
            a_off,
            as_off,
            bs_off,
            a_bot_delta,
            as_bot_delta,
            nxt,
            BLOCK_K,
            SCALE_GROUPS,
        )
        acc_top, acc_bot = _psh_mma(
            smem_a_top.index(t % NUM_BUFFERS),
            smem_a_bot.index(t % NUM_BUFFERS),
            smem_as_top.index(t % NUM_BUFFERS),
            smem_as_bot.index(t % NUM_BUFFERS),
            smem_bs.index(t % NUM_BUFFERS),
            ring[j],
            acc_top,
            acc_bot,
            dot_a,
            scale_a,
            scale_b,
        )
        ring = (
            ring[:j]
            + (_psh_load_b(b_base, b_off, nxt, BLOCK_K, B_KSTEP),)
            + ring[j + 1 :]
        )
    # Drain: the last RING tiles, no more copies.
    for e in gl.static_range(RING):
        t = STEADY + e
        async_copy.wait_group(NUM_BUFFERS - 2 - e)
        acc_top, acc_bot = _psh_mma(
            smem_a_top.index(t % NUM_BUFFERS),
            smem_a_bot.index(t % NUM_BUFFERS),
            smem_as_top.index(t % NUM_BUFFERS),
            smem_as_bot.index(t % NUM_BUFFERS),
            smem_bs.index(t % NUM_BUFFERS),
            ring[(STEADY + e) % RING],
            acc_top,
            acc_bot,
            dot_a,
            scale_a,
            scale_b,
        )

    # Store each 64-row half through LDS (the operand stages are dead) so a
    # lane writes 16 bytes of a row: [64, 256] on four waves, 2 rows x 256
    # columns a wave instruction.
    store_layout: gl.constexpr = gl.BlockedLayout([1, 8], [2, 32], [WAVES, 1], [1, 0])
    offs_cm = gl.arange(0, HALF_M, gl.SliceLayout(1, store_layout))
    offs_cn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, store_layout))
    c_off = offs_cm[:, None] * stride_cm + offs_cn[None, :]
    c_top = c_ptr + m_start * stride_cm + n_start
    c_bot = c_top + HALF_M * stride_cm
    cdna4.buffer_store(
        gl.convert_layout(acc_top.to(c_ptr.dtype.element_ty), store_layout),
        c_top,
        c_off,
    )
    cdna4.buffer_store(
        gl.convert_layout(acc_bot.to(c_ptr.dtype.element_ty), store_layout),
        c_bot,
        c_off,
    )


def supports_psh_tile_shape(m: int, n: int, k: int) -> bool:
    """Whether the 128x256 preshuffled tile covers ``[m, k] x [n, k]``: at
    least one row tile, whole 256-column tiles and whole K-tile pairs (the
    256x256 tile's even K walk, so no K shift), with every operand and the
    output inside 32-bit element offsets (the tile's bases are int32)."""
    return (
        m >= PSH_BLOCK_M
        and n > 0
        and n % PSH_BLOCK_N == 0
        and k >= PSH_NUM_BUFFERS * PSH_BLOCK_K
        and k % (2 * PSH_BLOCK_K) == 0
        and max(m * k, n * k, m * n) < 2**31
    )


def psh_tile_operands_aligned(a_scales: torch.Tensor, b_scales: torch.Tensor) -> bool:
    """The scale copies move a dword a lane: K-contiguous scale rows whose
    strides and bases are dword aligned (the 256x256 tile's async-scale
    condition)."""
    return all(
        scale.stride(1) == 1 and scale.stride(0) % 4 == 0 and scale.data_ptr() % 4 == 0
        for scale in (a_scales, b_scales)
    )


def launch_gluon_mm_mxfp8_psh_gfx950(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scales: torch.Tensor,
    B_scales: torch.Tensor,
    out: torch.Tensor,
    *,
    b_preshuffled: bool = True,
    config: PshTileConfig = PshTileConfig(),
) -> torch.Tensor:
    """``out = A @ B.T`` with UE8M0 K32 scales on the preshuffled ``B``.

    The caller (``mm.launch_gluon_mm_mxfp8_gfx950``) has validated the
    operands, scales and output; this checks the tile's own conditions.
    ``b_preshuffled`` False reads a row-major ``B`` (the kernel's
    measurement form; ``mm`` selects the tile for a preshuffled weight only).
    ``config`` is the launch's row grouping and stages.
    """
    if config.num_buffers < PSH_MIN_BUFFERS or config.group_size_m < 1:
        raise ValueError(f"invalid 128x256 preshuffled MXFP8 tile config {config}")
    m, k = A.shape
    n = B.shape[0]
    if not supports_psh_tile_shape(m, n, k):
        raise ValueError(
            f"the 128x256 preshuffled MXFP8 tile does not cover M={m}, N={n}, K={k}"
        )
    if not B.is_contiguous() or not psh_tile_operands_aligned(A_scales, B_scales):
        raise ValueError(
            "the 128x256 preshuffled MXFP8 tile needs a contiguous preshuffled B "
            "and dword-aligned K-contiguous scale rows"
        )
    if A.stride(0) % 16 or A.data_ptr() % 16:
        raise ValueError("the 128x256 preshuffled MXFP8 tile needs 16-byte A rows")
    grid_mn = triton.cdiv(m, PSH_BLOCK_M) * (n // PSH_BLOCK_N)
    gluon_mm_mxfp8_psh_gfx950[(grid_mn,)](
        A,
        B,
        A_scales,
        B_scales,
        out,
        m,
        n,
        k,
        A.stride(0),
        B.stride(0),
        A_scales.stride(0),
        B_scales.stride(0),
        out.stride(0),
        grid_mn,
        BLOCK_M=PSH_BLOCK_M,
        BLOCK_N=PSH_BLOCK_N,
        BLOCK_K=PSH_BLOCK_K,
        NUM_BUFFERS=config.num_buffers,
        NUM_XCDS=PSH_NUM_XCDS,
        GROUP_SIZE_M=config.group_size_m,
        B_PRESHUFFLED=b_preshuffled,
        num_warps=PSH_NUM_WARPS,
        waves_per_eu=PSH_WAVES_PER_EU,
        llvm_fn_attrs=(("amdgpu-agpr-alloc", "0,0"),),
    )
    return out


__all__ = [
    "PshTileConfig",
    "PSH_BLOCK_M",
    "PSH_BLOCK_N",
    "gluon_mm_mxfp8_psh_gfx950",
    "launch_gluon_mm_mxfp8_psh_gfx950",
    "psh_tile_operands_aligned",
    "supports_psh_tile_shape",
]
