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

"""Small-M (decode) MXFP8 GEMM for gfx950.

Computes ``A @ B.T`` for E4M3 ``A [M, K]`` and ``B [N, K]`` with native
UE8M0 K32 scales or arbitrary FP32 K128 block scales. Both use FP32
accumulation; the FP32-scale contract produces BF16 output. Decode GEMMs
stream the weight once while the activation stays in L2,
so the kernel is organized around weight bandwidth: small N tiles, optional
split-K to occupy every CU, and a multi-buffered async global-to-LDS pipeline.

For native UE8M0, each K tile runs the scaled FP8 MFMA, which applies the
row and column E8M0 scales of every 32-value group in hardware, as the
large-tile MXFP8 GEMM does. The FP32-scale specialization runs the same FP8
K128 MFMAs unscaled and applies activation then weight scales to each
partial.
"""

from __future__ import annotations

import math
import os

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options, wait_vmem
from tokenspeed_kernel_amd._scratch import stream_scratch
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.preshuffle import (
    preshuffled_b_copy_layout,
    preshuffled_b_shared_layout,
    preshuffled_offsets,
    supports_preshuffled_mxfp8_weight,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.splitk import check_splitk_counters

cdna4 = gl.amd.cdna4
async_copy = cdna4.async_copy

MXFP8_SCALE_GROUP = 32
SCALE_GROUP = gl.constexpr(MXFP8_SCALE_GROUP)
_SUPPORTED_OUTPUT_DTYPES = {torch.float16, torch.bfloat16}


def _mxfp8_decode_launch_metadata(grid, kernel, args):
    """Expose algorithmic FLOPs and tensor traffic to Proton."""
    m, n, k = args["M"], args["N"], args["K"]
    scale_values = (
        4 * (m + triton.cdiv(n, 128)) * triton.cdiv(k, 128)
        if args.get("FP32_SCALES", False)
        else (m + n) * (k // MXFP8_SCALE_GROUP)
    )
    split_k = args["SPLIT_K"]
    partial_bytes = 0
    if split_k > 1:
        # Every split writes its FP32 tile; the last split reads them back.
        partial_bytes = 2 * split_k * m * n * 4
    return {
        "name": kernel.name,
        "flops8": 2 * m * n * k,
        "bytes": m * k
        + n * k
        + scale_values
        + m * n * args["c_ptr"].element_size()
        + partial_bytes,
    }


@gluon.constexpr_function
def _operand_shared_layout(dot_layout, shape, dtype, k_dim):
    """K-contiguous padded LDS layout for one MFMA operand tile.

    Prefer the compiler's conflict-free padded layout. It does not cover
    16-wide tiles; those use an identity layout padded every 1 KiB, the
    smallest interval a 64-lane x 16-byte direct-to-LDS copy accepts.
    """
    layout = cdna4.compute_efficient_padded_shared_layout(
        dot_layout, shape, dtype, True
    )
    if layout is None:
        order = [1, 0] if k_dim == 1 else [0, 1]
        layout = gl.PaddedSharedLayout.with_identity_for([[1024, 16]], shape, order)
    return layout


@gluon.constexpr_function
def _copy_layout(shared_layout, shape, num_warps):
    """Global-load layout whose warps each fill one contiguous 1 KiB LDS run.

    Direct-to-LDS copies on gfx950 write one contiguous run per warp, so the
    distributed layout follows the shared layout's own address bits: four
    register bits form each lane's 16-byte vector, the next six bits the
    lanes, then the warps; the rest become extra registers. A tile smaller
    than all warps leaves the surplus warps replicated (predicated off).
    """
    bases = [list(b) for b in shared_layout.offset_bases]
    warp_bits = num_warps.bit_length() - 1
    reg_bases = bases[:4]
    lane_bases = bases[4:10]
    warp_bases = bases[10 : 10 + warp_bits]
    reg_bases += bases[10 + warp_bits :]
    while len(warp_bases) < warp_bits:
        warp_bases.append([0, 0])
    return gl.DistributedLinearLayout(
        reg_bases=reg_bases,
        lane_bases=lane_bases,
        warp_bases=warp_bases,
        block_bases=[],
        shape=shape,
    )


@gluon.constexpr_function
def _scale_copy_layout(rows, groups, num_warps):
    """Direct-to-LDS copy layout of one ``[rows, groups]`` UE8M0 scale tile.

    Direct-to-LDS loads on gfx950 move at least 32 bits a lane, so each lane
    owns four adjacent group bytes of one row (one dword); the lanes then
    cover the row's dwords and the rows. Lanes and waves past the tile are
    replicated and predicated off by the lowering.
    """
    dwords = groups // 4
    return gl.BlockedLayout([1, 4], [64 // dwords, dwords], [num_warps, 1], [1, 0])


@gluon.constexpr_function
def _lcm(a, b):
    """The least common multiple of two positive constexpr ints."""
    return a * b // math.gcd(a, b)


@gluon.jit
def _remap_xcd(pid, num_programs, NUM_XCDS: gl.constexpr):
    # Hardware dispatches program i to XCD i % NUM_XCDS; give each XCD a
    # contiguous range of program ids instead.
    pids_per_xcd = (num_programs + NUM_XCDS - 1) // NUM_XCDS
    tall_xcds = num_programs % NUM_XCDS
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
    return pid


@gluon.jit
def _issue_stage(
    smem_a,
    smem_b,
    smem_as,
    smem_bs,
    a_ptr,
    b_ptr,
    a_scales_ptr,
    b_scales_ptr,
    a_offsets,
    b_offsets,
    as_offsets,
    bs_offsets,
    as_copy,
    bs_copy,
    b_reg_offsets,
    a_k_offs,
    b_k_offs,
    a_row_mask,
    as_cols,
    bs_cols,
    k0,
    k_begin,
    K: gl.constexpr,
    K_TAIL: gl.constexpr,
    GROUPS_PER_TILE: gl.constexpr,
    FP32_SCALES: gl.constexpr,
    ALIGNED_VALUES: gl.constexpr,
    LDS_A: gl.constexpr,
    LDS_B: gl.constexpr,
    B_DIRECT: gl.constexpr,
    B_KSTEP: gl.constexpr,
    stride_ask,
    stride_bsk,
    LOAD_B: gl.constexpr = True,
    STAGE_SCALES: gl.constexpr = True,
):
    """Start loading one K tile: scales into registers or LDS, values into LDS.

    UE8M0 scales load as one [rows, BLOCK_K / 32] tile per operand in the
    scaled MFMA's scale layout. FP32 scales load one row-scale vector for A
    and one column-scale vector for B per 128-value group, laid out like the
    accumulator's rows and columns. Scales go first: loads retire in issue
    order, so the wait for this tile's values also covers its scales.

    With ``LDS_A`` (``LDS_B``) the operand's UE8M0 tile is instead copied
    into the stage's LDS scale buffer by dword direct-to-LDS loads at
    ``as_copy`` (``bs_copy``), committed with its values (one VMEM
    instruction a wave in place of a byte load per scale register), and
    ``_mma_tile`` reads it back; its returned scale is a placeholder 0.

    With ``B_DIRECT`` the B values load straight into the MFMA operand
    registers at ``b_reg_offsets`` (16-byte loads, after the stage's A copy)
    and return as the third value, unless ``LOAD_B`` is off (the caller then
    loads them with ``_load_b``: the third value is a placeholder 0);
    otherwise B is copied into ``smem_b`` and only the scales return.

    With ``STAGE_SCALES`` off an LDS-staged operand's scales are not copied
    here: the caller copies several K tiles' scales at once
    (``_issue_scale_chunk``, ``SCALE_CHUNK``).
    """
    # Advance the scalar base pointers rather than the per-lane offsets, so a
    # runtime K loop adds nothing per lane and keeps no extra offset vectors.
    GROUP_SIZE: gl.constexpr = 128 if FP32_SCALES else SCALE_GROUP
    kg = k0 // GROUP_SIZE
    # An LDS-staged operand returns a placeholder: _mma_tile reads LDS.
    a_s = 0
    b_s = 0
    b_v = 0
    if FP32_SCALES:
        a_s = ()
        b_s = ()
        for g in gl.static_range(GROUPS_PER_TILE):
            group = kg + g
            if K_TAIL:
                group = gl.minimum(group, (K - 1) // 128 - k_begin // 128)
            a_s = a_s + (
                cdna4.buffer_load(a_scales_ptr, as_offsets + group * stride_ask),
            )
            b_s = b_s + (
                cdna4.buffer_load(b_scales_ptr, bs_offsets + group * stride_bsk),
            )
    elif K_TAIL:
        # Groups past K load scale 1.0 (code 127) for their zero-filled
        # values: a byte read past the row could be NaN (0xFF) or past the
        # allocation.
        a_s = cdna4.buffer_load(
            a_scales_ptr + kg,
            as_offsets,
            mask=as_cols + kg < K // SCALE_GROUP,
            other=127,
        )
        b_s = cdna4.buffer_load(
            b_scales_ptr + kg,
            bs_offsets,
            mask=bs_cols + kg < K // SCALE_GROUP,
            other=127,
        )
    else:
        if LDS_A:
            if STAGE_SCALES:
                async_copy.buffer_load_to_shared(smem_as, a_scales_ptr, as_copy + kg)
        else:
            a_s = cdna4.buffer_load(a_scales_ptr + kg, as_offsets)
        if LDS_B:
            if STAGE_SCALES:
                async_copy.buffer_load_to_shared(smem_bs, b_scales_ptr, bs_copy + kg)
        else:
            b_s = cdna4.buffer_load(b_scales_ptr + kg, bs_offsets)
    if not ALIGNED_VALUES:
        smem_a.store(
            cdna4.buffer_load(
                a_ptr + k0,
                a_offsets,
                mask=a_row_mask & (a_k_offs + k0 < K)[None, :],
                other=0.0,
            )
        )
        smem_b.store(
            cdna4.buffer_load(
                b_ptr + k0 * B_KSTEP,
                b_offsets,
                mask=(b_k_offs + k0 < K)[:, None],
                other=0.0,
            )
        )
    elif K_TAIL:
        # Zero both operands past K: an unmasked B tail would read the next
        # row, and zero times a NaN code would poison the accumulator.
        async_copy.buffer_load_to_shared(
            smem_a,
            a_ptr + k0,
            a_offsets,
            mask=a_row_mask & (a_k_offs + k0 < K)[None, :],
        )
        async_copy.buffer_load_to_shared(
            smem_b,
            b_ptr + k0 * B_KSTEP,
            b_offsets,
            mask=(b_k_offs + k0 < K)[:, None],
        )
    else:
        async_copy.buffer_load_to_shared(smem_a, a_ptr + k0, a_offsets, mask=a_row_mask)
        if not B_DIRECT:
            async_copy.buffer_load_to_shared(smem_b, b_ptr + k0 * B_KSTEP, b_offsets)
    async_copy.commit_group()
    if B_DIRECT:
        if LOAD_B:
            b_v = _load_b(b_ptr, k0, b_reg_offsets, B_KSTEP)
        stage = (a_s, b_s, b_v)
    else:
        # Two values, as before B_DIRECT: a third loop-carried placeholder
        # changes the row-major kernels' register allocation.
        stage = (a_s, b_s)
    return stage


@gluon.jit
def _issue_scale_chunk(
    smem_as, smem_bs, a_scales_ptr, b_scales_ptr, as_copy, bs_copy, kg
):
    """Copy ``SCALE_CHUNK`` K tiles of both operands' UE8M0 scales into one
    LDS chunk slot (``[rows, SCALE_CHUNK * BLOCK_K / 32]`` each), starting at
    scale group ``kg``. Uncommitted: the copies join the caller's next
    ``commit_group``, so the wait for that stage also covers them."""
    async_copy.buffer_load_to_shared(smem_as, a_scales_ptr, as_copy + kg)
    async_copy.buffer_load_to_shared(smem_bs, b_scales_ptr, bs_copy + kg)


@gluon.jit
def _chunked_step(
    t,
    j: gl.constexpr,
    slot,
    ISSUE_CHUNK: gl.constexpr,
    stage,
    acc,
    smem_a,
    smem_b,
    smem_as,
    smem_bs,
    a_ptr,
    b_ptr,
    a_scales_ptr,
    b_scales_ptr,
    a_offsets,
    b_offsets,
    as_offsets,
    bs_offsets,
    as_copy,
    bs_copy,
    a_k_offs,
    b_k_offs,
    a_row_mask,
    as_cols,
    bs_cols,
    k_begin,
    K: gl.constexpr,
    K_TAIL: gl.constexpr,
    GROUPS_PER_TILE: gl.constexpr,
    ALIGNED_VALUES: gl.constexpr,
    B_KSTEP: gl.constexpr,
    stride_ask,
    stride_bsk,
    dot_a: gl.constexpr,
    dot_b: gl.constexpr,
    mfma: gl.constexpr,
    scale_a: gl.constexpr,
    scale_b: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    SCALE_CHUNK: gl.constexpr,
):
    """One steady-state step of the chunked-scale pipeline (B through LDS).

    K tile ``t`` is tile ``j`` of its scale chunk, held in chunk slot
    ``slot``. With ``ISSUE_CHUNK`` (``j == 0``) the step first copies the next
    chunk's scales into the other slot, in the commit group of the stage it
    issues, ``t + NUM_BUFFERS - 1``, which completes before the next chunk's
    first tile ``t + SCALE_CHUNK`` is read (``SCALE_CHUNK >= NUM_BUFFERS -
    1``). The other slot's last reader, tile ``t - 1``, finished before the
    workgroup barrier that precedes this step's copies.
    """
    SCALE_GROUPS: gl.constexpr = BLOCK_K // SCALE_GROUP
    async_copy.wait_group(NUM_BUFFERS - 2)
    a_s, b_s = stage
    issue = t + NUM_BUFFERS - 1
    if ISSUE_CHUNK:
        _issue_scale_chunk(
            smem_as.index(1 - slot),
            smem_bs.index(1 - slot),
            a_scales_ptr,
            b_scales_ptr,
            as_copy,
            bs_copy,
            (t + SCALE_CHUNK) * SCALE_GROUPS,
        )
    nxt = _issue_stage(
        smem_a.index(issue % NUM_BUFFERS),
        smem_b.index(issue % NUM_BUFFERS),
        smem_as,
        smem_bs,
        a_ptr,
        b_ptr,
        a_scales_ptr,
        b_scales_ptr,
        a_offsets,
        b_offsets,
        as_offsets,
        bs_offsets,
        as_copy,
        bs_copy,
        0,
        a_k_offs,
        b_k_offs,
        a_row_mask,
        as_cols,
        bs_cols,
        issue * BLOCK_K,
        k_begin,
        K,
        K_TAIL,
        GROUPS_PER_TILE,
        False,
        ALIGNED_VALUES,
        True,
        True,
        False,
        B_KSTEP,
        stride_ask,
        stride_bsk,
        True,
        False,
    )
    acc = _mma_tile(
        smem_a.index(t % NUM_BUFFERS),
        smem_b.index(t % NUM_BUFFERS),
        smem_as.index(slot).slice(j * SCALE_GROUPS, SCALE_GROUPS, dim=1),
        smem_bs.index(slot).slice(j * SCALE_GROUPS, SCALE_GROUPS, dim=1),
        a_s,
        b_s,
        0,
        acc,
        dot_a,
        dot_b,
        mfma,
        scale_a,
        scale_b,
        BLOCK_M,
        BLOCK_N,
        GROUPS_PER_TILE,
        False,
        True,
        True,
        False,
    )
    return acc, nxt


@gluon.jit
def _load_b(b_ptr, k0, b_reg_offsets, B_KSTEP: gl.constexpr):
    """One K tile of B straight into the MFMA operand registers."""
    return cdna4.buffer_load(b_ptr + k0 * B_KSTEP, b_reg_offsets)


@gluon.jit
def _mma_tile(
    buf_a,
    buf_b,
    buf_as,
    buf_bs,
    a_s,
    b_s,
    b_v,
    acc,
    dot_a: gl.constexpr,
    dot_b: gl.constexpr,
    mfma: gl.constexpr,
    scale_a: gl.constexpr,
    scale_b: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    GROUPS_PER_TILE: gl.constexpr,
    FP32_SCALES: gl.constexpr,
    LDS_A: gl.constexpr,
    LDS_B: gl.constexpr,
    B_DIRECT: gl.constexpr,
):
    """Accumulate one K tile with the arithmetic of its scale contract.

    ``LDS_A`` (``LDS_B``) reads the operand's UE8M0 scales from its LDS stage
    ``buf_as`` (``buf_bs``) in the scaled MFMA's scale layout; otherwise
    ``a_s`` (``b_s``) holds them in registers. ``B_DIRECT`` takes the B
    values from the registers ``b_v`` instead of ``buf_b``.
    """
    if LDS_A:
        a_s = buf_as.load(scale_a)
    if LDS_B:
        b_s = buf_bs.load(scale_b)
    if FP32_SCALES:
        for g in gl.static_range(GROUPS_PER_TILE):
            a = buf_a.slice(g * 128, 128, dim=1).load(dot_a)
            b = buf_b.slice(g * 128, 128, dim=0).load(dot_b)
            partial = cdna4.mfma_scaled(
                a,
                None,
                "e4m3",
                b,
                None,
                "e4m3",
                gl.zeros((BLOCK_M, BLOCK_N), gl.float32, mfma),
            )
            acc = gl.fma(partial * a_s[g][:, None], b_s[g][None, :], acc)
    else:
        if B_DIRECT:
            acc = cdna4.mfma_scaled(
                buf_a.load(dot_a), a_s, "e4m3", b_v, b_s, "e4m3", acc
            )
        else:
            acc = cdna4.mfma_scaled(
                buf_a.load(dot_a), a_s, "e4m3", buf_b.load(dot_b), b_s, "e4m3", acc
            )
    return acc


@gluon.jit
def _pipeline_step(
    t,
    stage,
    acc,
    smem_a,
    smem_b,
    smem_as,
    smem_bs,
    a_ptr,
    b_ptr,
    a_scales_ptr,
    b_scales_ptr,
    a_offsets,
    b_offsets,
    as_offsets,
    bs_offsets,
    as_copy,
    bs_copy,
    b_reg_offsets,
    a_k_offs,
    b_k_offs,
    a_row_mask,
    as_cols,
    bs_cols,
    k_begin,
    K: gl.constexpr,
    K_TAIL: gl.constexpr,
    GROUPS_PER_TILE: gl.constexpr,
    FP32_SCALES: gl.constexpr,
    ALIGNED_VALUES: gl.constexpr,
    LDS_A: gl.constexpr,
    LDS_B: gl.constexpr,
    B_DIRECT: gl.constexpr,
    B_KSTEP: gl.constexpr,
    stride_ask,
    stride_bsk,
    dot_a: gl.constexpr,
    dot_b: gl.constexpr,
    mfma: gl.constexpr,
    scale_a: gl.constexpr,
    scale_b: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    SCALE_CHUNK: gl.constexpr = 1,
    j: gl.constexpr = 0,
    slot=0,
    ISSUE_CHUNK: gl.constexpr = False,
    B_EARLY: gl.constexpr = False,
    STEP_FENCE: gl.constexpr = False,
    READS_FIRST: gl.constexpr = True,
):
    """One steady-state step: wait for K tile ``t`` (its registers in
    ``stage``), issue tile ``t + NUM_BUFFERS - 1``, accumulate tile ``t``
    (then, with ``B_DIRECT``, load the issued tile's B into the freed
    registers). Every step issues one stage, so NUM_BUFFERS - 2 stay in
    flight.

    With ``SCALE_CHUNK`` > 1 the scales come from chunk slot ``slot`` (tile
    ``j`` of its chunk) and ``ISSUE_CHUNK`` first copies the next chunk into
    the other slot, as ``_chunked_step`` does for B through LDS.

    With ``B_DIRECT`` the step runs aiter's ``bmm_a8w8_mxscale`` order
    instead (``_direct_b_step``): tile ``t``'s LDS reads first, then the
    copies, then the MFMAs. ``READS_FIRST`` False keeps the copies-first
    order below for it too (``TOKENSPEED_MXFP8_DIRECT_B_READS_FIRST=0``)."""
    if B_DIRECT and READS_FIRST:
        return _direct_b_step(
            t,
            stage,
            acc,
            smem_a,
            smem_as,
            smem_bs,
            a_ptr,
            b_ptr,
            a_scales_ptr,
            b_scales_ptr,
            a_offsets,
            as_copy,
            bs_copy,
            b_reg_offsets,
            a_row_mask,
            B_KSTEP,
            dot_a,
            scale_a,
            scale_b,
            BLOCK_K,
            NUM_BUFFERS,
            SCALE_CHUNK,
            j,
            slot,
            ISSUE_CHUNK,
            B_EARLY,
            STEP_FENCE,
        )
    SCALE_GROUPS: gl.constexpr = BLOCK_K // SCALE_GROUP
    async_copy.wait_group(NUM_BUFFERS - 2)
    a_s, b_s, b_v = stage
    issue = t + NUM_BUFFERS - 1
    if ISSUE_CHUNK:
        _issue_scale_chunk(
            smem_as.index(1 - slot),
            smem_bs.index(1 - slot),
            a_scales_ptr,
            b_scales_ptr,
            as_copy,
            bs_copy,
            (t + SCALE_CHUNK) * SCALE_GROUPS,
        )
    if SCALE_CHUNK > 1:
        stage_as = smem_as
        stage_bs = smem_bs
    else:
        stage_as = smem_as.index(issue % NUM_BUFFERS)
        stage_bs = smem_bs.index(issue % NUM_BUFFERS)
    nxt = _issue_stage(
        smem_a.index(issue % NUM_BUFFERS),
        smem_b.index(issue % NUM_BUFFERS),
        stage_as,
        stage_bs,
        a_ptr,
        b_ptr,
        a_scales_ptr,
        b_scales_ptr,
        a_offsets,
        b_offsets,
        as_offsets,
        bs_offsets,
        as_copy,
        bs_copy,
        b_reg_offsets,
        a_k_offs,
        b_k_offs,
        a_row_mask,
        as_cols,
        bs_cols,
        issue * BLOCK_K,
        k_begin,
        K,
        K_TAIL,
        GROUPS_PER_TILE,
        FP32_SCALES,
        ALIGNED_VALUES,
        LDS_A,
        LDS_B,
        B_DIRECT,
        B_KSTEP,
        stride_ask,
        stride_bsk,
        False,
        SCALE_CHUNK == 1,
    )
    if SCALE_CHUNK > 1:
        buf_as = smem_as.index(slot).slice(j * SCALE_GROUPS, SCALE_GROUPS, dim=1)
        buf_bs = smem_bs.index(slot).slice(j * SCALE_GROUPS, SCALE_GROUPS, dim=1)
    else:
        buf_as = smem_as.index(t % NUM_BUFFERS)
        buf_bs = smem_bs.index(t % NUM_BUFFERS)
    acc = _mma_tile(
        smem_a.index(t % NUM_BUFFERS),
        smem_b.index(t % NUM_BUFFERS),
        buf_as,
        buf_bs,
        a_s,
        b_s,
        b_v,
        acc,
        dot_a,
        dot_b,
        mfma,
        scale_a,
        scale_b,
        BLOCK_M,
        BLOCK_N,
        GROUPS_PER_TILE,
        FP32_SCALES,
        LDS_A,
        LDS_B,
        B_DIRECT,
    )
    if B_DIRECT:
        # After the MFMA that read this slot's registers, so the load can
        # write them in place (no copy, no wait for loads in flight).
        a_n, b_n, _ = nxt
        nxt = (a_n, b_n, _load_b(b_ptr, issue * BLOCK_K, b_reg_offsets, B_KSTEP))
    return acc, nxt


@gluon.jit
def _direct_b_step(
    t,
    stage,
    acc,
    smem_a,
    smem_as,
    smem_bs,
    a_ptr,
    b_ptr,
    a_scales_ptr,
    b_scales_ptr,
    a_offsets,
    as_copy,
    bs_copy,
    b_reg_offsets,
    a_row_mask,
    B_KSTEP: gl.constexpr,
    dot_a: gl.constexpr,
    scale_a: gl.constexpr,
    scale_b: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    SCALE_CHUNK: gl.constexpr,
    j: gl.constexpr,
    slot,
    ISSUE_CHUNK: gl.constexpr,
    B_EARLY: gl.constexpr = False,
    STEP_FENCE: gl.constexpr = False,
):
    """One steady-state step with B straight to registers, in aiter's
    ``bmm_a8w8_mxscale`` order: wait for K tile ``t`` (and the workgroup
    barrier that publishes its A stage), at a chunk's first tile copy the
    next scale chunk, read all of tile ``t``'s A values and both operands'
    scales out of LDS, then issue stage ``t + NUM_BUFFERS - 1``'s A copy,
    then run the tile's MFMAs, then load the issued tile's B into the
    registers the MFMAs freed (``stage``'s ring slot).

    Reading before copying keeps every LDS read of the tile in one burst
    whose latency the copies' issue covers, where the copies-first order
    left the compiler reading two A fragments at a time just ahead of their
    MFMAs (an exposed LDS round trip every two MFMAs, ``lgkmcnt`` waits),
    and it keeps a chunk's extra barrier (the slot copy against the reads)
    off any LDS read in flight. The stage the A copy overwrites, and the
    scale slot the chunk copy overwrites, were last read in step ``t - 1``,
    before this step's barrier. The MFMA operands, their scales and order are
    those of ``_mma_tile``: results are bitwise.

    With ``B_EARLY`` the issued tile's B loads first, right after the wait,
    into a ring slot of its own (the register ring has one slot more than
    the stages in flight, aiter's ``b_ahead + 1`` sets): ``stage`` is then
    tile ``t``'s slot and the returned stage the issued tile's.

    ``STEP_FENCE`` ends the step with a scheduling barrier too, as aiter's
    steps end: the next step's wait, workgroup barrier and LDS reads stay
    after this step's MFMAs instead of being interleaved with them."""
    SCALE_GROUPS: gl.constexpr = BLOCK_K // SCALE_GROUP
    async_copy.wait_group(NUM_BUFFERS - 2)
    _, _, b_v = stage
    issue = t + NUM_BUFFERS - 1
    if B_EARLY:
        b_n = _load_b(b_ptr, issue * BLOCK_K, b_reg_offsets, B_KSTEP)
    if SCALE_CHUNK > 1:
        buf_as = smem_as.index(slot).slice(j * SCALE_GROUPS, SCALE_GROUPS, dim=1)
        buf_bs = smem_bs.index(slot).slice(j * SCALE_GROUPS, SCALE_GROUPS, dim=1)
    else:
        buf_as = smem_as.index(t % NUM_BUFFERS)
        buf_bs = smem_bs.index(t % NUM_BUFFERS)
    if ISSUE_CHUNK:
        # Before the reads: the shared-memory analysis cannot tell the two
        # chunk slots apart (the slot is a runtime index), so it orders this
        # copy against the reads with a workgroup barrier; here, right after
        # the step's own barrier, no LDS read is in flight for it to drain
        # (after the reads it would wait for all of them, lgkmcnt(0)).
        _issue_scale_chunk(
            smem_as.index(1 - slot),
            smem_bs.index(1 - slot),
            a_scales_ptr,
            b_scales_ptr,
            as_copy,
            bs_copy,
            (t + SCALE_CHUNK) * SCALE_GROUPS,
        )
    # Scales first: the first MFMA needs them and its first A fragment, and
    # LDS reads retire in order.
    a_s = buf_as.load(scale_a)
    b_s = buf_bs.load(scale_b)
    a_v = smem_a.index(t % NUM_BUFFERS).load(dot_a)
    # Keep the reads ahead of the copies (aiter: "an LDS read issued after an
    # in-flight copy" is ordered behind it).
    gl.amd.hint.sched_barrier()
    if SCALE_CHUNK == 1:
        async_copy.buffer_load_to_shared(
            smem_as.index(issue % NUM_BUFFERS),
            a_scales_ptr,
            as_copy + issue * SCALE_GROUPS,
        )
        async_copy.buffer_load_to_shared(
            smem_bs.index(issue % NUM_BUFFERS),
            b_scales_ptr,
            bs_copy + issue * SCALE_GROUPS,
        )
    async_copy.buffer_load_to_shared(
        smem_a.index(issue % NUM_BUFFERS),
        a_ptr + issue * BLOCK_K,
        a_offsets,
        mask=a_row_mask,
    )
    async_copy.commit_group()
    # Keep the copies ahead of the MFMAs.
    gl.amd.hint.sched_barrier()
    acc = cdna4.mfma_scaled(a_v, a_s, "e4m3", b_v, b_s, "e4m3", acc)
    if not B_EARLY:
        # After the MFMAs that read this slot's registers, so the load writes
        # them in place (no copy, no wait for loads in flight).
        b_n = _load_b(b_ptr, issue * BLOCK_K, b_reg_offsets, B_KSTEP)
    if STEP_FENCE:
        gl.amd.hint.sched_barrier()
    return acc, (0, 0, b_n)


@gluon.constexpr_function
def _group32_store_layout(block_m, block_n, num_warps):
    """Each lane owns eight adjacent columns of a row; four lanes share one
    32-column group (the BF16 grouped decode GEMM's coalesced store layout)."""
    lanes_n = min(block_n // 8, 64)
    return gl.BlockedLayout([1, 8], [64 // lanes_n, lanes_n], [num_warps, 1], [1, 0])


@gluon.jit
def _store_group32_e4m3(
    acc,
    codes_ptr,
    scales_ptr,
    row0,
    col0,
    M,
    N,
    stride_cm,
    stride_sm,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Store an FP32 tile as group-32 E4M3 codes of its BF16 rounding.

    The rule is gluon_quantize_fp8_group32_ue8m0_gfx950's (and the BF16
    grouped decode GEMM's ``QUANT_OUT``): the UE8M0 byte rounds
    ``max(amax, 1e-4) / 448`` up to a power of two by its FP32 bits, and each
    value is multiplied by the exact reciprocal of that power, so the codes
    and bytes equal that quantizer's on the BF16 output.
    """
    layout: gl.constexpr = _group32_store_layout(BLOCK_M, BLOCK_N, NUM_WARPS)
    values = gl.convert_layout(acc.to(gl.bfloat16).to(gl.float32), layout=layout)
    groups = gl.reshape(values, [BLOCK_M, BLOCK_N // 32, 32])
    amax = gl.maximum(gl.max(gl.abs(groups), 2), 1.0e-4)
    bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
    inverse = 1.0 / (exponent << 23).to(gl.float32, bitcast=True)
    codes = gl.reshape(
        (groups * gl.expand_dims(inverse, 2)).to(gl.float8e4nv), [BLOCK_M, BLOCK_N]
    )
    codes = gl.convert_layout(codes, layout=layout)
    rows = row0 + gl.arange(0, BLOCK_M, gl.SliceLayout(1, layout))
    cols = col0 + gl.arange(0, BLOCK_N, gl.SliceLayout(0, layout))
    gl.store(
        codes_ptr + rows[:, None] * stride_cm + cols[None, :],
        codes,
        mask=(rows[:, None] < M) & (cols[None, :] < N),
    )
    scale_layout: gl.constexpr = gl.SliceLayout(2, groups.type.layout)
    srows = row0 + gl.arange(0, BLOCK_M, gl.SliceLayout(1, scale_layout))
    sgroups = col0 // 32 + gl.arange(0, BLOCK_N // 32, gl.SliceLayout(0, scale_layout))
    gl.store(
        scales_ptr + srows[:, None] * stride_sm + sgroups[None, :],
        exponent.to(gl.uint8),
        mask=(srows[:, None] < M) & (sgroups[None, :] < N // 32),
    )


# M follows the batch; without do_not_specialize its value-1 and
# divisible-by-16 classes would each compile another binary.
@gluon.jit(launch_metadata=_mxfp8_decode_launch_metadata, do_not_specialize=("M",))
def gluon_mm_mxfp8_decode_gfx950(
    a_ptr,
    b_ptr,
    a_scales_ptr,
    b_scales_ptr,
    c_ptr,
    partial_ptr,
    counter_ptr,
    M,
    N,
    K: gl.constexpr,
    stride_am,
    stride_bn,
    stride_asm,
    stride_bsn,
    stride_cm,
    stride_ask,
    stride_bsk,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    SPLIT_K: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    FP32_SCALES: gl.constexpr,
    ALIGNED_VALUES: gl.constexpr,
    GROUP_N: gl.constexpr = 0,
    stride_ag=0,
    stride_asg=0,
    QUANT_OUT: gl.constexpr = False,
    out_scales_ptr=None,
    stride_osm=0,
    LDS_SCALES: gl.constexpr = False,
    DIRECT_B: gl.constexpr = False,
    B_PRESHUFFLED: gl.constexpr = False,
    SCALE_CHUNK: gl.constexpr = 1,
    B_EARLY: gl.constexpr = False,
    STEP_FENCE: gl.constexpr = False,
    READS_FIRST: gl.constexpr = True,
):
    """Multi-buffered FP8 GEMM for decode-sized ``M``.

    Program ids enumerate (split, n tile, m tile) with the M tile fastest, so
    programs that share a weight tile are adjacent and, after the XCD remap,
    share one XCD's L2. Each program streams its K slice through a
    ``NUM_BUFFERS``-deep ring of LDS buffers filled by async copies; the
    scale bytes of each K tile are loaded into registers just ahead of its
    values. Only the ring's fill and drain are unrolled; the steady state is a
    runtime loop, so code size and compile time do not grow with ``K``.

    With ``SPLIT_K > 1`` each split stores its FP32 partial tile and bumps the
    tile's arrival counter; the last arriving split sums all partials in split
    order (deterministic), writes C, and resets the counter for the next
    launch.

    ``GROUP_N > 0`` makes the launch a grouped GEMM (DeepSeek V4.1's wo_a):
    the ``N`` output columns are ``N / GROUP_N`` groups of ``GROUP_N``, B and
    C stay one ``[N, K]`` weight and one ``[M, N]`` output, and the columns of
    group ``g`` read A and its scales ``g * stride_ag`` / ``g * stride_asg``
    elements past the given bases (A ``[M, groups, K]`` token-major). Every
    N tile lies in one group (``GROUP_N % BLOCK_N == 0``, the launcher checks).

    ``QUANT_OUT`` stores C as group-32 E4M3 codes of the BF16-rounded result
    and their UE8M0 bytes at ``out_scales_ptr + row * stride_osm + col // 32``
    (``_store_group32_e4m3``), the activation an MXFP8 GEMM reads next.

    ``LDS_SCALES`` stages each K tile's UE8M0 scales through a
    ``NUM_BUFFERS``-deep LDS ring beside its values (dword direct-to-LDS
    copies in the stage's commit group) instead of per-lane byte loads into
    registers, so the in-flight stages hold no scale registers and the VMEM
    queue carries one scale copy an operand a stage instead of one load per
    scale register. A direct-to-LDS copy must fill whole waves' contiguous
    runs, so a tile whose A or B scale tile has fewer than 64 dwords (fewer
    than 64 rows at BLOCK_K 128, 32 at 256), or that runs on one wave, keeps
    its register loads (the per-operand split serves only that rule). It needs
    native UE8M0 scales, no K tail and dword-aligned scale rows (and group
    stride); the launcher checks.

    ``DIRECT_B`` loads B straight into the MFMA operand registers, the
    stages in flight held in a register ring, instead of through LDS, where
    each wave reads only its own columns of the B tile: on tiles whose scales
    stage through LDS with one wave row (``WARPS_M == 1``), aligned values and
    no K tail. A K tile's VMEM work is then the A copy, the B loads and the
    two scale copies, with only A and the scales passing through LDS (as
    amd_kernels' and aiter's MXFP8 GEMMs do). It applies only to a
    preshuffled B: from a row-major weight the operand layout's 16-byte loads
    cover half of each of 16 rows' 128-byte lines (measured slower than B
    through LDS).

    ``B_PRESHUFFLED``: B is the (16, 16)-preshuffled weight
    (``preshuffle.py``; rows ``stride_bn`` = K bytes apart). Its K tiles
    advance 16 bytes a K column, and B through LDS takes the preshuffled
    LDS order, so each wave's copy is 1 KiB of consecutive weight bytes;
    the MFMA operands, their order and so the results are bitwise those of
    the row-major weight.

    ``SCALE_CHUNK`` > 1 (where the scales stage through LDS)
    copies ``SCALE_CHUNK`` K tiles of scales at once into one of two LDS
    chunk slots, every ``SCALE_CHUNK`` tiles, instead of one K tile's with
    every stage. A K tile's scales are 4 bytes of each of the tile's rows,
    rows ``K / 32`` bytes apart, so a stage's dword copy touches one 128-byte
    line a lane (64 a wave instruction; 8 such copies a 128x128 K tile on
    four waves, twice the lines of its 32 value copies), and the stage's
    VMEM instructions queue behind them at issue, before the MFMAs. A chunk
    copy moves ``4 * SCALE_CHUNK`` contiguous bytes of a row
    (``64 / SCALE_CHUNK`` rows a wave instruction). The steady loop unrolls
    by ``SCALE_CHUNK`` (with ``B_DIRECT`` by the least common multiple of
    ``SCALE_CHUNK`` and its register ring, ``NUM_BUFFERS - 1``); the scale
    bytes and the MFMA sequence are unchanged, so results are bitwise those
    of the per-stage copies. Needs ``K_TILES / SPLIT_K`` a multiple of
    ``SCALE_CHUNK`` and ``SCALE_CHUNK >= NUM_BUFFERS - 1`` (the launcher
    checks, ``_scale_chunk``).

    ``B_EARLY`` (with ``B_DIRECT`` and ``SCALE_CHUNK`` > 1): the register
    ring of B holds one tile more than the stages in flight, and each step
    loads the tile it issues into the free slot before its LDS reads rather
    than into its own slot after its MFMAs (aiter's ``b_ahead + 1`` register
    sets); the steady loop unrolls by lcm(ring, chunk) and the MFMAs are
    unchanged (bitwise). ``STEP_FENCE`` (with ``B_DIRECT``): each steady step
    ends with a scheduling barrier (``_direct_b_step``), bitwise too.
    ``READS_FIRST`` (with ``B_DIRECT``; default True) runs each steady step in
    ``_direct_b_step``'s order; False keeps the copies-first step of B
    through LDS (``_pipeline_step``), its MFMAs the same, so bitwise too.
    """
    gl.static_assert(NUM_BUFFERS >= 2)
    gl.static_assert(not LDS_SCALES or (not FP32_SCALES and K % BLOCK_K == 0))
    gl.static_assert(GROUP_N == 0 or GROUP_N % BLOCK_N == 0)
    gl.static_assert(not QUANT_OUT or (BLOCK_N % 32 == 0 and not FP32_SCALES))
    gl.static_assert(BLOCK_K % 128 == 0)
    gl.static_assert(not B_PRESHUFFLED or not FP32_SCALES)
    gl.static_assert(not DIRECT_B or B_PRESHUFFLED)
    NUM_WARPS: gl.constexpr = WARPS_M * WARPS_N
    K_TILES: gl.constexpr = (K + BLOCK_K - 1) // BLOCK_K
    gl.static_assert(K_TILES % SPLIT_K == 0)
    TILES_PER_SPLIT: gl.constexpr = K_TILES // SPLIT_K
    gl.static_assert(TILES_PER_SPLIT >= NUM_BUFFERS - 1)
    K_TAIL: gl.constexpr = K % BLOCK_K != 0

    pid = gl.program_id(axis=0)
    num_pid_m = gl.cdiv(M, BLOCK_M)
    num_pid_n = gl.cdiv(N, BLOCK_N)
    num_tiles = num_pid_m * num_pid_n
    if NUM_XCDS > 1:
        pid = _remap_xcd(pid, num_tiles * SPLIT_K, NUM_XCDS)
    tile = pid % num_tiles
    split = pid // num_tiles
    pid_m = tile % num_pid_m
    pid_n = tile // num_pid_m
    if GROUP_N > 0:
        group = pid_n // (GROUP_N // BLOCK_N)
        a_ptr += group * stride_ag
        a_scales_ptr += group * stride_asg
    k_begin = split * (TILES_PER_SPLIT * BLOCK_K)

    GROUPS_PER_TILE: gl.constexpr = BLOCK_K // (128 if FP32_SCALES else SCALE_GROUP)
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 128],
        transposed=True,
        warps_per_cta=[WARPS_M, WARPS_N],
    )
    # With per-group scales, k_width 16 keeps each lane's K values inside the
    # 32-value groups its scale bytes cover; 32 would straddle two groups.
    dot_a: gl.constexpr = gl.DotOperandLayout(0, mfma, 32 if FP32_SCALES else 16)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mfma, 32 if FP32_SCALES else 16)
    row_layout: gl.constexpr = gl.SliceLayout(1, mfma)
    col_layout: gl.constexpr = gl.SliceLayout(0, mfma)

    shared_a: gl.constexpr = _operand_shared_layout(
        dot_a, [BLOCK_M, BLOCK_K], a_ptr.dtype.element_ty, 1
    )
    if B_PRESHUFFLED:
        shared_b: gl.constexpr = preshuffled_b_shared_layout(
            BLOCK_K, BLOCK_N, NUM_WARPS
        )
        gload_b: gl.constexpr = preshuffled_b_copy_layout(BLOCK_K, BLOCK_N, NUM_WARPS)
    else:
        shared_b: gl.constexpr = _operand_shared_layout(
            dot_b, [BLOCK_K, BLOCK_N], b_ptr.dtype.element_ty, 0
        )
        gload_b: gl.constexpr = _copy_layout(shared_b, [BLOCK_K, BLOCK_N], NUM_WARPS)
    # A preshuffled B advances 16 bytes a K column (a 16-row group's K tile
    # is 16 x BLOCK_K consecutive bytes).
    B_KSTEP: gl.constexpr = 16 if B_PRESHUFFLED else 1
    gload_a: gl.constexpr = _copy_layout(shared_a, [BLOCK_M, BLOCK_K], NUM_WARPS)
    smem_a = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [NUM_BUFFERS, BLOCK_M, BLOCK_K], shared_a
    )
    SCALE_GROUPS: gl.constexpr = BLOCK_K // SCALE_GROUP
    # One dword a lane: each operand's scale tile must cover a whole wave
    # (64 dwords), and both stage or neither, on two waves or more: staging
    # one operand alone (or on one wave) keeps the byte loads in the loop and
    # adds the LDS round trip, measured slower on MI355X.
    LDS_STAGE: gl.constexpr = (
        LDS_SCALES
        and NUM_WARPS >= 2
        and BLOCK_M * SCALE_GROUPS >= 4 * 64
        and BLOCK_N * SCALE_GROUPS >= 4 * 64
    )
    LDS_A: gl.constexpr = LDS_STAGE
    LDS_B: gl.constexpr = LDS_STAGE
    # Each wave reads only its own B columns when WARPS_M == 1.
    B_DIRECT: gl.constexpr = (
        DIRECT_B and LDS_STAGE and WARPS_M == 1 and ALIGNED_VALUES and not K_TAIL
    )
    if B_DIRECT:
        # Unused: B goes straight to registers.
        smem_b = smem_a
    else:
        smem_b = gl.allocate_shared_memory(
            b_ptr.dtype.element_ty, [NUM_BUFFERS, BLOCK_K, BLOCK_N], shared_b
        )
    # Scales a chunk copy moves: SCALE_CHUNK K tiles into one of two slots.
    CHUNK: gl.constexpr = SCALE_CHUNK if LDS_STAGE else 1
    gl.static_assert(CHUNK == 1 or TILES_PER_SPLIT % CHUNK == 0)
    gl.static_assert(CHUNK == 1 or CHUNK >= NUM_BUFFERS - 1)
    SCALE_SLOTS: gl.constexpr = 2 if CHUNK > 1 else NUM_BUFFERS
    shared_scale: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
    if LDS_A:
        smem_as = gl.allocate_shared_memory(
            a_scales_ptr.dtype.element_ty,
            [SCALE_SLOTS, BLOCK_M, CHUNK * SCALE_GROUPS],
            shared_scale,
        )
    else:
        # Unused: the register path never touches it.
        smem_as = smem_a
    if LDS_B:
        smem_bs = gl.allocate_shared_memory(
            b_scales_ptr.dtype.element_ty,
            [SCALE_SLOTS, BLOCK_N, CHUNK * SCALE_GROUPS],
            shared_scale,
        )
    else:
        smem_bs = smem_b

    offs_am = gl.arange(0, BLOCK_M, gl.SliceLayout(1, gload_a))
    a_k_offs = gl.arange(0, BLOCK_K, gl.SliceLayout(0, gload_a))
    # Activation rows past M are masked (no memory traffic, zero fill); weight
    # rows past N are clamped to the last row. The store mask drops both.
    a_rows = pid_m * BLOCK_M + offs_am
    a_row_mask = (a_rows < M)[:, None]
    a_offsets = a_rows[:, None] * stride_am + (k_begin + a_k_offs)[None, :]
    if ALIGNED_VALUES:
        a_offsets = gl.max_contiguous(gl.multiple_of(a_offsets, [1, 16]), [1, 16])

    offs_bn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, gload_b))
    b_k_offs = gl.arange(0, BLOCK_K, gl.SliceLayout(1, gload_b))
    b_rows = gl.minimum(pid_n * BLOCK_N + offs_bn, N - 1)
    if B_PRESHUFFLED:
        b_offsets = preshuffled_offsets(
            b_rows[None, :], (k_begin + b_k_offs)[:, None], stride_bn
        )
    else:
        b_offsets = b_rows[None, :] * stride_bn + (k_begin + b_k_offs)[:, None]
        if ALIGNED_VALUES:
            b_offsets = gl.max_contiguous(gl.multiple_of(b_offsets, [16, 1]), [16, 1])
    if B_DIRECT:
        # B in the MFMA operand layout: each lane's 16 K bytes are contiguous,
        # and a wave's are 1 KiB of consecutive preshuffled weight bytes.
        r_bn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, dot_b))
        r_bk = gl.arange(0, BLOCK_K, gl.SliceLayout(1, dot_b))
        r_rows = gl.minimum(pid_n * BLOCK_N + r_bn, N - 1)
        b_reg_offsets = preshuffled_offsets(
            r_rows[None, :], (k_begin + r_bk)[:, None], stride_bn
        )
    else:
        b_reg_offsets = 0
    if K_TAIL or not ALIGNED_VALUES:
        a_k_offs = a_k_offs + k_begin
        b_k_offs = b_k_offs + k_begin

    as_rows = gl.minimum(pid_m * BLOCK_M + gl.arange(0, BLOCK_M, row_layout), M - 1)
    bs_rows = gl.minimum(pid_n * BLOCK_N + gl.arange(0, BLOCK_N, col_layout), N - 1)
    # Scale-group columns for the UE8M0 scale offsets and K-tail masks.
    as_cols = 0
    bs_cols = 0
    if FP32_SCALES:
        # scale_a / scale_b are unused by the FP32 contract's arithmetic.
        scale_a: gl.constexpr = row_layout
        scale_b: gl.constexpr = col_layout
        as_offsets = as_rows * stride_asm + (k_begin // 128) * stride_ask
        bs_offsets = (bs_rows // 128) * stride_bsn + (k_begin // 128) * stride_bsk
    else:
        scale_a: gl.constexpr = cdna4.get_mfma_scale_layout(
            dot_a, [BLOCK_M, BLOCK_K // SCALE_GROUP]
        )
        scale_b: gl.constexpr = cdna4.get_mfma_scale_layout(
            dot_b, [BLOCK_N, BLOCK_K // SCALE_GROUP]
        )
        sa_rows = gl.minimum(
            pid_m * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, scale_a)), M - 1
        )
        sb_rows = gl.minimum(
            pid_n * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(1, scale_b)), N - 1
        )
        as_cols = (
            k_begin // SCALE_GROUP
            + gl.arange(0, BLOCK_K // SCALE_GROUP, gl.SliceLayout(0, scale_a))[None, :]
            + 0 * sa_rows[:, None]
        )
        bs_cols = (
            k_begin // SCALE_GROUP
            + gl.arange(0, BLOCK_K // SCALE_GROUP, gl.SliceLayout(0, scale_b))[None, :]
            + 0 * sb_rows[:, None]
        )
        as_offsets = sa_rows[:, None] * stride_asm + as_cols
        bs_offsets = sb_rows[:, None] * stride_bsn + bs_cols
    # Copy offsets of the LDS-staged scale tiles (unused placeholders
    # otherwise): rows clamp to the last valid row as the register path's do,
    # and each lane's dword starts at a multiple of four groups (the launcher
    # checks the row and group strides and the bases).
    as_copy = 0
    bs_copy = 0
    if LDS_A:
        gload_as: gl.constexpr = _scale_copy_layout(
            BLOCK_M, CHUNK * SCALE_GROUPS, NUM_WARPS
        )
        ca_rows = gl.minimum(
            pid_m * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, gload_as)),
            M - 1,
        )
        ca_cols = k_begin // SCALE_GROUP + gl.arange(
            0, CHUNK * SCALE_GROUPS, gl.SliceLayout(0, gload_as)
        )
        as_copy = gl.multiple_of(
            gl.multiple_of(ca_rows * stride_asm, 4)[:, None] + ca_cols[None, :],
            [1, 4],
        )
    if LDS_B:
        gload_bs: gl.constexpr = _scale_copy_layout(
            BLOCK_N, CHUNK * SCALE_GROUPS, NUM_WARPS
        )
        cb_rows = gl.minimum(
            pid_n * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(1, gload_bs)),
            N - 1,
        )
        cb_cols = k_begin // SCALE_GROUP + gl.arange(
            0, CHUNK * SCALE_GROUPS, gl.SliceLayout(0, gload_bs)
        )
        bs_copy = gl.multiple_of(
            gl.multiple_of(cb_rows * stride_bsn, 4)[:, None] + cb_cols[None, :],
            [1, 4],
        )

    # Software pipeline over the K tiles: fill NUM_BUFFERS - 1 stages, run a
    # runtime loop that consumes one stage and issues the next, then drain.
    # Only the fill and drain are unrolled, so code size does not grow with K.
    # The in-flight stages' scales (and direct B values) ride in a tuple
    # rotated every iteration.
    scales = ()
    for t in gl.static_range(NUM_BUFFERS - 1):
        if CHUNK > 1:
            if t == 0:
                # The first chunk (tiles 0..CHUNK-1) rides in stage 0's group.
                _issue_scale_chunk(
                    smem_as.index(0),
                    smem_bs.index(0),
                    a_scales_ptr,
                    b_scales_ptr,
                    as_copy,
                    bs_copy,
                    0,
                )
        scales = scales + (
            _issue_stage(
                smem_a.index(t),
                smem_b.index(t),
                smem_as.index(t % SCALE_SLOTS),
                smem_bs.index(t % SCALE_SLOTS),
                a_ptr,
                b_ptr,
                a_scales_ptr,
                b_scales_ptr,
                a_offsets,
                b_offsets,
                as_offsets,
                bs_offsets,
                as_copy,
                bs_copy,
                b_reg_offsets,
                a_k_offs,
                b_k_offs,
                a_row_mask,
                as_cols,
                bs_cols,
                t * BLOCK_K,
                k_begin,
                K,
                K_TAIL,
                GROUPS_PER_TILE,
                FP32_SCALES,
                ALIGNED_VALUES,
                LDS_A,
                LDS_B,
                B_DIRECT,
                B_KSTEP,
                stride_ask,
                stride_bsk,
                True,
                CHUNK == 1,
            ),
        )

    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, mfma)
    STEADY: gl.constexpr = TILES_PER_SPLIT - (NUM_BUFFERS - 1)
    RING: gl.constexpr = NUM_BUFFERS - 1
    # B's register slots: one more with B_EARLY (the issued tile's own).
    EARLY: gl.constexpr = B_EARLY and B_DIRECT and CHUNK > 1
    SLOTS: gl.constexpr = RING + 1 if EARLY else RING
    if EARLY:
        # Slot RING's first load comes in step 0; until then it holds a copy.
        scales = scales + (scales[0],)
    if B_DIRECT and CHUNK > 1:
        # Both rings at once: unrolled by UNROLL = lcm(RING, CHUNK), tile
        # base + j reads register slot j % RING and scale chunk slot
        # (base / CHUNK + j / CHUNK) % 2, and each chunk's first step copies
        # the next chunk (every chunk after one of these starts below STEADY).
        UNROLL: gl.constexpr = _lcm(SLOTS, CHUNK)
        UNROLL_MAIN: gl.constexpr = STEADY - STEADY % UNROLL
        for base in range(0, UNROLL_MAIN, UNROLL):
            for j in gl.static_range(UNROLL):
                acc, nxt = _pipeline_step(
                    base + j,
                    scales[j % SLOTS],
                    acc,
                    smem_a,
                    smem_b,
                    smem_as,
                    smem_bs,
                    a_ptr,
                    b_ptr,
                    a_scales_ptr,
                    b_scales_ptr,
                    a_offsets,
                    b_offsets,
                    as_offsets,
                    bs_offsets,
                    as_copy,
                    bs_copy,
                    b_reg_offsets,
                    a_k_offs,
                    b_k_offs,
                    a_row_mask,
                    as_cols,
                    bs_cols,
                    k_begin,
                    K,
                    K_TAIL,
                    GROUPS_PER_TILE,
                    FP32_SCALES,
                    ALIGNED_VALUES,
                    LDS_A,
                    LDS_B,
                    B_DIRECT,
                    B_KSTEP,
                    stride_ask,
                    stride_bsk,
                    dot_a,
                    dot_b,
                    mfma,
                    scale_a,
                    scale_b,
                    BLOCK_M,
                    BLOCK_N,
                    BLOCK_K,
                    NUM_BUFFERS,
                    CHUNK,
                    j % CHUNK,
                    (base // CHUNK + j // CHUNK) % 2,
                    j % CHUNK == 0,
                    EARLY,
                    STEP_FENCE,
                    READS_FIRST=READS_FIRST,
                )
                scales = (
                    scales[: (j + RING) % SLOTS]
                    + (nxt,)
                    + scales[(j + RING) % SLOTS + 1 :]
                )
        for j in gl.static_range(STEADY % UNROLL):
            acc, nxt = _pipeline_step(
                UNROLL_MAIN + j,
                scales[j % SLOTS],
                acc,
                smem_a,
                smem_b,
                smem_as,
                smem_bs,
                a_ptr,
                b_ptr,
                a_scales_ptr,
                b_scales_ptr,
                a_offsets,
                b_offsets,
                as_offsets,
                bs_offsets,
                as_copy,
                bs_copy,
                b_reg_offsets,
                a_k_offs,
                b_k_offs,
                a_row_mask,
                as_cols,
                bs_cols,
                k_begin,
                K,
                K_TAIL,
                GROUPS_PER_TILE,
                FP32_SCALES,
                ALIGNED_VALUES,
                LDS_A,
                LDS_B,
                B_DIRECT,
                B_KSTEP,
                stride_ask,
                stride_bsk,
                dot_a,
                dot_b,
                mfma,
                scale_a,
                scale_b,
                BLOCK_M,
                BLOCK_N,
                BLOCK_K,
                NUM_BUFFERS,
                CHUNK,
                j % CHUNK,
                (UNROLL_MAIN + j) // CHUNK % 2,
                j % CHUNK == 0 and UNROLL_MAIN + j + CHUNK < TILES_PER_SPLIT,
                EARLY,
                STEP_FENCE,
                READS_FIRST=READS_FIRST,
            )
            scales = (
                scales[: (j + RING) % SLOTS] + (nxt,) + scales[(j + RING) % SLOTS + 1 :]
            )
    elif B_DIRECT:
        # Tile t's registers live in ring slot t % RING. Unrolling the steady
        # state by RING keeps every slot in place: rotating a tuple would copy
        # registers whose loads are still in flight, which waits for them.
        STEADY_MAIN: gl.constexpr = STEADY - STEADY % RING
        for base in range(0, STEADY_MAIN, RING):
            for j in gl.static_range(RING):
                acc, nxt = _pipeline_step(
                    base + j,
                    scales[j],
                    acc,
                    smem_a,
                    smem_b,
                    smem_as,
                    smem_bs,
                    a_ptr,
                    b_ptr,
                    a_scales_ptr,
                    b_scales_ptr,
                    a_offsets,
                    b_offsets,
                    as_offsets,
                    bs_offsets,
                    as_copy,
                    bs_copy,
                    b_reg_offsets,
                    a_k_offs,
                    b_k_offs,
                    a_row_mask,
                    as_cols,
                    bs_cols,
                    k_begin,
                    K,
                    K_TAIL,
                    GROUPS_PER_TILE,
                    FP32_SCALES,
                    ALIGNED_VALUES,
                    LDS_A,
                    LDS_B,
                    B_DIRECT,
                    B_KSTEP,
                    stride_ask,
                    stride_bsk,
                    dot_a,
                    dot_b,
                    mfma,
                    scale_a,
                    scale_b,
                    BLOCK_M,
                    BLOCK_N,
                    BLOCK_K,
                    NUM_BUFFERS,
                    READS_FIRST=READS_FIRST,
                )
                scales = scales[:j] + (nxt,) + scales[j + 1 :]
        for j in gl.static_range(STEADY % RING):
            acc, nxt = _pipeline_step(
                STEADY_MAIN + j,
                scales[j],
                acc,
                smem_a,
                smem_b,
                smem_as,
                smem_bs,
                a_ptr,
                b_ptr,
                a_scales_ptr,
                b_scales_ptr,
                a_offsets,
                b_offsets,
                as_offsets,
                bs_offsets,
                as_copy,
                bs_copy,
                b_reg_offsets,
                a_k_offs,
                b_k_offs,
                a_row_mask,
                as_cols,
                bs_cols,
                k_begin,
                K,
                K_TAIL,
                GROUPS_PER_TILE,
                FP32_SCALES,
                ALIGNED_VALUES,
                LDS_A,
                LDS_B,
                B_DIRECT,
                B_KSTEP,
                stride_ask,
                stride_bsk,
                dot_a,
                dot_b,
                mfma,
                scale_a,
                scale_b,
                BLOCK_M,
                BLOCK_N,
                BLOCK_K,
                NUM_BUFFERS,
                READS_FIRST=READS_FIRST,
            )
            scales = scales[:j] + (nxt,) + scales[j + 1 :]
    elif CHUNK > 1:
        # Unrolled by CHUNK: tile base + j reads chunk slot (base / CHUNK) % 2,
        # and each chunk's first step copies the next chunk into the other.
        # Every chunk after one of these starts before the split's last tile
        # (CHUNK_MAIN <= STEADY < TILES_PER_SPLIT), so each copies its next.
        CHUNK_MAIN: gl.constexpr = STEADY - STEADY % CHUNK
        for base in range(0, CHUNK_MAIN, CHUNK):
            slot = (base // CHUNK) % 2
            for j in gl.static_range(CHUNK):
                acc, nxt = _chunked_step(
                    base + j,
                    j,
                    slot,
                    j == 0,
                    scales[0],
                    acc,
                    smem_a,
                    smem_b,
                    smem_as,
                    smem_bs,
                    a_ptr,
                    b_ptr,
                    a_scales_ptr,
                    b_scales_ptr,
                    a_offsets,
                    b_offsets,
                    as_offsets,
                    bs_offsets,
                    as_copy,
                    bs_copy,
                    a_k_offs,
                    b_k_offs,
                    a_row_mask,
                    as_cols,
                    bs_cols,
                    k_begin,
                    K,
                    K_TAIL,
                    GROUPS_PER_TILE,
                    ALIGNED_VALUES,
                    B_KSTEP,
                    stride_ask,
                    stride_bsk,
                    dot_a,
                    dot_b,
                    mfma,
                    scale_a,
                    scale_b,
                    BLOCK_M,
                    BLOCK_N,
                    BLOCK_K,
                    NUM_BUFFERS,
                    CHUNK,
                )
                scales = scales[1:] + (nxt,)
        for j in gl.static_range(STEADY % CHUNK):
            # The chunk after this one exists only if it starts before the
            # split's last tile.
            acc, nxt = _chunked_step(
                CHUNK_MAIN + j,
                j,
                (CHUNK_MAIN // CHUNK) % 2,
                j == 0 and CHUNK_MAIN + CHUNK < TILES_PER_SPLIT,
                scales[0],
                acc,
                smem_a,
                smem_b,
                smem_as,
                smem_bs,
                a_ptr,
                b_ptr,
                a_scales_ptr,
                b_scales_ptr,
                a_offsets,
                b_offsets,
                as_offsets,
                bs_offsets,
                as_copy,
                bs_copy,
                a_k_offs,
                b_k_offs,
                a_row_mask,
                as_cols,
                bs_cols,
                k_begin,
                K,
                K_TAIL,
                GROUPS_PER_TILE,
                ALIGNED_VALUES,
                B_KSTEP,
                stride_ask,
                stride_bsk,
                dot_a,
                dot_b,
                mfma,
                scale_a,
                scale_b,
                BLOCK_M,
                BLOCK_N,
                BLOCK_K,
                NUM_BUFFERS,
                CHUNK,
            )
            scales = scales[1:] + (nxt,)
    else:
        for t in range(STEADY):
            # Every iteration issues one stage, so NUM_BUFFERS - 2 stay in flight.
            async_copy.wait_group(NUM_BUFFERS - 2)
            a_s, b_s = scales[0]
            issue = t + NUM_BUFFERS - 1
            next_scales = _issue_stage(
                smem_a.index(issue % NUM_BUFFERS),
                smem_b.index(issue % NUM_BUFFERS),
                smem_as.index(issue % NUM_BUFFERS),
                smem_bs.index(issue % NUM_BUFFERS),
                a_ptr,
                b_ptr,
                a_scales_ptr,
                b_scales_ptr,
                a_offsets,
                b_offsets,
                as_offsets,
                bs_offsets,
                as_copy,
                bs_copy,
                b_reg_offsets,
                a_k_offs,
                b_k_offs,
                a_row_mask,
                as_cols,
                bs_cols,
                issue * BLOCK_K,
                k_begin,
                K,
                K_TAIL,
                GROUPS_PER_TILE,
                FP32_SCALES,
                ALIGNED_VALUES,
                LDS_A,
                LDS_B,
                B_DIRECT,
                B_KSTEP,
                stride_ask,
                stride_bsk,
            )
            acc = _mma_tile(
                smem_a.index(t % NUM_BUFFERS),
                smem_b.index(t % NUM_BUFFERS),
                smem_as.index(t % NUM_BUFFERS),
                smem_bs.index(t % NUM_BUFFERS),
                a_s,
                b_s,
                0,
                acc,
                dot_a,
                dot_b,
                mfma,
                scale_a,
                scale_b,
                BLOCK_M,
                BLOCK_N,
                GROUPS_PER_TILE,
                FP32_SCALES,
                LDS_A,
                LDS_B,
                B_DIRECT,
            )
            scales = scales[1:] + (next_scales,)
    for e in gl.static_range(RING):
        t = STEADY + e
        async_copy.wait_group(NUM_BUFFERS - 2 - e)
        if B_DIRECT:
            a_s, b_s, b_v = scales[(STEADY + e) % SLOTS]
        else:
            a_s, b_s = scales[e]
            b_v = 0
        if CHUNK > 1:
            # Static: tile STEADY + e of its chunk, in that chunk's slot.
            buf_as = smem_as.index((STEADY + e) // CHUNK % 2).slice(
                (STEADY + e) % CHUNK * SCALE_GROUPS, SCALE_GROUPS, dim=1
            )
            buf_bs = smem_bs.index((STEADY + e) // CHUNK % 2).slice(
                (STEADY + e) % CHUNK * SCALE_GROUPS, SCALE_GROUPS, dim=1
            )
        else:
            buf_as = smem_as.index(t % NUM_BUFFERS)
            buf_bs = smem_bs.index(t % NUM_BUFFERS)
        acc = _mma_tile(
            smem_a.index(t % NUM_BUFFERS),
            smem_b.index(t % NUM_BUFFERS),
            buf_as,
            buf_bs,
            a_s,
            b_s,
            b_v,
            acc,
            dot_a,
            dot_b,
            mfma,
            scale_a,
            scale_b,
            BLOCK_M,
            BLOCK_N,
            GROUPS_PER_TILE,
            FP32_SCALES,
            LDS_A,
            LDS_B,
            B_DIRECT,
        )

    offs_cm = gl.arange(0, BLOCK_M, gl.SliceLayout(1, mfma))
    offs_cn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, mfma))
    cm = pid_m * BLOCK_M + offs_cm
    cn = pid_n * BLOCK_N + offs_cn
    if SPLIT_K > 1:
        tile_elems: gl.constexpr = BLOCK_M * BLOCK_N
        partial_offsets = offs_cm[:, None] * BLOCK_N + offs_cn[None, :]
        cdna4.buffer_store(
            ptr=partial_ptr + (split * num_tiles + tile) * tile_elems,
            offsets=partial_offsets,
            stored_value=acc,
            cache=".wt",
        )
        # Publish the partial without an acq_rel atomic, whose L2 writeback and
        # invalidate cost more than the GEMM: ".wt" writes through to memory,
        # every wave waits for its stores to complete (vmcnt), and the barrier
        # orders all waves' stores before the counter bump.
        wait_vmem()
        gl.barrier()
        old = gl.atomic_add(counter_ptr + tile, 1, sem="relaxed", scope="gpu")
        if old != SPLIT_K - 1:
            return
        # Sum in split order, not arrival order, so results are deterministic.
        # ".cv" bypasses caches so partials from other XCDs are not stale.
        acc = cdna4.buffer_load(
            ptr=partial_ptr + tile * tile_elems,
            offsets=partial_offsets,
            cache=".cv",
        )
        for s in gl.static_range(1, SPLIT_K):
            acc += cdna4.buffer_load(
                ptr=partial_ptr + (s * num_tiles + tile) * tile_elems,
                offsets=partial_offsets,
                cache=".cv",
            )
        gl.store(counter_ptr + tile, 0)
    if QUANT_OUT:
        _store_group32_e4m3(
            acc,
            c_ptr,
            out_scales_ptr,
            pid_m * BLOCK_M,
            pid_n * BLOCK_N,
            M,
            N,
            stride_cm,
            stride_osm,
            BLOCK_M,
            BLOCK_N,
            NUM_WARPS,
        )
        return
    c_offsets = cm[:, None] * stride_cm + cn[None, :]
    c_mask = (cm[:, None] < M) & (cn[None, :] < N)
    cdna4.buffer_store(
        ptr=c_ptr,
        offsets=c_offsets,
        stored_value=acc.to(c_ptr.dtype.element_ty),
        mask=c_mask,
    )


def _get_partial_scratch(device: torch.device, numel: int) -> torch.Tensor:
    """Return stream-local FP32 split-K partials (``_scratch.stream_scratch``)."""
    return stream_scratch(
        ("fp32_partials", numel),
        device,
        lambda: torch.empty((numel,), device=device, dtype=torch.float32),
    )


# UE8M0 scales staged through LDS (``LDS_SCALES``) where a launch allows it;
# read once. "0" keeps every launch's scales in registers, loaded beside each
# K tile's values (the kernel's path before LDS_SCALES; scale chunks and B
# straight to registers need the staged scales, so they go too).
_DECODE_LDS_SCALES = os.environ.get("TOKENSPEED_MXFP8_DECODE_LDS_SCALES", "1") != "0"


def _lds_scales(config, K, A_scales, B_scales, stride_asg) -> bool:
    """Whether a launch stages its UE8M0 scales through LDS (``LDS_SCALES``).

    Native UE8M0 scales whose K walk has no tail and whose scale rows, group
    stride and bases are dword-aligned (the direct-to-LDS copy moves one
    dword a lane); the FP32 block-scale contract keeps its register loads,
    and so does every launch with ``TOKENSPEED_MXFP8_DECODE_LDS_SCALES=0``.
    """
    block_k = config[2]
    return (
        _DECODE_LDS_SCALES
        and A_scales.dtype == torch.uint8
        and K % block_k == 0
        and all(
            scale.stride(0) % 4 == 0 and scale.data_ptr() % 4 == 0
            for scale in (A_scales, B_scales)
        )
        and stride_asg % 4 == 0
    )


# UE8M0 scales copied several K tiles at a time (``SCALE_CHUNK``) where the
# kernel stages them and B through LDS: the largest chunk in K tiles (8, 4
# or 2; read once). "0" or "1" keeps one K tile's scales a stage.
_MAX_SCALE_CHUNK = int(os.environ.get("TOKENSPEED_MXFP8_DECODE_SCALE_CHUNK", "8"))
if _MAX_SCALE_CHUNK not in (0, 1, 2, 4, 8):
    raise ValueError("TOKENSPEED_MXFP8_DECODE_SCALE_CHUNK takes 0, 1, 2, 4 or 8")
# LDS a workgroup may allocate on gfx950.
_LDS_BYTES = 160 * 1024


# (N, K, config) launches that keep one K tile's scales a stage (the one
# exception to _scale_chunk): at each, a DEP8 or TP4 row measured slower
# with chunks in two leases (shared down, DSpark context_wkv, TP4 5120 x
# 2048), or no row faster (wq_a_wkv 257-512). Their code is the per-stage
# copies'.
_PER_STAGE_SCALE_CONFIGS = frozenset(
    {
        (1792, 5120, (128, 64, 256, 2, 1, 2, 2, 8)),
        (5120, 2304, (128, 64, 128, 2, 1, 3, 1, 8)),
        (1536, 5120, (64, 32, 256, 2, 1, 3, 5, 8)),
        (5120, 2048, (128, 64, 128, 2, 1, 3, 1, 8)),
    }
)


def _value_lds_bytes(rows: int, block_k: int) -> int:
    """LDS of one stage's ``[rows, block_k]`` E4M3 tile in the padded operand
    layouts (32 bytes of padding a KiB)."""
    return rows * block_k + rows * block_k // 1024 * 32


def _scale_chunk(config, K, lds_scales: bool, b_in_lds: bool = True) -> int:
    """K tiles of UE8M0 scales a chunk copy moves (``SCALE_CHUNK``), 1 for one
    K tile's a stage.

    Chunks need the scales staged through LDS (``lds_scales``; the kernel
    takes the chunk only where it stages them), a split's K tiles a whole
    number of chunks, at least
    ``NUM_BUFFERS - 1`` tiles a chunk (the next chunk's copy rides in a
    stage that completes before its first tile), at most 64 dwords a chunk
    row (a wave instruction covers whole rows) and the two chunk slots in
    LDS beside the value ring (B's stages too unless ``b_in_lds`` is off: B
    straight to registers). The largest of 8, 4 and 2 that qualifies and
    is at most ``TOKENSPEED_MXFP8_DECODE_SCALE_CHUNK`` (default 8).
    """
    block_m, block_n, block_k, warps_m, warps_n, num_buffers, split_k, _ = config
    if not lds_scales:
        return 1
    tiles = K // block_k // split_k
    groups = block_k // MXFP8_SCALE_GROUP
    values = num_buffers * (
        _value_lds_bytes(block_m, block_k)
        + (_value_lds_bytes(block_n, block_k) if b_in_lds else 0)
    )
    for chunk in (8, 4, 2):
        if (
            chunk <= _MAX_SCALE_CHUNK
            and tiles % chunk == 0
            and chunk >= num_buffers - 1
            and chunk * groups // 4 <= 64
            and values + 2 * (block_m + block_n) * chunk * groups <= _LDS_BYTES
        ):
            return chunk
    return 1


# B of a preshuffled weight straight into registers (``DIRECT_B``) where the
# kernel allows it, rather than through the preshuffled LDS order; read once.
_PRESHUFFLED_DIRECT_B = (
    os.environ.get("TOKENSPEED_MXFP8_PRESHUFFLE_DIRECT_B", "1") != "0"
)


# B of the issued tile loaded before a step's LDS reads, into a register ring
# one slot deeper (B_EARLY, aiter's b_ahead + 1 sets), where B goes straight
# to registers beside scale chunks; read once. Opt-in ("1").
_DIRECT_B_EARLY = os.environ.get("TOKENSPEED_MXFP8_DIRECT_B_EARLY", "0") == "1"
# A scheduling barrier at the end of each direct-B step (STEP_FENCE); read
# once. Opt-in ("1").
_DIRECT_B_STEP_FENCE = os.environ.get("TOKENSPEED_MXFP8_DIRECT_B_FENCE", "0") == "1"
# Each direct-B steady step in aiter's order, its LDS reads before the
# copies (READS_FIRST, _direct_b_step); read once. "0" keeps the
# copies-first step (the order before it). B_EARLY and STEP_FENCE act on
# the reads-first step only.
_DIRECT_B_READS_FIRST = (
    os.environ.get("TOKENSPEED_MXFP8_DIRECT_B_READS_FIRST", "1") != "0"
)
if (_DIRECT_B_EARLY or _DIRECT_B_STEP_FENCE) and not _DIRECT_B_READS_FIRST:
    raise ValueError(
        "TOKENSPEED_MXFP8_DIRECT_B_EARLY=1 and TOKENSPEED_MXFP8_DIRECT_B_FENCE=1 "
        "act on the reads-first direct-B step only "
        "(TOKENSPEED_MXFP8_DIRECT_B_READS_FIRST=0 keeps the copies-first one)"
    )


def _direct_b(config, b_preshuffled: bool) -> bool:
    """Whether a launch may load B straight to registers (``DIRECT_B``): a
    preshuffled B (``TOKENSPEED_MXFP8_PRESHUFFLE_DIRECT_B``, default on); the
    kernel takes it where its scales stage through LDS and ``WARPS_M == 1``."""
    return b_preshuffled and _PRESHUFFLED_DIRECT_B


def _launch(
    A,
    B,
    A_scales,
    B_scales,
    C,
    config,
    counters,
    *,
    group_n=0,
    stride_ag=0,
    stride_asg=0,
    out_scales=None,
    b_preshuffled=False,
):
    """Launch the decode kernel; ``group_n`` > 0 runs the grouped form (A's
    group stride ``stride_ag``, its scales' ``stride_asg``), ``out_scales``
    the quantizing epilogue into E4M3 ``C`` and ``b_preshuffled`` reads B as
    the (16, 16)-preshuffled weight (see the kernel's docstring)."""
    block_m, block_n, block_k, warps_m, warps_n, num_buffers, split_k, num_xcds = config
    M, K = A.shape
    N = B.shape[0]
    num_tiles = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
    if split_k > 1:
        check_splitk_counters(counters, num_tiles, A.device, "gfx950 MXFP8 decode GEMM")
        partial = _get_partial_scratch(
            A.device, num_tiles * split_k * block_m * block_n
        )
    else:
        partial = counters = C
    fp32_scales = A_scales.dtype == torch.float32
    lds_scales = _lds_scales(config, K, A_scales, B_scales, stride_asg)
    # K128 FP8 operands need more per-wave state than one or two waves hold;
    # distribute a full 64-square tile over four waves. The tuned configs
    # already list the warps they run; this covers heuristic ones.
    if block_m == 64 and block_n == 64 and warps_m * warps_n < 4:
        warps_m, warps_n = 2, 2
    aligned = all(
        value.stride(0) % 16 == 0 and value.data_ptr() % 16 == 0 for value in (A, B)
    )
    direct_b = _direct_b(config, b_preshuffled)
    # The kernel's B_DIRECT where its scales stage (the only tiles chunks act on).
    b_in_lds = not (direct_b and warps_m == 1 and aligned)
    gluon_mm_mxfp8_decode_gfx950[(num_tiles * split_k,)](
        A,
        B,
        A_scales,
        B_scales,
        C,
        partial,
        counters,
        M,
        N,
        K,
        A.stride(0),
        B.stride(0),
        A_scales.stride(0),
        B_scales.stride(0),
        C.stride(0),
        A_scales.stride(1),
        B_scales.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        WARPS_M=warps_m,
        WARPS_N=warps_n,
        NUM_BUFFERS=num_buffers,
        SPLIT_K=split_k,
        NUM_XCDS=num_xcds,
        FP32_SCALES=fp32_scales,
        ALIGNED_VALUES=aligned,
        num_warps=warps_m * warps_n,
        **(
            {
                "GROUP_N": group_n,
                "stride_ag": stride_ag,
                "stride_asg": stride_asg,
            }
            if group_n
            else {}
        ),
        **(
            {
                "QUANT_OUT": True,
                "out_scales_ptr": out_scales,
                "stride_osm": out_scales.stride(0),
            }
            if out_scales is not None
            else {}
        ),
        LDS_SCALES=lds_scales,
        DIRECT_B=direct_b,
        B_PRESHUFFLED=b_preshuffled,
        SCALE_CHUNK=(
            1
            if (N, K, tuple(config)) in _PER_STAGE_SCALE_CONFIGS
            else _scale_chunk(config, K, lds_scales, b_in_lds)
        ),
        **({"B_EARLY": True} if direct_b and _DIRECT_B_EARLY else {}),
        **({"STEP_FENCE": True} if direct_b and _DIRECT_B_STEP_FENCE else {}),
        **({"READS_FIRST": False} if direct_b and not _DIRECT_B_READS_FIRST else {}),
        **extern_compile_options(),
    )
    return C


# Tile configuration: (BLOCK_M, BLOCK_N, BLOCK_K, WARPS_M, WARPS_N,
# NUM_BUFFERS, SPLIT_K, NUM_XCDS). A call uses the config of the smallest M
# bucket covering its M, so M stays a runtime argument within a bucket.
# Buckets above 256 rows serve only the shapes that list them.
DECODE_M_BUCKETS = (16, 32, 64, 128, 256, 512, 768, 1024)
MAX_M = DECODE_M_BUCKETS[-1]
_Config = tuple[int, int, int, int, int, int, int, int]

# Sweeps on gfx950 at the DeepSeek V4.1 TP4 decode shapes (graph-replayed,
# rotating buffers), keyed by (N, K) and then by M bucket (measured at
# M = 6, 24, 48, 96, 192, 384). The 2**26-element weights (25600x6144,
# 5120x15360) keep no 128/256 buckets: mm() routes them to the large-tile
# kernel above 64 rows. Only shapes with a 512 bucket, where this kernel beat
# the large-tile one at 384 rows, take it above 256 rows.
# Other shapes use _heuristic_config.
#
# DSV41_DEP8_DECODE_BUCKETS: DeepSeek V4.1 Flash at DEP8, whose decode pass
# pads its rows to 257-1,024 (mostly 513-768), adds the entries marked so:
# the 512 bucket of the shared expert down (5120, 2304) and of the DSpark
# context_wkv (1536, 5120: a 128x64x256 tile on two waves, split 2, its
# scales staged through LDS, faster than the 32x64x128 one-wave tile at
# every row of the bucket in two leases of the decode-tile sweep,
# gfx950-dsv41-dep8-decode-tiles.json); with the UE8M0 scales copied in
# chunks of K tiles (SCALE_CHUNK), wq_a_wkv's 768 and 1,024 buckets and
# DSpark context_wkv's 1,024 bucket on a 128x64x128 tile of 2x2 waves, and
# wo_b's 768 bucket on a 128x128x128 tile of 2x4 waves. Each was swept
# against the UE8M0 large-tile alternatives on MI355X under HIP graph replay
# after the benchmark's 256 MiB cache clear and is faster than the
# large-tile kernel (and its smaller tiles, mm._NATIVE_TUNED_CONFIGS) at
# every row measured in its bucket, by at least 0.5 us with disjoint
# repetitions for the chunked ones. The indexer wq_b's 768 and 1,024
# buckets gave way to the large-tile kernel's 128x64 tile
# (mm._NATIVE_TUNED_CONFIGS), faster at every row of both buckets.
_DECODE_CONFIGS: dict[tuple[int, int], dict[int, _Config]] = {
    (8192, 1280): {
        16: (16, 32, 256, 1, 2, 6, 1, 8),
        32: (32, 32, 256, 1, 2, 6, 1, 8),
        64: (64, 32, 256, 2, 1, 4, 1, 8),
        128: (64, 64, 256, 2, 2, 3, 1, 8),
        256: (128, 64, 128, 2, 1, 4, 1, 8),
        512: (128, 128, 128, 2, 2, 3, 1, 8),
    },
    (5120, 2048): {
        16: (16, 32, 256, 1, 2, 6, 1, 8),
        32: (32, 32, 256, 2, 1, 4, 1, 8),
        64: (16, 64, 256, 1, 2, 3, 1, 8),
        128: (32, 64, 256, 1, 1, 3, 1, 8),
        256: (32, 128, 128, 1, 2, 3, 1, 8),
        512: (128, 64, 128, 2, 1, 3, 1, 8),
    },
    (1152, 5120): {
        16: (16, 32, 256, 1, 2, 4, 5, 8),
        32: (32, 32, 256, 1, 1, 4, 5, 8),
        64: (32, 16, 128, 1, 1, 4, 5, 8),
        128: (32, 64, 256, 1, 1, 3, 4, 8),
        256: (32, 64, 256, 1, 1, 4, 2, 8),
        512: (32, 64, 256, 1, 1, 3, 1, 8),
    },
    (5120, 576): {
        16: (16, 32, 128, 1, 2, 6, 1, 8),
        32: (32, 32, 128, 2, 2, 6, 1, 8),
        64: (16, 64, 128, 1, 2, 6, 1, 8),
        128: (32, 64, 128, 1, 4, 6, 1, 8),
        256: (64, 64, 128, 2, 2, 3, 1, 8),
        512: (128, 64, 128, 4, 2, 4, 1, 8),
    },
    (1792, 5120): {
        16: (16, 16, 256, 1, 1, 4, 4, 8),
        32: (32, 16, 256, 1, 1, 4, 4, 8),
        64: (32, 32, 256, 2, 1, 4, 2, 8),
        128: (64, 32, 256, 2, 1, 6, 2, 8),
        256: (128, 32, 128, 2, 1, 4, 2, 8),
        512: (128, 64, 256, 2, 1, 2, 2, 8),
        # DSV41_DEP8_DECODE_BUCKETS (wq_a_wkv, scale chunks).
        768: (128, 64, 128, 2, 2, 4, 1, 8),
        1024: (128, 64, 128, 2, 2, 4, 1, 8),
    },
    (4096, 1280): {
        16: (16, 16, 256, 1, 1, 6, 1, 8),
        32: (16, 32, 256, 1, 2, 4, 1, 8),
        64: (32, 32, 256, 2, 1, 4, 1, 8),
        128: (64, 32, 256, 2, 1, 4, 1, 8),
        256: (64, 64, 256, 2, 2, 4, 1, 8),
        512: (128, 64, 256, 4, 1, 3, 1, 8),
    },
    # Shared expert down (DSV41_DEP8_DECODE_BUCKETS): only the 512 bucket;
    # up to 256 rows the heuristic configs.
    (5120, 2304): {
        512: (128, 64, 128, 2, 1, 3, 1, 8),
    },
    (1536, 5120): {
        16: (16, 32, 256, 1, 1, 6, 4, 8),
        32: (32, 32, 256, 1, 1, 4, 5, 8),
        64: (32, 32, 256, 1, 2, 3, 5, 8),
        128: (64, 32, 256, 2, 1, 3, 5, 8),
        256: (32, 64, 128, 1, 1, 4, 2, 8),
        # DSV41_DEP8_DECODE_BUCKETS (DSpark context_wkv).
        512: (128, 64, 256, 2, 1, 3, 2, 8),
        1024: (128, 64, 128, 2, 2, 4, 1, 8),
    },
    # DSV41_DEP8_DECODE_BUCKETS: wo_b, 513-768 rows only.
    (5120, 8192): {
        768: (128, 128, 128, 2, 4, 4, 1, 8),
    },
    (25600, 6144): {
        16: (16, 64, 256, 1, 2, 2, 1, 8),
        32: (32, 128, 256, 1, 1, 3, 1, 8),
        64: (64, 128, 256, 1, 2, 3, 1, 8),
    },
    (5120, 15360): {
        16: (16, 32, 256, 1, 2, 2, 4, 8),
        32: (32, 32, 256, 1, 1, 3, 4, 8),
        64: (64, 128, 256, 1, 2, 3, 5, 8),
    },
}

# TOKENSPEED_DSV41_MXFP8_DEP8_TABLES (read once at import): unset or any
# value but "0" keeps the DeepSeek V4.1 DEP8 tables (the DSV41_DEP8 entries
# above and mm._NATIVE_TUNED_CONFIGS); "0" drops them, so the decode kernel
# and the large-tile kernel select as before them: the entries the
# DSV41_DEP8_DECODE_BUCKETS added go, DSpark context_wkv's 512 bucket keeps
# its one-wave 32x64x128 tile, and the large-tile kernel runs the 256x256
# tile with the cost model's splits at every row.
DSV41_MXFP8_DEP8_TABLES_ENV = "TOKENSPEED_DSV41_MXFP8_DEP8_TABLES"


def dsv41_mxfp8_dep8_tables_from_env(environ=os.environ) -> bool:
    """Whether the DeepSeek V4.1 DEP8 MXFP8 tables are on
    (``TOKENSPEED_DSV41_MXFP8_DEP8_TABLES``; on unless "0")."""
    return environ.get(DSV41_MXFP8_DEP8_TABLES_ENV, "1") != "0"


DSV41_MXFP8_DEP8_TABLES = dsv41_mxfp8_dep8_tables_from_env()

# Each DSV41_DEP8_DECODE_BUCKETS entry of _DECODE_CONFIGS and the config its
# bucket held before it (None: the bucket had no entry).
_DSV41_DEP8_DECODE_PRIOR: dict[tuple[int, int], dict[int, _Config | None]] = {
    (1792, 5120): {768: None, 1024: None},
    (5120, 2304): {512: None},
    (1536, 5120): {512: (32, 64, 128, 1, 1, 3, 2, 8), 1024: None},
    (5120, 8192): {768: None},
}


def _without_dsv41_dep8_decode_buckets(
    configs: dict[tuple[int, int], dict[int, _Config]],
) -> dict[tuple[int, int], dict[int, _Config]]:
    """``configs`` with each DSV41_DEP8_DECODE_BUCKETS entry replaced by the
    config before it, or removed (and a shape left with no bucket removed)."""
    table = {shape: dict(buckets) for shape, buckets in configs.items()}
    for shape, prior in _DSV41_DEP8_DECODE_PRIOR.items():
        buckets = table.get(shape, {})
        for bucket, config in prior.items():
            if config is None:
                buckets.pop(bucket, None)
            else:
                buckets[bucket] = config
        if buckets:
            table[shape] = buckets
        else:
            table.pop(shape, None)
    return table


if not DSV41_MXFP8_DEP8_TABLES:
    _DECODE_CONFIGS = _without_dsv41_dep8_decode_buckets(_DECODE_CONFIGS)

# The (16, 16)-preshuffled weight's own entries (TOKENSPEED_DSV41_MXFP8_PRESHUFFLE),
# which take precedence over _DECODE_CONFIGS for it and add buckets above 256
# rows for it alone (supports_gluon_mm_mxfp8_decode_gfx950's b_preshuffled):
# one-wave-row tiles, whose B loads straight into registers (DIRECT_B,
# _direct_b_step). Each is the DEP8 decode-tile sweep's pick on MI355X (HIP
# graph replay, 256 MiB clear, 3 repetitions; gfx950-dsv41-dep8-decode-tiles
# with the preshuffled weight): faster than the preshuffled weight's served
# selection at every row of its bucket, by at least 0.5 us with disjoint
# repetitions. One K split everywhere (no arrival counters).
_PRESHUFFLED_DECODE_CONFIGS: dict[tuple[int, int], dict[int, _Config]] = {
    # wo_b: 513-768 (1.2-5.8 us a launch).
    (5120, 8192): {768: (128, 128, 128, 1, 4, 4, 1, 8)},
    # wq_a_wkv: 769-1,024 (1.0-2.0 us).
    (1792, 5120): {1024: (64, 128, 128, 1, 4, 4, 1, 8)},
    # The shared expert's gate_up: 257-512 (4.9-12.1 us), 513-768 (1.7-7.4
    # us), over the large tile.
    (4608, 5120): {
        512: (64, 128, 128, 1, 4, 4, 1, 8),
        768: (128, 128, 128, 1, 4, 4, 1, 8),
    },
    # The shared expert's down: 513-768 (4.1-6.2 us), over the large tile.
    (5120, 2304): {768: (128, 128, 128, 1, 4, 3, 1, 8)},
    # The indexer's wq_b: 513-1,024 (1.0-1.9 us), over the large tile's
    # 128x64 tile.
    (4096, 1280): {
        768: (128, 128, 128, 1, 4, 3, 1, 8),
        1024: (128, 128, 128, 1, 4, 3, 1, 8),
    },
    # DSpark context_wkv: 769-1,024 (1.4-2.6 us).
    (1536, 5120): {1024: (64, 128, 128, 1, 4, 4, 1, 8)},
}

# The FP32 block-scale contract's own sweeps, which take precedence for it:
# GLM-5.3 q_b / wq_b / o_proj at TP8 and TP4 on MI355X under graph replay
# with cold weights, at the row counts no other FP32 kernel serves faster.
_FP32_DECODE_CONFIGS: dict[tuple[int, int], dict[int, _Config]] = {
    (2048, 2048): {
        128: (64, 16, 128, 2, 1, 6, 1, 8),
        256: (64, 32, 128, 2, 1, 6, 1, 8),
    },
    (4096, 2048): {
        128: (64, 32, 128, 2, 1, 6, 1, 8),
        256: (64, 64, 128, 2, 2, 6, 1, 8),
    },
    (6144, 2048): {
        64: (64, 32, 128, 2, 1, 6, 1, 8),
        128: (64, 64, 128, 2, 2, 6, 1, 8),
        256: (64, 32, 128, 1, 1, 3, 1, 8),
    },
}

# Untuned fallback per M bucket: (BLOCK_M, BLOCK_N, WARPS_M, WARPS_N,
# NUM_BUFFERS) with BLOCK_K = 128, the most common winners above.
_HEURISTIC_TILES: dict[int, tuple[int, int, int, int, int]] = {
    16: (16, 32, 1, 2, 8),
    32: (32, 32, 1, 2, 6),
    64: (32, 64, 2, 2, 4),
    128: (64, 64, 2, 2, 4),
    256: (64, 64, 1, 2, 3),
}
# Split K until the grid reaches this many programs.
_MIN_PROGRAMS = 128


def _heuristic_config(M: int, N: int, K: int, bucket: int) -> _Config:
    block_m, block_n, warps_m, warps_n, num_buffers = _HEURISTIC_TILES[bucket]
    block_k = 128
    k_tiles = triton.cdiv(K, block_k)
    tiles = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
    split_k = 1
    for candidate in (2, 4, 5, 8):
        if tiles * split_k >= _MIN_PROGRAMS:
            break
        if k_tiles % candidate == 0 and k_tiles // candidate >= 4:
            split_k = candidate
    num_buffers = min(num_buffers, max(2, k_tiles // split_k))
    return (block_m, block_n, block_k, warps_m, warps_n, num_buffers, split_k, 8)


def _choose_config(
    M: int, N: int, K: int, fp32_scales: bool, b_preshuffled: bool = False
) -> _Config:
    """The config of the smallest bucket covering ``M``: the FP32 contract's
    own, then (``b_preshuffled``) the preshuffled weight's, then the tuned
    table's, else the heuristic tile."""
    bucket = next(bound for bound in DECODE_M_BUCKETS if M <= bound)
    tuned = (_FP32_DECODE_CONFIGS if fp32_scales else {}).get((N, K), {}).get(bucket)
    if tuned is None and b_preshuffled:
        tuned = _PRESHUFFLED_DECODE_CONFIGS.get((N, K), {}).get(bucket)
    if tuned is None:
        tuned = _DECODE_CONFIGS.get((N, K), {}).get(bucket)
    if tuned is not None:
        return tuned
    return _heuristic_config(M, N, K, bucket)


def gluon_mm_mxfp8_decode_num_counters_gfx950(
    m: int, n: int, k: int, *, fp32_scales: bool, b_preshuffled: bool = False
) -> int:
    """Split-K arrival counters a decode MXFP8 launch needs; 0 without split-K.

    ``fp32_scales`` is whether the launch takes FP32 K128 block scales (the
    contract has its own measured configurations) rather than UE8M0 ones;
    ``b_preshuffled`` whether B is the preshuffled weight (its own configs).
    """
    block_m, block_n, *_, split_k, _ = _choose_config(
        m, n, k, fp32_scales, b_preshuffled
    )
    if split_k == 1:
        return 0
    return triton.cdiv(m, block_m) * triton.cdiv(n, block_n)


def supports_gluon_mm_mxfp8_decode_gfx950(
    m: int, n: int, k: int, b_preshuffled: bool = False
) -> bool:
    """Whether the decode MXFP8 GEMM covers an ``[m, k] x [n, k]`` problem.

    Up to 256 rows every shape; above, only an ``(n, k)`` with a tuned config
    for the bucket covering ``m`` (with ``b_preshuffled``, a preshuffled
    weight's own config too, ``_PRESHUFFLED_DECODE_CONFIGS``).
    """
    if not 1 <= m <= MAX_M:
        return False
    bucket = next(bound for bound in DECODE_M_BUCKETS if m <= bound)
    return (
        (
            m <= 256
            or bucket in _DECODE_CONFIGS.get((n, k), {})
            or (b_preshuffled and bucket in _PRESHUFFLED_DECODE_CONFIGS.get((n, k), {}))
        )
        and n >= 16
        and k >= 128
        and k % MXFP8_SCALE_GROUP == 0
        # Buffer offsets are 32-bit.
        and n * k < 2**31
    )


def _validate_scale(name: str, scale: torch.Tensor, rows: int, k: int) -> None:
    expected = (rows, k // MXFP8_SCALE_GROUP)
    if scale.dtype != torch.uint8 or tuple(scale.shape) != expected:
        raise ValueError(
            f"{name} must be uint8 E8M0 with shape {expected}, "
            f"got dtype={scale.dtype}, shape={tuple(scale.shape)}"
        )
    if scale.stride(1) != 1:
        raise ValueError(f"{name} must have unit inner stride")


def launch_gluon_mm_mxfp8_decode_gfx950(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scales: torch.Tensor,
    B_scales: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    alpha: torch.Tensor | None,
    block_size: list[int],
    counters: torch.Tensor,
    out: torch.Tensor | None,
    b_preshuffled: bool = False,
) -> torch.Tensor:
    """Compute a decode-sized MXFP8 ``A @ B.T`` on gfx950.

    Args:
        A: E4M3 activation ``[M, K]`` with unit inner stride and
            ``1 <= M <= 256``; ``257 <= M <= 1024`` only for ``(N, K)`` pairs
            with a config for the bucket covering ``M`` (see
            ``supports_gluon_mm_mxfp8_decode_gfx950``). Native UE8M0
            additionally requires 16-byte-aligned rows.
        B: E4M3 weight ``[N, K]`` with the same value-stride contract;
            ``K`` must be a multiple of 32.
        A_scales: uint8 UE8M0 ``[M, K/32]`` with unit inner stride, or FP32
            ``[M, ceil(K/128)]`` with arbitrary strides.
        B_scales: uint8 UE8M0 ``[N, K/32]`` with unit inner stride, or FP32
            ``[ceil(N/128), ceil(K/128)]`` with arbitrary strides.
        out_dtype: BF16 or FP16 output element type.
        alpha: Optional output multiplier applied after the GEMM.
        block_size: ``[1, 32]`` for UE8M0 or ``[128, 128]`` for FP32 scales;
            the latter requires BF16 output.
        counters: Zeroed int32 split-K arrival counters, at least
            ``gluon_mm_mxfp8_decode_num_counters_gfx950(M, N, K, fp32_scales=...)``
            of them;
            the launch leaves them zeroed (see ``splitk.py``).
        out: Optional ``[M, N]`` output with unit inner stride.
        b_preshuffled: ``B`` holds the (16, 16)-preshuffled bytes of the
            weight (``preshuffle_mxfp8_weight_gfx950``): contiguous, UE8M0
            scales, ``N % 16 == 0``; the result is bitwise the row-major
            weight's.

    Returns:
        The supplied ``out`` tensor or a newly allocated ``[M, N]`` tensor.
    """
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("gfx950 MXFP8 decode GEMM requires rank-2 A and B")
    if A.dtype != torch.float8_e4m3fn or B.dtype != torch.float8_e4m3fn:
        raise TypeError("gfx950 MXFP8 decode GEMM requires E4M3 A and B")
    if not A.is_cuda or B.device != A.device:
        raise ValueError("gfx950 MXFP8 decode GEMM requires colocated GPU operands")
    fp32_scales = list(block_size) == [128, 128]
    if list(block_size) not in ([1, MXFP8_SCALE_GROUP], [128, 128]):
        raise ValueError("gfx950 decode GEMM requires block_size=[1, 32] or [128, 128]")
    if out_dtype not in _SUPPORTED_OUTPUT_DTYPES:
        raise TypeError(f"gfx950 MXFP8 decode GEMM does not support {out_dtype}")
    if fp32_scales and out_dtype != torch.bfloat16:
        raise TypeError("FP32 block-scale decode GEMM requires BF16 output")
    M, K = A.shape
    N, b_k = B.shape
    if b_k != K:
        raise ValueError(f"gfx950 MXFP8 decode GEMM K mismatch: A={K}, B={b_k}")
    if not supports_gluon_mm_mxfp8_decode_gfx950(M, N, K, b_preshuffled):
        raise ValueError(f"gfx950 MXFP8 decode GEMM does not cover M={M}, N={N}, K={K}")
    for name, tensor in (("A", A), ("B", B)):
        if (
            tensor.stride(1) != 1
            or (not fp32_scales and tensor.stride(0) % 16 != 0)
            or (not fp32_scales and tensor.data_ptr() % 16 != 0)
        ):
            raise ValueError(
                f"gfx950 MXFP8 decode GEMM requires {name} with unit inner "
                "stride and 16-byte-aligned rows"
            )
    if A_scales.device != A.device or B_scales.device != A.device:
        raise ValueError("gfx950 MXFP8 decode scales must share the operand device")
    if fp32_scales:
        for name, scale, rows in (
            ("A_scales", A_scales, M),
            ("B_scales", B_scales, triton.cdiv(N, 128)),
        ):
            if scale.dtype != torch.float32 or tuple(scale.shape) != (
                rows,
                triton.cdiv(K, 128),
            ):
                raise ValueError(
                    f"{name} must be FP32 with shape {(rows, triton.cdiv(K, 128))}, "
                    f"got dtype={scale.dtype}, shape={tuple(scale.shape)}"
                )
    else:
        _validate_scale("A_scales", A_scales, M, K)
        _validate_scale("B_scales", B_scales, N, K)

    if out is None:
        output = torch.empty((M, N), device=A.device, dtype=out_dtype)
    else:
        output = out
        if (
            tuple(output.shape) != (M, N)
            or output.dtype != out_dtype
            or output.device != A.device
            or output.stride(1) != 1
        ):
            raise ValueError(
                "gfx950 MXFP8 decode out must have matching shape/device/dtype "
                "and unit inner stride"
            )
    if b_preshuffled and (
        fp32_scales
        or not B.is_contiguous()
        or not supports_preshuffled_mxfp8_weight(N, K)
    ):
        raise ValueError(
            "a preshuffled gfx950 MXFP8 decode weight must be a contiguous "
            "[N, K] with N % 16 == 0 and UE8M0 scales"
        )
    _launch(
        A,
        B,
        A_scales,
        B_scales,
        output,
        _choose_config(M, N, K, fp32_scales, b_preshuffled),
        counters,
        b_preshuffled=b_preshuffled,
    )
    if alpha is not None:
        output.mul_(alpha.to(device=output.device, dtype=output.dtype))
    return output


__all__ = [
    "gluon_mm_mxfp8_decode_num_counters_gfx950",
    "launch_gluon_mm_mxfp8_decode_gfx950",
    "supports_gluon_mm_mxfp8_decode_gfx950",
]
