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

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options, wait_vmem
from tokenspeed_kernel_amd._scratch import stream_scratch
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import dep8_regions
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
def _scale_shared_layout(rows, groups):
    """LDS layout of one K tile's [rows, groups] scale bytes.

    A scaled 16x16x128 MFMA lane reads group ``lane // 16 + 4 * step`` of its
    row for K step ``step``; storing each row's groups as (group % 4) major
    puts a lane's bytes for all steps of the tile next to each other, so one
    LDS read fetches them.
    """
    steps = max(groups // 4, 1)
    bases = []
    s = 1
    while s < steps:
        bases.append([0, 4 * s])
        s *= 2
    g = 1
    while g < min(groups, 4):
        bases.append([0, g])
        g *= 2
    r = 1
    while r < rows:
        bases.append([r, 0])
        r *= 2
    return gl.SharedLinearLayout(offset_bases=bases)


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
    stride_ask,
    stride_bsk,
    b_reg_offsets,
    B_PRESHUFFLED: gl.constexpr,
    STAGE_SCALES: gl.constexpr = True,
):
    """Start loading one K tile: scales into registers or LDS, values into LDS.

    With ``B_PRESHUFFLED`` the weight values load straight into registers in the
    MFMA operand layout (no LDS); only the activation tile goes through LDS.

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

    With ``STAGE_SCALES`` off an LDS-staged operand's scales are not copied
    here: the caller copies several K tiles' scales at once
    (``_issue_scale_chunk``, ``SCALE_CHUNK``).
    """
    # Advance the scalar base pointers rather than the per-lane offsets, so a
    # runtime K loop adds nothing per lane and keeps no extra offset vectors.
    GROUP_SIZE: gl.constexpr = 128 if FP32_SCALES else SCALE_GROUP
    kg = k0 // GROUP_SIZE
    b_offsets, b_step = b_offsets
    if B_PRESHUFFLED:
        # The split prologue or chunk copies supply both scales in LDS.
        a_s = k0
        b_s = k0
    elif FP32_SCALES:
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
        # An LDS-staged operand returns a placeholder: _mma_tile reads LDS.
        a_s = 0
        b_s = 0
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
    b_v = a_s
    if B_PRESHUFFLED:
        # Preshuffled: K advances in 1 KiB blocks of 64 K.
        b_v = cdna4.buffer_load(b_ptr + k0 * 16, b_reg_offsets)
        async_copy.buffer_load_to_shared(smem_a, a_ptr + k0, a_offsets, mask=a_row_mask)
    elif not ALIGNED_VALUES:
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
                b_ptr + k0 * b_step,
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
            smem_b, b_ptr + k0 * b_step, b_offsets, mask=(b_k_offs + k0 < K)[:, None]
        )
    else:
        async_copy.buffer_load_to_shared(smem_a, a_ptr + k0, a_offsets, mask=a_row_mask)
        async_copy.buffer_load_to_shared(smem_b, b_ptr + k0 * b_step, b_offsets)
    async_copy.commit_group()
    return a_s, b_s, b_v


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
    smem_ls_a,
    smem_ls_b,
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
    b_reg_offsets,
    B_PRESHUFFLED: gl.constexpr,
):
    """One steady-state step of the chunked-scale pipeline (B via LDS or registers).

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
    a_s, b_s, b_v = stage
    issue = t + NUM_BUFFERS - 1
    if ISSUE_CHUNK:
        _issue_scale_chunk(
            smem_ls_a.index(1 - slot),
            smem_ls_b.index(1 - slot),
            a_scales_ptr,
            b_scales_ptr,
            as_copy,
            bs_copy,
            (t + SCALE_CHUNK) * SCALE_GROUPS,
        )
    nxt = _issue_stage(
        smem_a.index(issue % NUM_BUFFERS),
        smem_b.index(issue % NUM_BUFFERS),
        smem_ls_a,
        smem_ls_b,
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
        issue * BLOCK_K,
        k_begin,
        K,
        K_TAIL,
        GROUPS_PER_TILE,
        False,
        ALIGNED_VALUES,
        True,
        True,
        stride_ask,
        stride_bsk,
        b_reg_offsets,
        B_PRESHUFFLED,
        False,
    )
    acc = _mma_tile(
        smem_a.index(t % NUM_BUFFERS),
        smem_b.index(t % NUM_BUFFERS),
        a_s,
        b_s,
        b_v,
        acc,
        dot_a,
        dot_b,
        mfma,
        BLOCK_M,
        BLOCK_N,
        GROUPS_PER_TILE,
        False,
        B_PRESHUFFLED,
        t,
        smem_ls_a,
        smem_ls_b,
        scale_a,
        scale_b,
        smem_ls_a.index(slot).slice(j * SCALE_GROUPS, SCALE_GROUPS, dim=1),
        smem_ls_b.index(slot).slice(j * SCALE_GROUPS, SCALE_GROUPS, dim=1),
        True,
        True,
    )
    return acc, nxt


@gluon.jit
def _mma_tile(
    buf_a,
    buf_b,
    a_s,
    b_s,
    b_v,
    acc,
    dot_a: gl.constexpr,
    dot_b: gl.constexpr,
    mfma: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    GROUPS_PER_TILE: gl.constexpr,
    FP32_SCALES: gl.constexpr,
    B_PRESHUFFLED: gl.constexpr,
    t,
    smem_as,
    smem_bs,
    scale_a: gl.constexpr,
    scale_b: gl.constexpr,
    buf_ls_a,
    buf_ls_b,
    LDS_A: gl.constexpr,
    LDS_B: gl.constexpr,
):
    """Accumulate one K tile with the arithmetic of its scale contract.

    ``LDS_A`` (``LDS_B``) reads the operand's UE8M0 scales from its LDS stage
    ``buf_ls_a`` (``buf_ls_b``) in the scaled MFMA's scale layout; otherwise
    ``a_s`` (``b_s``) holds them in registers (or, with ``B_PRESHUFFLED``,
    the split's scale tiles ``smem_as`` / ``smem_bs`` do).
    """
    if B_PRESHUFFLED and not LDS_A:
        a_s = smem_as.index(t).load(scale_a)
        b_s = smem_bs.index(t).load(scale_b)
    if LDS_A:
        a_s = buf_ls_a.load(scale_a)
    if LDS_B:
        b_s = buf_ls_b.load(scale_b)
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
    elif B_PRESHUFFLED:
        acc = cdna4.mfma_scaled(buf_a.load(dot_a), a_s, "e4m3", b_v, b_s, "e4m3", acc)
    else:
        acc = cdna4.mfma_scaled(
            buf_a.load(dot_a), a_s, "e4m3", buf_b.load(dot_b), b_s, "e4m3", acc
        )
    return acc


@gluon.jit
def _swiglu_weight_rows(n_tile, cols, BLOCK_N: gl.constexpr, INTER: gl.constexpr):
    """Return the weight rows of a SwiGLU tile's columns.

    Each 64 columns hold 32 gate rows, then the matching 32 up rows
    (``INTER`` rows later).
    """
    w = cols % 64
    act = n_tile * (BLOCK_N // 2) + (cols // 64) * 32 + w % 32
    return act + INTER * (w // 32)


@gluon.jit
def _steady_step(
    t,
    scales,
    acc,
    smem_a,
    smem_b,
    a_ptr,
    b_ptr,
    a_scales_ptr,
    b_scales_ptr,
    a_offsets,
    b_offsets,
    as_offsets,
    bs_offsets,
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
    stride_ask,
    stride_bsk,
    b_reg_offsets,
    B_PRESHUFFLED: gl.constexpr,
    dot_a: gl.constexpr,
    dot_b: gl.constexpr,
    mfma: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    smem_as,
    smem_bs,
    scale_a: gl.constexpr,
    scale_b: gl.constexpr,
    smem_ls_a,
    smem_ls_b,
    as_copy,
    bs_copy,
    LDS_A: gl.constexpr,
    LDS_B: gl.constexpr,
):
    """One steady-state K step: wait for stage t, issue stage t + NUM_BUFFERS - 1, accumulate stage t."""
    # Every iteration issues one stage, so NUM_BUFFERS - 2 stay in flight.
    async_copy.wait_group(NUM_BUFFERS - 2)
    a_s, b_s, b_v = scales[0]
    issue = t + NUM_BUFFERS - 1
    next_scales = _issue_stage(
        smem_a.index(issue % NUM_BUFFERS),
        smem_b.index(issue % NUM_BUFFERS),
        smem_ls_a.index(issue % NUM_BUFFERS),
        smem_ls_b.index(issue % NUM_BUFFERS),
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
        issue * BLOCK_K,
        k_begin,
        K,
        K_TAIL,
        GROUPS_PER_TILE,
        FP32_SCALES,
        ALIGNED_VALUES,
        LDS_A,
        LDS_B,
        stride_ask,
        stride_bsk,
        b_reg_offsets,
        B_PRESHUFFLED,
    )
    acc = _mma_tile(
        smem_a.index(t % NUM_BUFFERS),
        smem_b.index(t % NUM_BUFFERS),
        a_s,
        b_s,
        b_v,
        acc,
        dot_a,
        dot_b,
        mfma,
        BLOCK_M,
        BLOCK_N,
        GROUPS_PER_TILE,
        FP32_SCALES,
        B_PRESHUFFLED,
        t,
        smem_as,
        smem_bs,
        scale_a,
        scale_b,
        smem_ls_a.index(t % NUM_BUFFERS),
        smem_ls_b.index(t % NUM_BUFFERS),
        LDS_A,
        LDS_B,
    )
    scales = scales[1:] + (next_scales,)
    return scales, acc


@gluon.jit
def _preshuffled_offsets(n, k, K: gl.constexpr):
    offsets = ((n // 16) * (K // 64) * 1024 + (n % 16) * 16)[None, :] + (
        (k // 64) * 1024 + ((k % 64) // 16) * 256 + k % 16
    )[:, None]
    return gl.max_contiguous(gl.multiple_of(offsets, [16, 1]), [16, 1])


@gluon.jit
def _issue_wo_b96_a(a, buffers, ao, mask, t, DEPTH: gl.constexpr):
    for i in gl.static_range(3):
        async_copy.buffer_load_to_shared(
            buffers[i].index(t % DEPTH), a + t * 128, ao[i], mask=mask[i]
        )
    async_copy.commit_group()


@gluon.jit
def _load_wo_b96(b, sa, sb, bo, sao, sbo, t):
    # One preshuffled B fragment serves all three row fragments.
    bv = cdna4.buffer_load(b + t * 128 * 16, bo)
    bs = cdna4.buffer_load(sb + t * 4, sbo)
    scales = ()
    for i in gl.static_range(3):
        scales += (cdna4.buffer_load(sa + t * 4, sao[i]),)
    return bv, bs, scales


@gluon.jit
def _accumulate_wo_b96(acc, stage, buffers, t, DOT: gl.constexpr, DEPTH: gl.constexpr):
    bv, bs, scales = stage
    result = ()
    for i in gl.static_range(3):
        av = buffers[i].index(t % DEPTH).load(DOT)
        result += (cdna4.mfma_scaled(av, scales[i], "e4m3", bv, bs, "e4m3", acc[i]),)
    return result


@gluon.jit
def _wo_b96(
    a,
    b,
    sa,
    sb,
    c,
    M,
    N,
    K: gl.constexpr,
    am,
    asm_stride,
    bsn,
    cm,
    DEPTH: gl.constexpr,
    XCDS: gl.constexpr,
):
    """Unsplit output B. Each wave owns 96 rows by 32 adjacent columns."""
    tiles_m = gl.cdiv(M, 96)
    pid = _remap_xcd(gl.program_id(0), tiles_m * (N // 128), XCDS)
    m0 = (pid % tiles_m) * 96
    n0 = (pid // tiles_m) * 128
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[32, 32, 64], transposed=True, warps_per_cta=[1, 4]
    )
    da: gl.constexpr = gl.DotOperandLayout(0, mfma, 16)
    db: gl.constexpr = gl.DotOperandLayout(1, mfma, 16)
    la: gl.constexpr = cdna4.get_mfma_scale_layout(da, [32, 4])
    lb: gl.constexpr = cdna4.get_mfma_scale_layout(db, [128, 4])
    shared: gl.constexpr = _operand_shared_layout(da, [32, 128], a.dtype.element_ty, 1)
    copy: gl.constexpr = _copy_layout(shared, [32, 128], 4)
    ak = gl.arange(0, 128, gl.SliceLayout(0, copy))
    ar = gl.arange(0, 32, gl.SliceLayout(1, copy))
    sr = gl.arange(0, 32, gl.SliceLayout(1, la))
    sg = gl.arange(0, 4, gl.SliceLayout(0, la))
    buffers = ()
    ao = ()
    mask = ()
    sao = ()
    zero = ()
    for i in gl.static_range(3):
        buffers += (
            gl.allocate_shared_memory(a.dtype.element_ty, [DEPTH, 32, 128], shared),
        )
        rows = m0 + i * 32 + ar
        offsets = rows[:, None] * am + ak[None, :]
        ao += (gl.max_contiguous(gl.multiple_of(offsets, [1, 16]), [1, 16]),)
        mask += ((rows < M)[:, None],)
        sao += (
            gl.minimum(m0 + i * 32 + sr, M - 1)[:, None] * asm_stride + sg[None, :],
        )
        zero += (gl.zeros((32, 128), gl.float32, mfma),)
    bn = n0 + gl.arange(0, 128, gl.SliceLayout(0, db))
    bk = gl.arange(0, 128, gl.SliceLayout(1, db))
    bo = _preshuffled_offsets(bn, bk, K)
    sn = n0 + gl.arange(0, 128, gl.SliceLayout(1, lb))
    sbo = sn[:, None] * bsn + gl.arange(0, 4, gl.SliceLayout(0, lb))[None, :]
    # Keep A eight stages deep, but only double-buffer B and scales in
    # registers to avoid moving a full ring of values at each iteration.
    stage = _load_wo_b96(b, sa, sb, bo, sao, sbo, 0)
    for j in gl.static_range(DEPTH - 1):
        _issue_wo_b96_a(a, buffers, ao, mask, j, DEPTH)
    STEADY: gl.constexpr = K // 128 - DEPTH + 1
    # Match the large tile's 32x32x64 MFMAs and its three FP32 sums.
    # Keep the load pipeline live across the K-pair boundaries and only
    # reset the accumulators. The last partial includes the drain below.
    PAIRS: gl.constexpr = K // 256
    gl.static_assert(K % 256 == 0 and STEADY >= 2 * (2 * PAIRS // 3))
    total = zero
    for part in gl.static_range(3):
        acc = zero
        for t in range(
            2 * (part * PAIRS // 3),
            2 * ((part + 1) * PAIRS // 3) if part < 2 else STEADY,
        ):
            async_copy.wait_group(DEPTH - 2)
            _issue_wo_b96_a(a, buffers, ao, mask, t + DEPTH - 1, DEPTH)
            next_stage = _load_wo_b96(b, sa, sb, bo, sao, sbo, t + 1)
            acc = _accumulate_wo_b96(acc, stage, buffers, t, da, DEPTH)
            stage = next_stage
        if part < 2:
            total = (total[0] + acc[0], total[1] + acc[1], total[2] + acc[2])
    for j in gl.static_range(DEPTH - 1):
        async_copy.wait_group(DEPTH - 2 - j)
        if j < DEPTH - 2:
            next_stage = _load_wo_b96(b, sa, sb, bo, sao, sbo, STEADY + j + 1)
        acc = _accumulate_wo_b96(acc, stage, buffers, STEADY + j, da, DEPTH)
        if j < DEPTH - 2:
            stage = next_stage
    col = n0 + gl.arange(0, 128, gl.SliceLayout(0, mfma))
    for i in gl.static_range(3):
        row = m0 + i * 32 + gl.arange(0, 32, gl.SliceLayout(1, mfma))
        cdna4.buffer_store(
            ptr=c,
            offsets=row[:, None] * cm + col[None, :],
            stored_value=(total[i] + acc[i]).to(c.dtype.element_ty),
            mask=(row < M)[:, None],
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
    q_ptr,
    qs_ptr,
    stride_qm,
    stride_qsm,
    SWIGLU: gl.constexpr,
    INTER: gl.constexpr,
    HAS_LIMIT: gl.constexpr,
    LIMIT: gl.constexpr,
    B_PRESHUFFLED: gl.constexpr,
    SCALE_TILES: gl.constexpr,
    GROUP_N: gl.constexpr,
    stride_ag,
    stride_asg,
    QUANT: gl.constexpr,
    LDS_SCALES: gl.constexpr = False,
    SCALE_CHUNK: gl.constexpr = 1,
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

    With ``SWIGLU`` the weight is ``[gate | up]`` (``2 INTER`` rows) and every
    64 tile columns pair 32 gate rows with their up rows. The epilogue rounds
    the products to BF16 as C, applies ``silu(gate) * up`` (gate at most
    ``LIMIT``, up within it), rounds to BF16, and stores the group-32 E4M3
    codes ``[M, INTER]`` and UE8M0 exponents ``[M, INTER / 32]`` instead of C,
    as ``silu_and_mul_quantize_fp8_group32`` would.

    With ``GROUP_N > 0`` the weight stacks groups of ``GROUP_N`` rows and the
    tiles of group ``g`` read the activation and its scales ``g * stride_ag``
    and ``g * stride_asg`` further on (a grouped projection in one launch).

    With ``QUANT`` the epilogue rounds C to BF16 and stores its group-32 E4M3
    codes ``[M, N]`` and UE8M0 exponents ``[M, N / 32]`` instead of C.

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
    stride); the launcher checks. With preshuffled weights only grouped
    quantizing decode can opt into chunks instead of the split prologue. The
    ``SWIGLU`` epilogue's interleaved weight rows keep the register loads.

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
    by ``SCALE_CHUNK``; the scale bytes and the MFMA sequence are unchanged,
    so results are bitwise those of the per-stage copies. Needs
    ``K_TILES / SPLIT_K`` a multiple of ``SCALE_CHUNK`` and
    ``SCALE_CHUNK >= NUM_BUFFERS - 1`` (the launcher checks, ``_scale_chunk``).
    """
    if BLOCK_M == 96:
        gl.static_assert(
            B_PRESHUFFLED
            and not FP32_SCALES
            and not QUANT
            and not SWIGLU
            and GROUP_N == 0
        )
        gl.static_assert(
            BLOCK_N == 128
            and BLOCK_K == 128
            and WARPS_M == 1
            and WARPS_N == 4
            and SPLIT_K == 1
            and K % 128 == 0
        )
        _wo_b96(
            a_ptr,
            b_ptr,
            a_scales_ptr,
            b_scales_ptr,
            c_ptr,
            M,
            N,
            K,
            stride_am,
            stride_asm,
            stride_bsn,
            stride_cm,
            NUM_BUFFERS,
            NUM_XCDS,
        )
    else:
        _decode_tile(
            a_ptr,
            b_ptr,
            a_scales_ptr,
            b_scales_ptr,
            c_ptr,
            partial_ptr,
            counter_ptr,
            M,
            N,
            K,
            stride_am,
            stride_bn,
            stride_asm,
            stride_bsn,
            stride_cm,
            stride_ask,
            stride_bsk,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            WARPS_M,
            WARPS_N,
            NUM_BUFFERS,
            SPLIT_K,
            NUM_XCDS,
            FP32_SCALES,
            ALIGNED_VALUES,
            q_ptr,
            qs_ptr,
            stride_qm,
            stride_qsm,
            SWIGLU,
            INTER,
            HAS_LIMIT,
            LIMIT,
            B_PRESHUFFLED,
            SCALE_TILES,
            GROUP_N,
            stride_ag,
            stride_asg,
            QUANT,
            LDS_SCALES,
            SCALE_CHUNK,
        )


@gluon.jit
def _decode_tile(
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
    q_ptr,
    qs_ptr,
    stride_qm,
    stride_qsm,
    SWIGLU: gl.constexpr,
    INTER: gl.constexpr,
    HAS_LIMIT: gl.constexpr,
    LIMIT: gl.constexpr,
    B_PRESHUFFLED: gl.constexpr,
    SCALE_TILES: gl.constexpr,
    GROUP_N: gl.constexpr,
    stride_ag,
    stride_asg,
    QUANT: gl.constexpr,
    LDS_SCALES: gl.constexpr = False,
    SCALE_CHUNK: gl.constexpr = 1,
):
    gl.static_assert(NUM_BUFFERS >= 2)
    gl.static_assert(not LDS_SCALES or (not FP32_SCALES and K % BLOCK_K == 0))
    gl.static_assert(BLOCK_K % 128 == 0)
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
    k_begin = split * (TILES_PER_SPLIT * BLOCK_K)
    if GROUP_N > 0:
        gl.static_assert(GROUP_N % BLOCK_N == 0)
        group = (pid_n * BLOCK_N) // GROUP_N
        a_ptr = a_ptr + group * stride_ag
        a_scales_ptr = a_scales_ptr + group * stride_asg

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
    shared_b: gl.constexpr = _operand_shared_layout(
        dot_b, [BLOCK_K, BLOCK_N], b_ptr.dtype.element_ty, 0
    )
    gload_a: gl.constexpr = _copy_layout(shared_a, [BLOCK_M, BLOCK_K], NUM_WARPS)
    gload_b: gl.constexpr = _copy_layout(shared_b, [BLOCK_K, BLOCK_N], NUM_WARPS)
    smem_a = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [NUM_BUFFERS, BLOCK_M, BLOCK_K], shared_a
    )
    if B_PRESHUFFLED:
        smem_b = smem_a
    else:
        smem_b = gl.allocate_shared_memory(
            b_ptr.dtype.element_ty, [NUM_BUFFERS, BLOCK_K, BLOCK_N], shared_b
        )
    SCALE_GROUPS: gl.constexpr = BLOCK_K // SCALE_GROUP
    # One dword a lane: each operand's scale tile must cover a whole wave
    # (64 dwords), and both stage or neither, on two waves or more: staging
    # one operand alone (or on one wave) keeps the byte loads in the loop and
    # adds the LDS round trip, measured slower on MI355X.
    LDS_STAGE: gl.constexpr = (
        LDS_SCALES
        and (not B_PRESHUFFLED or (QUANT and GROUP_N > 0 and SCALE_CHUNK > 1))
        and not SWIGLU
        and NUM_WARPS >= 2
        and BLOCK_M * SCALE_GROUPS >= 4 * 64
        and BLOCK_N * SCALE_GROUPS >= 4 * 64
    )
    LDS_A: gl.constexpr = LDS_STAGE
    LDS_B: gl.constexpr = LDS_STAGE
    # Scales a chunk copy moves: SCALE_CHUNK K tiles into one of two slots.
    CHUNK: gl.constexpr = SCALE_CHUNK if LDS_STAGE else 1
    gl.static_assert(CHUNK == 1 or TILES_PER_SPLIT % CHUNK == 0)
    gl.static_assert(CHUNK == 1 or CHUNK >= NUM_BUFFERS - 1)
    SCALE_SLOTS: gl.constexpr = 2 if CHUNK > 1 else NUM_BUFFERS
    shared_scale: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
    if LDS_A:
        smem_ls_a = gl.allocate_shared_memory(
            a_scales_ptr.dtype.element_ty,
            [SCALE_SLOTS, BLOCK_M, CHUNK * SCALE_GROUPS],
            shared_scale,
        )
    else:
        # Unused: the register path never touches it.
        smem_ls_a = smem_a
    if LDS_B:
        smem_ls_b = gl.allocate_shared_memory(
            b_scales_ptr.dtype.element_ty,
            [SCALE_SLOTS, BLOCK_N, CHUNK * SCALE_GROUPS],
            shared_scale,
        )
    else:
        smem_ls_b = smem_a
    # The weight loads straight into registers in the MFMA operand layout from
    # its preshuffled copy (preshuffle_mxfp8_decode_weight): 1 KiB blocks of
    # 16 rows x 64 K, a lane's 16 K values contiguous, the 64 lanes of one
    # load reading one contiguous run.
    bd_k = k_begin + gl.arange(0, BLOCK_K, gl.SliceLayout(1, dot_b))
    if SWIGLU:
        bd_n = _swiglu_weight_rows(
            pid_n, gl.arange(0, BLOCK_N, gl.SliceLayout(0, dot_b)), BLOCK_N, INTER
        )
    else:
        bd_n = gl.minimum(
            pid_n * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(0, dot_b)), N - 1
        )
    b_reg_offsets = _preshuffled_offsets(bd_n, bd_k, K)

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
    if SWIGLU:
        b_rows = _swiglu_weight_rows(pid_n, offs_bn, BLOCK_N, INTER)
    else:
        b_rows = gl.minimum(pid_n * BLOCK_N + offs_bn, N - 1)
    if stride_bn is None:
        # Single packed bank. Keep the selected LDS pipeline and scale loads.
        b_offsets = (_preshuffled_offsets(b_rows, k_begin + b_k_offs, K), 16)
    else:
        offsets = b_rows[None, :] * stride_bn + (k_begin + b_k_offs)[:, None]
        if ALIGNED_VALUES:
            offsets = gl.max_contiguous(gl.multiple_of(offsets, [16, 1]), [16, 1])
        b_offsets = (offsets, 1)
    if K_TAIL or not ALIGNED_VALUES:
        a_k_offs = a_k_offs + k_begin
        b_k_offs = b_k_offs + k_begin

    as_rows = gl.minimum(pid_m * BLOCK_M + gl.arange(0, BLOCK_M, row_layout), M - 1)
    if SWIGLU:
        bs_rows = _swiglu_weight_rows(
            pid_n, gl.arange(0, BLOCK_N, col_layout), BLOCK_N, INTER
        )
    else:
        bs_rows = gl.minimum(pid_n * BLOCK_N + gl.arange(0, BLOCK_N, col_layout), N - 1)
    # Scale-group columns for the UE8M0 scale offsets and K-tail masks.
    as_cols = 0
    bs_cols = 0
    if FP32_SCALES:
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
        if SWIGLU:
            sb_rows = _swiglu_weight_rows(
                pid_n,
                gl.arange(0, BLOCK_N, gl.SliceLayout(1, scale_b)),
                BLOCK_N,
                INTER,
            )
        else:
            sb_rows = gl.minimum(
                pid_n * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(1, scale_b)),
                N - 1,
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

    if FP32_SCALES:
        scale_a: gl.constexpr = mfma
        scale_b: gl.constexpr = mfma
    smem_as = smem_a
    smem_bs = smem_a
    scale_loads = ()
    if B_PRESHUFFLED and CHUNK == 1:
        # Every scale byte of this split, one [rows, groups] tile per K tile,
        # loaded once. The loads go out before the pipeline fill and land in
        # LDS after it, so their latency overlaps the fill's.
        GPT: gl.constexpr = BLOCK_K // SCALE_GROUP
        sl2: gl.constexpr = gl.BlockedLayout([1, GPT], [64, 1], [NUM_WARPS, 1], [1, 0])
        sh_a: gl.constexpr = _scale_shared_layout(BLOCK_M, GPT)
        sh_b: gl.constexpr = _scale_shared_layout(BLOCK_N, GPT)
        sg = gl.arange(0, GPT, gl.SliceLayout(0, sl2))
        sr_a = gl.minimum(
            pid_m * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, sl2)), M - 1
        )
        if SWIGLU:
            sr_b = _swiglu_weight_rows(
                pid_n, gl.arange(0, BLOCK_N, gl.SliceLayout(1, sl2)), BLOCK_N, INTER
            )
        else:
            sr_b = gl.minimum(
                pid_n * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(1, sl2)), N - 1
            )
        # The launcher checks every scale row starts GPT-byte aligned, so each
        # lane loads its row's tile bytes at once.
        sa_base = sr_a[:, None] * stride_asm + (k_begin // SCALE_GROUP + sg)[None, :]
        sa_base = gl.max_contiguous(gl.multiple_of(sa_base, [1, GPT]), [1, GPT])
        sb_base = sr_b[:, None] * stride_bsn + (k_begin // SCALE_GROUP + sg)[None, :]
        sb_base = gl.max_contiguous(gl.multiple_of(sb_base, [1, GPT]), [1, GPT])
        smem_as = gl.allocate_shared_memory(gl.uint8, [SCALE_TILES, BLOCK_M, GPT], sh_a)
        smem_bs = gl.allocate_shared_memory(gl.uint8, [SCALE_TILES, BLOCK_N, GPT], sh_b)
        for i in gl.static_range(TILES_PER_SPLIT):
            scale_loads = scale_loads + (
                (
                    cdna4.buffer_load(a_scales_ptr + i * GPT, sa_base),
                    cdna4.buffer_load(b_scales_ptr + i * GPT, sb_base),
                ),
            )

    # Software pipeline over the K tiles: fill NUM_BUFFERS - 1 stages, run a
    # runtime loop that consumes one stage and issues the next, then drain.
    # Only the fill and drain are unrolled, so code size does not grow with K.
    # The in-flight stages' scales ride in a tuple rotated every iteration.
    scales = ()
    for t in gl.static_range(NUM_BUFFERS - 1):
        if CHUNK > 1:
            if t == 0:
                # The first chunk (tiles 0..CHUNK-1) rides in stage 0's group.
                _issue_scale_chunk(
                    smem_ls_a.index(0),
                    smem_ls_b.index(0),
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
                smem_ls_a.index(t % SCALE_SLOTS),
                smem_ls_b.index(t % SCALE_SLOTS),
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
                t * BLOCK_K,
                k_begin,
                K,
                K_TAIL,
                GROUPS_PER_TILE,
                FP32_SCALES,
                ALIGNED_VALUES,
                LDS_A,
                LDS_B,
                stride_ask,
                stride_bsk,
                b_reg_offsets,
                B_PRESHUFFLED,
                CHUNK == 1,
            ),
        )

    if B_PRESHUFFLED and CHUNK == 1:
        for i in gl.static_range(TILES_PER_SPLIT):
            smem_as.index(i).store(scale_loads[i][0])
            smem_bs.index(i).store(scale_loads[i][1])
        gl.barrier()
    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, mfma)
    STEADY: gl.constexpr = TILES_PER_SPLIT - (NUM_BUFFERS - 1)
    if B_PRESHUFFLED and CHUNK == 1:
        # The stage tuple rotates once per step; unrolling the steady state by
        # its length returns every stage to its slot, so the weight registers
        # are never copied (a copy would wait for its load and drain the
        # pipeline).
        UNROLL: gl.constexpr = NUM_BUFFERS - 1
        for t0 in range(0, STEADY - STEADY % UNROLL, UNROLL):
            for j in gl.static_range(UNROLL):
                scales, acc = _steady_step(
                    t0 + j,
                    scales,
                    acc,
                    smem_a,
                    smem_b,
                    a_ptr,
                    b_ptr,
                    a_scales_ptr,
                    b_scales_ptr,
                    a_offsets,
                    b_offsets,
                    as_offsets,
                    bs_offsets,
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
                    stride_ask,
                    stride_bsk,
                    b_reg_offsets,
                    B_PRESHUFFLED,
                    dot_a,
                    dot_b,
                    mfma,
                    BLOCK_M,
                    BLOCK_N,
                    BLOCK_K,
                    NUM_BUFFERS,
                    smem_as,
                    smem_bs,
                    scale_a,
                    scale_b,
                    smem_ls_a,
                    smem_ls_b,
                    as_copy,
                    bs_copy,
                    LDS_A,
                    LDS_B,
                )
        for j in gl.static_range(STEADY % UNROLL):
            scales, acc = _steady_step(
                STEADY - STEADY % UNROLL + j,
                scales,
                acc,
                smem_a,
                smem_b,
                a_ptr,
                b_ptr,
                a_scales_ptr,
                b_scales_ptr,
                a_offsets,
                b_offsets,
                as_offsets,
                bs_offsets,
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
                stride_ask,
                stride_bsk,
                b_reg_offsets,
                B_PRESHUFFLED,
                dot_a,
                dot_b,
                mfma,
                BLOCK_M,
                BLOCK_N,
                BLOCK_K,
                NUM_BUFFERS,
                smem_as,
                smem_bs,
                scale_a,
                scale_b,
                smem_ls_a,
                smem_ls_b,
                as_copy,
                bs_copy,
                LDS_A,
                LDS_B,
            )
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
                    smem_ls_a,
                    smem_ls_b,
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
                    b_reg_offsets,
                    B_PRESHUFFLED,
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
                smem_ls_a,
                smem_ls_b,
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
                b_reg_offsets,
                B_PRESHUFFLED,
            )
            scales = scales[1:] + (nxt,)
    else:
        for t in range(STEADY):
            scales, acc = _steady_step(
                t,
                scales,
                acc,
                smem_a,
                smem_b,
                a_ptr,
                b_ptr,
                a_scales_ptr,
                b_scales_ptr,
                a_offsets,
                b_offsets,
                as_offsets,
                bs_offsets,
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
                stride_ask,
                stride_bsk,
                b_reg_offsets,
                B_PRESHUFFLED,
                dot_a,
                dot_b,
                mfma,
                BLOCK_M,
                BLOCK_N,
                BLOCK_K,
                NUM_BUFFERS,
                smem_as,
                smem_bs,
                scale_a,
                scale_b,
                smem_ls_a,
                smem_ls_b,
                as_copy,
                bs_copy,
                LDS_A,
                LDS_B,
            )
    for e in gl.static_range(NUM_BUFFERS - 1):
        t = TILES_PER_SPLIT - (NUM_BUFFERS - 1) + e
        async_copy.wait_group(NUM_BUFFERS - 2 - e)
        a_s, b_s, b_v = scales[e]
        if CHUNK > 1:
            # Static: tile STEADY + e of its chunk, in that chunk's slot.
            buf_ls_a = smem_ls_a.index((STEADY + e) // CHUNK % 2).slice(
                (STEADY + e) % CHUNK * SCALE_GROUPS, SCALE_GROUPS, dim=1
            )
            buf_ls_b = smem_ls_b.index((STEADY + e) // CHUNK % 2).slice(
                (STEADY + e) % CHUNK * SCALE_GROUPS, SCALE_GROUPS, dim=1
            )
        else:
            buf_ls_a = smem_ls_a.index(t % NUM_BUFFERS)
            buf_ls_b = smem_ls_b.index(t % NUM_BUFFERS)
        acc = _mma_tile(
            smem_a.index(t % NUM_BUFFERS),
            smem_b.index(t % NUM_BUFFERS),
            a_s,
            b_s,
            b_v,
            acc,
            dot_a,
            dot_b,
            mfma,
            BLOCK_M,
            BLOCK_N,
            GROUPS_PER_TILE,
            FP32_SCALES,
            B_PRESHUFFLED,
            t,
            smem_as,
            smem_bs,
            scale_a,
            scale_b,
            buf_ls_a,
            buf_ls_b,
            LDS_A,
            LDS_B,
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
    if SWIGLU:
        # Pair each 32 gate columns with their up columns through LDS.
        gl.static_assert(BLOCK_N % 64 == 0)
        smem_c = gl.allocate_shared_memory(
            gl.bfloat16, [BLOCK_M, BLOCK_N], gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        )
        smem_c.store(acc.to(gl.bfloat16))
        gl.barrier()
        group_layout: gl.constexpr = gl.BlockedLayout(
            [1, 8], [16, 4], [NUM_WARPS, 1], [1, 0]
        )
        # Row bases in int64; offsets within the tile stay int32.
        q_row0 = pid_m.to(gl.int64) * BLOCK_M
        q_tile = q_ptr + q_row0 * stride_qm
        qs_tile = qs_ptr + q_row0 * stride_qsm
        local_rows = gl.arange(0, BLOCK_M, gl.SliceLayout(1, group_layout))
        valid_rows = pid_m * BLOCK_M + local_rows < M
        q_cols = gl.arange(0, 32, gl.SliceLayout(0, group_layout))
        for j in gl.static_range(BLOCK_N // 64):
            gate = smem_c.slice(64 * j, 32, 1).load(group_layout).to(gl.float32)
            up = smem_c.slice(64 * j + 32, 32, 1).load(group_layout).to(gl.float32)
            if HAS_LIMIT:
                gate = gl.minimum(gate, LIMIT)
                up = gl.minimum(gl.maximum(up, -LIMIT), LIMIT)
            h = (gate * (1.0 / (1.0 + gl.exp(-gate))) * up).to(gl.bfloat16)
            h = h.to(gl.float32)
            amax = gl.maximum(gl.max(gl.abs(h), axis=1), 1.0e-4)
            bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
            exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
            inverse = 1.0 / (exponent << 23).to(gl.float32, bitcast=True)
            group = pid_n * (BLOCK_N // 64) + j
            gl.store(
                q_tile + local_rows[:, None] * stride_qm + group * 32 + q_cols[None, :],
                (h * inverse[:, None]).to(gl.float8e4nv),
                mask=valid_rows[:, None],
            )
            gl.store(
                qs_tile + local_rows * stride_qsm + group,
                exponent.to(gl.uint8),
                mask=valid_rows,
            )
    elif QUANT:
        gl.static_assert(BLOCK_N % 32 == 0)
        lanes_n: gl.constexpr = BLOCK_N // 8 if BLOCK_N // 8 < 64 else 64
        quant_layout: gl.constexpr = gl.BlockedLayout(
            [1, 8], [64 // lanes_n, lanes_n], [NUM_WARPS, 1], [1, 0]
        )
        values = gl.convert_layout(
            acc.to(gl.bfloat16).to(gl.float32), layout=quant_layout
        )
        qgroups = gl.reshape(values, [BLOCK_M, BLOCK_N // 32, 32])
        amax = gl.maximum(gl.max(gl.abs(qgroups), 2), 1.0e-4)
        bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
        exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
        inverse = 1.0 / (exponent << 23).to(gl.float32, bitcast=True)
        codes = gl.reshape(
            (qgroups * gl.expand_dims(inverse, 2)).to(gl.float8e4nv),
            [BLOCK_M, BLOCK_N],
        )
        codes = gl.convert_layout(codes, layout=quant_layout)
        qm = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, quant_layout))
        qn = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(0, quant_layout))
        gl.store(
            q_ptr + qm[:, None] * stride_qm + qn[None, :],
            codes,
            mask=(qm[:, None] < M) & (qn[None, :] < N),
        )
        scale_layout: gl.constexpr = gl.SliceLayout(2, qgroups.type.layout)
        sm = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, scale_layout))
        sg = pid_n * (BLOCK_N // 32) + gl.arange(
            0, BLOCK_N // 32, gl.SliceLayout(0, scale_layout)
        )
        gl.store(
            qs_ptr + sm[:, None] * stride_qsm + sg[None, :],
            exponent.to(gl.uint8),
            mask=(sm[:, None] < M) & (sg[None, :] < N // 32),
        )
    else:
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


def preshuffle_mxfp8_decode_weight(weight: torch.Tensor) -> torch.Tensor:
    """Reorder an E4M3 ``[N, K]`` weight for the preshuffled direct-B kernel.

    Blocks of 16 rows x 64 K are 1 KiB each, ordered (row block, K block); in a
    block, 16-value K chunks are major and rows minor, so the 64 lanes of one
    MFMA operand load read one contiguous 1 KiB run.
    """
    n, k = weight.shape
    if n % 16 or k % 64:
        raise ValueError("preshuffled MXFP8 weights need N % 16 == 0 and K % 64 == 0")
    return (
        weight.view(n // 16, 16, k // 64, 4, 16)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
        .view(n, k)
    )


def _lds_scales(config, K, A_scales, B_scales, stride_asg) -> bool:
    """Whether a launch can stage its UE8M0 scales through LDS
    (``LDS_SCALES``).

    Native UE8M0 scales whose K walk has no tail and whose scale rows, group
    stride and bases are dword-aligned (the direct-to-LDS copy moves one
    dword a lane); the FP32 block-scale contract keeps its register loads.
    ``_launch`` stages them only where ``dep8_regions`` runs the DEP8 launch
    options (main's launches keep every scale in registers, loaded beside
    each K tile's values).
    """
    block_k = config[2]
    return (
        A_scales.dtype == torch.uint8
        and K % block_k == 0
        and all(
            scale.stride(0) % 4 == 0 and scale.data_ptr() % 4 == 0
            for scale in (A_scales, B_scales)
        )
        and stride_asg % 4 == 0
    )


# LDS a workgroup may allocate on gfx950.
_LDS_BYTES = 160 * 1024


# (N, K, config) launches that keep one K tile's scales a stage: at each, a
# DEP8 or TP4 row measured slower with chunks in both leases of
# dsv41-mi355-dep8-token-time r3-mxfp8 (shared down 400 rows, DSpark
# context_wkv 96, TP4 5120 x 2048 448), or no row faster (wq_a_wkv 257-512:
# 0 lower, 3 higher of 34 points). Their code is the per-stage copies'.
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


def _scale_chunk(config, K, lds_scales: bool) -> int:
    """K tiles of UE8M0 scales a chunk copy moves (``SCALE_CHUNK``), 1 for one
    K tile's a stage.

    Chunks need the scales staged through LDS (``lds_scales``; the kernel
    takes the chunk only where it stages them and B goes through LDS too,
    which the LDS check below assumes), a split's K tiles a whole number of
    chunks, at least
    ``NUM_BUFFERS - 1`` tiles a chunk (the next chunk's copy rides in a
    stage that completes before its first tile), at most 64 dwords a chunk
    row (a wave instruction covers whole rows) and the two chunk slots in
    LDS beside the value ring: the largest of 8, 4 and 2 that qualifies
    (the final build's served chunk, 8, where it does).
    """
    block_m, block_n, block_k, warps_m, warps_n, num_buffers, split_k, _ = config
    if not lds_scales:
        return 1
    tiles = K // block_k // split_k
    groups = block_k // MXFP8_SCALE_GROUP
    values = num_buffers * (
        _value_lds_bytes(block_m, block_k) + _value_lds_bytes(block_n, block_k)
    )
    for chunk in (8, 4, 2):
        if (
            tiles % chunk == 0
            and chunk >= num_buffers - 1
            and chunk * groups // 4 <= 64
            and values + 2 * (block_m + block_n) * chunk * groups <= _LDS_BYTES
        ):
            return chunk
    return 1


def _launch(
    A,
    B,
    A_scales,
    B_scales,
    C,
    config,
    counters,
    swiglu,
    B_preshuffled,
    group_n=0,
    quant=None,
    grouped_chunk=None,
    packed_only=False,
):
    """``swiglu`` is ``(codes, scales, limit)`` for the SwiGLU epilogue, else None.

    ``B_preshuffled`` is ``preshuffle_mxfp8_decode_weight(B)``, or None to read
    ``B`` through LDS. ``group_n > 0``: ``A`` is ``[M, G, K]``, ``A_scales``
    ``[M, G * K / 32]`` and ``B`` stacks ``G`` groups of ``group_n`` rows.
    ``quant`` is ``(codes, scales)`` for the group-32 FP8 epilogue, else None.
    """
    block_m, block_n, block_k, warps_m, warps_n, num_buffers, split_k, num_xcds = config
    M, K = A.shape[0], A.shape[-1]
    N = B.shape[0]
    epilogue = swiglu if quant is None else quant
    num_tiles = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
    if split_k > 1:
        check_splitk_counters(counters, num_tiles, A.device, "gfx950 MXFP8 decode GEMM")
        partial = _get_partial_scratch(
            A.device, num_tiles * split_k * block_m * block_n
        )
    else:
        partial = counters = C
    fp32_scales = A_scales.dtype == torch.float32
    # K128 FP8 operands need more per-wave state than one or two waves hold;
    # distribute a full 64-square tile over four waves. The tuned configs
    # already list the warps they run; this covers heuristic ones.
    if block_m == 64 and block_n == 64 and warps_m * warps_n < 4:
        warps_m, warps_n = 2, 2
    stride_asg = K // MXFP8_SCALE_GROUP if group_n else 0
    # The LDS-staged scales (in chunks of K tiles) are DEP8 launch options:
    # they run where dep8_regions says so at these rows (TABLES or LAUNCH;
    # TOKENSPEED_DSV41_MXFP8_DEP8), and act where B goes through LDS in row
    # order. Grouped quantizing decode can also stage scales independently
    # of the preshuffled weight values, which stay in registers.
    lds_scales = (
        B_preshuffled is None
        and swiglu is None
        and dep8_regions.uses_launch_options(N, K, M)
        and _lds_scales(config, K, A_scales, B_scales, stride_asg)
    )
    if grouped_chunk is not None:
        lds_scales = True
    gluon_mm_mxfp8_decode_gfx950[(num_tiles * split_k,)](
        A,
        B if B_preshuffled is None else B_preshuffled,
        A_scales,
        B_scales,
        C,
        partial,
        counters,
        M,
        N,
        K,
        A.stride(0),
        None if packed_only else B.stride(0),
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
        ALIGNED_VALUES=all(
            value.stride(0) % 16 == 0 and value.data_ptr() % 16 == 0 for value in (A, B)
        ),
        q_ptr=C if epilogue is None else epilogue[0],
        qs_ptr=C if epilogue is None else epilogue[1],
        stride_qm=0 if epilogue is None else epilogue[0].stride(0),
        stride_qsm=0 if epilogue is None else epilogue[1].stride(0),
        SWIGLU=swiglu is not None,
        # Only the SwiGLU epilogue reads INTER; 0 keeps one plain binary per N.
        INTER=0 if swiglu is None else N // 2,
        HAS_LIMIT=swiglu is not None and swiglu[2] is not None,
        LIMIT=0.0 if swiglu is None or swiglu[2] is None else float(swiglu[2]),
        B_PRESHUFFLED=B_preshuffled is not None,
        # LDS slots for the split's scale tiles (a power of two).
        SCALE_TILES=(
            0
            if B_preshuffled is None
            else triton.next_power_of_2(K // block_k // split_k)
        ),
        GROUP_N=group_n,
        stride_ag=A.stride(1) if group_n else 0,
        stride_asg=stride_asg,
        QUANT=quant is not None,
        LDS_SCALES=lds_scales,
        SCALE_CHUNK=grouped_chunk
        or (
            1
            if (N, K, tuple(config)) in _PER_STAGE_SCALE_CONFIGS
            else _scale_chunk(config, K, lds_scales)
        ),
        num_warps=warps_m * warps_n,
        **extern_compile_options(),
    )
    return C


# Tile configuration: (BLOCK_M, BLOCK_N, BLOCK_K, WARPS_M, WARPS_N,
# NUM_BUFFERS, SPLIT_K, NUM_XCDS). A call uses the config of the smallest M
# bucket covering its M, so M stays a runtime argument within a bucket.
# Buckets above 256 rows serve only the shapes that list them (above 512,
# only dep8_regions.DEP8_DECODE_CONFIGS does).
DECODE_M_BUCKETS = (16, 32, 64, 128, 256, 512, 768, 1024)
MAX_M = DECODE_M_BUCKETS[-1]
_Config = tuple[int, int, int, int, int, int, int, int]

# Sweeps on gfx950 at the DeepSeek V4.1 TP4 decode shapes (graph-replayed,
# rotating buffers), keyed by (N, K) and then by M bucket (measured at
# M = 6, 24, 48, 96, 192, 384). The 2**26-element weights (25600x6144,
# 5120x15360) keep no 128/256 buckets: mm() routes them to the large-tile
# kernel from 64 rows on. Only shapes with a 512 bucket, where this kernel beat
# the large-tile one at 384 rows, take it above 256 rows.
# Other shapes use _heuristic_config.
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
    },
    (4096, 1280): {
        16: (16, 16, 256, 1, 1, 6, 1, 8),
        32: (16, 32, 256, 1, 2, 4, 1, 8),
        64: (32, 32, 256, 2, 1, 4, 1, 8),
        128: (64, 32, 256, 2, 1, 4, 1, 8),
        256: (64, 64, 256, 2, 2, 4, 1, 8),
        512: (128, 64, 256, 4, 1, 3, 1, 8),
    },
    (1536, 5120): {
        16: (16, 32, 256, 1, 1, 6, 4, 8),
        32: (32, 32, 256, 1, 1, 4, 5, 8),
        64: (32, 32, 256, 1, 2, 3, 5, 8),
        128: (64, 32, 256, 2, 1, 3, 5, 8),
        256: (32, 64, 128, 1, 1, 4, 2, 8),
        512: (32, 64, 128, 1, 1, 3, 2, 8),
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

# DeepSeek V4.1 DEP8's decode buckets above 256 rows (the shared expert down,
# DSpark context_wkv, wq_a_wkv, wo_b) are dep8_regions.DEP8_DECODE_CONFIGS,
# laid over this table where dep8_regions.DEP8_MXFP8_REGIONS runs its tables
# (_tuned_decode_configs).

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


# Configs of the preshuffled-weight kernel (B_PRESHUFFLED: the weight loads
# straight into registers, the split's scales sit in LDS), keyed like
# _DECODE_CONFIGS. Swept on MI355X under graph replay with cold weights at
# M = 54-384 (DeepSeek V4.1 TP4, 6 rows a request). A table may also key a
# row count inside a bucket (96, 192): rows up to it take that entry. Buckets
# without an entry read the canonical weight.
_PRESHUFFLED_DECODE_CONFIGS: dict[tuple[int, int], dict[int, _Config]] = {
    (1792, 5120): {
        64: (64, 32, 256, 2, 1, 3, 4, 8),
        128: (32, 64, 256, 1, 4, 6, 2, 8),
        192: (64, 64, 256, 1, 4, 4, 2, 8),
        256: (64, 32, 256, 1, 2, 4, 1, 8),
        512: (64, 64, 256, 1, 4, 4, 1, 8),
    },
    (5120, 2048): {
        64: (32, 64, 256, 1, 4, 4, 1, 8),
        96: (32, 64, 256, 1, 4, 4, 1, 8),
        128: (32, 32, 256, 1, 1, 4, 1, 8),
        192: (32, 128, 256, 1, 4, 4, 1, 8),
        256: (64, 128, 256, 1, 4, 4, 1, 8),
        512: (64, 128, 256, 1, 4, 4, 1, 8),
    },
    (8192, 1280): {
        64: (32, 64, 256, 1, 2, 4, 1, 8),
        128: (64, 64, 256, 1, 4, 3, 1, 8),
        # Eight waves: 144-384 rows 0.4-1.0 us faster than four.
        256: (64, 128, 256, 1, 8, 3, 1, 8),
        512: (128, 128, 256, 1, 8, 2, 1, 8),
    },
    (4096, 1280): {
        128: (64, 32, 256, 1, 2, 3, 1, 8),
        256: (64, 64, 256, 1, 4, 4, 1, 8),
        512: (64, 128, 256, 1, 4, 3, 1, 8),
    },
}


def _preshuffled_decode_configs(M: int, N: int, K: int) -> dict[int, _Config]:
    """The preshuffled-weight configs of an ``[M, K] x [N, K]`` launch:
    ``_PRESHUFFLED_DECODE_CONFIGS``' and, where ``dep8_regions`` runs its
    decode-kernel extension at these rows
    (``TOKENSPEED_DSV41_MXFP8_DECODE_EXT``), its preshuffled entries over
    them."""
    table = _PRESHUFFLED_DECODE_CONFIGS.get((N, K), {})
    dep8 = dep8_regions.DEP8_PRESHUFFLED_DECODE_CONFIGS.get((N, K))
    if dep8 and dep8_regions.uses_decode_ext(N, K, M):
        return {**table, **dep8}
    return table


WO_B96_TILE = (96, 128, 128, 1, 4, 8, 1, 8)


def _wo_b96_layout(A, B, A_scales, B_scales, out_dtype, block_size, out, B_preshuffled):
    return (
        out_dtype == torch.bfloat16
        and block_size == [1, 32]
        and A.is_contiguous()
        and B.is_contiguous()
        and A.data_ptr() % 16 == B.data_ptr() % 16 == 0
        and B_preshuffled.dtype == B.dtype
        and B_preshuffled.device == B.device
        and B_preshuffled.data_ptr() % 16 == 0
        and B_preshuffled.is_contiguous()
        and B_preshuffled.shape == B.shape
        and (out is None or out.is_contiguous())
        and all(
            s.dtype == torch.uint8 and s.is_contiguous() and s.data_ptr() % 4 == 0
            for s in (A_scales, B_scales)
        )
    )


def can_launch_wo_b96(
    A, B, A_scales, B_scales, out_dtype, block_size, out, B_preshuffled
):
    return (
        B_preshuffled is not None
        and dep8_regions.uses_wo_b96(A.shape[0], *B.shape)
        and _wo_b96_layout(
            A, B, A_scales, B_scales, out_dtype, block_size, out, B_preshuffled
        )
    )


def _choose_preshuffled_config(M: int, N: int, K: int) -> _Config | None:
    if not 1 <= M <= MAX_M:
        return None
    bucket = next(bound for bound in DECODE_M_BUCKETS if M <= bound)
    if dep8_regions.uses_wo_b96(M, N, K):
        return WO_B96_TILE
    table = _preshuffled_decode_configs(M, N, K)
    finer = [rows for rows in table if M <= rows < bucket]
    return table[min(finer)] if finer else table.get(bucket)


def supports_preshuffled_mxfp8_decode_gfx950(n: int, k: int) -> bool:
    """Whether some decode row count reads ``preshuffle_mxfp8_decode_weight``."""
    if (n, k) == dep8_regions.WO_B96_SHAPE and dep8_regions.WO_B96_FORCED:
        return True
    return (n, k) in _PRESHUFFLED_DECODE_CONFIGS or (
        n,
        k,
    ) in _PRESHUFFLED_SWIGLU_DECODE_CONFIGS


def _tuned_decode_configs(M: int, N: int, K: int) -> dict[int, _Config]:
    """The tuned configs by M bucket of an ``[M, K] x [N, K]`` launch:
    ``_DECODE_CONFIGS``' and, where ``dep8_regions`` runs the DEP8 tables at
    these rows (``TOKENSPEED_DSV41_MXFP8_DEP8``), its buckets over them; where
    it runs its decode-kernel extension (``TOKENSPEED_DSV41_MXFP8_DECODE_EXT``),
    that extension's row-major buckets under those."""
    table = _DECODE_CONFIGS.get((N, K), {})
    dep8 = dep8_regions.DEP8_DECODE_CONFIGS.get((N, K))
    if dep8 and dep8_regions.uses_tables(N, K, M):
        table = {**table, **dep8}
    # Where the DEP8 decode-kernel extension runs, its row-major buckets
    # bring the rows to this kernel (a bucket in force wins).
    ext = dep8_regions.DEP8_EXT_DECODE_CONFIGS.get((N, K))
    if ext and dep8_regions.uses_decode_ext(N, K, M):
        table = {**ext, **table}
    return table


def _choose_config(M: int, N: int, K: int, fp32_scales: bool) -> _Config:
    bucket = next(bound for bound in DECODE_M_BUCKETS if M <= bound)
    tuned = (_FP32_DECODE_CONFIGS if fp32_scales else {}).get((N, K), {}).get(bucket)
    if tuned is None:
        tuned = _tuned_decode_configs(M, N, K).get(bucket)
    if tuned is not None:
        return tuned
    return _heuristic_config(M, N, K, bucket)


def gluon_mm_mxfp8_decode_num_counters_gfx950(
    m: int, n: int, k: int, *, fp32_scales: bool, preshuffled: bool
) -> int:
    """Split-K arrival counters a decode MXFP8 launch needs; 0 without split-K.

    ``fp32_scales`` is whether the launch takes FP32 K128 block scales (the
    contract has its own measured configurations) rather than UE8M0 ones;
    ``preshuffled`` whether it also passes the preshuffled weight.
    """
    configs = []
    if preshuffled and not fp32_scales:
        config = _choose_preshuffled_config(m, n, k)
        if config is not None:
            configs.append(config)
    # Unaligned scales can fall back only where a canonical tile exists.
    if supports_gluon_mm_mxfp8_decode_gfx950(m, n, k):
        configs.append(_choose_config(m, n, k, fp32_scales))
    if not configs:
        raise ValueError(f"gfx950 MXFP8 decode GEMM does not cover M={m}, N={n}, K={k}")
    return max(
        triton.cdiv(m, block_m) * triton.cdiv(n, block_n) if split_k > 1 else 0
        for block_m, block_n, *_, split_k, _ in configs
    )


def supports_gluon_mm_mxfp8_decode_gfx950(m: int, n: int, k: int) -> bool:
    """Whether the decode MXFP8 GEMM covers an ``[m, k] x [n, k]`` problem.

    Up to 256 rows every shape; above, only an ``(n, k)`` with a tuned config
    for the bucket covering ``m`` (``_tuned_decode_configs``).
    """
    return (
        1 <= m <= MAX_M
        and (
            m <= 256
            or next(bound for bound in DECODE_M_BUCKETS if m <= bound)
            in _tuned_decode_configs(m, n, k)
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
    counters: torch.Tensor | None,
    out: torch.Tensor | None,
    B_preshuffled: torch.Tensor | None,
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
        B_preshuffled: Optional ``preshuffle_mxfp8_decode_weight(B)``. Row
            counts with a preshuffled config load it straight into registers
            instead of staging ``B`` in LDS (UE8M0 scales only).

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
    if not supports_gluon_mm_mxfp8_decode_gfx950(M, N, K) and not (
        not fp32_scales
        and B_preshuffled is not None
        and dep8_regions.uses_wo_b96(M, N, K)
    ):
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
    packed_only = B_preshuffled is B
    config = None
    if B_preshuffled is not None and not fp32_scales:
        if B_preshuffled.shape != B.shape or not B_preshuffled.is_contiguous():
            raise ValueError("preshuffled MXFP8 weight must be a contiguous [N, K]")
        config = _choose_preshuffled_config(M, N, K)
        if config == WO_B96_TILE and not _wo_b96_layout(
            A, B, A_scales, B_scales, out_dtype, block_size, output, B_preshuffled
        ):
            raise ValueError(
                "wo_b96 requires aligned contiguous BF16 output and MXFP8 operands"
            )
        groups = 0 if config is None else config[2] // MXFP8_SCALE_GROUP
        if groups and any(
            s.stride(0) % groups or s.data_ptr() % groups for s in (A_scales, B_scales)
        ):
            # The scale preload reads each row's tile bytes as one vector.
            config = None
    if config is None:
        if not supports_gluon_mm_mxfp8_decode_gfx950(M, N, K):
            raise ValueError("wo_b96 requires aligned preshuffled operands")
        B_preshuffled = None
        config = _choose_config(M, N, K, fp32_scales)
    _launch(
        A,
        B,
        A_scales,
        B_scales,
        output,
        config,
        counters,
        None,
        B_preshuffled,
        packed_only=packed_only and B_preshuffled is None,
    )
    if alpha is not None:
        output.mul_(alpha.to(device=output.device, dtype=output.dtype))
    return output


# SwiGLU-epilogue configs keyed like _DECODE_CONFIGS: (N, K) = (2 * inter,
# hidden), then M bucket. Tiles span a multiple of 64 columns (32 gate and 32
# up rows each). Swept on MI355X under graph replay at M = 12, 24, 48, 96,
# 192, 384.
_SWIGLU_DECODE_CONFIGS: dict[tuple[int, int], dict[int, _Config]] = {
    # DeepSeek V4.1 shared expert at TP4 (inter 576, hidden 5120).
    (1152, 5120): {
        16: (16, 64, 128, 1, 2, 3, 5, 8),
        32: (16, 64, 128, 1, 2, 4, 5, 8),
        64: (16, 64, 128, 1, 2, 4, 4, 8),
        128: (16, 64, 128, 1, 2, 3, 2, 8),
        256: (32, 64, 128, 1, 2, 3, 2, 8),
        512: (32, 64, 128, 1, 2, 4, 1, 8),
    },
}


# Preshuffled-weight SwiGLU-epilogue configs, keyed like
# _PRESHUFFLED_DECODE_CONFIGS (96 is a row count inside the 128 bucket).
# Swept on MI355X under graph replay with cold weights at M = 6-384.
_PRESHUFFLED_SWIGLU_DECODE_CONFIGS: dict[tuple[int, int], dict[int, _Config]] = {
    (1152, 5120): {
        16: (16, 64, 256, 1, 1, 4, 5, 8),
        32: (16, 64, 256, 1, 1, 4, 4, 8),
        64: (32, 64, 512, 1, 4, 3, 5, 8),
        96: (32, 64, 256, 1, 4, 4, 4, 8),
        128: (32, 64, 512, 1, 4, 3, 2, 8),
        256: (32, 64, 512, 1, 4, 3, 2, 8),
        512: (32, 64, 512, 1, 4, 3, 2, 8),
    },
}


def _choose_swiglu_config(M: int, N: int, K: int) -> _Config | None:
    if not 1 <= M <= MAX_M:
        return None
    bucket = next(bound for bound in DECODE_M_BUCKETS if M <= bound)
    return _SWIGLU_DECODE_CONFIGS.get((N, K), {}).get(bucket)


def _choose_preshuffled_swiglu_config(M: int, N: int, K: int) -> _Config | None:
    if not 1 <= M <= MAX_M:
        return None
    bucket = next(bound for bound in DECODE_M_BUCKETS if M <= bound)
    table = _PRESHUFFLED_SWIGLU_DECODE_CONFIGS.get((N, K), {})
    finer = [rows for rows in table if M <= rows < bucket]
    return table[min(finer)] if finer else table.get(bucket)


def supports_gluon_mm_mxfp8_decode_swiglu_gfx950(m: int, n: int, k: int) -> bool:
    """Whether the SwiGLU-epilogue decode GEMM covers ``[m, k] x [n, k]``."""
    config = _choose_swiglu_config(m, n, k)
    return config is not None and (n // 2) % (config[1] // 2) == 0


def gluon_mm_mxfp8_decode_swiglu_num_counters_gfx950(m: int, n: int, k: int) -> int:
    """Split-K arrival counters a SwiGLU-epilogue launch needs; 0 without split-K.

    Covers both the canonical and the preshuffled-weight config.
    """
    configs = (
        _choose_swiglu_config(m, n, k),
        _choose_preshuffled_swiglu_config(m, n, k),
    )
    return max(
        triton.cdiv(m, block_m) * triton.cdiv(n, block_n) if split_k > 1 else 0
        for block_m, block_n, *_, split_k, _ in filter(None, configs)
    )


def launch_gluon_mm_mxfp8_decode_swiglu_gfx950(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scales: torch.Tensor,
    B_scales: torch.Tensor,
    limit: float | None,
    counters: torch.Tensor,
    B_preshuffled: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Group-32 FP8 ``silu(gate) * up`` of a decode-sized MXFP8 gate/up GEMM.

    Bit for bit ``silu_and_mul_quantize_fp8_group32`` of this GEMM's BF16
    output, in one launch.

    Args:
        A: E4M3 activation ``[M, K]`` with unit inner stride and 16-byte rows.
        B: E4M3 ``[gate | up]`` weight ``[2 I, K]``, same contract.
        A_scales: uint8 UE8M0 ``[M, K/32]`` with unit inner stride.
        B_scales: uint8 UE8M0 ``[2 I, K/32]`` with unit inner stride.
        limit: Optional SwiGLU limit (gate at most ``limit``, up within it).
        counters: Zeroed int32 split-K counters, at least
            ``gluon_mm_mxfp8_decode_swiglu_num_counters_gfx950`` of them; the
            launch leaves them zeroed.
        B_preshuffled: ``preshuffle_mxfp8_decode_weight(B)``, or None. Row
            counts with a preshuffled config load it straight into registers.

    Returns:
        E4M3 codes ``[M, I]`` and uint8 UE8M0 scales ``[M, I / 32]``.
    """
    M, K = A.shape
    N = B.shape[0]
    if (
        A.dtype != torch.float8_e4m3fn
        or B.dtype != torch.float8_e4m3fn
        or B.shape[1] != K
        or not supports_gluon_mm_mxfp8_decode_swiglu_gfx950(M, N, K)
    ):
        raise ValueError(
            f"gfx950 SwiGLU decode GEMM does not cover M={M}, N={N}, K={K}"
        )
    for name, tensor in (("A", A), ("B", B)):
        if (
            tensor.stride(1) != 1
            or tensor.stride(0) % 16 != 0
            or tensor.data_ptr() % 16 != 0
        ):
            raise ValueError(
                f"gfx950 SwiGLU decode GEMM requires {name} with unit inner "
                "stride and 16-byte-aligned rows"
            )
    _validate_scale("A_scales", A_scales, M, K)
    _validate_scale("B_scales", B_scales, N, K)
    codes = torch.empty((M, N // 2), dtype=torch.float8_e4m3fn, device=A.device)
    scales = torch.empty(
        (M, N // 2 // MXFP8_SCALE_GROUP), dtype=torch.uint8, device=A.device
    )
    packed_only = B_preshuffled is B
    config = None
    if B_preshuffled is not None:
        if B_preshuffled.shape != B.shape or not B_preshuffled.is_contiguous():
            raise ValueError("preshuffled MXFP8 weight must be a contiguous [N, K]")
        config = _choose_preshuffled_swiglu_config(M, N, K)
        groups = 0 if config is None else config[2] // MXFP8_SCALE_GROUP
        if groups and any(
            s.stride(0) % groups or s.data_ptr() % groups for s in (A_scales, B_scales)
        ):
            # The scale preload reads each row's tile bytes as one vector.
            config = None
    if config is None:
        B_preshuffled = None
        config = _choose_swiglu_config(M, N, K)
    _launch(
        A,
        B,
        A_scales,
        B_scales,
        codes,
        config,
        counters,
        (codes, scales, limit),
        B_preshuffled,
        packed_only=packed_only and B_preshuffled is None,
    )
    return codes, scales


# Grouped quantizing-epilogue configs keyed by (groups, N, K), then M bucket;
# the weight is read preshuffled. Swept on MI355X under graph replay with cold
# weights (DeepSeek V4.1 wo_a at TP4: two 1024 x 4096 groups).
#
# (8, 1024, 4096) is DeepSeek V4.1's wo_a at attention TP 1 (DEP8): eight
# 1024 x 4096 groups. Its tiles are the DEP8 C=1,024 campaign's (T2) as the
# rebuild campaign ported them onto this kernel (6698a3ec; dropped with the
# switch in 6a4ad261), the 16-1,024 buckets of amd_kernels'
# mxfp8_grouped_g8_n1024_k4096 row windows on this kernel's tile tuple; not
# yet swept on it (the rebuild's r2c-kdecide timed it at 45.4 / 47.0 / 57.0
# us at 426 / 492 / 570 rows against main's BF16 bmm and quantize 78.6 /
# 71.5 / 74.3). The model runs it only inside the wo_a region table
# (tokenspeed_kernel.ops.attention.dsv41.regions.WO_A_MXFP8_REGIONS).
_GROUPED_SCALE_TILE = (64, 128, 256, 1, 4, 3, 1, 8)
_GROUPED_QUANT_DECODE_CONFIGS: dict[tuple[int, int, int], dict[int, _Config]] = {
    (2, 1024, 4096): {
        16: (16, 32, 256, 1, 1, 4, 2, 8),
        32: (16, 32, 256, 1, 1, 4, 2, 8),
        64: (16, 32, 512, 1, 2, 4, 1, 8),
        128: (32, 32, 512, 1, 2, 4, 1, 8),
        256: (32, 64, 512, 1, 4, 4, 1, 8),
        512: (32, 64, 512, 1, 4, 3, 1, 8),
    },
    (8, 1024, 4096): {
        16: (16, 32, 256, 1, 2, 5, 1, 8),
        32: (32, 32, 256, 1, 2, 5, 1, 8),
        64: (64, 32, 128, 4, 1, 5, 1, 8),
        128: (64, 64, 256, 2, 2, 3, 1, 8),
        256: _GROUPED_SCALE_TILE,
        512: _GROUPED_SCALE_TILE,
        768: _GROUPED_SCALE_TILE,
        1024: (128, 256, 128, 1, 4, 3, 1, 8),
    },
}


def _choose_grouped_quant_config(M: int, G: int, N: int, K: int) -> _Config | None:
    if not 1 <= M <= MAX_M:
        return None
    bucket = next(bound for bound in DECODE_M_BUCKETS if M <= bound)
    return _GROUPED_QUANT_DECODE_CONFIGS.get((G, N, K), {}).get(bucket)


def supports_gluon_grouped_mm_mxfp8_decode_quant_gfx950(
    m: int, g: int, n: int, k: int
) -> bool:
    """Whether the grouped quantizing decode GEMM covers ``[m, g, k] x [g, n, k]``."""
    return _choose_grouped_quant_config(m, g, n, k) is not None


def gluon_grouped_mm_mxfp8_decode_quant_num_counters_gfx950(
    m: int, g: int, n: int, k: int
) -> int:
    """Split-K arrival counters a grouped quantizing launch needs; 0 without split-K."""
    config = _choose_grouped_quant_config(m, g, n, k)
    if config is None or config[6] == 1:
        return 0
    return triton.cdiv(m, config[0]) * triton.cdiv(g * n, config[1])


def launch_gluon_grouped_mm_mxfp8_decode_quant_gfx950(
    A: torch.Tensor,
    A_scales: torch.Tensor,
    B_preshuffled: torch.Tensor,
    B_scales: torch.Tensor,
    counters: torch.Tensor,
    config: _Config | None = None,
    *,
    global_decode_graph_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Group-32 FP8 codes of a grouped decode-sized MXFP8 projection.

    Computes ``out[:, g] = A[:, g] @ B[g].T`` for every group in one launch,
    rounds it to BF16 and quantizes every 32 output columns to E4M3 with a
    UE8M0 exponent, as ``grouped_bf16_projection_quantize_fp8`` does for BF16
    operands.

    Args:
        A: E4M3 ``[M, G, K]`` codes with unit inner stride and 16-byte rows.
        A_scales: uint8 UE8M0 ``[M, G * K / 32]`` with unit inner stride.
        B_preshuffled: ``preshuffle_mxfp8_decode_weight`` of the E4M3
            ``[G * N, K]`` weight (group ``g`` owns rows ``g * N`` on).
        B_scales: uint8 UE8M0 ``[G * N, K / 32]`` with unit inner stride.
        counters: Zeroed int32 split-K counters, at least
            ``gluon_grouped_mm_mxfp8_decode_quant_num_counters_gfx950`` of
            them; the launch leaves them zeroed.
        config: Optional tile config overriding the table (sweeps).
        global_decode_graph_rows: Physical rows of a qualified global decode
            graph during its warmup or recording, otherwise None.

    Returns:
        E4M3 codes ``[M, G * N]`` and uint8 UE8M0 scales ``[M, G * N / 32]``.
    """
    return _launch_grouped_quant(
        A,
        A_scales,
        B_preshuffled,
        B_scales,
        counters,
        config,
        decode=True,
        global_decode_graph_rows=global_decode_graph_rows,
    )


def _launch_grouped_quant(
    A,
    A_scales,
    B_preshuffled,
    B_scales,
    counters,
    config,
    *,
    decode,
    global_decode_graph_rows,
):
    if A.ndim != 3 or B_preshuffled.ndim != 2:
        raise ValueError("grouped MXFP8 decode GEMM expects [M, G, K] and [G * N, K]")
    M, G, K = A.shape
    if B_preshuffled.shape[0] % G or B_preshuffled.shape[1] != K:
        raise ValueError("grouped MXFP8 decode GEMM group/K mismatch")
    N = B_preshuffled.shape[0] // G
    if config is None:
        config = _choose_grouped_quant_config(M, G, N, K)
    if config is None:
        raise ValueError(
            f"grouped MXFP8 decode GEMM has no config for M={M} G={G} N={N} K={K}"
        )
    if A.dtype != torch.float8_e4m3fn or B_preshuffled.dtype != torch.float8_e4m3fn:
        raise TypeError("grouped MXFP8 decode GEMM requires E4M3 operands")
    if (
        A.stride(2) != 1
        or A.stride(1) % 16
        or A.stride(0) % 16
        or A.data_ptr() % 16
        or not B_preshuffled.is_contiguous()
    ):
        raise ValueError("grouped MXFP8 decode GEMM needs 16-byte aligned rows")
    _validate_scale("A_scales", A_scales, M, G * K)
    _validate_scale("B_scales", B_scales, G * N, K)
    # Buffer offsets are 32-bit; each tile's group base is a 64-bit pointer.
    if (
        (M - 1) * A.stride(0) + K >= 2**31
        or (M - 1) * A_scales.stride(0) + K // MXFP8_SCALE_GROUP >= 2**31
        or (G * N - 1) * B_scales.stride(0) + K // MXFP8_SCALE_GROUP >= 2**31
        or G * N * K >= 2**31
    ):
        raise ValueError("grouped MXFP8 decode GEMM offsets exceed 32 bits")
    gpt = config[2] // MXFP8_SCALE_GROUP
    if N % config[1] or config[1] % 32 or K % config[2]:
        raise ValueError("grouped MXFP8 decode config needs whole tiles")
    if any(s.stride(0) % gpt or s.data_ptr() % gpt for s in (A_scales, B_scales)):
        raise ValueError("grouped MXFP8 decode scales need tile-aligned rows")
    codes = torch.empty((M, G * N), dtype=torch.float8_e4m3fn, device=A.device)
    scales = torch.empty(
        (M, G * N // MXFP8_SCALE_GROUP), dtype=torch.uint8, device=A.device
    )
    _launch(
        A,
        B_preshuffled,
        A_scales,
        B_scales,
        codes,
        config,
        counters,
        None,
        B_preshuffled,
        group_n=N,
        quant=(codes, scales),
        grouped_chunk=(
            4
            if decode
            and tuple(config) == _GROUPED_SCALE_TILE
            and dep8_regions.uses_grouped_scales(
                M, G, N, K, global_decode_graph_rows=global_decode_graph_rows
            )
            else None
        ),
    )
    return codes, scales


# Prompt rows (above MAX_M) of the grouped quantizing GEMM: DeepSeek V4.1's
# wo_a at attention TP 1 (eight 1024 x 4096 groups) where the prefill
# attention writes its MXFP8 input (WO_A_MXFP8_PROMPT_REGIONS). The same
# kernel on the same preshuffled weight (the E4M3 copy the decode rows read;
# vLLM's AITER batched_gemm_a8w8_mxscale_bpreshuffle also reads a preshuffled
# weight above 1,024 rows) with its group-32 epilogue, so wo_b's input needs
# no quantize launch either. One tile for every prompt row count, M a runtime
# argument, one binary: t128x256x256-w1x4-b2, the tile r3-d1r's sweep at
# 32,768 rows (the generator's decode_config, 3 repetitions) timed lower than
# the 1,024 bucket's t128x256x128-w1x4-b3 it replaces: 1,586.39 against
# 1,728.51 us, 0.918 [0.893, 0.927]; every other compiling tile was higher.
_GROUPED_QUANT_PROMPT_CONFIGS: dict[tuple[int, int, int], _Config] = {
    (8, 1024, 4096): (128, 256, 256, 1, 4, 2, 1, 8),
}


def _choose_grouped_quant_prompt_config(
    M: int, G: int, N: int, K: int
) -> _Config | None:
    """The grouped quantizing GEMM's config at any row count: the decode
    table's up to ``MAX_M`` rows, above it ``_GROUPED_QUANT_PROMPT_CONFIGS``'
    while the launcher's 32-bit activation offsets hold."""
    if M <= MAX_M:
        return _choose_grouped_quant_config(M, G, N, K)
    if (M - 1) * G * K + K >= 2**31:
        return None
    return _GROUPED_QUANT_PROMPT_CONFIGS.get((G, N, K))


def supports_gluon_grouped_mm_mxfp8_prompt_quant_gfx950(
    m: int, g: int, n: int, k: int
) -> bool:
    """Whether ``launch_gluon_grouped_mm_mxfp8_prompt_quant_gfx950`` covers
    ``[m, g, k] x [g, n, k]`` (any row count of a shape with prompt tiles)."""
    return _choose_grouped_quant_prompt_config(m, g, n, k) is not None


def launch_gluon_grouped_mm_mxfp8_prompt_quant_gfx950(
    A: torch.Tensor,
    A_scales: torch.Tensor,
    B_preshuffled: torch.Tensor,
    B_scales: torch.Tensor,
    counters: torch.Tensor,
    config: _Config | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``launch_gluon_grouped_mm_mxfp8_decode_quant_gfx950`` at prompt rows:
    the same arguments and outputs, with the prompt tile above ``MAX_M`` rows
    (``_choose_grouped_quant_prompt_config``) and the decode table's at or
    below it. ``config`` overrides the choice (sweeps)."""
    if config is None:
        M, G, K = A.shape
        N = B_preshuffled.shape[0] // max(1, G)
        config = _choose_grouped_quant_prompt_config(M, G, N, K)
        if config is None:
            raise ValueError(
                f"grouped MXFP8 GEMM has no prompt config for M={M} G={G} N={N} K={K}"
            )
    return _launch_grouped_quant(
        A,
        A_scales,
        B_preshuffled,
        B_scales,
        counters,
        config,
        decode=False,
        global_decode_graph_rows=None,
    )


__all__ = [
    "can_launch_wo_b96",
    "gluon_grouped_mm_mxfp8_decode_quant_num_counters_gfx950",
    "launch_gluon_grouped_mm_mxfp8_decode_quant_gfx950",
    "launch_gluon_grouped_mm_mxfp8_prompt_quant_gfx950",
    "supports_gluon_grouped_mm_mxfp8_decode_quant_gfx950",
    "supports_gluon_grouped_mm_mxfp8_prompt_quant_gfx950",
    "preshuffle_mxfp8_decode_weight",
    "supports_preshuffled_mxfp8_decode_gfx950",
    "gluon_mm_mxfp8_decode_num_counters_gfx950",
    "gluon_mm_mxfp8_decode_swiglu_num_counters_gfx950",
    "launch_gluon_mm_mxfp8_decode_gfx950",
    "launch_gluon_mm_mxfp8_decode_swiglu_gfx950",
    "supports_gluon_mm_mxfp8_decode_gfx950",
    "supports_gluon_mm_mxfp8_decode_swiglu_gfx950",
]
