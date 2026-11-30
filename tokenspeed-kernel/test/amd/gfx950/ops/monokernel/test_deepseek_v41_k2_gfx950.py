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
"""DeepSeek V4.1 monokernel K2 chained launch (``k2.attn_wo_kernel``):
``attn_split`` -> ``attn_combine`` -> ``wo_a`` -> ``wo_a_quant`` -> ``wo_b``
(-> ``wo_b_sum``) in one launch against TokenSpeed's regular decode chain,
bit for bit: ``selected_attention_rope`` (the attention output), the grouped
``wo_a`` decode GEMM with its quantizing epilogue (the codes and scales) and
``gluon_mm_mxfp8_decode_gfx950`` (the rank's ``wo_b`` partial), at TP4
(16 real heads of 64 padded, 2 ``wo_a`` groups, ``wo_b`` K 2048) and
1/6/8/16/32/48 rows, and at TP2 (32 real heads, 4 groups, K 4096: ``wo_b``
split 4 ways) and 1/6/12/24/48 rows (``tp_shapes``). Each intermediate the launch hands from stage to stage
through the mailbox is compared too, so a missing flag or a stale cache
line shows as a wrong attention output, wrong codes or wrong ``wo_b``
bits. Every output starts as NaN / 0x7F / 0xFF, and one scratch serves
three launches (a new tag each).

``test_attn_wo_all_reduce_equals_iris`` runs the launch on 4 ranks (one
process a GPU, 4 GPUs; ``..._tp2``: 2 ranks of TP2's shapes, 2 GPUs, always
one-shot) with the attention all-reduce in the kernel: each
rank's ``reduced`` must equal the model's producer all-reduce of the
regular chain's partials (``create_iris_state``, ``iris_acquire_outputs``,
``iris_all_reduce_symmetric``: one-shot below 16 rows, two-shot from 16)
bit for bit.

``test_attn_wo_ffn_seam_equals_regular`` adds the FFN's mHC seam to that
4-rank launch (``attn_wo_plan(world=4, ffn_seam=True)``): from each rank's
``reduced`` the launch's ``slice`` / ``norm`` / ``mix`` / ``gate`` must give
TokenSpeed's decode FFN seam (``models/deepseek_v41.py``
``DeepseekV41DecoderLayer.forward``) bit for bit: the settled streams
(``mhc_post`` of the reduced attention output with the attention seam's
post / comb), the FFN input (``mhc_apply_pre`` with its pre and
``ffn_norm``), that input's group-32 E4M3 codes and UE8M0 scales as the
shared expert's ``v41_quantize_fp8`` makes them (``quantize_fp8``,
token_group 32, ue8m0), and the FFN mixes (``mhc_mixes`` with
``hc_ffn_*``)."""

from __future__ import annotations

import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from test_deepseek_v41_attn_gfx950 import (  # noqa: E402
    GLOBAL_WIDTH,
    HEADS,
    SCALE,
    SWA_WIDTH,
    _inputs,
    _reference,
)
from test_deepseek_v41_front_gfx950 import _fp8, _gemm  # noqa: E402
from test_deepseek_v41_seam_gfx950 import (  # noqa: E402
    HC_EPS,
    SINKHORN_ITERS,
)
from test_deepseek_v41_seam_gfx950 import _inputs as _seam_inputs  # noqa: E402
from test_deepseek_v41_wo_gfx950 import GROUPS, _woa_regular  # noqa: E402
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (  # noqa: E402
    attn,
    k2,
    seam,
    wo,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (  # noqa: E402
    HIDDEN,
)

K = GROUPS * wo.WOA_N  # wo_b's K at TP4
REAL_HEADS = 16  # TP4
TP2_ROWS = [1, 6, 12, 24, 48]


def tp_shapes(tp: int) -> tuple[int, int, int]:
    """``(wo_a groups, wo_b K, real heads)`` of a rank at attention TP
    ``tp``: ``(2, 2048, 16)`` at TP4, ``(4, 4096, 32)`` at TP2."""
    groups = 8 // tp
    return groups, groups * wo.WOA_N, HEADS // tp


def _weights(seed: int, tp: int = 4):
    groups, k, _ = tp_shapes(tp)
    g = torch.Generator().manual_seed(seed)
    w_a = (torch.randn(groups, wo.WOA_N, wo.WOA_K, generator=g) * 0.02).bfloat16()
    w_b = _fp8((HIDDEN, k), 32.0, g)
    w_b_scales = torch.randint(110, 118, (HIDDEN, k // 32), generator=g)
    return w_a.cuda(), w_b.cuda(), w_b_scales.to(torch.uint8).cuda()


EPS = 1e-6  # the checkpoint's rms_norm_eps (ffn_norm and the mixes' RMS)


def _seam_buffers(rows, seam_inputs, reduced):
    """``seam.SeamOperands`` for the FFN seam on ``reduced``; every output
    starts as NaN / 0x7F / 0xFF."""
    _, residual, post, comb, pre, weight, hc_fn, hc_scale, hc_base = seam_inputs
    dev = dict(device="cuda")
    nan = float("nan")
    res_out = torch.full_like(residual, nan)
    lin = torch.full_like(reduced, nan)
    out = torch.full_like(reduced, nan)
    codes = torch.full((rows, HIDDEN), 0x7F, dtype=torch.uint8, **dev)
    scales = torch.full((rows, HIDDEN // 32), 0xFF, dtype=torch.uint8, **dev)
    splits = int(seam.MIX_SPLITS)
    projection = torch.empty(splits, rows, 24, **dev)
    square_sum = torch.empty(splits, rows, **dev)
    mixes = [torch.full((rows, n), nan, **dev) for n in (4, 4, 16)]
    return (
        *(reduced, residual, post, comb, pre, weight, res_out, lin, out),
        *(codes.view(torch.float8_e4m3fn), scales, hc_fn, hc_scale, hc_base),
        *(projection, square_sum, *mixes),
    )


def _launch(
    plan,
    scratch,
    step,
    inputs,
    weights,
    rank=0,
    world=1,
    bases=None,
    seam_inputs=None,
    tp=4,
):
    q, sink, segments, positions, cos_sin = inputs
    w_a, w_b, w_b_scales = weights
    groups, k, real_heads = tp_shapes(tp)
    rows = q.shape[0]
    swa, swa_slots, swa_lens, glob, global_slots, global_lens = segments
    with_global = glob is not None
    global_width = GLOBAL_WIDTH if with_global else 0
    constants = k2.attn_wo_constants(
        rows,
        HEADS,
        SWA_WIDTH,
        global_width,
        groups,
        k,
        rank,
        world,
        seam_inputs is not None,
        EPS,
        HC_EPS,
        live_heads=real_heads,
    )
    splits, head_blocks = constants["SPLITS"], constants["HEAD_BLOCKS"]
    dev = dict(device="cuda")
    out = torch.full_like(q, float("nan"))
    part = (
        torch.empty(rows, splits, HEADS, 2, **dev),
        torch.empty(rows, splits, HEADS, 512, **dev),
        torch.empty(rows, splits, 512, **dev),
        torch.empty(rows, splits, dtype=torch.int32, **dev),
        torch.empty(rows, head_blocks, dtype=torch.int32, **dev),
    )
    if not with_global:
        glob, global_slots, global_lens = swa, swa_slots, swa_lens
    operands = (
        *(q, swa, swa_slots, swa_lens, glob, global_slots, global_lens, sink, out),
        *part,
        positions,
        cos_sin,
    )
    cols = groups * wo.WOA_N
    codes = torch.full((rows, cols), 0x7F, dtype=torch.uint8, **dev)
    scales = torch.full((rows, cols // 32), 0xFF, dtype=torch.uint8, **dev)
    woa_operands = (
        out,
        w_a,
        torch.empty(constants["WOA_SPLITS"], rows, cols, **dev),
        codes.view(torch.float8_e4m3fn),
        scales,
    )
    out_b = torch.full((rows, HIDDEN), float("nan"), dtype=torch.bfloat16, **dev)
    wo_operands = (
        codes.view(torch.float8_e4m3fn),
        scales,
        w_b,
        w_b_scales,
        torch.empty(constants["WO_SPLITS"], rows, HIDDEN, **dev),
        out_b,
    )
    reduced = seam_operands = None
    if world > 1:
        reduced = torch.full((rows, HIDDEN), float("nan"), dtype=torch.bfloat16, **dev)
    if seam_inputs is not None:
        seam_operands = _seam_buffers(rows, seam_inputs, reduced)
    k2.attn_wo_kernel[(plan.grid,)](
        scratch,
        torch.full((1,), step, dtype=torch.int32, **dev),
        operands,
        woa_operands,
        wo_operands,
        bases,
        reduced,
        None if seam_operands is None else seam.operand_table(seam_operands),
        None,
        q.stride(0),
        q.stride(1),
        swa.stride(0),
        swa_slots.stride(0),
        swa_slots.shape[1],
        glob.stride(0) if with_global else 0,
        global_slots.stride(0) if with_global else 0,
        global_width,
        out.stride(0),
        out.stride(1),
        SCALE,
        swa.shape[0] * 64,
        glob.shape[0] * 64 if with_global else 0,
        HEADS,
        cos_sin.stride(0),
        PLAN=plan.key,
        **constants,
        num_warps=attn.NUM_WARPS,
        **extern_compile_options(),
    )
    torch.cuda.synchronize()
    if seam_inputs is not None:
        return out, codes, scales, out_b, reduced, seam_operands
    if world > 1:
        return out, codes, scales, out_b, reduced
    return out, codes, scales, out_b


def _check(rows, context, with_global, seed, plan=None, scratch=None, tp=4):
    groups, k, real_heads = tp_shapes(tp)
    global_width = GLOBAL_WIDTH if with_global else 0
    if plan is None:
        plan = k2.attn_wo_plan(
            rows, HEADS, SWA_WIDTH, global_width, groups, k, live_heads=real_heads
        )
        scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    inputs = _inputs(rows, context, real_heads, with_global, seed)
    weights = _weights(seed + 1, tp)
    ref = _reference(*inputs)
    x = ref.view(rows, HEADS // 8, wo.WOA_K)[:, :groups]
    ref_codes, ref_scales = _woa_regular(x, weights[0])
    ref_b = _gemm(ref_codes, ref_scales, weights[1], weights[2])
    ref_codes = ref_codes.view(torch.uint8)
    for step in range(1, 4):  # the same scratch serves every launch (new tag)
        out, codes, scales, out_b = _launch(
            plan, scratch, seed * 8 + step, inputs, weights, tp=tp
        )
        assert torch.equal(out, ref), (step, (out != ref).sum().item())
        assert torch.equal(codes, ref_codes), (step, (codes != ref_codes).sum().item())
        assert torch.equal(scales, ref_scales), (step, "scales")
        assert torch.equal(out_b, ref_b), (step, (out_b != ref_b).sum().item())


@pytest.mark.parametrize("context", [3000, 70000])
@pytest.mark.parametrize("rows", [1, 6, 8, 16, 32, 48])
def test_attn_wo_equals_regular_chain(rows, context):
    _check(rows, context, True, 11 * rows + context % 97)


@pytest.mark.parametrize("rows", [6, 48])
def test_attn_wo_swa_only_layer(rows):
    _check(rows, 3000, False, 500 + rows)


@pytest.mark.parametrize("rows", TP2_ROWS)
def test_attn_wo_equals_regular_chain_tp2(rows):
    """TP2's rank: 32 real heads (two live 16-head combine groups), 4 wo_a
    groups at the regular grouped GEMM's splits, wo_b K 4096 split 4 ways
    (wo_b_sum)."""
    _check(rows, 70000, True, 13 * rows + 7, tp=2)
    if rows in (6, 48):
        _check(rows, 3000, False, 600 + rows, tp=2)


def test_attn_wo_alternating_rows_share_scratch():
    """6- and 48-row launches (10 / 5 attention splits, unsplit / split
    wo_b) alternate on one scratch."""
    plans = {
        r: k2.attn_wo_plan(
            r, HEADS, SWA_WIDTH, GLOBAL_WIDTH, GROUPS, K, live_heads=REAL_HEADS
        )
        for r in (6, 48)
    }
    pairs = max(p.scratch_pairs for p in plans.values())
    scratch = torch.zeros(pairs, dtype=torch.int64, device="cuda")
    for i in range(4):
        rows = 6 if i % 2 == 0 else 48
        _check(rows, 70000, True, 9100 + i, plans[rows], scratch)


WORLD = 4  # the TP4 tests' ranks; the TP2 tests run 2


def _check_ffn_seam(rows, reduced, seam_inputs, seam_operands, where):
    """The launch's FFN seam outputs against TokenSpeed's regular decode
    FFN seam kernels on the same reduced attention output."""
    from tokenspeed_kernel.ops.quantization import quantize_fp8
    from tokenspeed_kernel.ops.residual import mhc_apply_pre, mhc_mixes, mhc_post

    _, residual, post, comb, pre, weight, hc_fn, hc_scale, hc_base = seam_inputs
    res_out, _, out, codes, scales = seam_operands[6:11]
    pre_out, post_out, comb_out = seam_operands[16:19]
    # DeepseekV41DecoderLayer.forward's FFN seam at decode (prefer_overlap):
    # V41HCPost.finish -> v41_hc_post -> mhc_post; _v41_hc_input ->
    # mhc_apply_pre with ffn_norm; v41_hc_mixes -> mhc_mixes (hc_ffn_*).
    settled = mhc_post(reduced, residual, post.unsqueeze(-1), comb)
    normed = mhc_apply_pre(settled, pre, norm_weight=weight, norm_eps=EPS)
    # The shared expert's gate_up input: v41_quantize_fp8 of the FFN input.
    ref_codes, ref_scales = quantize_fp8(
        normed,
        granularity="token_group",
        group_size=32,
        scale_encoding="ue8m0",
        enable_pdl=False,
        override=None,
        solution=None,
    )
    ref_pre, ref_post, ref_comb = mhc_mixes(
        settled, hc_fn, hc_scale, hc_base, EPS, HC_EPS, SINKHORN_ITERS
    )
    assert torch.equal(res_out, settled), (where, "settled streams")
    assert torch.equal(out, normed), (where, (out != normed).sum().item())
    assert torch.equal(codes.view(torch.uint8), ref_codes.view(torch.uint8)), (
        where,
        "codes",
    )
    assert torch.equal(scales, ref_scales.view(torch.uint8)), (where, "scales")
    assert torch.equal(pre_out, ref_pre), (where, "pre")
    assert torch.equal(post_out, ref_post), (where, "post")
    assert torch.equal(comb_out.view(rows, 4, 4), ref_comb), (where, "comb")


def _reduce_worker(
    rank: int, port: int, rows: int, ffn_seam: bool = False, world: int = WORLD
) -> None:
    """One rank of a ``world``-rank TP group (``world`` 4 or 2, the TP's
    shapes)."""
    from tokenspeed_kernel.ops.communication._iris import get_or_create_context
    from tokenspeed_kernel.ops.communication.iris import (
        _use_two_stage_producer_direct,
        create_iris_state,
        iris_acquire_outputs,
        iris_all_reduce_symmetric,
    )

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://localhost:{port}",
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=900),
    )
    try:
        dev = torch.device(f"cuda:{rank}")
        groups, k, real_heads = tp_shapes(world)
        assert wo.attn_reduce_two_shot(rows, world) == _use_two_stage_producer_direct(
            world, rows * HIDDEN, torch.bfloat16
        )
        heap = 256 << 20
        state = create_iris_state(
            dist.group.WORLD, rank, 0, rows * HIDDEN, torch.bfloat16, heap, dev
        )
        ctx = get_or_create_context(heap_size=heap)
        plan = k2.attn_wo_plan(
            rows,
            HEADS,
            SWA_WIDTH,
            GLOBAL_WIDTH,
            groups,
            k,
            world=world,
            ffn_seam=ffn_seam,
            live_heads=real_heads,
        )
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        torch.cuda.synchronize()
        dist.barrier()
        # Each rank its own heads' query, caches and weights (a TP rank).
        seed = 31 * rows + 1000 * rank
        inputs = _inputs(rows, 70000, real_heads, True, seed)
        weights = _weights(seed + 1, world)
        ref = _reference(*inputs)
        x = ref.view(rows, HEADS // 8, wo.WOA_K)[:, :groups]
        ref_codes, ref_scales = _woa_regular(x, weights[0])
        ref_b = _gemm(ref_codes, ref_scales, weights[1], weights[2])
        (target,) = iris_acquire_outputs(state, ((rows, HIDDEN),))
        target.copy_(ref_b)
        (expected,) = iris_all_reduce_symmetric(state, (target,))
        expected = expected.clone()
        torch.cuda.synchronize()
        for step in range(1, 4):  # the same scratch serves every launch
            dist.barrier()
            # The residual streams and the attention seam's mixes are
            # replicated over the TP group: one seed on every rank.
            seam_inputs = _seam_inputs(rows, 77 * rows + step) if ffn_seam else None
            got = _launch(
                plan,
                scratch,
                64 * rows + step,
                inputs,
                weights,
                rank,
                world,
                state.peers.bases,
                seam_inputs,
                world,
            )
            out, codes, scales, out_b, reduced = got[:5]
            assert torch.equal(out_b, ref_b), (rank, step, "wo_b partial")
            assert torch.equal(reduced, expected), (
                rank,
                step,
                (reduced != expected).sum().item(),
            )
            if ffn_seam:
                _check_ffn_seam(rows, expected, seam_inputs, got[5], (rank, step))
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("rows", [1, 6, 8, 16, 32, 48])
def test_attn_wo_all_reduce_equals_iris(rows):
    """One-shot order (rank's own partial first) below 16 rows, two-shot
    (rank order, gl.sum) from 16 rows; 48 rows push from wo_b_sum."""
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"{WORLD} GPUs are required")
    with socket.socket() as sock:
        sock.bind(("localhost", 0))
        port = sock.getsockname()[1]
    mp.spawn(_reduce_worker, args=(port, rows), nprocs=WORLD, join=True)


@pytest.mark.parametrize("rows", [1, 6, 8, 16, 32, 48])
def test_attn_wo_ffn_seam_equals_regular(rows):
    """The FFN seam after the in-kernel all-reduce: slice task t polls
    attn_reduce task t's flag (one-shot below 16 rows, two-shot from 16;
    48 rows: split wo_b, norm / gate row tasks on CTAs 160-255)."""
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"{WORLD} GPUs are required")
    with socket.socket() as sock:
        sock.bind(("localhost", 0))
        port = sock.getsockname()[1]
    mp.spawn(_reduce_worker, args=(port, rows, True), nprocs=WORLD, join=True)


def _spawn(rows: int, ffn_seam: bool, world: int) -> None:
    if torch.cuda.device_count() < world:
        pytest.skip(f"{world} GPUs are required")
    with socket.socket() as sock:
        sock.bind(("localhost", 0))
        port = sock.getsockname()[1]
    mp.spawn(
        _reduce_worker, args=(port, rows, ffn_seam, world), nprocs=world, join=True
    )


@pytest.mark.parametrize("rows", TP2_ROWS)
def test_attn_wo_all_reduce_equals_iris_tp2(rows):
    """2 ranks of TP2's shapes: the one-shot order (Iris takes no two-shot
    at 2 ranks); wo_b split 4 ways, so wo_b_sum pushes at every row count."""
    _spawn(rows, False, 2)


@pytest.mark.parametrize("rows", TP2_ROWS)
def test_attn_wo_ffn_seam_equals_regular_tp2(rows):
    """The served K2 at TP2: the FFN seam after the 2-rank all-reduce."""
    _spawn(rows, True, 2)
