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
"""DeepSeek V4.1 monokernel K2 routed MXFP4 experts (``deepseek_v41/
experts.py``, launched alone by ``k2.experts_kernel``) against TokenSpeed's
regular gfx950 decode, bit for bit: the precomputed-route MoE entry
``gluon_mxfp_precomputed_mxfp4_fused_moe`` (finalized: the activation
quantizer, ``_stage1_mxfp4_direct_mfma_gluon``, ``_stage2_mxfp4_direct_mfma_gluon``)
followed by ``torch.add(routed, shared)`` as ``forward_normal`` joins the
shared expert. The E2M1 activation codes and scales, the MXFP4 intermediate
and its scales and the joined BF16 output are compared with ``torch.equal``.
TP4 (all 384 experts a rank, intermediate 576), 1/2/6/8/16/32 rows, routes
that every row shares, disjoint routes and random routes (SwiGLU limit
10, alpha 1, beta 0); 6- and 32-row launches alternate on one scratch. At 48 rows the
regular dispatch leaves the direct family, so the launch is refused.

``test_experts_all_reduce_equals_iris`` runs the launch on 4 ranks (one
process a GPU, symmetric scratch on the Iris heap, replicated rows and
routes, each rank its own expert shard and shared partial): every rank's
joined partial must equal the regular path's and the in-launch MoE
all-reduce must equal ``iris_all_reduce_symmetric`` of the regular
partials (one-shot below 16 rows, two-shot from 16) bit for bit.

The ``_tp2`` cases run the same at TP2's shard (intermediate 1152 a rank,
1/6/12 rows: the regular slot-parallel direct decode's bound at that width),
the all-reduce on 2 ranks (one-shot)."""

from __future__ import annotations

import tempfile
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (  # noqa: E402
    experts,
    k2,
    wo,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (  # noqa: E402
    HIDDEN,
    ROUTED,
    SWIGLU_LIMIT,
    TOPK,
    inter,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.decode_stage1 import (  # noqa: E402
    invoke_stage1_mxfp4_mfma_decode_gluon,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused import (  # noqa: E402
    _extract_gluon_raw_s,
    _extract_gluon_raw_w,
    _quantize_mxfp4_activation,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused.moe import (  # noqa: E402
    gluon_mxfp_precomputed_mxfp4_fused_moe,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.scale_layout import (  # noqa: E402
    empty_swizzled_cdna4_mxfp4_scale,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.weight_preprocess import (  # noqa: E402
    preprocess_gluon_mxfp4_gfx950_moe_weights,
)

INTER = inter(4)  # TP4: 576
ROWS = [1, 2, 6, 8, 16, 32]
TP2_INTER = inter(2)  # 1152
TP2_ROWS = [1, 6, 12]
PATTERNS = ["shared", "disjoint", "random"]
SWIGLU = dict(swiglu_alpha=1.0, swiglu_limit=SWIGLU_LIMIT, swiglu_beta=0.0)


WORLD = 4


def _rendezvous() -> str:
    """A ``file://`` init_method for one spawned process group. A TCP port
    picked free and released can be taken by another process on a shared host
    before rank 0 binds it (EADDRINUSE at the TCP store)."""
    return f"file://{tempfile.mkdtemp(prefix='rdzv-')}/store"


@pytest.fixture(scope="module")
def weights():
    return _weights(4100)


@pytest.fixture(scope="module")
def weights_tp2():
    return _weights(4200, TP2_INTER)


def _weights(seed: int, width: int = INTER):
    """Random MXFP4 experts at a shard of ``width`` intermediate columns (TP4's
    by default), prepared by the regular gfx950 weight preprocessing (gdot128
    shuffle, CDNA4-swizzled scales)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    module = torch.nn.Module()
    module.w13_input_layout = "interleaved"
    module.quant_config = SimpleNamespace(use_dynamic_mxfp4_activations=True)

    def payload(*shape):
        return torch.randint(
            0, 256, shape, dtype=torch.uint8, device="cuda", generator=g
        )

    def scales(*shape):
        return torch.randint(
            117, 123, shape, dtype=torch.uint8, device="cuda", generator=g
        )

    module.w13_weight = torch.nn.Parameter(
        payload(ROUTED, 2 * width, HIDDEN // 2), requires_grad=False
    )
    module.w13_weight_scale = torch.nn.Parameter(
        scales(ROUTED, 2 * width, HIDDEN // 32), requires_grad=False
    )
    module.w2_weight = torch.nn.Parameter(
        payload(ROUTED, HIDDEN, width // 2), requires_grad=False
    )
    module.w2_weight_scale = torch.nn.Parameter(
        scales(ROUTED, HIDDEN, width // 32), requires_grad=False
    )
    preprocess_gluon_mxfp4_gfx950_moe_weights({}, module)
    w13 = _extract_gluon_raw_w(module.w13_weight_triton_tensor)
    w2 = _extract_gluon_raw_w(module.w2_weight_triton_tensor)
    # The launch's compile-time widths are the unpadded ones.
    assert w13.shape[2] == 2 * width and w2.shape[2] == HIDDEN
    return SimpleNamespace(
        w13_weight=module.w13_weight_triton_tensor,
        w2_weight=module.w2_weight_triton_tensor,
        w13_mx_scale=module.w13_precision_config.b_mx_scale,
        w2_mx_scale=module.w2_precision_config.b_mx_scale,
        w13=w13,
        w13_scale=_extract_gluon_raw_s(module.w13_precision_config.b_mx_scale),
        w2=w2,
        w2_scale=_extract_gluon_raw_s(module.w2_precision_config.b_mx_scale),
    )


def _routes(rows: int, pattern: str, seed: int):
    g = torch.Generator().manual_seed(seed)
    if pattern == "shared":  # every row the same six experts
        ids = torch.randperm(ROUTED, generator=g)[:TOPK].repeat(rows, 1)
    elif pattern == "disjoint":  # no expert in two rows
        ids = torch.randperm(ROUTED, generator=g)[: rows * TOPK].view(rows, TOPK)
    else:
        ids = torch.stack(
            [torch.randperm(ROUTED, generator=g)[:TOPK] for _ in range(rows)]
        )
    w = torch.rand(rows, TOPK, generator=g) + 0.05
    w = w / w.sum(1, keepdim=True) * 1.5
    return ids.to(torch.int32).cuda(), w.float().cuda()


def _logical_scales(scales, rows, cols):
    """The logical ``[rows, cols]`` of a padded CDNA4-swizzled allocation."""
    m = torch.arange(rows, device=scales.device)[:, None]
    k = torch.arange(cols, device=scales.device)[None, :]
    mb = m % 32
    swizzled = (((k // 8 * 4 + k % 4) * 16 + mb % 16) * 2 + (k % 8) // 4) * 2 + mb // 16
    flat = scales.as_strided((scales.numel(),), (1,))
    return flat[swizzled * scales.stride(0) + (m // 32) * scales.stride(1)]


def _regular(wt, hidden, ids, topk_weights, shared, width=INTER):
    """The regular decode's routed output joined with the shared partial, its
    activation codes / scales and the direct stage 1's intermediate."""
    rows = hidden.shape[0]
    routed = gluon_mxfp_precomputed_mxfp4_fused_moe(
        hidden,
        topk_weights,
        ids,
        wt.w13_weight,
        wt.w2_weight,
        w13_mx_scale=wt.w13_mx_scale,
        w2_mx_scale=wt.w2_mx_scale,
        expert_start=0,
        global_num_experts=ROUTED,
        do_finalize=True,
        x_quantized=None,
        **SWIGLU,
    )
    q, q_scale = _quantize_mxfp4_activation(hidden)
    inter = torch.empty(rows * TOPK, width // 2, dtype=torch.uint8, device="cuda")
    inter_scale = empty_swizzled_cdna4_mxfp4_scale(
        rows * TOPK, width // 32, device="cuda"
    )
    invoke_stage1_mxfp4_mfma_decode_gluon(
        q,
        q_scale,
        wt.w13,
        wt.w13_scale,
        ids,
        inter,
        TOPK,
        0,
        inter_scale,
        prefetch_tiles=experts.regular_config(rows, width)["PREFETCH"],
        BLOCK_N=64,
        **SWIGLU,
    )
    return (
        torch.add(routed, shared),
        q,
        _logical_scales(q_scale, rows, HIDDEN // 32),
        inter,
        _logical_scales(inter_scale, rows * TOPK, width // 32),
    )


def _launch(
    plan,
    scratch,
    step,
    wt,
    hidden,
    ids,
    topk_weights,
    shared,
    rank=0,
    world=1,
    bases=None,
    width=INTER,
):
    rows = hidden.shape[0]
    dev = dict(device="cuda")
    reduced = None
    if world > 1:
        reduced = torch.full((rows, HIDDEN), float("nan"), dtype=torch.bfloat16, **dev)
    q = torch.full((rows, HIDDEN // 2), 0x77, dtype=torch.uint8, **dev)
    q_scale = empty_swizzled_cdna4_mxfp4_scale(rows, HIDDEN // 32, **dev).fill_(0xFF)
    inter = torch.full((rows * TOPK, width // 2), 0x77, dtype=torch.uint8, **dev)
    inter_scale = empty_swizzled_cdna4_mxfp4_scale(rows * TOPK, width // 32, **dev)
    inter_scale.fill_(0xFF)
    out = torch.full((rows, HIDDEN), float("nan"), dtype=torch.bfloat16, **dev)
    table = experts.stride_table(
        q_scale, wt.w13, wt.w13_scale, inter_scale, wt.w2, wt.w2_scale
    )
    operands = (
        *(hidden, q, q_scale, wt.w13, wt.w13_scale, ids, topk_weights),
        *(inter, inter_scale, wt.w2, wt.w2_scale, shared, out),
    )
    k2.experts_kernel[(plan.grid,)](
        scratch,
        torch.full((1,), step, dtype=torch.int32, **dev),
        operands,
        torch.tensor(table, dtype=torch.int32, **dev),
        bases,
        reduced,
        None,
        PLAN=plan.key,
        **k2.experts_constants(rows, width, rank=rank, world=world),
        num_warps=experts.NUM_WARPS,
        **extern_compile_options(),
    )
    torch.cuda.synchronize()
    got = (
        out,
        q,
        _logical_scales(q_scale, rows, HIDDEN // 32),
        inter,
        _logical_scales(inter_scale, rows * TOPK, width // 32),
    )
    return got + (reduced,) if world > 1 else got


def _check(wt, rows, pattern, seed, plan=None, scratch=None, width=INTER):
    if plan is None:
        plan = k2.experts_plan(rows, width)
        scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    g = torch.Generator().manual_seed(seed)
    hidden = torch.randn(rows, HIDDEN, generator=g).bfloat16().cuda()
    shared = torch.randn(rows, HIDDEN, generator=g).bfloat16().cuda()
    ids, topk_weights = _routes(rows, pattern, seed)
    ref = _regular(wt, hidden, ids, topk_weights, shared, width)
    names = ("out", "codes", "scales", "intermediate", "intermediate scales")
    for step in range(1, 3):  # the same scratch serves every launch (new tag)
        got = _launch(
            plan,
            scratch,
            seed * 8 + step,
            wt,
            hidden,
            ids,
            topk_weights,
            shared,
            width=width,
        )
        for name, a, b in zip(names, got, ref):
            assert torch.equal(a, b), (step, name, (a != b).sum().item())


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("rows", ROWS)
def test_experts_equal_regular_decode(weights, rows, pattern):
    if pattern == "disjoint" and rows * TOPK > ROUTED:
        pytest.skip("more routes than experts")
    _check(weights, rows, pattern, 700 + rows + 50 * PATTERNS.index(pattern))


def test_experts_alternating_rows_share_scratch(weights):
    """6- and 32-row launches (16- and 32-column down tiles) alternate on
    one scratch."""
    plans = {r: k2.experts_plan(r, INTER) for r in (6, 32)}
    pairs = max(p.scratch_pairs for p in plans.values())
    scratch = torch.zeros(pairs, dtype=torch.int64, device="cuda")
    for i in range(4):
        rows = 6 if i % 2 == 0 else 32
        _check(weights, rows, "random", 9700 + i, plans[rows], scratch)


def test_experts_refuse_rows_past_the_direct_family():
    with pytest.raises(ValueError):
        k2.experts_plan(48, INTER)
    for rows in (24, 48):  # TP2: the regular direct decode stops at 12 rows
        with pytest.raises(ValueError):
            k2.experts_plan(rows, TP2_INTER)


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("rows", TP2_ROWS)
def test_experts_equal_regular_decode_tp2(weights_tp2, rows, pattern):
    if pattern == "disjoint" and rows * TOPK > ROUTED:
        pytest.skip("more routes than experts")
    seed = 800 + rows + 50 * PATTERNS.index(pattern)
    _check(weights_tp2, rows, pattern, seed, width=TP2_INTER)


def _reduce_worker(rank: int, rendezvous: str, rows: int, world: int = WORLD) -> None:
    """One rank of a ``world``-rank MoE TP group at that TP's shard."""
    width = inter(world)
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
        init_method=rendezvous,
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=900),
    )
    try:
        dev = torch.device(f"cuda:{rank}")
        assert wo.attn_reduce_two_shot(rows, world) == _use_two_stage_producer_direct(
            world, rows * HIDDEN, torch.bfloat16
        )
        heap = 256 << 20
        state = create_iris_state(
            dist.group.WORLD, rank, 0, rows * HIDDEN, torch.bfloat16, heap, dev
        )
        ctx = get_or_create_context(heap_size=heap)
        plan = k2.experts_plan(rows, width, world)
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        wt = _weights(4100 + 17 * rank, width)  # each rank its own expert shard
        # MoE TP: rows and routes replicated, the shared partial per rank.
        g = torch.Generator().manual_seed(500 + rows)
        hidden = torch.randn(rows, HIDDEN, generator=g).bfloat16().cuda()
        ids, topk_weights = _routes(rows, "random", 600 + rows)
        shared = (
            torch.randn(rows, HIDDEN, generator=torch.Generator().manual_seed(rank))
            .bfloat16()
            .cuda()
        )
        ref = _regular(wt, hidden, ids, topk_weights, shared, width)
        (target,) = iris_acquire_outputs(state, ((rows, HIDDEN),))
        target.copy_(ref[0])
        (expected,) = iris_all_reduce_symmetric(state, (target,))
        expected = expected.clone()
        torch.cuda.synchronize()
        dist.barrier()
        for step in range(1, 4):  # the same scratch serves every launch
            dist.barrier()
            got = _launch(
                plan,
                scratch,
                64 * rows + step,
                wt,
                hidden,
                ids,
                topk_weights,
                shared,
                rank,
                world,
                state.peers.bases,
                width,
            )
            assert torch.equal(got[0], ref[0]), (rank, step, "MoE partial")
            assert torch.equal(got[5], expected), (
                rank,
                step,
                (got[5] != expected).sum().item(),
            )
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("rows", ROWS)
def test_experts_all_reduce_equals_iris(rows):
    """One-shot order (rank's own partial first) below 16 rows, two-shot
    (rank order, gl.sum) from 16 rows."""
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"{WORLD} GPUs are required")
    rendezvous = _rendezvous()
    mp.spawn(_reduce_worker, args=(rendezvous, rows), nprocs=WORLD, join=True)


@pytest.mark.parametrize("rows", TP2_ROWS)
def test_experts_all_reduce_equals_iris_tp2(rows):
    """2 ranks at TP2's shard: the one-shot order (Iris takes no two-shot at
    2 ranks)."""
    if torch.cuda.device_count() < 2:
        pytest.skip("2 GPUs are required")
    rendezvous = _rendezvous()
    mp.spawn(_reduce_worker, args=(rendezvous, rows, 2), nprocs=2, join=True)
