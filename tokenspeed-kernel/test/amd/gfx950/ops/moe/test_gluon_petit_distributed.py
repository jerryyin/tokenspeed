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

"""Four- and eight-rank numerical checks for the registered Petit

Run with torchrun --standalone --nproc_per_node=<4 or 8> -m pytest
--import-mode=importlib <path-to-this-file>. Optional PETIT_OUTPUT_DIR saves outputs for an exact
before/after comparison. Local fixtures are independent of benchmark timing
scope. Normal single-process pytest skips the GPU test.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import tokenspeed_kernel
import torch
import torch.distributed as dist
from tokenspeed_kernel._triton import triton
from tokenspeed_kernel.ops.moe import gluon as petit
from tokenspeed_kernel.ops.moe import moe_apply as kernel_moe_apply
from tokenspeed_kernel.ops.moe import moe_plan as kernel_moe_plan
from tokenspeed_kernel.ops.moe import moe_process_weights as kernel_moe_process_weights
from tokenspeed_kernel.ops.moe import petit_output_rows
from tokenspeed_kernel.ops.moe.gluon import gluon_petit_capacity
from tokenspeed_kernel.ops.tuning import kernel_warmup
from utils import is_cdna4


@dataclass(frozen=True)
class _BenchmarkProfile:
    name: str
    experts: int
    top_k: int
    hidden: int
    logical_intermediate: int
    compute_intermediate: int
    activation: str
    has_bias: bool
    clamp: float | None = None
    world_sizes: tuple[int, ...] = (8,)


_PROFILES = {
    "gpt_oss_120b": _BenchmarkProfile(
        name="gpt_oss_120b",
        experts=128,
        top_k=4,
        hidden=2880,
        logical_intermediate=2880,
        compute_intermediate=3072,
        activation="swiglu",
        has_bias=True,
    ),
    "dsv4": _BenchmarkProfile(
        name="dsv4",
        experts=384,
        top_k=6,
        hidden=7168,
        logical_intermediate=3072,
        compute_intermediate=3072,
        activation="swiglu",
        has_bias=False,
    ),
    "kimi_k3": _BenchmarkProfile(
        name="kimi_k3",
        experts=896,
        top_k=16,
        hidden=3584,
        logical_intermediate=3072,
        compute_intermediate=3072,
        activation="situ",
        has_bias=False,
    ),
    "muse_spark": _BenchmarkProfile(
        name="muse_spark",
        experts=256,
        top_k=8,
        hidden=4096,
        logical_intermediate=4096,
        compute_intermediate=4096,
        activation="silu",
        has_bias=False,
    ),
    **{
        name: _BenchmarkProfile(
            name=name,
            experts=experts,
            top_k=top_k,
            hidden=5120,
            logical_intermediate=2304,
            compute_intermediate=2560,
            activation="swiglu",
            has_bias=False,
            clamp=10.0,
            world_sizes=(4, 8),
        )
        for name, experts, top_k in (
            ("dsv41_flash", 384, 6),
            ("dsv41_flash_dspark", 128, 3),
        )
    },
    # DeepSeek V4.1 Flash's 384 experts with 32 redundant slots: 416 slots,
    # 52 a rank, registered at EP8 only. Here the slots are the kernel's
    # experts; the rebalance test routes 384 logical experts onto them.
    "dsv41_flash_r32": _BenchmarkProfile(
        name="dsv41_flash_r32",
        experts=416,
        top_k=6,
        hidden=5120,
        logical_intermediate=2304,
        compute_intermediate=2560,
        activation="swiglu",
        has_bias=False,
        clamp=10.0,
        world_sizes=(8,),
    ),
}


def _parameter(shape: tuple[int, ...], device: torch.device) -> torch.nn.Parameter:
    return torch.nn.Parameter(
        torch.zeros(shape, dtype=torch.uint8, device=device),
        requires_grad=False,
    )


class _TestMoeLayer(torch.nn.Module):
    def __init__(
        self, profile: _BenchmarkProfile, ep_size: int, device: torch.device
    ) -> None:
        super().__init__()
        local_experts = profile.experts // ep_size
        self.num_experts = profile.experts
        self.top_k = profile.top_k
        self.hidden_size = profile.hidden
        self.intermediate_size = profile.logical_intermediate
        self.num_local_experts = local_experts
        self.ep_size = ep_size
        self.tp_size = 1
        self.activation = profile.activation
        self.activation_situ_beta = 4.0 if profile.activation == "situ" else None
        self.activation_situ_linear_beta = (
            25.0 if profile.activation == "situ" else None
        )
        self.swiglu_beta = 1.0 if profile.has_bias else None
        if profile.has_bias:
            self.swiglu_arg = argparse.Namespace(alpha=1.702, limit=7.0)
        elif profile.clamp is not None:
            self.swiglu_arg = argparse.Namespace(alpha=None, limit=profile.clamp)
        else:
            self.swiglu_arg = None
        self.w13_input_layout = "interleaved" if profile.has_bias else "concatenated"
        self.register_parameter(
            "w13_weight",
            _parameter(
                (
                    local_experts,
                    2 * profile.logical_intermediate,
                    profile.hidden // 2,
                ),
                device,
            ),
        )
        self.register_parameter(
            "w13_weight_scale",
            _parameter(
                (
                    local_experts,
                    2 * profile.logical_intermediate,
                    profile.hidden // 32,
                ),
                device,
            ),
        )
        self.register_parameter(
            "w2_weight",
            _parameter(
                (
                    local_experts,
                    profile.hidden,
                    profile.logical_intermediate // 2,
                ),
                device,
            ),
        )
        self.register_parameter(
            "w2_weight_scale",
            _parameter(
                (
                    local_experts,
                    profile.hidden,
                    profile.logical_intermediate // 32,
                ),
                device,
            ),
        )
        if profile.has_bias:
            self.register_parameter(
                "w13_weight_bias",
                torch.nn.Parameter(
                    torch.zeros(
                        (local_experts, 2 * profile.logical_intermediate),
                        dtype=torch.bfloat16,
                        device=device,
                    ),
                    requires_grad=False,
                ),
            )
            self.register_parameter(
                "w2_weight_bias",
                torch.nn.Parameter(
                    torch.zeros(
                        (local_experts, profile.hidden),
                        dtype=torch.bfloat16,
                        device=device,
                    ),
                    requires_grad=False,
                ),
            )
        else:
            self.register_parameter("w13_weight_bias", None)
            self.register_parameter("w2_weight_bias", None)


def _capacity(profile: _BenchmarkProfile, ep_size: int) -> int:
    """The per-rank token capacity a server sizes this profile's workspace to."""
    # Exercise the forced protocols at their supported heap size.
    if profile.name == "dsv41_flash_r32" and (
        _petit_launch_module().kShareInputForced
        or _petit_launch_module().kReadyTilesForced
        or _petit_launch_module().kFusedPromptForced
    ):
        return 32768
    return gluon_petit_capacity(
        profile.experts,
        profile.top_k,
        profile.hidden,
        profile.logical_intermediate,
        ep_size,
    ).max_tokens_per_rank


def _make_plan(profile: _BenchmarkProfile, ep_size: int, *, capacity=None) -> dict:
    return kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation=profile.activation,
        requires_deferred_finalize=False,
        routing_mode="precomputed_topk",
        a2a_backend="gluon_petit",
        ep_size=ep_size,
        ispp=profile.logical_intermediate,
        fp8_scale_block_shape=None,
        internal_activation_dtype="mxfp4",
        with_bias=profile.has_bias,
        process_group=None,
        hidden=profile.hidden,
        swiglu_form=(
            "generalized"
            if profile.has_bias
            else "standard" if profile.activation == "swiglu" else None
        ),
        activation_clamped=profile.has_bias or profile.clamp is not None,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
        deepep_mode=None,
        deepep_low_latency_max_num_tokens_per_gpu=None,
        persistent_max_num_tokens_per_gpu=(
            _capacity(profile, ep_size) if capacity is None else capacity
        ),
        solution="gluon",
    )


def _routing(
    tokens: int,
    rank: int,
    profile: _BenchmarkProfile,
    world_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    token = torch.arange(tokens, dtype=torch.int32, device=device)[:, None]
    route = torch.arange(profile.top_k, dtype=torch.int32, device=device)[None, :]
    local_experts = profile.experts // world_size
    destination = (rank + token + token // 16 + route) % world_size
    local = (token * profile.top_k + route) % local_experts
    ids = (destination * local_experts + local).to(torch.int32).contiguous()
    raw_weights = 1.0 + ((token + 2 * route) % 7).to(torch.float32)
    weights = (raw_weights / raw_weights.sum(dim=1, keepdim=True)).contiguous()
    return ids, weights


def _quantized_reference(
    value: torch.Tensor, *, input_quantization: bool
) -> torch.Tensor:
    """Reference input/intermediate scales and nearest-even E2M1 values."""
    shape = value.shape
    blocks = value.float().reshape(-1, 32)
    maximum = blocks.abs().amax(dim=1)
    if input_quantization:
        bits = (maximum * (1.0 / 6.0)).contiguous().view(torch.int32)
        exponent = (bits >> 23) + ((bits & 0x7FFFFF) != 0).int()
    else:
        bits = maximum.contiguous().view(torch.int32)
        exponent = (((bits + 0x00400000) & 0x7F800000) >> 23).clamp(min=2) - 2
    scale = (exponent << 23).view(torch.float32)[:, None]
    # A zero scale denotes an all-zero block; avoid division by zero in the oracle.
    scale = torch.where(scale == 0, 1.0, scale)
    normalized = blocks.abs() / scale
    # Tie priority is even E2M1 code, matching the hardware RNE conversion.
    levels = torch.tensor([0.0, 1.0, 2.0, 4.0, 0.5, 1.5, 3.0, 6.0], device=value.device)
    closest = (normalized[..., None] - levels).abs().argmin(dim=-1)
    return (levels[closest] * blocks.sign() * scale).reshape(shape)


def _weights(layer, profile, rank: int, world_size: int, slot_experts=None) -> None:
    """Sparse nonzero weights give an independent, inexpensive exact matmul oracle.

    ``slot_experts`` (a placement: the logical expert each of the
    ``profile.experts`` slots holds, rank-major) fills local slot ``s`` of
    ``rank`` with expert ``slot_experts[rank * local_experts + s]``; without it
    the slot holds the expert of its own index (the trivial placement).
    """
    device = layer.w13_weight.device
    inter = profile.logical_intermediate
    hidden = profile.hidden
    rows = torch.arange(2 * inter, device=device)
    gate = rows % 2 == 0 if profile.has_bias else rows < inter
    channel = rows // 2 if profile.has_bias else rows % inter
    cols = (channel * 7 + torch.where(gate, 0, 3)) % hidden
    for local in range(profile.experts // world_size):
        expert = rank * (profile.experts // world_size) + local
        if slot_experts is not None:
            expert = int(slot_experts[expert])
        codes = torch.where(gate, 2 + expert % 3, 2 + (expert + 1) % 3).to(torch.uint8)
        layer.w13_weight[local, rows, cols // 2] = (codes << ((cols % 2) * 4)).to(
            torch.uint8
        )
        out_rows = torch.arange(hidden, device=device)
        out_cols = (out_rows * 11 + expert) % inter
        layer.w2_weight[local, out_rows, out_cols // 2] = (
            (2 + expert % 3) << ((out_cols % 2) * 4)
        ).to(torch.uint8)
        if profile.has_bias:
            layer.w13_weight_bias[local].copy_(
                torch.where(gate, 0.03125 * (expert % 3 + 1), -0.03125)
            )
            layer.w2_weight_bias[local].fill_(0.015625 * (expert % 5 - 2))
    layer.w13_weight_scale.data.fill_(123)
    layer.w2_weight_scale.data.fill_(123)


def _route_reference(x, ids, profile, *, quantize=_quantized_reference):
    """Each selected expert's BF16 output, ``[tokens, top_k, hidden]`` in FP32."""
    xq = quantize(x, input_quantization=True)
    inter = profile.logical_intermediate
    channel = torch.arange(inter, device=x.device)
    output_cols = torch.arange(profile.hidden, device=x.device)
    routes = torch.zeros(
        (*ids.shape, profile.hidden), dtype=torch.float32, device=x.device
    )
    # The sparse weights above select one input per matrix row. Both matrix
    # products are therefore exact FP32 multiplies, with no reduction ambiguity.
    levels = (1.0, 1.5, 2.0)
    for expert in range(profile.experts):
        token, slot = torch.where(ids == expert)
        if token.numel() == 0:
            continue
        gate = xq[token[:, None], (channel * 7) % profile.hidden] * (
            levels[expert % 3] / 16
        )
        up = xq[token[:, None], (channel * 7 + 3) % profile.hidden] * (
            levels[(expert + 1) % 3] / 16
        )
        if profile.has_bias:
            gate += 0.03125 * (expert % 3 + 1)
            up -= 0.03125
            gate = gate.clamp(max=7)
            hidden = gate * torch.sigmoid(1.702 * gate) * (up.clamp(-7, 7) + 1)
        elif profile.clamp is not None:
            hidden = torch.nn.functional.silu(gate.clamp(max=profile.clamp)) * (
                up.clamp(-profile.clamp, profile.clamp)
            )
        elif profile.activation == "situ":
            hidden = (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (
                25.0 * torch.tanh(up / 25.0)
            )
        else:
            hidden = gate * torch.sigmoid(gate) * up
        hidden = quantize(hidden, input_quantization=False)
        result = hidden[:, (output_cols * 11 + expert) % inter] * (
            levels[expert % 3] / 16
        )
        if profile.has_bias:
            result += 0.015625 * (expert % 5 - 2)
        routes[token, slot] = result
    return routes


def _reference(x, ids, weights, profile):
    routes = _route_reference(x, ids, profile)
    # The kernel rounds each weighted route to BF16 before FP32 combine.
    routed = (routes * weights[..., None]).to(torch.bfloat16).float()
    return routed.sum(dim=1).to(torch.bfloat16)


_WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))


def _check_eager_and_refreshed_graph(
    refresh, run, x, ids, weights, profile, name, rank
):
    """Check an eager call, then a captured graph replayed after refresh steps 0-2.

    Every replay must match the reference, and the eager call (step 0) or a new
    eager call (later steps) bit for bit. With PETIT_OUTPUT_DIR set, each replay's
    output is saved as ``<name>-<step>-rank<rank>.pt``.
    """
    output_dir = os.environ.get("PETIT_OUTPUT_DIR")
    eager = run().clone()
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    for step in (0, 1, 2):
        refresh(step)
        graph.replay()
        actual = captured.clone()
        expected = _reference(x, ids, weights, profile)
        # Sparse inputs keep the quantization-aware reference tight; BF16
        # route rounding permits one final BF16 rounding difference.
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=8e-3)
        torch.testing.assert_close(
            actual, eager if step == 0 else run(), atol=0, rtol=0
        )
        assert torch.isfinite(actual).all()
        if output_dir:
            directory = Path(output_dir)
            directory.mkdir(parents=True, exist_ok=True)
            torch.save(actual.cpu(), directory / f"{name}-{step}-rank{rank}.pt")
        dist.barrier()


def _rank_device():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    rank = dist.get_rank()
    device = torch.device("cuda", local_rank)
    return rank, device


def _check_all_ranks(device, check):
    """Report a local assertion to peers before any rank advances."""
    error = None
    try:
        check()
    except AssertionError as exc:
        error = exc
    flag = torch.tensor([int(error is not None)], device=device)
    dist.all_reduce(flag)
    if error is not None:
        raise error
    assert int(flag.item()) == 0, f"{int(flag.item())} other rank(s) failed"


_reference_decode_only = pytest.mark.skipif(
    _WORLD_SIZE != 8
    or not is_cdna4()
    or os.environ.get("TOKENSPEED_DSV41_REFERENCE_DECODE") != "1",
    reason="reference decode EXPERIMENT requires eight gfx950 GPUs and opt-in",
)


@_reference_decode_only
@torch.no_grad()
def test_distributed_reference_decode_large_projection():
    """EXPERIMENT: the first graph probe runs wo_a in BF16, then wo_b."""
    from amd_kernels import warm_up
    from amd_kernels.gemm.mxfp8_grouped_g8_n1024_k4096 import reference as grouped_ref
    from amd_kernels.gemm.mxfp8_n5120_k8192 import reference as down_ref
    from tokenspeed_kernel.ops.moe import amd_reference_decode as ref

    rank, device = _rank_device()
    gen = torch.Generator(device=device).manual_seed(769 + rank)
    rows = 160 * (5 + 1)

    # Small integer codes and power-of-two scales keep the grouped FP32
    # sum exact, so its rounding cannot move wo_b across a quantization tie.
    def codes(*shape):
        return torch.randint(
            -4, 5, shape, device=device, generator=gen, dtype=torch.float32
        ).to(torch.float8_e4m3fn)

    def scales(*shape):
        return torch.randint(
            121, 125, shape, device=device, generator=gen, dtype=torch.uint8
        )

    x, xs = codes(rows, 8, 4096), scales(rows, 1024)
    w, ws = codes(8192, 4096), scales(8, 32, 128)
    b, bs = down_ref.quantize_mxfp8(
        torch.randn(5120, 8192, device=device, generator=gen) * 0.02
    )
    grouped = ref.grouped_weight(w, ws)
    down = ref.dense_weight(
        SimpleNamespace(
            weight=b,
            weight_scale_inv=bs,
            quant_method=SimpleNamespace(decode_weight=None),
        )
    )
    # Run first in a fresh torchrun, before the six-row boundary case.
    name = "gemm/mxfp8_grouped_g8_n1024_k4096"
    entries = {(name, ()), (name + "/mxfp8", ()), ("gemm/mxfp8_n5120_k8192", ())}
    assert entries.isdisjoint(warm_up.warmed())
    ref.warmup_output(grouped, down)
    assert entries <= warm_up.warmed()

    def run():
        return ref.project_output(x, xs, grouped, down)

    def check(actual, eager):
        assert isinstance(actual, torch.Tensor) and actual.dtype == torch.bfloat16
        assert actual.shape == (rows, 5120) and torch.isfinite(actual).all()
        assert torch.equal(actual, eager)
        projected = grouped_ref.grouped_gemm_reference(x.flatten(1), xs, w, ws)
        expected = down_ref.mxfp8_linear_reference(projected, b, bs)
        metrics = down_ref.compare(actual, expected)
        assert metrics["cos"] >= down_ref.COS_MIN, metrics
        assert metrics["rel_l2"] <= down_ref.REL_L2_MAX, metrics

    first = run()
    _check_all_ranks(device, lambda: check(first, run()))
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    graph.replay()
    _check_all_ranks(device, lambda: check(captured, first))
    x.copy_(codes(*x.shape))
    xs.copy_(scales(*xs.shape))
    graph.replay()
    _check_all_ranks(device, lambda: check(captured, run()))


@_reference_decode_only
@pytest.mark.parametrize(
    "profile_name,buckets",
    [
        ("dsv41_flash", (6, 192, 432, 498, 960)),
        ("dsv41_flash_dspark", (5, 160, 360, 415, 800)),
    ],
)
@torch.no_grad()
def test_distributed_reference_decode_ep8(profile_name, buckets):
    """EXPERIMENT: sparse checkpoint oracle, idle peer and refreshed graph."""
    from amd_kernels.moe import prepare_router_topk
    from amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8.reference import (
        dequant_mxfp8,
        quantize_mxfp8,
    )
    from tokenspeed_kernel.ops.moe import amd_reference_decode as ref

    def quantize(value, *, input_quantization):
        return dequant_mxfp8(*quantize_mxfp8(value))

    rank, device = _rank_device()
    profile = _PROFILES[profile_name]
    group = dist.new_group(backend="gloo")
    layer = _TestMoeLayer(profile, 8, device)
    _weights(layer, profile, rank, 8)
    ep, packed = ref.prepare_ep(ref.pack_slots(layer), profile.top_k, rank, group, None)
    gate = torch.eye(profile.experts, profile.hidden, device=device).bfloat16()
    bias = torch.arange(profile.experts, device=device, dtype=torch.float32) * 1e-5
    router = prepare_router_topk(gate, bias, profile.top_k)
    gen = torch.Generator(device=device).manual_seed(1234 + rank)

    for maximum in buckets:
        n = 0 if rank == 0 and maximum == buckets[0] else maximum
        x = torch.randn(
            n, profile.hidden, dtype=torch.bfloat16, device=device, generator=gen
        )
        pad = torch.zeros(n, dtype=torch.bool, device=device)
        ids = torch.empty((0, profile.top_k), device=device, dtype=torch.int32)
        weights = torch.empty_like(ids, dtype=torch.float32)

        def run():
            if not n:
                return (
                    ep(x, None, packed, weights, ids, rows_hint=maximum),
                    weights,
                    ids,
                )
            scores, indices = router(x, 1.5, is_padding=pad)
            out = ep(*quantize_mxfp8(x), packed, scores, indices, rows_hint=maximum)
            return out, scores, indices

        run()
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run()
        for live in (n, max(n - profile.top_k, 0)):
            x.neg_()
            pad[live:] = True
            graph.replay()
            actual, scores, indices = (t.clone() for t in captured)
            eager, eager_scores, eager_indices = run()

            def check():
                assert torch.equal(actual[:live], eager[:live])
                assert torch.equal(scores, eager_scores)
                assert torch.equal(indices, eager_indices)
                assert (indices[live:] == -1).all() and (scores[live:] == 0).all()
                assert torch.isfinite(actual[:live]).all()
                if not live:
                    return
                # Use the actual selected routes, avoiding any tie-breaking assumption.
                score = torch.nn.functional.softplus(
                    x[:live, : profile.experts].float()
                ).sqrt()
                picked = (score + bias).gather(1, indices[:live].long())
                torch.testing.assert_close(
                    picked,
                    (score + bias).topk(profile.top_k).values,
                    atol=2e-6,
                    rtol=2e-6,
                )
                selected = score.gather(1, indices[:live].long())
                expected = selected * (1.5 / selected.sum(1, keepdim=True))
                torch.testing.assert_close(
                    scores[:live], expected, atol=1e-5, rtol=1e-5
                )
                routes = _route_reference(
                    x[:live], indices[:live], profile, quantize=quantize
                )
                slots = (routes * scores[:live, :, None]).bfloat16()
                oracle = slots.float().sum(1).bfloat16()
                cos = torch.nn.functional.cosine_similarity(
                    actual[:live].float(), oracle.float()
                )
                assert cos.min() >= 0.9999, cos.min()

            _check_all_ranks(device, check)
    dist.destroy_process_group(group)


def _listed_slots(slots, lengths):
    """Build the oracle's lists by indexing each rectangular row directly."""
    cols = torch.arange(slots.shape[1], device=slots.device)
    valid = (cols < lengths[:, None]) & (slots >= 0)
    ends = valid.sum(1).cumsum(0)
    return torch.cat((ends.new_zeros(1), ends)), slots[valid]


def _decode_attention_matrix(test):
    test = pytest.mark.parametrize(
        "early", [False, True], ids=["pending", "published"]
    )(test)
    test = pytest.mark.parametrize(
        "combined", [False, True], ids=["window", "combined"]
    )(test)
    return pytest.mark.parametrize("rows", [6, 128, 129, 528, 768, 786])(test)


@_reference_decode_only
@_decode_attention_matrix
@torch.no_grad()
def test_distributed_reference_decode_agreement(rows, combined, early, capsys):
    """EXPERIMENT: check the replacement independently of sparse conformance."""
    with capsys.disabled():
        _check_decode_attention(rows, combined, early, mode="agreement")


@_reference_decode_only
@_decode_attention_matrix
@torch.no_grad()
def test_distributed_reference_decode_rectangular(rows, combined, early):
    """EXPERIMENT: compare both decoder primitives to the same selected keys."""
    _check_decode_attention(rows, combined, early, mode="conformance")


@_reference_decode_only
@pytest.mark.parametrize("rows", [528, 768])
@pytest.mark.parametrize("early", [False, True], ids=["pending", "published"])
@torch.no_grad()
def test_distributed_reference_decode_sparse_only(rows, early, capsys):
    """EXPERIMENT: isolate the window comparator without rectangular attention."""
    # Preserve each rank's diagnostics even if torchrun stops a peer during
    # pytest's failure summary.
    with capsys.disabled():
        _check_decode_attention(rows, False, early, mode="sparse_only")


def _check_decode_attention(rows, combined, early, *, mode):
    from amd_kernels.attention.sparse_mla_decode_fp8kv_h64_d512_rot64.reference import (
        COS_MIN,
        attention_reference,
        dequant,
        epilogue_reference,
        inverse_rope,
    )
    from tokenspeed_kernel.ops.attention import dsv41
    from tokenspeed_kernel.ops.moe import amd_reference_decode as ref

    rank, device = _rank_device()
    sparse_only = mode == "sparse_only"
    gen = torch.Generator(device=device).manual_seed(913 + rank)
    fp8 = torch.float8_e4m3fn

    def rand(*shape):
        return torch.randn(*shape, device=device, generator=gen)

    def segment(width):
        # Pages are separated by a poisoned row. Live prefixes have holes,
        # repeated keys and plausible but excluded keys beyond each length.
        storage = rand(32, 65, 512).to(fp8).view(torch.uint8)
        storage[:, 64] = 127
        slots = torch.randint(
            64, 1024, (rows, width), generator=gen, device=device, dtype=torch.int32
        )
        lengths = torch.arange(rows, device=device, dtype=torch.int32) % width + 1
        lengths[0] = width
        lengths[-2:] = 0
        slots[1:, 1] = -1
        slots[:, 3] = slots[:, 2]
        return storage, slots, lengths

    storage, slots, lengths = segment(128)
    more, other, counts = segment(512) if combined else (None, None, None)
    extra = more[:, :64] if combined else None
    original_extra = more.clone() if combined else None
    if combined:
        # One row reads global keys only. One reads only the new SWA key.
        lengths[2] = 0
        counts[1] = 0
    destinations = torch.arange(rows, device=device) + 1024
    destinations[-2:] = -1
    slots[:, 0] = destinations
    positions = torch.arange(rows, device=device).flip(0) + 17
    positions[-2:] = -1
    # Exact quarter turns vary by position and pair. Both cache writers
    # must agree byte for byte despite their different BF16 rounding points.
    signs = rand(rows + 17, 32).sign()
    rope = torch.cat((torch.zeros_like(signs), signs), 1)
    inverse = torch.cat((torch.zeros_like(signs), -signs), 1)
    pos = positions.clamp_min(0)
    sink = torch.linspace(-3, 3, 64, device=device)
    q = (rand(rows, 64, 512) * 0.5).bfloat16()
    values = rand(rows, 512).bfloat16()
    # Exercise saturating insertion without letting the outlier dominate QK.
    values[0, 0] = 512
    q[0, :, 0] = 0
    rotated = inverse_rope(q, pos, inverse).bfloat16()
    expected = storage.clone()
    dest = destinations[:-2]
    kv = inverse_rope(values[:, None], pos, inverse)[:, 0]
    expected[dest // 64, dest % 64] = kv[:-2].clamp(-448, 448).to(fp8).view(torch.uint8)
    lists = _listed_slots(slots, lengths)
    extras = _listed_slots(other, counts) if combined else (None, None)
    main = storage[:, :64]
    before = storage.clone()
    if early or not sparse_only:
        dsv41.swa_rope_scatter(
            values, positions, rope, main, destinations, "swa_e4m3", None, None, 0.0
        )
        assert torch.equal(storage, expected)
    # Early publication can come with the Q norm (deferred rotation)
    # or with the query projection (already rotated).
    deferred = not early or rank % 2 == 0
    query = q if deferred else rotated.clone()
    rectangular = None
    if not sparse_only:
        args = (
            query,
            main,
            slots,
            lengths,
            extra,
            other,
            counts,
            sink,
            512**-0.5,
            None,
            positions,
            inverse,
            rope if deferred else None,
        )
        rectangular = dsv41.selected_attention_rope_mxfp8(*args)
        if rows <= 128:
            assert rectangular is None
            rectangular = ref.quantize_split_attention(
                dsv41.selected_attention_rope(*args)
            )
        assert rectangular is not None
        assert torch.equal(storage, expected)

    if mode == "agreement":
        # The sparse call reuses the same pages. Verify that it leaves both
        # the candidate's codes and its scales untouched, including padding.
        snapshot = [x.view(torch.uint8).clone() for x in rectangular]
        if combined:
            assert torch.equal(more, original_extra)
    if not early and not sparse_only:
        storage.copy_(before)
    assert torch.equal(storage, expected if early else before)
    sparse = ref.sparse_attention(
        query,
        main,
        slots,
        lengths,
        extra,
        other,
        counts,
        sink,
        512**-0.5,
        positions,
        rope,
        deferred,
        insert=None if early else (values, destinations),
    )
    assert (sparse is None) == (rows > 768)
    assert torch.equal(storage, expected if early or sparse is not None else before)
    if combined:
        assert torch.equal(more, original_extra)

    # Gather only the independently listed keys from the expected pages.
    # Attention and sink use FP64, then BF16 and the inverse rotation.
    exact = attention_reference(
        rotated.to(fp8),
        1.0,
        expected[:, :64].contiguous(),
        *lists,
        extra.contiguous() if combined else None,
        *extras,
        1.0,
        sink,
        512**-0.5,
    )
    want = inverse_rope(exact, pos, rope)

    def compare(name, got, target):
        cosine = torch.nn.functional.cosine_similarity(got[:-2], target[:-2], dim=-1)
        relative = (got - target).norm() / target.norm()
        if mode == "agreement":
            print(
                f"EXPERIMENT agreement rank={rank} rows={rows} combined={combined} "
                f"early={early} deferred={deferred} comparison={name} "
                f"cosine={cosine.min().item()} relative={relative.item()}",
                flush=True,
            )
        assert cosine.min() >= 0.99, cosine.min()
        assert relative <= 0.1, relative
        return relative

    def check():
        for indices, lens, oracle in ((slots, lengths, lists), (other, counts, extras)):
            if indices is not None:
                ptr, packed = ref.ragged_slots(indices, lens)
                assert torch.equal(ptr, oracle[0])
                assert torch.equal(packed[: oracle[1].numel()], oracle[1])
        if mode == "agreement":
            for output, saved in zip(rectangular, snapshot, strict=True):
                assert torch.equal(output.view(torch.uint8), saved)
        for name, result in (("rectangular", rectangular), ("sparse", sparse)):
            if result is None:
                continue
            codes, scales = result
            assert codes.shape == q.shape and codes.dtype == fp8
            assert scales.shape == (rows, 1024) and scales.dtype == torch.uint8
            got = dequant(codes.flatten(1), scales).view_as(want)
            assert torch.isfinite(got).all()
            assert torch.count_nonzero(got[-2:]) == 0
            relative = compare(name, got, want)
            if mode == "agreement":
                if name == "rectangular":
                    candidate = got
                else:
                    compare("direct", candidate, got)
        if sparse is not None and mode != "agreement":
            # The sparse implementation also has a tighter, post-quantization
            # contract, measured over all heads of each nonempty token.
            codes, scales = sparse
            actual = dequant(codes.flatten(1), scales)
            reference = epilogue_reference(exact, pos, rope)
            target = dequant(*reference)
            cosine = torch.nn.functional.cosine_similarity(actual[:-2], target[:-2])
            native_failure = None
            if sparse_only:
                native_failure = diagnose(cosine, actual, target, reference, relative)
            # Full precision and where: a rounded tensor printed "tensor(0.9999) >=
            # 0.9999" for 0.99989195 (r17-rect of run 20261230T144710Z-f9355b889c).
            assert cosine.min() >= COS_MIN, (
                f"sparse post-quantization cosine {cosine.min().item()!r} < {COS_MIN} "
                f"at row {cosine.argmin().item()} of {cosine.numel()} on rank {rank} "
                f"(rows={rows} early={early} deferred={deferred})"
            )
            if native_failure is not None:
                raise native_failure

    def diagnose(cosine, actual, target, reference, relative):
        from amd_kernels.attention import sparse_mla_decode
        from amd_kernels.attention.sparse_mla_decode_fp8kv_h64_d512_rot64.reference import (
            check_close,
        )

        if rank == 0:
            print(
                f"EXPERIMENT test={__file__} adapter={ref.__file__} "
                f"oracle={check_close.__code__.co_filename}",
                flush=True,
            )

        # Independently feed the oracle's Q, pages and lists to the package's
        # BF16 test mode. Re-encode that output to separate attention from packing.
        unit = torch.ones(1, device=device)
        pre = torch.empty_like(exact)
        sparse_mla_decode(
            rotated.to(fp8),
            expected[:, :64],
            lists[0].int(),
            lists[1],
            None,
            None,
            None,
            sink,
            512**-0.5,
            unit,
            unit,
            pos,
            rope,
            None,
            None,
            out_bf16=pre,
        )
        repacked = epilogue_reference(pre, pos, rope)
        codes, scales = sparse
        raw = codes.flatten(1).view(torch.uint8)

        def cos64(x, y):
            return torch.nn.functional.cosine_similarity(
                x[:-2].flatten(1).double(), y[:-2].flatten(1).double()
            )

        post = cos64(actual, target)
        native = cos64(actual, want)
        ideal = cos64(target, want)
        attention = cos64(pre, exact)
        row = cosine.argmin().item()
        head = torch.nn.functional.cosine_similarity(
            actual.view_as(want)[:-2], want[:-2], dim=-1
        )
        print(
            f"EXPERIMENT sparse rank={rank} rows={rows} early={early} deferred={deferred} "
            f"row={row} fp32={cosine[row].item()} fp64={post[row].item()} "
            f"min64={post.min().item()} row64={post.argmin().item()} "
            f"head={head.min().item()} relative={relative.item()} "
            f"native={native.min().item()} native_row={native.argmin().item()} "
            f"ideal={ideal.min().item()} pre={attention.min().item()} "
            f"repack_codes={(raw != repacked[0]).sum().item()} "
            f"repack_scales={(scales != repacked[1]).sum().item()}",
            flush=True,
        )
        for r in (cosine < COS_MIN).nonzero().flatten().tolist():
            a, b = actual[r].double(), target[r].double()
            j = (a - b).abs().argmax().item()
            before_pack = inverse_rope(pre[r : r + 1], pos[r : r + 1], rope).flatten()
            print(
                f"EXPERIMENT mismatch rank={rank} rows={rows} early={early} row={r} "
                f"keys={(lists[0][r+1] - lists[0][r]).item()} "
                f"fp32={cosine[r].item()} fp64={post[r].item()} "
                f"dot={a.dot(b).item()} aa={a.dot(a).item()} bb={b.dot(b).item()} "
                f"head={head[r].min().item()} native={native[r].item()} "
                f"ideal={ideal[r].item()} pre={attention[r].item()} "
                f"codes={(raw[r] != reference[0][r]).sum().item()} "
                f"scales={(scales[r] != reference[1][r]).sum().item()} "
                f"index={j} before_pack={before_pack[j].item()},{want[r].flatten()[j].item()} "
                f"code={raw[r,j].item()},{reference[0][r,j].item()} "
                f"scale={scales[r,j//32].item()},{reference[1][r,j//32].item()} "
                f"decoded={a[j].item()},{b[j].item()}",
                flush=True,
            )
        # Report both failures even when the package compares against a
        # different target. Padding has no defined cosine.
        try:
            check_close(
                raw[:-2], scales[:-2], exact[:-2], pos[:-2], rope, "EXPERIMENT sparse"
            )
        except AssertionError as error:
            print(
                f"EXPERIMENT check_close failed rank={rank} rows={rows} early={early} {error}",
                flush=True,
            )
            return error
        return None

    _check_all_ranks(device, check)


@_reference_decode_only
@torch.no_grad()
def test_distributed_reference_decode_boundaries():
    """EXPERIMENT: check packed cache reads and the delayed shared projection."""
    from amd_kernels.attention.rope_fp8_kv_insert_h64_d512_rot64.reference import (
        rope_fp8_kv_insert_ref,
    )
    from amd_kernels.attention.sparse_mla_decode_fp8kv_h64_d512_rot64.reference import (
        COS_MIN,
        attention_reference,
        dequant,
        epilogue_reference,
    )
    from amd_kernels.gemm.mxfp8_grouped_g8_n1024_k4096 import reference as grouped_ref
    from amd_kernels.gemm.mxfp8_postmix_add_hc4_n5120_k2304.reference import (
        postmix_gemm_reference,
        quantize_mxfp8,
    )
    from amd_kernels.norm.mhc_post_pre_rmsnorm_h5120.reference import (
        mhc_post_pre_rmsnorm_reference,
    )
    from amd_kernels.norm.rmsnorm_dual_mxfp8_q1280_kv512.reference import (
        dequantize_mxfp8,
        rmsnorm_dual_mxfp8_reference,
    )
    from tokenspeed_kernel.ops.moe import amd_reference_decode as ref

    rank, device = _rank_device()
    gen = torch.Generator(device=device).manual_seed(333 + rank)

    def rand(*shape):
        return torch.randn(*shape, device=device, generator=gen)

    q = rand(6, 64, 512).bfloat16()
    main, extra = rand(2, 2, 64, 512).to(torch.float8_e4m3fn).unbind()
    slots = torch.tensor([[3, -1, 67, 8]] * 6, device=device)
    lengths = torch.arange(6, device=device) % 4 + 1
    other = slots.flip(1)
    positions = torch.arange(6, device=device)
    angle = rand(6, 32)
    rope = torch.cat([angle.cos(), angle.sin()], dim=1)
    sink = rand(64)
    q_norm = SimpleNamespace(weight=rand(1280).bfloat16(), variance_epsilon=1e-6)
    kv_norm = SimpleNamespace(weight=rand(512).bfloat16(), variance_epsilon=1e-6)
    latent, kv = rand(6, 1792).bfloat16().split((1280, 512), dim=1)
    qc, qs, values = ref.dual_norm(latent, kv, q_norm, kv_norm)
    ec, es, ev = rmsnorm_dual_mxfp8_reference(
        latent, kv, q_norm.weight, kv_norm.weight, 1e-6
    )

    def check_norms():
        for a, b in (
            (values, ev),
            (dequantize_mxfp8(qc, qs), dequantize_mxfp8(ec, es)),
        ):
            assert (
                torch.nn.functional.cosine_similarity(a.float(), b.float()).min()
                >= 0.9999
            )

    _check_all_ranks(device, check_norms)
    destinations = torch.tensor([3, 8, 67, -1, 65, 66], device=device)
    unit = torch.ones(1, device=device)
    rotated, published = rope_fp8_kv_insert_ref(
        q, values, main, destinations, positions, rope, unit, unit
    )
    codes, scales = ref.sparse_attention(
        q,
        main,
        slots,
        lengths,
        extra,
        other,
        lengths,
        sink,
        512**-0.5,
        positions,
        rope,
        True,
        insert=(values, destinations),
    )
    _check_all_ranks(
        device,
        lambda: torch.testing.assert_close(
            main.view(torch.uint8), published.view(torch.uint8)
        ),
    )
    expected = attention_reference(
        rotated,
        1.0,
        main,
        *_listed_slots(slots, lengths),
        extra,
        *_listed_slots(other, lengths),
        1.0,
        sink,
        512**-0.5,
    )

    def check_attention():
        # Compare at the same rounding boundary, including the MXFP8 epilogue.
        want = epilogue_reference(expected, positions, rope)
        cosine = torch.nn.functional.cosine_similarity(
            dequant(codes.flatten(1), scales), dequant(*want)
        )
        assert cosine.min() >= COS_MIN, cosine.min()

    _check_all_ranks(device, check_attention)
    weight = rand(8192, 4096).to(torch.float8_e4m3fn)
    exponents = torch.randint(
        115, 124, (8, 32, 128), dtype=torch.uint8, device=device, generator=gen
    )
    grouped = ref.grouped_weight(weight, exponents)
    projected = ref.project_output(codes, scales, grouped, None)
    expected_projection = grouped_ref.grouped_gemm_mxfp8_reference(
        codes.flatten(1), scales, weight, exponents
    )

    def check_grouped():
        assert isinstance(projected, tuple)
        metrics = grouped_ref.compare(
            grouped_ref.dequantize_mxfp8(*projected),
            grouped_ref.dequantize_mxfp8(*expected_projection),
        )
        assert metrics["cos"] >= grouped_ref.COS_MIN, metrics
        assert metrics["rel_l2"] <= grouped_ref.QUANT_REL_L2_MAX, metrics

    _check_all_ranks(device, check_grouped)

    weight, weight_scale = quantize_mxfp8(rand(5120, 2304) * 0.02)
    linear = SimpleNamespace(
        weight=weight,
        weight_scale_inv=weight_scale,
        quant_method=SimpleNamespace(decode_weight=None),
    )
    down = ref.dense_weight(linear)
    fn, scale, base = rand(24, 20480) * 0.003, rand(3), rand(24)
    pack = ref.MixWeights.prepare(fn, routed=True)
    norm = SimpleNamespace(weight=rand(5120).bfloat16(), variance_epsilon=1e-6)
    for m in (6, 192):
        residual, routed = rand(m, 4, 5120).bfloat16(), rand(m, 5120).bfloat16()
        activation = quantize_mxfp8(rand(m, 2304))
        pre, post, comb = (
            rand(m, 4).sigmoid(),
            rand(m, 4).sigmoid(),
            rand(m, 4, 4).softmax(-1),
        )
        pending = SimpleNamespace(
            x=ref.DecodePost(down, activation, routed), post=post, comb=comb
        )
        actual = ref.seam(
            residual, pre, pending, pack, scale, base, norm, 1e-6, 1e-6, 20
        )
        updated = postmix_gemm_reference(
            *activation, weight, weight_scale, residual, routed, post, comb
        )
        reference = mhc_post_pre_rmsnorm_reference(
            updated,
            fn,
            scale,
            base,
            1e-6,
            1e-6,
            1e-6,
            2.0,
            20,
            pre,
            None,
            None,
            None,
            norm.weight,
            1e-6,
        )

        def check():
            assert actual is not None
            for got, want in zip(actual[:5], reference, strict=True):
                assert got.shape == want.shape and torch.isfinite(got).all()
                cosine = torch.nn.functional.cosine_similarity(
                    got.float().flatten(1), want.float().flatten(1)
                )
                assert cosine.min() >= 0.9999, cosine.min()
            assert actual[5].shape == (m, 5120) and actual[6].shape == (m, 160)

        _check_all_ranks(device, check)


def _variant_layers(profile, ws, rank, device):
    plan = _make_plan(profile, ws)
    layers = {}
    for kind in ("sparse", "dense"):
        layer = _TestMoeLayer(profile, ws, device)
        _weights(layer, profile, rank, ws)
        if kind == "dense":
            _dense_weights(layer, rank)
        kernel_moe_process_weights(plan, layer)
        layers[kind] = layer
    return plan, layers


@pytest.mark.skipif(
    _WORLD_SIZE not in (4, 8) or not is_cdna4(),
    reason="requires torchrun with four or eight gfx950 GPUs",
)
@pytest.mark.parametrize("profile_name", tuple(_PROFILES))
def test_distributed_petit_reference(profile_name):
    profile = _PROFILES[profile_name]
    if _WORLD_SIZE not in profile.world_sizes:
        sizes = "/".join(map(str, profile.world_sizes))
        pytest.skip(f"{profile_name} is registered for EP{sizes} only")
    expected_root = os.environ.get("PETIT_EXPECTED_RUNTIME_ROOT")
    if expected_root is not None:
        assert (
            Path(tokenspeed_kernel.__file__)
            .resolve()
            .is_relative_to(Path(expected_root).resolve())
        ), "pytest imported a different runtime checkout"
    rank, device = _rank_device()
    ws = _WORLD_SIZE
    layer = _TestMoeLayer(profile, ws, device)
    capacity = _capacity(profile, ws)
    _weights(layer, profile, rank, ws)
    plan = _make_plan(profile, ws)
    kernel_moe_process_weights(plan, layer)
    # Exercise empty source ranks, padding/tile boundaries and capacity, then
    # refresh both hidden states and destinations within the same captured graph.
    # Petit picks its producer geometry per rank from the token count; for the
    # DSpark draft it switches at 12 and 24 tokens. EP4 keeps the empty and
    # single-token ranks and starts one rank at each switch, so one call still
    # mixes all three geometries, as the EP8 counts do.
    for case, counts in (
        ("balanced", [16] * ws),
        ("uneven", {8: [0, 1, 15, 16, 31, 32, 63, 64], 4: [0, 1, 12, 24]}[ws]),
        ("partial_scales", [256] * ws),
        # For both DSv4.1 profiles, 640 tokens take the 4-warp 64-row stage-1 tile
        # (Flash 480-1,007 tokens, DSpark 352-703).
        ("stage1_m64_w4", [640] * ws),
        ("capacity", [capacity] + [1] * (ws - 1)),
        # Refreshed steps route every rank's tokens to one destination, which
        # fills its worst-case receive pool.
        ("full", [capacity] * ws),
    ):
        count = counts[rank]
        x = torch.empty((count, profile.hidden), device=device, dtype=torch.bfloat16)
        ids, weights = _routing(count, rank, profile, ws, device)

        def refresh(step):
            values = torch.arange(x.numel(), device=device).reshape(x.shape)
            # Clamped profiles need inputs large enough to cross the clamp.
            input_scale = (
                4.0
                if profile.activation == "situ" or profile.clamp is not None
                else 1.0 / 32
            )
            x.copy_(
                (((values * 13 + rank * 7 + step * 17) % 127) - 63).float()
                * input_scale
            )
            new_ids, new_weights = _routing(count, rank + step, profile, ws, device)
            if step:
                # Concentrate routes on one destination without duplicate experts.
                new_ids = (new_ids % (profile.experts // ws)) + (step % ws) * (
                    profile.experts // ws
                )
            ids.copy_(new_ids)
            weights.copy_(new_weights)

        def run():
            return kernel_moe_apply(
                plan,
                x,
                layer,
                x.new_empty((count, 0)),
                topk_weights=weights,
                topk_ids=ids,
                num_tokens_global=sum(counts),
                max_num_tokens_per_gpu=max(counts),
                min_num_tokens_per_gpu=min(counts),
                do_finalize=True,
                low_latency=None,
                overlap_fn=None,
                shared_input=None,
                shared_weight=None,
                shared_out=None,
                routing_staged=False,
            )

        refresh(0)
        _check_eager_and_refreshed_graph(
            refresh, run, x, ids, weights, profile, f"{profile_name}-{case}", rank
        )


# A prefill step of 32,768 tokens per GPU: past the old 4 GiB heap's capacity
# at EP4 and EP8 for every profile.
_PREFILL_STEP_TOKENS = 32768


def _one_expert_routing(
    tokens: int, destination: int, profile: _BenchmarkProfile, world_size: int, device
) -> torch.Tensor:
    """Top-k ids sending every token's first route to ``destination``'s first
    local expert, and its other routes to distinct other experts there."""
    local_experts = profile.experts // world_size
    token = torch.arange(tokens, dtype=torch.int64, device=device)[:, None]
    route = torch.arange(1, profile.top_k, dtype=torch.int64, device=device)[None, :]
    others = 1 + (token * (profile.top_k - 1) + route - 1) % (local_experts - 1)
    local = torch.cat((torch.zeros_like(token), others), dim=1)
    return (destination * local_experts + local).to(torch.int32).contiguous()


@pytest.mark.skipif(
    _WORLD_SIZE not in (4, 8) or not is_cdna4(),
    reason="requires torchrun with four or eight gfx950 GPUs",
)
@pytest.mark.parametrize("profile_name", ("dsv41_flash", "dsv41_flash_dspark"))
def test_distributed_petit_takes_a_32k_token_prefill_step(profile_name):
    """Every rank sends a 32,768-token step; refreshed steps send each token's
    first route to one expert, so it receives every rank's tokens: 131,072 rows
    at EP4 and 262,144 at EP8, past the 17-bit receive count Petit once packed.
    The heap then spans more than 2^32 bytes: the higher ranks' receive slots
    start more than 4 GiB past its base.
    """
    profile = _PROFILES[profile_name]
    rank, device = _rank_device()
    ws = _WORLD_SIZE
    assert (
        _capacity(profile, ws) >= _PREFILL_STEP_TOKENS
    ), f"{profile_name} at EP{ws} holds {_capacity(profile, ws)} tokens per rank"
    layer = _TestMoeLayer(profile, ws, device)
    _weights(layer, profile, rank, ws)
    plan = _make_plan(profile, ws)
    kernel_moe_process_weights(plan, layer)
    counts = [_PREFILL_STEP_TOKENS] * ws
    count = counts[rank]
    x = torch.empty((count, profile.hidden), device=device, dtype=torch.bfloat16)
    ids, weights = _routing(count, rank, profile, ws, device)

    def refresh(step):
        values = torch.arange(x.numel(), device=device).reshape(x.shape)
        x.copy_((((values * 13 + rank * 7 + step * 17) % 127) - 63).float() * 4.0)
        new_ids, new_weights = _routing(count, rank + step, profile, ws, device)
        if step:
            new_ids = _one_expert_routing(count, step % ws, profile, ws, device)
        ids.copy_(new_ids)
        weights.copy_(new_weights)

    def run():
        return kernel_moe_apply(
            plan,
            x,
            layer,
            x.new_empty((count, 0)),
            topk_weights=weights,
            topk_ids=ids,
            num_tokens_global=sum(counts),
            max_num_tokens_per_gpu=max(counts),
            do_finalize=True,
            low_latency=None,
            overlap_fn=None,
            shared_input=None,
            shared_weight=None,
            shared_out=None,
            routing_staged=False,
        )

    refresh(0)
    _check_eager_and_refreshed_graph(
        refresh, run, x, ids, weights, profile, f"{profile_name}-prefill_step", rank
    )


_PETIT_KERNELS = frozenset(
    {"MegaMoEStage1", "MegaMoEStage2", "MegaMoECombine", "MegaMoEStage12Combine"}
)


@pytest.mark.skipif(
    _WORLD_SIZE != 4 or not is_cdna4(),
    reason="requires torchrun with four gfx950 GPUs",
)
@pytest.mark.parametrize("profile_name", ("dsv41_flash", "dsv41_flash_dspark"))
def test_distributed_petit_startup_warmup_compiles_every_variant(profile_name):
    """After one Petit call under startup warmup, no serving count compiles.

    The warmup call compiles (without launching) every kernel variant a rank
    can launch at this capacity; afterwards Triton's in-process cache must
    hit for every count, including the 848-row tail of a 50,000-token prompt
    that once compiled for 27-28 s inside a serving step.
    """
    profile = _PROFILES[profile_name]
    rank, device = _rank_device()
    ws = _WORLD_SIZE
    layer = _TestMoeLayer(profile, ws, device)
    _weights(layer, profile, rank, ws)
    capacity = _capacity(profile, ws)
    plan = _make_plan(profile, ws)
    kernel_moe_process_weights(plan, layer)
    state = layer._moe_backend_state
    workspace = petit._get_workspace(device, state.profile)
    # Another test in this process may have compiled this workspace already.
    workspace.variants_compiled = False

    def run(counts, do_finalize):
        count = counts[rank]
        x = torch.zeros((count, profile.hidden), device=device, dtype=torch.bfloat16)
        ids, weights = _routing(count, rank, profile, ws, device)
        out = kernel_moe_apply(
            plan,
            x,
            layer,
            x.new_empty((count, 0)),
            topk_weights=weights,
            routing_staged=False,
            topk_ids=ids,
            num_tokens_global=sum(counts),
            max_num_tokens_per_gpu=max(counts),
            do_finalize=do_finalize,
            low_latency=None,
            overlap_fn=None,
            shared_input=None,
            shared_weight=None,
            shared_out=None,
        )
        torch.cuda.synchronize()
        dist.barrier()
        return out

    run([16] * ws, do_finalize=True)
    assert not workspace.variants_compiled, "compiled outside startup warmup"
    with kernel_warmup(enabled=True):
        run([16] * ws, do_finalize=True)
    assert workspace.variants_compiled
    counts = workspace.config.variant_token_counts(reduce_routes=True)
    route_counts = workspace.config.variant_token_counts(reduce_routes=False)
    expected = {
        "dsv41_flash": (0, 1, 2, 480, 481, 512, 513, 1008, 1009),
        "dsv41_flash_dspark": (0, 1, 2, 12, 16, 24, 32, 352, 353, 704, 705),
    }
    if any(workspace.config.decode_modes(n) for n in counts if n):
        # The decode modes (TOKENSPEED_PETIT_DECODE_MODES=1 here at EP4) name
        # their calls' variants too: the count classes split at their bound
        # and between 0 rows and their rows.
        assert set(expected[profile_name]) <= set(counts)
    else:
        assert counts == expected[profile_name]

    compiled = []
    previous = triton.knobs.runtime.jit_cache_hook

    def cache_hook(**kwargs):
        # Triton calls this on every in-process cache miss, before it compiles
        # or loads a kernel from its disk cache.
        if kwargs["fn"].name in _PETIT_KERNELS:
            compiled.append((kwargs["fn"].name, kwargs["key"]))
        return previous(**kwargs) if previous is not None else None

    triton.knobs.runtime.jit_cache_hook = cache_hook
    try:
        for count in sorted(
            {*counts, *route_counts, 848, 849, 1023, 1024, capacity - 1, capacity}
        ):
            for do_finalize in (True, False):
                run([count] * ws, do_finalize=do_finalize)
        # Uneven ranks, as data-parallel attention produces them.
        run([848, 0, 1, capacity], do_finalize=True)
        run([3, 848, 1009, 0], do_finalize=False)
    finally:
        triton.knobs.runtime.jit_cache_hook = previous
    assert not compiled, f"rank {rank} compiled Petit kernels in serving: {compiled}"


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) != 8 or not is_cdna4(),
    reason="requires torchrun with eight gfx950 GPUs",
)
@pytest.mark.parametrize("profile_name", sorted(_PROFILES))
def test_distributed_petit_deferred_routes(profile_name):
    """Deferred finalize returns every unweighted route to its source rank.

    Because finalized and deferred launches share one workspace, the test
    alternates them in eager execution and CUDA graph replay with changed
    inputs.
    """
    rank, device = _rank_device()
    profile = _PROFILES[profile_name]
    layer = _TestMoeLayer(profile, 8, device)
    _weights(layer, profile, rank, 8)
    plan = _make_plan(profile, 8)
    assert plan["supports_deferred_finalize"]
    kernel_moe_process_weights(plan, layer)
    for counts in (
        [0, 1, 15, 16, 31, 32, 63, 64],
        [128] * 8,
        [_capacity(profile, 8)] + [0] * 7,
    ):
        count = counts[rank]
        x = torch.empty((count, profile.hidden), device=device, dtype=torch.bfloat16)
        ids, weights = _routing(count, rank, profile, 8, device)

        def refresh(step):
            values = torch.arange(x.numel(), device=device).reshape(x.shape)
            input_scale = 4.0 if profile.activation == "situ" else 1.0 / 32
            x.copy_(
                (((values * 13 + rank * 7 + step * 17) % 127) - 63).float()
                * input_scale
            )
            new_ids, new_weights = _routing(count, rank + step, profile, 8, device)
            if step:
                new_ids = (new_ids % (profile.experts // 8)) + (step % 8) * (
                    profile.experts // 8
                )
            ids.copy_(new_ids)
            weights.copy_(new_weights)

        def run(do_finalize):
            return kernel_moe_apply(
                plan,
                x,
                layer,
                x.new_empty((count, 0)),
                topk_weights=weights,
                topk_ids=ids,
                num_tokens_global=sum(counts),
                max_num_tokens_per_gpu=max(counts),
                do_finalize=do_finalize,
                low_latency=None,
                overlap_fn=None,
                shared_input=None,
                shared_weight=None,
                shared_out=None,
                routing_staged=False,
            )

        refresh(0)
        routes, route_weights, route_map = run(False)
        assert routes.shape == (count, profile.top_k, profile.hidden)
        assert route_weights is weights and route_map is None
        eager_routes = routes.clone()
        # A finalized launch reuses the workspace and must restore the weights.
        eager_combined = run(True).clone()
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured_routes, _, _ = run(False)
            captured_combined = run(True)
        for step in (0, 1, 2):
            refresh(step)
            graph.replay()
            # One exact nonzero per weight row: routes match the reference bits.
            expected = _route_reference(x, ids, profile).to(torch.bfloat16)
            torch.testing.assert_close(captured_routes, expected, atol=0, rtol=0)
            torch.testing.assert_close(
                captured_combined,
                _reference(x, ids, weights, profile),
                atol=2e-6,
                rtol=8e-3,
            )
            if step == 0:
                torch.testing.assert_close(
                    captured_routes, eager_routes, atol=0, rtol=0
                )
                torch.testing.assert_close(
                    captured_combined, eager_combined, atol=0, rtol=0
                )
            dist.barrier()


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) != 8 or not is_cdna4(),
    reason="requires torchrun with eight gfx950 GPUs",
)
def test_distributed_petit_routes_follow_back_to_back_launches():
    """Back-to-back small launches never return an earlier launch's routes.

    Peers write each launch's routes into the same workspace rows; the combine
    copies them out with coherent loads, and an ordinary kernel reads every
    copy immediately, with no other traffic in between to evict cached lines.
    """
    rank, device = _rank_device()
    profile = _PROFILES["muse_spark"]
    layer = _TestMoeLayer(profile, 8, device)
    _weights(layer, profile, rank, 8)
    plan = _make_plan(profile, 8)
    kernel_moe_process_weights(plan, layer)
    counts = [1, 2, 3, 4, 1, 2, 3, 4]
    count = counts[rank]
    iterations = 48
    inputs = []
    for step in range(iterations):
        values = torch.arange(count * profile.hidden, device=device).reshape(
            count, profile.hidden
        )
        x = ((((values * 13 + rank * 7 + step * 29) % 127) - 63).float() / 32).to(
            torch.bfloat16
        )
        ids, weights = _routing(count, rank + step, profile, 8, device)
        inputs.append((x, ids, weights))
    x = torch.empty_like(inputs[0][0])
    ids = torch.empty_like(inputs[0][1])
    weights = torch.empty_like(inputs[0][2])
    sums = torch.empty((iterations, count, profile.top_k), device=device)

    def run_all():
        for step, (step_x, step_ids, step_weights) in enumerate(inputs):
            x.copy_(step_x)
            ids.copy_(step_ids)
            weights.copy_(step_weights)
            routes, _, _ = kernel_moe_apply(
                plan,
                x,
                layer,
                x.new_empty((count, 0)),
                topk_weights=weights,
                topk_ids=ids,
                num_tokens_global=sum(counts),
                max_num_tokens_per_gpu=max(counts),
                do_finalize=False,
                low_latency=None,
                overlap_fn=None,
                shared_input=None,
                shared_weight=None,
                shared_out=None,
                routing_staged=False,
            )
            sums[step].copy_(routes.float().sum(-1))

    expected = torch.stack(
        [
            _route_reference(step_x, step_ids, profile)
            .to(torch.bfloat16)
            .float()
            .sum(-1)
            for step_x, step_ids, _ in inputs
        ]
    )
    run_all()
    torch.testing.assert_close(sums, expected, atol=0, rtol=0)
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_all()
    for _ in range(3):
        sums.zero_()
        graph.replay()
        torch.testing.assert_close(sums, expected, atol=0, rtol=0)
        dist.barrier()


def _send_counts(layer, device: torch.device, num_tokens: int) -> torch.Tensor:
    """This rank's per-expert routed-row counts of its last two Petit launches.

    Petit's Stage1 counts the routes each launch sends to every expert in its
    local workspace (``SendCounterOffset(expert) + parity * 4``, one int32 per
    epoch parity), so ``[num_experts, 2]`` holds the last two launches' dispatch
    counts, one per column. They are the dispatch metadata: a row past the
    launch's live count adds to no expert's count.
    """
    state = layer._moe_backend_state
    workspace = petit._get_workspace(device, state.profile)
    info = petit._import_petit_kernel().ops.mega_moe_workspace_info(
        dist.get_rank(), workspace.config._solution_id_for_tokens(num_tokens)
    )
    start = info.input_topk_expert_id_offset + info.max_tokens_per_rank * info.topk * 4
    torch.cuda.synchronize()
    raw = workspace.heap.local_tensor().view(torch.uint8)
    words = raw[start : start + info.num_experts * 8].view(torch.int32)
    return words.view(info.num_experts, 2).clone()


def _expert_counts(ids: torch.Tensor, experts: int) -> torch.Tensor:
    return torch.bincount(ids.reshape(-1).long(), minlength=experts).to(torch.int32)


# Rows per request of a DeepSeek V4.1 decode step with DSpark: the target
# verifies 6 rows a request. The live pair is a request ratio, so the row
# count per request only scales the rows.
_DECODE_ROWS_PER_REQUEST = 6


@pytest.mark.skipif(
    _WORLD_SIZE not in (4, 8) or not is_cdna4(),
    reason="requires torchrun with four or eight gfx950 GPUs",
)
@pytest.mark.parametrize(
    "profile_name", ("dsv41_flash", "dsv41_flash_dspark", "dsv41_flash_r32")
)
def test_distributed_petit_padded_decode_replay_routes_live_rows_only(profile_name):
    """A padded decode-graph replay dispatches its live rows only.

    ForwardStepRunner replays a decode graph at the attention-DP group's
    largest batch and writes each rank's (live, padded) request counts into
    ``gluon_petit_live_requests`` around the replay. Petit's Stage1 then
    dispatches, and its Combine writes, only the first
    ``rows * live // padded`` rows. The filler rows here are identical inputs
    routed to the same six experts on every rank, as a replay's sentinel-slot
    rows are. One captured graph per case is replayed at several live counts
    a rank: the live rows equal the unpadded eager call bit for bit (and the
    reference), the per-expert dispatch counts equal the live rows' alone, and
    the same replay with the pair at (1, 1) (every row routed, the behavior
    before the runner armed Petit's pair) still gives the same live rows while
    its counts include every filler route.
    """
    profile = _PROFILES[profile_name]
    ws = _WORLD_SIZE
    if ws not in profile.world_sizes:
        pytest.skip(f"{profile_name} is not registered for EP{ws}")
    rank, device = _rank_device()
    layer = _TestMoeLayer(profile, ws, device)
    _weights(layer, profile, rank, ws)
    plan = _make_plan(profile, ws)
    kernel_moe_process_weights(plan, layer)
    # The workspace build already created the device's pair, eagerly: one
    # first created inside a capture would hold uninitialized counts.
    pairs = sys.modules["lib.moe.rocm.mega_moe"]._api()._live_rows_pairs
    assert pairs[device].tolist() == [1, 1]
    pair = petit.gluon_petit_live_requests(device)
    assert pair is pairs[device]
    per_request = _DECODE_ROWS_PER_REQUEST
    # Six experts on as many ranks as there are, the same on every rank.
    filler_ids = torch.tensor(
        [
            (route % ws) * (profile.experts // ws) + route
            for route in range(profile.top_k)
        ],
        dtype=torch.int32,
        device=device,
    )

    # Live requests per rank for each replay of one case's graph; the padded
    # count is the group's largest batch, so one rank has no filler.
    served = [78, 97, 60, 91, 85, 97, 70, 64][:ws]
    edge = [1, 160, 0, 159, 2, 160, 1, 80][:ws]
    for case, padded, replays in (
        # r2-trace5: 77.6 live of a DP maximum of 97.0 requests a rank.
        ("served", 97, (served, [97] * ws, [1] * ws)),
        # The largest captured batch with one live request on rank 0.
        ("edge", 160, (edge, [160 - r for r in range(ws)])),
    ):
        rows = padded * per_request
        x = torch.empty((rows, profile.hidden), device=device, dtype=torch.bfloat16)
        ids, weights = _routing(rows, rank, profile, ws, device)
        values = torch.arange(x.numel(), device=device).reshape(x.shape)
        x.copy_((((values * 13 + rank * 7) % 127) - 63).float() * 4.0)
        x0, ids0, weights0 = x.clone(), ids.clone(), weights.clone()

        def run(rows_now, do_finalize):
            out = kernel_moe_apply(
                plan,
                x[:rows_now],
                layer,
                x.new_empty((rows_now, 0)),
                topk_weights=weights[:rows_now],
                topk_ids=ids[:rows_now],
                num_tokens_global=rows * ws,
                max_num_tokens_per_gpu=rows,
                do_finalize=do_finalize,
                low_latency=None,
                overlap_fn=None,
                shared_input=None,
                shared_weight=None,
                shared_out=None,
                routing_staged=False,
            )
            # Without finalize, Petit returns each row's unweighted routes.
            return out if do_finalize else out[0]

        torch.cuda.synchronize()
        dist.barrier()
        # Captured as the runner captures: with the pair at (1, 1). The
        # deferred-finalize call returns routes, [rows, top_k, hidden].
        graphs, captured = {}, {}
        for do_finalize in (True, False):
            graphs[do_finalize] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[do_finalize]):
                captured[do_finalize] = run(rows, do_finalize)
        for lives, do_finalize in itertools.product(replays, (True, False)):
            graph, out = graphs[do_finalize], captured[do_finalize]
            persistent = do_finalize and _writes_persistent_rows(out, device)
            live = lives[rank]
            live_rows = live * per_request
            # The filler rows: one identical row and route set, as a replay's
            # sentinel-slot rows are.
            x.copy_(x0)
            ids.copy_(ids0)
            weights.copy_(weights0)
            x[live_rows:] = x0[-1]
            ids[live_rows:] = filler_ids
            weights[live_rows:] = weights0[-1]
            torch.cuda.synchronize()
            dist.barrier()
            unpadded = run(live_rows, do_finalize).clone()
            pair[0].fill_(live)
            pair[1].fill_(padded)
            try:
                graph.replay()
                masked = out.clone()
                masked_counts = _send_counts(layer, device, rows)
            finally:
                pair.fill_(1)
            graph.replay()
            routed = out.clone()
            routed_counts = _send_counts(layer, device, rows)
            live_counts = _expert_counts(ids[:live_rows], profile.experts)
            all_counts = _expert_counts(ids, profile.experts)
            print(
                f"[padded-replay] rank {rank} {profile_name} {case} "
                f"{'finalized' if do_finalize else 'routes'} live "
                f"{live}/{padded} requests ({live_rows}/{rows} rows) routes "
                f"dispatched masked {masked_counts.sum(dim=0).tolist()} "
                f"(1, 1) {routed_counts.sum(dim=0).tolist()}; filler experts "
                f"{filler_ids.tolist()} masked "
                f"{masked_counts[filler_ids.long()].tolist()} (1, 1) "
                f"{routed_counts[filler_ids.long()].tolist()}; filler rows "
                f"max|masked| {masked[live_rows:].float().abs().max().item() if live_rows < rows else 0.0} "
                f"max|(1, 1)| {routed[live_rows:].float().abs().max().item() if live_rows < rows else 0.0}"
            )

            def check():
                # The live rows equal the unpadded call bit for bit, masked
                # or with every filler row routed.
                torch.testing.assert_close(masked[:live_rows], unpadded, atol=0, rtol=0)
                torch.testing.assert_close(routed[:live_rows], unpadded, atol=0, rtol=0)
                if live_rows and do_finalize:
                    torch.testing.assert_close(
                        masked[:live_rows],
                        _reference(
                            x[:live_rows],
                            ids[:live_rows],
                            weights[:live_rows],
                            profile,
                        ),
                        atol=2e-6,
                        rtol=8e-3,
                    )
                assert torch.isfinite(masked).all()
                # The masked replay's filler rows are zero (no expert's
                # output); at (1, 1) they are the experts' outputs. A call
                # that writes the workspace's persistent output rows
                # (TOKENSPEED_PETIT_PERSISTENT_OUTPUT) launches no zeroing:
                # its filler rows hold zeros or rows an earlier call left,
                # finite (checked above; the next test checks their values).
                if not persistent:
                    assert torch.count_nonzero(masked[live_rows:]) == 0
                if live_rows < rows:
                    assert torch.count_nonzero(routed[live_rows:]) > 0
                    if do_finalize:
                        torch.testing.assert_close(
                            routed[live_rows:],
                            _reference(
                                x[live_rows:],
                                ids[live_rows:],
                                weights[live_rows:],
                                profile,
                            ),
                            atol=2e-6,
                            rtol=8e-3,
                        )
                # The unpadded call and the masked replay dispatched exactly
                # the live rows' routes: both parity columns hold them.
                assert torch.equal(masked_counts[:, 0], live_counts)
                assert torch.equal(masked_counts[:, 1], live_counts)
                # The same replay at (1, 1) dispatches every filler route too
                # (this also checks that the counters are read right).
                assert sorted(routed_counts.T.tolist()) == sorted(
                    [all_counts.tolist(), live_counts.tolist()]
                )

            _check_all_ranks(device, check)
            dist.barrier()
        del graphs, graph
        torch.cuda.synchronize()
        dist.barrier()
    assert pair.tolist() == [1, 1]


def _persistent_rows(device: torch.device) -> list[torch.Tensor]:
    """The persistent output buffers of this device's Petit workspaces."""
    return [
        workspace.output_rows
        for (index, _), workspace in petit._workspace_cache.items()
        if index == device.index and workspace.output_rows is not None
    ]


def _writes_persistent_rows(out: torch.Tensor, device: torch.device) -> bool:
    """Whether a captured call's output is a workspace's persistent rows."""
    return any(out.data_ptr() == rows.data_ptr() for rows in _persistent_rows(device))


@pytest.mark.skipif(
    _WORLD_SIZE != 8 or not is_cdna4(),
    reason="requires torchrun with eight gfx950 GPUs",
)
def test_distributed_petit_persistent_output_rows_follow_each_replays_pair(
    monkeypatch,
):
    """A captured call writing persistent output rows matches main's replay.

    With TOKENSPEED_PETIT_PERSISTENT_OUTPUT forced on, a captured, finalized
    EP8 call of DeepSeek V4.1 Flash's Petit writes into its workspace's
    zero-initialised [1024, hidden] buffer and launches no zeroing kernel.
    One 64-row call is captured with the switch off and one with it on, and
    each is replayed under the (live, padded) request pairs (64, 64),
    (40, 64), (16, 64), (64, 64), one row a request. Each replay's first
    ``64 * live // padded`` rows equal the switch-off replay's bit for bit;
    every filler row is finite and equals zero or that row of an earlier
    replay of the switch-on graph (the rows only Combine writes).
    """
    profile = _PROFILES["dsv41_flash"]
    ws = _WORLD_SIZE
    rank, device = _rank_device()
    layer = _TestMoeLayer(profile, ws, device)
    _weights(layer, profile, rank, ws)
    plan = _make_plan(profile, ws)
    kernel_moe_process_weights(plan, layer)
    pair = petit.gluon_petit_live_requests(device)
    assert pair.tolist() == [1, 1]
    rows, padded = 64, 64
    pairs = ((64, padded), (40, padded), (16, padded), (64, padded))
    x = torch.empty((rows, profile.hidden), device=device, dtype=torch.bfloat16)
    ids, weights = _routing(rows, rank, profile, ws, device)
    values = torch.arange(x.numel(), device=device).reshape(x.shape)
    x.copy_((((values * 13 + rank * 7) % 127) - 63).float() * 4.0)

    def run():
        return kernel_moe_apply(
            plan,
            x,
            layer,
            x.new_empty((rows, 0)),
            topk_weights=weights,
            topk_ids=ids,
            num_tokens_global=rows * ws,
            max_num_tokens_per_gpu=rows,
            do_finalize=True,
            low_latency=None,
            overlap_fn=None,
            shared_input=None,
            shared_weight=None,
            shared_out=None,
            routing_staged=False,
        )

    replays = {}
    for on in (False, True):
        monkeypatch.setattr(petit_output_rows, "kPersistentOutputForced", on)
        if on:
            # A workspace built with the switch off has no buffer: give it
            # the one its build would have allocated.
            for (index, _), workspace in petit._workspace_cache.items():
                if index == device.index and workspace.output_rows is None:
                    workspace.output_rows = petit_output_rows.allocate_rows(
                        profile.hidden, device
                    )
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = run()
        assert _writes_persistent_rows(out, device) == on
        outs = []
        try:
            for live, pad in pairs:
                pair[0].fill_(live)
                pair[1].fill_(pad)
                graph.replay()
                torch.cuda.synchronize()
                outs.append(out.clone())
        finally:
            pair.fill_(1)
        replays[on] = outs
        del graph
        torch.cuda.synchronize()
        dist.barrier()

    def check():
        for i, ((live, pad), on, off) in enumerate(
            zip(pairs, replays[True], replays[False])
        ):
            live_rows = rows * live // pad
            torch.testing.assert_close(
                on[:live_rows], off[:live_rows], atol=0, rtol=0, msg=f"replay {i}"
            )
            assert torch.isfinite(on).all(), f"replay {i}"
            for row in range(live_rows, rows):
                earlier = [torch.zeros_like(on[row])]
                earlier += [prev[row] for prev in replays[True][:i]]
                assert any(
                    torch.equal(on[row], e) for e in earlier
                ), f"replay {i} filler row {row}"
            print(
                f"[persistent-output] rank {rank} replay {i} live {live}/{pad} "
                f"({live_rows}/{rows} rows) filler max|on| "
                f"{on[live_rows:].float().abs().max().item() if live_rows < rows else 0.0}"
            )

    _check_all_ranks(device, check)
    dist.barrier()
    assert pair.tolist() == [1, 1]


def _decode_combine_apply(
    plan, layer, x, ids, weights, counts, rows, finalize=True, overlap=None
):
    """One Petit call of ``rows`` rows a rank, as the decode-combine tests run it."""
    out = kernel_moe_apply(
        plan,
        x[:rows],
        layer,
        x.new_empty((rows, 0)),
        topk_weights=weights[:rows],
        topk_ids=ids[:rows],
        num_tokens_global=sum(counts),
        max_num_tokens_per_gpu=max(counts),
        do_finalize=finalize,
        low_latency=None,
        overlap_fn=overlap,
        shared_input=None,
        shared_weight=None,
        shared_out=None,
        routing_staged=False,
    )
    return out if finalize else out[0]


def _decode_combine_rows(count, rank, profile, device):
    """Decode rows with the quantizer's special cases (an all-zero row, an
    all-zero 32-value group, a row scaled by 2^-100)."""
    values = torch.arange(count * profile.hidden, device=device)
    x = (
        ((((values * 13 + rank * 7) % 127) - 63).float() * 4.0)
        .reshape(count, profile.hidden)
        .to(torch.bfloat16)
    )
    if count >= 3:
        x[0] = 0
        x[1, 96:128] = 0
        x[2] = (x[2].float() * 2.0**-100).to(torch.bfloat16)
    return x


@pytest.mark.skipif(
    _WORLD_SIZE != 8 or not is_cdna4(),
    reason="requires torchrun with eight gfx950 GPUs",
)
@pytest.mark.parametrize("profile_name", ("dsv41_flash", "dsv41_flash_dspark"))
def test_distributed_petit_decode_combine_bit_exact(profile_name):
    """Petit's decode combine (TOKENSPEED_PETIT_DECODE_COMBINE, forced on
    here) changes no output bit and clears the filler rows itself.

    With the decode modes and the shared W2 options at their tables (the
    served build), a finalized EP8 call of 1-1,024 rows a rank runs the
    combine inside its fused stage-1 launch (MegaMoEStage12Combine) and
    launches neither MegaMoECombine nor the filler rows' zeroing kernel. Every
    output must equal the separate combine's bit for bit: eager, deferred
    routes (which keep the separate combine), a captured graph replayed at
    (1, 1) and as a padded decode replay with a (live, padded) request pair
    per rank, an idle rank (0 live requests) among them. Before each padded
    replay the captured output is filled with NaN, so a filler row the launch
    did not write shows. Cases: the served 466 and 582 rows a rank (eight-wave
    tiles with shared W2), 60 rows (the four-wave m32 tile), the 1,024-row
    edge, and mixed rows with one rank at 1,100 rows (past the decode modes:
    three launches and the separate combine, paired with its peers' decode
    combine through the same epoch signals) and one at 0. Sparse weights are
    checked against the exact reference too.
    """
    profile = _PROFILES[profile_name]
    ws = _WORLD_SIZE
    module = _petit_launch_module()
    rank, device = _rank_device()
    plan, layers = _variant_layers(profile, ws, rank, device)
    pair = petit.gluon_petit_live_requests(device)
    per_request = _DECODE_ROWS_PER_REQUEST
    initial = (
        module.kDecodeModesForced,
        module.kShareW2Forced,
        module.kDecodeCombineForced,
    )

    cases = [
        # (name, rows a rank, padded requests, live requests a rank)
        ("served-466", [466] * ws, None, None),
        ("served-582", [582] * ws, 97, [78, 97, 60, 91, 85, 97, 70, 64]),
        ("m32-60", [60] * ws, 10, [7, 10, 3, 9, 0, 5, 10, 1]),
        ("edge-1024", [1024] * ws, None, None),
        ("mixed", [1, 33, 64, 65, 0, 97, 466, 1100], None, None),
    ]
    try:
        # The served build's tables for the decode modes and shared W2.
        module.kDecodeModesForced = None
        module.kShareW2Forced = None
        for case, counts, padded_requests, lives in cases:
            count = counts[rank]
            x = _decode_combine_rows(count, rank, profile, device)
            ids, weights = _served_decode_routing(count, rank, profile, device, 0)
            for kind, layer in layers.items():
                workspace = petit._get_workspace(
                    device, layer._moe_backend_state.profile
                )
                outputs = {}
                for name, combine in (("separate", False), ("decode_combine", True)):
                    module.kDecodeCombineForced = combine
                    if count:
                        solution = workspace.config._solution_id_for_tokens(count)
                        fused = module.MegaMoEStage2Tile(solution, count) == "fused"
                        assert fused == (count <= 1024)
                        assert module.MegaMoEDecodeCombine(solution, count) == (
                            combine and fused
                        )
                        assert petit._launch_zeroes_filler_rows(workspace, count) == (
                            combine and fused
                        )
                    result = {
                        "eager": _decode_combine_apply(
                            plan, layer, x, ids, weights, counts, count
                        ).clone(),
                        "routes": _decode_combine_apply(
                            plan, layer, x, ids, weights, counts, count, False
                        ).clone(),
                    }
                    torch.cuda.synchronize()
                    dist.barrier()
                    graph = torch.cuda.CUDAGraph()
                    graph_ids, graph_weights = ids.clone(), weights.clone()
                    with torch.cuda.graph(graph):
                        captured = _decode_combine_apply(
                            plan, layer, x, graph_ids, graph_weights, counts, count
                        )
                    graph.replay()
                    result["replay"] = captured.clone()
                    if padded_requests is not None:
                        captured.fill_(float("nan"))
                        pair[0].fill_(lives[rank])
                        pair[1].fill_(padded_requests)
                        try:
                            graph.replay()
                            result["padded-replay"] = captured.clone()
                        finally:
                            pair.fill_(1)
                        result["live-eager"] = _decode_combine_apply(
                            plan,
                            layer,
                            x,
                            ids,
                            weights,
                            counts,
                            lives[rank] * per_request,
                        ).clone()
                    torch.cuda.synchronize()
                    dist.barrier()
                    del graph
                    outputs[name] = result

                def check():
                    base = outputs["separate"]
                    for name, got in outputs.items():
                        for key, value in got.items():
                            torch.testing.assert_close(
                                value,
                                base[key],
                                atol=0,
                                rtol=0,
                                equal_nan=False,
                                msg=f"{case} {kind} {name} {key}",
                            )
                        torch.testing.assert_close(
                            got["replay"], got["eager"], atol=0, rtol=0
                        )
                        if padded_requests is not None:
                            live_rows = lives[rank] * per_request
                            torch.testing.assert_close(
                                got["padded-replay"][:live_rows],
                                got["live-eager"],
                                atol=0,
                                rtol=0,
                            )
                            filler = got["padded-replay"][live_rows:]
                            assert not torch.isnan(filler).any(), (case, name)
                            assert torch.count_nonzero(filler) == 0, (case, name)
                    assert torch.isfinite(base["eager"]).all()
                    if kind == "sparse" and count:
                        expected = _reference(x, ids, weights, profile)
                        torch.testing.assert_close(
                            outputs["decode_combine"]["eager"],
                            expected,
                            atol=2e-6,
                            rtol=8e-3,
                        )
                    print(
                        f"[decode-combine] rank {rank} {profile_name} {case} {kind}: "
                        f"{count} rows, {len(base)} outputs bit-identical"
                    )

                _check_all_ranks(device, check)
                dist.barrier()
    finally:
        (
            module.kDecodeModesForced,
            module.kShareW2Forced,
            module.kDecodeCombineForced,
        ) = initial
    assert pair.tolist() == [1, 1]


@pytest.mark.skipif(
    _WORLD_SIZE != 8 or not is_cdna4(),
    reason="requires torchrun with eight gfx950 GPUs",
)
@pytest.mark.parametrize("combine", (False, True))
def test_distributed_petit_decode_combine_replays_without_hanging(combine):
    """Many replays of captured decode steps with Petit's decode combine
    complete, under the conditions its protocol must survive.

    Each rank captures one graph per rank r and per row count (582 rows a
    rank, the served eight-wave tile with shared W2, and 60, the four-wave
    m32 tile): rank r's graph spins ``_sleep`` before its calls on rank r
    only (one late rank, as a decode round's skew), forks a BF16 GEMM onto a
    side stream that holds CUs beside the calls (as the forked shared expert
    does), and runs PETIT_DECODE_COMBINE_LAYERS (8) back-to-back calls of one
    layer, each a fused launch with the combine inside. The graphs replay
    PETIT_DECODE_COMBINE_REPLAYS times (3,000), rotating the late rank and
    cycling (live, padded) request pairs per rank (an idle rank among them).
    Every 50 replays a recorded event must complete within
    PETIT_DECODE_COMBINE_TIMEOUT_S (120 s), else the test fails naming the
    replay instead of hanging. Afterwards each graph's last replay must equal
    eager calls bit for bit (the live rows; the filler rows zero). The same
    replays with the separate combine (``combine`` False) are the control: a
    hang in both is not the decode combine's.
    """
    profile = _PROFILES["dsv41_flash"]
    ws = _WORLD_SIZE
    module = _petit_launch_module()
    rank, device = _rank_device()
    replays = int(os.environ.get("PETIT_DECODE_COMBINE_REPLAYS", "3000"))
    timeout_s = float(os.environ.get("PETIT_DECODE_COMBINE_TIMEOUT_S", "120"))
    calls = int(os.environ.get("PETIT_DECODE_COMBINE_LAYERS", "8"))
    per_request = _DECODE_ROWS_PER_REQUEST
    layer = _TestMoeLayer(profile, ws, device)
    _weights(layer, profile, rank, ws)
    plan = _make_plan(profile, ws)
    kernel_moe_process_weights(plan, layer)
    pair = petit.gluon_petit_live_requests(device)
    initial = (
        module.kDecodeModesForced,
        module.kShareW2Forced,
        module.kDecodeCombineForced,
    )
    sizes = {582: 97, 60: 10}
    live_cycles = {
        582: (
            (97,) * 8,
            (78, 97, 60, 91, 85, 97, 70, 64),
            (1, 97, 0, 50, 97, 2, 96, 3),
        ),
        60: ((10,) * 8, (7, 10, 3, 9, 0, 5, 10, 1), (0, 0, 10, 1, 2, 3, 4, 5)),
    }
    side = torch.cuda.Stream(device)
    a = torch.randn((2048, 5120), device=device, dtype=torch.bfloat16)
    b = torch.randn((5120, 5120), device=device, dtype=torch.bfloat16)
    try:
        module.kDecodeModesForced = None
        module.kShareW2Forced = None
        module.kDecodeCombineForced = combine
        inputs, graphs, outs = {}, {}, {}
        for rows in sizes:
            counts = [rows] * ws
            x = _decode_combine_rows(rows, rank, profile, device)
            ids, weights = _served_decode_routing(rows, rank, profile, device, 1)
            inputs[rows] = (x, ids, weights, counts)
            solution = petit._get_workspace(
                device, layer._moe_backend_state.profile
            ).config._solution_id_for_tokens(rows)
            assert module.MegaMoEDecodeCombine(solution, rows) == combine
            _decode_combine_apply(plan, layer, x, ids, weights, counts, rows)
            torch.cuda.synchronize()
            dist.barrier()
            for late in range(ws):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    if late == rank:
                        torch.cuda._sleep(2_000_000)
                    fork = torch.cuda.Event()
                    fork.record()
                    side.wait_event(fork)
                    with torch.cuda.stream(side):
                        shared = a @ b
                    results = [
                        _decode_combine_apply(
                            plan, layer, x, ids, weights, counts, rows
                        )
                        for _ in range(calls)
                    ]
                    join = torch.cuda.Event()
                    join.record(side)
                    torch.cuda.current_stream().wait_event(join)
                graphs[rows, late] = graph
                outs[rows, late] = (results, shared)
                torch.cuda.synchronize()
                dist.barrier()
        order = [(rows, late) for late in range(ws) for rows in sizes]
        done = torch.cuda.Event()
        last_pair = {}
        try:
            for i in range(replays):
                rows, late = order[i % len(order)]
                lives = live_cycles[rows][(i // len(order)) % len(live_cycles[rows])]
                pair[0].fill_(lives[rank])
                pair[1].fill_(sizes[rows])
                graphs[rows, late].replay()
                last_pair[rows, late] = lives[rank]
                if (i + 1) % 50 == 0 or i + 1 == replays:
                    done.record()
                    start = time.monotonic()
                    while not done.query():
                        if time.monotonic() - start > timeout_s:
                            raise AssertionError(
                                f"rank {rank}: replay {i} ({rows} rows, late rank "
                                f"{late}, live {lives[rank]}/{sizes[rows]}) not done "
                                f"after {timeout_s} s (decode combine {combine})"
                            )
                        time.sleep(0.01)
        finally:
            pair.fill_(1)
        torch.cuda.synchronize()
        dist.barrier()
        print(
            f"[decode-combine] rank {rank}: combine {combine}, {replays} replays "
            f"of {calls} calls done"
        )
        mismatches = []
        for (rows, late), (results, _) in outs.items():
            x, ids, weights, counts = inputs[rows]
            live_rows = last_pair[rows, late] * per_request
            eager = _decode_combine_apply(
                plan, layer, x, ids, weights, counts, live_rows
            )
            for k, got in enumerate(results):
                if not torch.equal(got[:live_rows], eager) or torch.count_nonzero(
                    got[live_rows:]
                ):
                    mismatches.append((rows, late, k))
        torch.cuda.synchronize()
        dist.barrier()
        assert not mismatches, f"rank {rank}: {mismatches[:8]}"
    finally:
        (
            module.kDecodeModesForced,
            module.kShareW2Forced,
            module.kDecodeCombineForced,
        ) = initial
    assert pair.tolist() == [1, 1]


@pytest.mark.skipif(
    _WORLD_SIZE != 8 or not is_cdna4(),
    reason="requires torchrun with eight gfx950 GPUs",
)
@pytest.mark.parametrize("profile_name", ("dsv41_flash", "dsv41_flash_dspark"))
def test_distributed_petit_decode_returns_bit_exact(profile_name):
    """Petit's decode returns (TOKENSPEED_PETIT_DECODE_RETURNS, forced on
    here) change no output bit, with the separate combine and with the decode
    combine (TOKENSPEED_PETIT_DECODE_COMBINE).

    With the decode modes and the shared W2 options at their tables (the
    served build), a call of 1-1,024 rows a rank runs its fused stage two
    with the returns epilogue: each ticket loads its rows' destinations
    before its K loop and returns each row as 16-byte stores (64 lanes a
    512-column row in the eight-wave tile, 32 lanes a 256-column row in the
    four-wave one), back to back. Every output of the three switched
    configurations (returns, returns with the decode combine, the decode
    combine alone) must equal main's bit for bit: eager, deferred routes, a
    captured graph replayed at (1, 1) and as a padded decode replay with a
    (live, padded) request pair per rank, an idle rank (0 live requests)
    among them, into an output filled with NaN first (the filler rows must be
    zero: the zeroing launch's, or the decode combine's). Cases: the served
    466 and 582 rows a rank (eight-wave tiles with shared W2 pair tickets and
    single-block tails), 60 rows (the four-wave m32 tile), 300 rows (m64, four
    waves, below the eight-wave tile in the DSpark draft's geometry), the
    1,024-row edge, and mixed rows with one rank at 1,100 rows (past the
    decode modes: main's three launches beside its peers' returns) and one at
    0. Sparse weights are checked against the exact reference too.
    """
    profile = _PROFILES[profile_name]
    ws = _WORLD_SIZE
    module = _petit_launch_module()
    rank, device = _rank_device()
    plan, layers = _variant_layers(profile, ws, rank, device)
    pair = petit.gluon_petit_live_requests(device)
    per_request = _DECODE_ROWS_PER_REQUEST
    initial = (
        module.kDecodeModesForced,
        module.kShareW2Forced,
        module.kDecodeCombineForced,
        module.kDecodeReturnsForced,
    )

    cases = [
        # (name, rows a rank, padded requests, live requests a rank)
        ("served-466", [466] * ws, None, None),
        ("served-582", [582] * ws, 97, [78, 97, 60, 91, 85, 97, 70, 64]),
        ("m32-60", [60] * ws, 10, [7, 10, 3, 9, 0, 5, 10, 1]),
        ("m64-300", [300] * ws, 50, [50, 1, 0, 49, 25, 50, 12, 40]),
        ("edge-1024", [1024] * ws, None, None),
        ("mixed", [1, 33, 64, 65, 0, 97, 466, 1100], None, None),
    ]
    # (name, decode returns, decode combine); main first, the reference.
    configs = (
        ("main", False, False),
        ("returns", True, False),
        ("returns+combine", True, True),
        ("combine", False, True),
    )
    try:
        # The served build's tables for the decode modes and shared W2.
        module.kDecodeModesForced = None
        module.kShareW2Forced = None
        for case, counts, padded_requests, lives in cases:
            count = counts[rank]
            x = _decode_combine_rows(count, rank, profile, device)
            ids, weights = _served_decode_routing(count, rank, profile, device, 0)
            for kind, layer in layers.items():
                workspace = petit._get_workspace(
                    device, layer._moe_backend_state.profile
                )
                outputs = {}
                for name, returns, combine in configs:
                    module.kDecodeReturnsForced = returns
                    module.kDecodeCombineForced = combine
                    if count:
                        solution = workspace.config._solution_id_for_tokens(count)
                        fused = module.MegaMoEStage2Tile(solution, count) == "fused"
                        assert fused == (count <= 1024)
                        assert module.MegaMoEDecodeReturns(solution, count) == (
                            returns and fused
                        )
                        assert module.MegaMoEDecodeCombine(solution, count) == (
                            combine and fused
                        )
                    result = {
                        "eager": _decode_combine_apply(
                            plan, layer, x, ids, weights, counts, count
                        ).clone(),
                        "routes": _decode_combine_apply(
                            plan, layer, x, ids, weights, counts, count, False
                        ).clone(),
                    }
                    torch.cuda.synchronize()
                    dist.barrier()
                    graph = torch.cuda.CUDAGraph()
                    graph_ids, graph_weights = ids.clone(), weights.clone()
                    with torch.cuda.graph(graph):
                        captured = _decode_combine_apply(
                            plan, layer, x, graph_ids, graph_weights, counts, count
                        )
                    graph.replay()
                    result["replay"] = captured.clone()
                    if padded_requests is not None:
                        captured.fill_(float("nan"))
                        pair[0].fill_(lives[rank])
                        pair[1].fill_(padded_requests)
                        try:
                            graph.replay()
                            result["padded-replay"] = captured.clone()
                        finally:
                            pair.fill_(1)
                        result["live-eager"] = _decode_combine_apply(
                            plan,
                            layer,
                            x,
                            ids,
                            weights,
                            counts,
                            lives[rank] * per_request,
                        ).clone()
                    torch.cuda.synchronize()
                    dist.barrier()
                    del graph
                    outputs[name] = result

                def check():
                    base = outputs["main"]
                    for name, got in outputs.items():
                        for key, value in got.items():
                            torch.testing.assert_close(
                                value,
                                base[key],
                                atol=0,
                                rtol=0,
                                equal_nan=False,
                                msg=f"{case} {kind} {name} {key}",
                            )
                        torch.testing.assert_close(
                            got["replay"], got["eager"], atol=0, rtol=0
                        )
                        if padded_requests is not None:
                            live_rows = lives[rank] * per_request
                            torch.testing.assert_close(
                                got["padded-replay"][:live_rows],
                                got["live-eager"],
                                atol=0,
                                rtol=0,
                            )
                            filler = got["padded-replay"][live_rows:]
                            assert not torch.isnan(filler).any(), (case, name)
                            assert torch.count_nonzero(filler) == 0, (case, name)
                    assert torch.isfinite(base["eager"]).all()
                    if kind == "sparse" and count:
                        expected = _reference(x, ids, weights, profile)
                        torch.testing.assert_close(
                            outputs["returns"]["eager"],
                            expected,
                            atol=2e-6,
                            rtol=8e-3,
                        )
                    print(
                        f"[decode-returns] rank {rank} {profile_name} {case} {kind}: "
                        f"{count} rows, {len(base)} outputs bit-identical in "
                        f"{len(outputs)} configurations"
                    )

                _check_all_ranks(device, check)
                dist.barrier()
    finally:
        (
            module.kDecodeModesForced,
            module.kShareW2Forced,
            module.kDecodeCombineForced,
            module.kDecodeReturnsForced,
        ) = initial
    assert pair.tolist() == [1, 1]


@pytest.mark.skipif(
    _WORLD_SIZE != 8 or not is_cdna4(),
    reason="requires torchrun with eight gfx950 GPUs",
)
@pytest.mark.parametrize("combine", (False, True))
def test_distributed_petit_decode_returns_replays_without_hanging(combine):
    """test_distributed_petit_decode_combine_replays_without_hanging's
    replays (3,000 replays of graphs of eight back-to-back calls at 582 and
    60 rows a rank, one late rank rotating, a forked BF16 GEMM holding CUs,
    cycled (live, padded) pairs with idle ranks, a completion deadline every
    50 replays, the last replays equal to eager calls) with Petit's decode
    returns forced on (TOKENSPEED_PETIT_DECODE_RETURNS), beside the separate
    combine (``combine`` False) and inside the decode combine (True). The
    returns add no wait and no signal, so a hang here that the decode
    combine's own test (returns off) does not show is the returns'."""
    module = _petit_launch_module()
    initial = module.kDecodeReturnsForced
    module.kDecodeReturnsForced = True
    try:
        test_distributed_petit_decode_combine_replays_without_hanging(combine)
        # The calls it replayed ran the returns (the decode modes' table and
        # the forced switch, as the replays left them restored but this one).
        module.kDecodeModesForced, decode = None, module.kDecodeModesForced
        try:
            spaces = list(petit._workspace_cache.values())
            assert spaces
            for workspace in spaces:
                for rows in (582, 60):
                    solution = workspace.config._solution_id_for_tokens(rows)
                    assert module.MegaMoEDecodeReturns(solution, rows)
        finally:
            module.kDecodeModesForced = decode
    finally:
        module.kDecodeReturnsForced = initial


@pytest.mark.skipif(
    _WORLD_SIZE not in (4, 8) or not is_cdna4(),
    reason="requires torchrun with four or eight gfx950 GPUs",
)
@pytest.mark.parametrize("profile_name", ("dsv41_flash", "dsv41_flash_dspark"))
def test_distributed_petit_permuted_placement_equals_trivial(profile_name):
    """A static expert permutation changes no output bit.

    DeepSeek V4.1 serves a per-layer expert permutation under Petit
    (``--init-expert-location``): slot ``p`` holds logical expert ``perm[p]``,
    the loader fills each rank's slots from the experts the placement assigns
    them, and the router's logical ids are mapped to their slots before Petit
    (``DeepseekV4MoE.static_dispatch``). Petit's per-row results do not depend
    on the tile's other rows and its Combine sums a token's routes in top-k
    order, so the placed layer's output equals the trivial layer's bit for bit
    (eager, and on CUDA graph replay with refreshed routes, including routes
    concentrated on one rank's logical experts that the permutation spreads)
    and passes the reference on the logical ids.
    """
    profile = _PROFILES[profile_name]
    ws = _WORLD_SIZE
    if ws not in profile.world_sizes:
        pytest.skip(f"{profile_name} is not registered for EP{ws}")
    rank, device = _rank_device()
    local_experts = profile.experts // ws
    # The same permutation on every rank (a seeded CPU generator).
    perm = torch.randperm(
        profile.experts, generator=torch.Generator().manual_seed(20261206)
    ).to(torch.int32)
    assert (perm != torch.arange(profile.experts, dtype=torch.int32)).any()
    slot_of = torch.empty_like(perm)
    slot_of[perm.long()] = torch.arange(profile.experts, dtype=torch.int32)
    slot_of = slot_of.to(device)
    layers, plans = {}, {}
    for name, slot_experts in (("trivial", None), ("placed", perm)):
        layers[name] = _TestMoeLayer(profile, ws, device)
        _weights(layers[name], profile, rank, ws, slot_experts=slot_experts)
        plans[name] = _make_plan(profile, ws)
        kernel_moe_process_weights(plans[name], layers[name])

    for case, counts in (
        ("uneven", {8: [0, 1, 15, 16, 31, 32, 63, 64], 4: [0, 1, 12, 24]}[ws]),
        ("balanced", [256] * ws),
        ("stage1_m64_w4", [640] * ws),
        ("one_busy", [1024] + [0] * (ws - 1)),
    ):
        count = counts[rank]
        x = torch.empty((count, profile.hidden), device=device, dtype=torch.bfloat16)
        ids, weights = _routing(count, rank, profile, ws, device)
        slots = torch.empty_like(ids)

        def refresh(step):
            values = torch.arange(x.numel(), device=device).reshape(x.shape)
            x.copy_((((values * 13 + rank * 7 + step * 17) % 127) - 63).float() * 4.0)
            new_ids, new_weights = _routing(count, rank + step, profile, ws, device)
            if step:
                # Every route on one rank's logical experts (trivially one
                # destination; the permutation spreads them).
                new_ids = (new_ids % local_experts) + (step % ws) * local_experts
            ids.copy_(new_ids)
            weights.copy_(new_weights)
            slots.copy_(slot_of[ids.long()])

        def run(name, topk_ids):
            return kernel_moe_apply(
                plans[name],
                x,
                layers[name],
                x.new_empty((count, 0)),
                topk_weights=weights,
                topk_ids=topk_ids,
                num_tokens_global=sum(counts),
                max_num_tokens_per_gpu=max(counts),
                do_finalize=True,
                low_latency=None,
                overlap_fn=None,
                shared_input=None,
                shared_weight=None,
                shared_out=None,
                routing_staged=False,
            )

        refresh(0)
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run("placed", slots)
        for step in (0, 1, 2):
            refresh(step)
            trivial = run("trivial", ids).clone()
            placed = run("placed", slots).clone()
            graph.replay()
            replayed = captured.clone()
            torch.cuda.synchronize()
            moved = int((slots // local_experts != ids // local_experts).sum())
            diff = (
                (placed.float() - trivial.float()).abs().max().item() if count else 0.0
            )
            print(
                f"[placement] rank {rank} {profile_name} {case} step {step} "
                f"rows {count} routes moved {moved} max|placed-trivial| {diff}"
            )

            def check():
                torch.testing.assert_close(placed, trivial, atol=0, rtol=0)
                torch.testing.assert_close(replayed, trivial, atol=0, rtol=0)
                if count:
                    torch.testing.assert_close(
                        placed,
                        _reference(x, ids, weights, profile),
                        atol=2e-6,
                        rtol=8e-3,
                    )

            _check_all_ranks(device, check)
            dist.barrier()
        del graph
        torch.cuda.synchronize()
        dist.barrier()


# Online expert rebalancing under Gluon Petit (--enable-eplb). Each profile
# names the slot count Petit compiles for (its ``experts``) and the routed
# experts the router chooses among; R = slots - routed replicas: R = 0 for
# the target and the DSpark draft at EP4 and EP8, R = 32 for the target at
# EP8 (416 slots).
_REBALANCE_ROUTED = {
    "dsv41_flash": 384,
    "dsv41_flash_dspark": 128,
    "dsv41_flash_r32": 384,
}


def _rebalance_runtime() -> SimpleNamespace:
    """The TokenSpeed runtime pieces of an online rebalance (skip without them)."""
    pytest.importorskip("tokenspeed.runtime.moe.expert_location_updater")
    from tokenspeed_kernel.ops.moe import EplbDispatch

    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.layers.moe.topk import StandardTopKOutput
    from tokenspeed.runtime.models import deepseek_v41_moe as v4
    from tokenspeed.runtime.moe.expert_location import ExpertLocationMetadata
    from tokenspeed.runtime.moe.expert_location_updater import ExpertLocationUpdater
    from tokenspeed.runtime.moe.expert_rebalance import plan_slot_moves

    return SimpleNamespace(
        Mapping=Mapping,
        StandardTopKOutput=StandardTopKOutput,
        v4=v4,
        ExpertLocationMetadata=ExpertLocationMetadata,
        ExpertLocationUpdater=ExpertLocationUpdater,
        plan_slot_moves=plan_slot_moves,
        EplbDispatch=EplbDispatch,
    )


def _slot_experts(
    routed: int,
    slots: int,
    world_size: int,
    seed: int,
    *,
    twice: int = 0,
    avoid: frozenset[int] = frozenset(),
) -> torch.Tensor:
    """A seeded placement: the logical expert of each of ``slots`` slots.

    Every routed expert once, ``slots - routed`` replicas spread evenly over
    the ranks, each rank's slots shuffled; the same on every rank. No rank
    holds an expert twice, except that rank 0's first ``twice`` replicas are
    copies of its own experts outside ``avoid`` (a rank receiving an expert
    into two slots: the second free-rides the first). ``[slots]`` int64.
    """
    generator = torch.Generator().manual_seed(seed)
    assert routed % world_size == 0 and (slots - routed) % world_size == 0
    base, local = routed // world_size, slots // world_size
    primary = torch.randperm(routed, generator=generator).tolist()
    ranks = [primary[r * base : (r + 1) * base] for r in range(world_size)]
    ranks[0] += [e for e in ranks[0] if e not in avoid][:twice]
    candidates = torch.randperm(routed, generator=generator).tolist()
    replicated: set[int] = set()
    for held in ranks:
        for expert in candidates:
            if len(held) == local:
                break
            if expert not in replicated and expert not in held:
                held.append(expert)
                replicated.add(expert)
        assert len(held) == local
    return torch.tensor(
        [
            held[i]
            for held in ranks
            for i in torch.randperm(local, generator=generator).tolist()
        ]
    )


class _PetitExperts(torch.nn.Module):
    """``MoELayer.forward`` for a bare V4.1 MoE layer: Petit on the slot ids.

    Keeps the slot ids the layer's routing handed Petit (``slot_ids``), which
    a captured call leaves in the graph's memory for every replay.
    """

    def __init__(self, plan: dict, layer: torch.nn.Module) -> None:
        super().__init__()
        self.plan = plan
        self.layer = layer
        self.slot_ids: torch.Tensor | None = None

    def forward(
        self,
        *,
        hidden_states,
        topk_output,
        num_global_tokens,
        max_num_tokens_per_gpu,
        do_finalize,
        low_latency,
        routing_prepared,
        x_quantized,
        routing_staged,
        min_num_tokens_per_gpu=None,
    ):
        assert routing_prepared is None and x_quantized is None
        assert not routing_staged and do_finalize
        self.slot_ids = topk_output.topk_ids
        return kernel_moe_apply(
            self.plan,
            hidden_states,
            self.layer,
            hidden_states.new_empty((hidden_states.shape[0], 0)),
            topk_weights=topk_output.topk_weights,
            topk_ids=topk_output.topk_ids,
            num_tokens_global=num_global_tokens,
            min_num_tokens_per_gpu=min_num_tokens_per_gpu,
            max_num_tokens_per_gpu=max_num_tokens_per_gpu,
            do_finalize=True,
            low_latency=None,
            overlap_fn=None,
            shared_input=None,
            shared_weight=None,
            shared_out=None,
            routing_staged=False,
        )


def _placed_petit_layer(
    rt,
    profile,
    routed,
    slot_experts,
    rank,
    ws,
    device,
    rows,
    *,
    capacity=None,
    storage=None,
):
    """A DeepSeek V4.1 MoE layer on Gluon Petit under online EPLB.

    Petit's weights fill each slot with its placement's expert, and the
    layer's routing (``DeepseekV4MoE._forward_routed_experts``) maps logical
    ids to slots through the placement's live tables and counts the routes,
    as a served layer does: by the per-route hash every Petit layer built
    under --enable-eplb holds (``petit_eplb_route_hash``). Returns the layer
    and its placement.
    """
    placement = rt.ExpertLocationMetadata.from_physical_to_logical_map(
        # A copy: the rebalance rewrites the placement's map in place.
        slot_experts[None, :].to(device, copy=True),
        routed,
        ep_size=ws,
        ep_rank=rank,
        ep_rank_nodes=(0,) * ws,
    )
    placement.enable_load_recording(
        rt.Mapping(rank=rank, world_size=ws, moe_ep_size=ws),
        local_rows=True,
        windowed=False,
    )
    placement.reserve_load_rows(max(rows, 1))
    layer = _TestMoeLayer(profile, ws, device)
    _weights(layer, profile, rank, ws, slot_experts=slot_experts)
    plan = _make_plan(profile, ws, capacity=capacity)
    if storage:
        plan.update(storage)
    kernel_moe_process_weights(plan, layer)
    moe = rt.v4.DeepseekV4MoE.__new__(rt.v4.DeepseekV4MoE)
    torch.nn.Module.__init__(moe)
    moe.use_gluon_petit = True
    moe.use_mega_moe = False
    moe.static_dispatch = None
    moe.experts = _PetitExperts(plan, layer)
    moe.eplb_routing = (
        rt.EplbDispatch(
            placement.logical_to_all_physical_map[0],
            placement.logical_to_all_physical_map_num_valid[0],
            placement.physical_load[0],
            placement.load_rows.recording_enabled,
            rank,
        ),
        placement.load_rows,
    )
    moe.eplb_route_hash = rt.v4.petit_eplb_route_hash(*moe.eplb_routing, layer_index=0)
    return moe, placement


@pytest.mark.skipif(
    _WORLD_SIZE not in (4, 8) or not is_cdna4(),
    reason="requires torchrun with four or eight gfx950 GPUs",
)
@pytest.mark.parametrize("profile_name", tuple(_REBALANCE_ROUTED))
def test_distributed_petit_rebalance_replays_as_the_new_placement(profile_name):
    """A captured layer, rebalanced live, replays as a layer built at the new
    placement, bit for bit.

    The served path of ``--enable-eplb`` under Gluon Petit: one DeepSeek V4.1
    MoE layer (``DeepseekV4MoE._forward_routed_experts``: the router's ids
    mapped to the live placement's slots by the per-route hash and counted,
    filler ids clamped, then Petit) built at placement A and captured in a CUDA
    graph. ``plan_slot_moves`` plans A -> B on every rank and
    ``ExpertLocationUpdater`` moves Petit's repacked slots over RCCL
    (``batch_isend_irecv``, same-GPU copies, free-riders) and switches the
    tables in place (``switch_layer``). Replaying the graph captured at A
    must then equal a layer built at B from the start, bit for bit: the
    output, the slot ids Petit received and the slot counters, over
    refreshed inputs including routes concentrated on one rank's experts.
    A padded replay after the move dispatches the live rows only (filler
    rows routed to an out-of-range id, which the clamp keeps routable),
    zeroes the filler rows and counts the live routes only. The layer then
    moves back B -> A and the same holds against a layer built at A. With
    replicas (dsv41_flash_r32, 32 at EP8) each placement holds 32 of the 384
    experts twice (B holds two of them twice on rank 0), the per-route hash
    spreads their routes over both copies and the plan A -> B has
    free-riders. The in-place switch must reach the captured hash launch.
    """
    _check_rebalance_replay(profile_name, ready_tiles=False, n16=False)


@pytest.mark.skipif(
    _WORLD_SIZE != 8 or not is_cdna4(), reason="requires eight gfx950 GPUs"
)
@pytest.mark.parametrize("profile_name", ("dsv41_flash", "dsv41_flash_dspark"))
@torch.no_grad()
def test_distributed_petit_n16_rebalance(profile_name):
    _check_rebalance_replay(profile_name, ready_tiles=False, n16=True)


def _check_rebalance_replay(profile_name, *, ready_tiles, n16):
    rt = _rebalance_runtime()
    profile = _PROFILES[profile_name]
    ws = _WORLD_SIZE
    if ws not in profile.world_sizes:
        pytest.skip(f"{profile_name} is not registered for EP{ws}")
    routed, slots = _REBALANCE_ROUTED[profile_name], profile.experts
    local_experts = slots // ws
    rank, device = _rank_device()
    group = dist.new_group(list(range(ws)))
    first = _slot_experts(routed, slots, ws, seed=20261223)
    maps = (
        first,
        _slot_experts(
            routed,
            slots,
            ws,
            seed=20261224,
            # With replicas, rank 0 receives two experts into two slots each.
            twice=2 if slots > routed else 0,
            avoid=frozenset(first[:local_experts].tolist()),
        ),
    )
    assert not torch.equal(maps[0], maps[1])
    counts_by_case = {
        "uneven": {8: [0, 1, 15, 16, 31, 32, 63, 64], 4: [0, 1, 12, 24]}[ws],
        "stage1_m64_w4": [640] * ws,
    }
    if ready_tiles:
        counts_by_case = {"below_512": [468] * ws, "above_512": [636] * ws}
    rows = max(max(counts) for counts in counts_by_case.values())
    moving, placed = _placed_petit_layer(
        rt,
        profile,
        routed,
        maps[0],
        rank,
        ws,
        device,
        rows,
        storage={"ep8_decode": True} if n16 else None,
    )
    fixed = [
        _placed_petit_layer(rt, profile, routed, m, rank, ws, device, rows)
        for m in maps
    ]
    updater = rt.ExpertLocationUpdater(
        placed,
        {0: moving.experts.layer._moe_backend_state.slot_tensors()},
        process_group=group,
        peer_ranks=tuple(range(ws)),
        ep_rank=rank,
        all_to_all_ep=True,
        num_groups=None,
        num_nodes=1,
    )
    updater.prewarm()
    state = moving.experts.layer._moe_backend_state
    slot_ptrs = [tensor.data_ptr() for tensor in state.slot_tensors()]
    if n16:
        from amd_kernels.moe import fused_ep_expert_weights

        options = dict(
            world=ws,
            top_k=profile.top_k,
            hidden=profile.hidden,
            inter=profile.logical_intermediate,
        )
        bound = fused_ep_expert_weights(*state.decode_slots, shuffled=True, **options)
        views = (bound.w13, bound.w13_scale, bound.w2, bound.w2_scale)
        assert len(slot_ptrs) == 4 and slot_ptrs == [t.data_ptr() for t in views]
    module = _petit_launch_module()
    config = petit._get_workspace(device, state.profile).config
    if profile_name == "dsv41_flash_r32" and module.kShareInputForced:
        assert module.MegaMoEShareInput(config._solution_id)
    pair = petit.gluon_petit_live_requests(device)
    routing = SimpleNamespace(experts=routed, top_k=profile.top_k)
    routed_per_rank = routed // ws

    def wait_for_move():
        if ready_tiles:
            _wait_or_hang(torch.cuda.current_stream().record_event(), 180, "live move")
        else:
            torch.cuda.synchronize()

    for case_index, (case, counts) in enumerate(counts_by_case.items()):
        current, target = case_index % 2, 1 - case_index % 2
        count = counts[rank]
        if ready_tiles:
            assert module.MegaMoEReadyTiles(
                config._solution_id_for_tokens(count), count
            )
        x = torch.empty((count, profile.hidden), device=device, dtype=torch.bfloat16)
        ids, weights = _routing(count, rank, routing, ws, device)

        def refresh(step):
            values = torch.arange(x.numel(), device=device).reshape(x.shape)
            x.copy_((((values * 13 + rank * 7 + step * 17) % 127) - 63).float() * 4.0)
            new_ids, new_weights = _routing(count, rank + step, routing, ws, device)
            if step:
                # Every route on one rank's logical experts.
                new_ids = (new_ids % routed_per_rank) + (step % ws) * routed_per_rank
            ids.copy_(new_ids)
            weights.copy_(new_weights)

        def run(moe, live=None):
            n = count if live is None else live
            topk = rt.StandardTopKOutput(weights[:n], ids[:n], None)
            return moe._forward_routed_experts(
                x[:n],
                topk,
                sum(counts),
                max(counts),
                True,
                low_latency=None,
                x_quantized=None,
                routing_staged=False,
            )

        refresh(0)
        wait_for_move()
        dist.barrier()
        eager = run(moving).clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run(moving)
        captured_slots = moving.experts.slot_ids
        graph.replay()
        before = captured.clone()
        at_current = run(fixed[current][0]).clone()
        wait_for_move()

        def check_before():
            torch.testing.assert_close(before, eager, atol=0, rtol=0)
            torch.testing.assert_close(before, at_current, atol=0, rtol=0)

        _check_all_ranks(device, check_before)
        dist.barrier()

        # The live move: plan, P2P over RCCL, same-GPU copies, table switch.
        moves = rt.plan_slot_moves(
            maps[current],
            maps[target],
            ep_rank=rank,
            ep_rank_nodes=(0,) * ws,
            num_local=local_experts,
        )
        updater.apply((0,), maps[target][None, :], {0: moves})
        wait_for_move()
        moved = torch.tensor(
            [len(moves.recv), len(moves.local_copy), len(moves.free_rider)],
            device=device,
        )
        dist.all_reduce(moved)
        print(
            f"[rebalance] rank {rank} {profile_name} {case} placement "
            f"{'AB'[current]} -> {'AB'[target]}: {len(moves.recv)} slots in, "
            f"{len(moves.send)} out, {len(moves.local_copy)} same-GPU, "
            f"{len(moves.free_rider)} free-riders; all ranks {moved.tolist()}"
        )
        assert int(moved[0]) > 0, "the plan moved no slot between GPUs"
        if slots > routed and target == 1:
            # Rank 0 receives two experts into two slots each.
            assert int(moved[2]) >= 2, "the replicated plan has no free-rider"
        assert slot_ptrs == [tensor.data_ptr() for tensor in state.slot_tensors()]
        assert torch.equal(placed.physical_to_logical_map_cpu[0], maps[target])
        if n16:
            # Check the views bound before capture against a fresh checkpoint
            # at the destination placement, including unused slots and scales.
            checkpoint = _TestMoeLayer(profile, ws, device)
            _weights(checkpoint, profile, rank, ws, slot_experts=maps[target])
            fresh = fused_ep_expert_weights(
                checkpoint.w13_weight,
                checkpoint.w13_weight_scale,
                checkpoint.w2_weight,
                checkpoint.w2_weight_scale,
                **options,
            )

            def verify_slots():
                expected = (fresh.w13, fresh.w13_scale, fresh.w2, fresh.w2_scale)
                for a, b in zip(views, expected, strict=True):
                    assert torch.equal(a.flatten(), b.flatten())

            _check_all_ranks(device, verify_slots)
            del fresh, checkpoint
        reference_moe, reference_placement = fixed[target]
        for step in (0, 1, 2):
            refresh(step)
            placed.physical_load.zero_()
            reference_placement.physical_load.zero_()
            graph.replay()
            replayed = captured.clone()
            replayed_slots = captured_slots.clone()
            # Compare the captured variant with the original after both moves.
            with pytest.MonkeyPatch.context() as patch:
                if module.MegaMoEShareInput(config._solution_id):
                    patch.setattr(module, "kShareInputForced", False)
                    config.check_input_protocol()
                if ready_tiles:
                    patch.setattr(module, "kReadyTilesForced", False)
                expected = run(reference_moe).clone()
            expected_slots = reference_moe.experts.slot_ids.clone()
            wait_for_move()
            diff = (
                (replayed.float() - expected.float()).abs().max().item()
                if count
                else 0.0
            )
            print(
                f"[rebalance] rank {rank} {profile_name} {case} step {step} rows "
                f"{count} max|replayed-built| {diff}"
            )

            def check():
                torch.testing.assert_close(replayed, expected, atol=0, rtol=0)
                assert torch.equal(replayed_slots, expected_slots)
                assert torch.equal(
                    maps[target][replayed_slots.long().cpu()], ids.long().cpu()
                )
                assert torch.equal(
                    placed.physical_load, reference_placement.physical_load
                )
                assert torch.equal(
                    placed.physical_load[0],
                    torch.bincount(replayed_slots.long().flatten(), minlength=slots),
                )
                if count:
                    torch.testing.assert_close(
                        replayed,
                        _reference(x, ids, weights, profile),
                        atol=2e-6,
                        rtol=8e-3,
                    )

            _check_all_ranks(device, check)
            dist.barrier()

        # A padded replay. A filler row's first route holds n_routed_experts
        # (what the gfx950 top-k writes for a non-finite row); its other
        # routes are distinct real experts.
        live = count // 2
        refresh(1)
        ids[live:, 0] = routed
        ids[live:, 1:] = torch.arange(1, profile.top_k, device=device, dtype=ids.dtype)
        placed.physical_load.zero_()
        reference_placement.physical_load.zero_()
        if count:
            pair[0].fill_(live)
            pair[1].fill_(count)
        try:
            with placed.load_rows.local_replay(count, live):
                graph.replay()
                wait_for_move()
        finally:
            pair.fill_(1)
        padded = captured.clone()
        padded_slots = captured_slots.clone()
        persistent = _writes_persistent_rows(captured, device)
        with pytest.MonkeyPatch.context() as patch:
            if ready_tiles:
                patch.setattr(module, "kReadyTilesForced", False)
            unpadded = run(reference_moe, live).clone()
        wait_for_move()

        def check_padded():
            torch.testing.assert_close(padded[:live], unpadded, atol=0, rtol=0)
            # Zero filler rows, or, where the call writes the workspace's
            # persistent output rows (TOKENSPEED_PETIT_PERSISTENT_OUTPUT), the
            # finite rows an earlier call left there (no zeroing launch).
            if persistent:
                assert bool(torch.isfinite(padded[live:]).all())
            else:
                assert torch.count_nonzero(padded[live:]) == 0
            # Clamped, the filler id has a slot (n_routed_experts - 1's), and no
            # filler route is counted.
            assert bool((padded_slots >= 0).all())
            assert torch.equal(
                placed.physical_load[0],
                torch.bincount(padded_slots[:live].long().flatten(), minlength=slots),
            )
            assert torch.equal(placed.physical_load, reference_placement.physical_load)

        _check_all_ranks(device, check_padded)
        del graph
        wait_for_move()
        dist.barrier()


# r2-place-rec's recorded decode load of DeepSeek V4.1 Flash's layer 10 (the
# AgentX hour's TokenSpeed expert-load records, decode-only steps, summed over
# the 8 DP ranks) under that hour's plan-2d placement: each physical slot's
# routes, scaled to 1-9999. Slot 81 takes 2.6 % of every route and rank 0's
# slots almost none, so served decode counts give experts of 0, 1-32, 33-64
# and several hundred rows on one rank.
_SERVED_DECODE_SLOT_WEIGHTS = (
    5,
    5,
    5,
    5,
    1,
    2,
    1,
    1,
    2,
    1,
    1,
    1,
    1,
    1,
    3,
    1,
    7,
    3,
    5,
    2,
    1,
    6,
    1,
    5,
    1,
    2,
    7,
    1,
    4,
    1,
    1,
    2,
    8,
    3,
    6615,
    1,
    7,
    3,
    1,
    1,
    6,
    1,
    1,
    4,
    3,
    2,
    1,
    1,
    9,
    130,
    19,
    390,
    7,
    171,
    156,
    196,
    254,
    10,
    67,
    328,
    21,
    213,
    479,
    117,
    38,
    7,
    9,
    9,
    14,
    52,
    137,
    33,
    14,
    141,
    29,
    424,
    67,
    10,
    26,
    95,
    496,
    9999,
    18,
    27,
    243,
    61,
    290,
    84,
    101,
    22,
    468,
    108,
    221,
    115,
    9,
    20,
    96,
    241,
    59,
    27,
    20,
    347,
    937,
    18,
    105,
    95,
    528,
    38,
    174,
    11,
    1039,
    1057,
    75,
    14,
    45,
    8,
    1326,
    66,
    417,
    114,
    1385,
    21,
    38,
    72,
    740,
    990,
    61,
    25,
    225,
    289,
    155,
    127,
    22,
    202,
    39,
    965,
    2459,
    54,
    584,
    30,
    40,
    316,
    93,
    109,
    289,
    140,
    99,
    583,
    83,
    24,
    18,
    180,
    38,
    25,
    141,
    72,
    403,
    62,
    1538,
    112,
    161,
    16,
    23,
    139,
    148,
    10,
    80,
    85,
    26,
    33,
    10,
    493,
    212,
    42,
    310,
    6223,
    70,
    181,
    142,
    48,
    388,
    214,
    107,
    52,
    877,
    494,
    32,
    670,
    275,
    30,
    330,
    114,
    32,
    1173,
    1566,
    693,
    17,
    341,
    73,
    2021,
    159,
    61,
    19,
    39,
    12,
    47,
    85,
    44,
    517,
    2319,
    421,
    190,
    118,
    95,
    141,
    112,
    197,
    237,
    148,
    128,
    35,
    134,
    1449,
    29,
    69,
    190,
    75,
    612,
    16,
    147,
    10,
    314,
    28,
    69,
    12,
    112,
    157,
    1389,
    44,
    16,
    80,
    597,
    561,
    697,
    146,
    51,
    79,
    132,
    71,
    311,
    18,
    1701,
    123,
    115,
    271,
    102,
    113,
    88,
    881,
    13,
    158,
    24,
    1540,
    23,
    72,
    20,
    207,
    14,
    839,
    22,
    350,
    138,
    20,
    415,
    4,
    200,
    564,
    48,
    59,
    26,
    240,
    370,
    3493,
    209,
    43,
    577,
    37,
    53,
    195,
    40,
    299,
    23,
    41,
    230,
    81,
    1419,
    1201,
    179,
    247,
    113,
    310,
    27,
    672,
    74,
    31,
    2893,
    71,
    169,
    64,
    122,
    131,
    381,
    1,
    57,
    34,
    771,
    20,
    10,
    135,
    18,
    288,
    318,
    143,
    44,
    14,
    165,
    426,
    366,
    31,
    1403,
    278,
    38,
    39,
    105,
    17,
    2182,
    39,
    2,
    656,
    34,
    959,
    182,
    9,
    374,
    20,
    388,
    19,
    574,
    151,
    773,
    3,
    73,
    97,
    92,
    17,
    231,
    204,
    27,
    302,
    74,
    226,
    22,
    14,
    1015,
    1645,
    53,
    140,
    264,
    47,
    40,
    838,
    184,
    41,
    48,
    334,
    11,
    65,
    107,
    62,
    453,
    1353,
    126,
    2821,
    726,
)


def _served_decode_routing(
    tokens: int, rank: int, profile: _BenchmarkProfile, device: torch.device, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each token's top-k distinct slots drawn by the recorded decode load."""
    weights = torch.tensor(_SERVED_DECODE_SLOT_WEIGHTS, dtype=torch.float64)
    # The DSpark draft's 128 experts take the load folded onto them.
    weights = weights.view(-1, profile.experts).sum(dim=0)
    gen = torch.Generator().manual_seed(seed * 1009 + rank)
    if tokens == 0:
        return (
            torch.empty((0, profile.top_k), dtype=torch.int32, device=device),
            torch.empty((0, profile.top_k), dtype=torch.float32, device=device),
        )
    ids = torch.multinomial(
        weights.expand(tokens, -1), profile.top_k, replacement=False, generator=gen
    )
    route_weights = torch.softmax(
        torch.rand((tokens, profile.top_k), generator=gen), dim=1
    )
    return (
        ids.to(torch.int32).to(device).contiguous(),
        route_weights.to(device).contiguous(),
    )


def _dense_weights(layer, rank: int) -> None:
    """Every MXFP4 code random and scales 2^-8..2^-4: each output sums 2,304 or
    5,120 nonzero products, so a changed accumulation order shows."""
    gen = torch.Generator().manual_seed(4099 + rank)
    for name, low, high in (
        ("w13_weight", 0, 256),
        ("w2_weight", 0, 256),
        ("w13_weight_scale", 119, 124),
        ("w2_weight_scale", 119, 124),
    ):
        parameter = getattr(layer, name)
        parameter.data.copy_(
            torch.randint(
                low, high, parameter.shape, generator=gen, dtype=torch.uint8
            ).to(parameter.device)
        )


def _petit_launch_module():
    """The module whose globals MegaMoESolutionAdapter.Invoke reads."""
    petit._import_petit_kernel()
    import lib.moe.rocm.mega_moe as forwarding

    return sys.modules[forwarding.MegaMoESolutionAdapter.__module__]


def _stage2_tickets(ids: torch.Tensor, profile, ws: int, rank: int) -> dict:
    """This rank's received rows per local expert, gathered from every rank's
    routes, binned as stage 2 sees them: experts with 1-32 rows (one block),
    33-64 (one pair), more (several pairs) and pairs ending in one block."""
    flat = ids.reshape(-1).contiguous()
    sizes = torch.tensor([flat.numel()], device=ids.device)
    all_sizes = [torch.empty_like(sizes) for _ in range(ws)]
    dist.all_gather(all_sizes, sizes)
    width = int(max(s.item() for s in all_sizes))
    padded = torch.full((width,), -1, dtype=flat.dtype, device=flat.device)
    padded[: flat.numel()] = flat
    gathered = [torch.empty_like(padded) for _ in range(ws)]
    dist.all_gather(gathered, padded)
    routes = torch.cat(gathered)
    routes = routes[routes >= 0].long()
    local = profile.experts // ws
    rows = torch.bincount(routes, minlength=profile.experts)[
        rank * local : (rank + 1) * local
    ]
    return {
        "1-32": int(((rows > 0) & (rows <= 32)).sum()),
        "33-64": int(((rows > 32) & (rows <= 64)).sum()),
        ">64": int((rows > 64).sum()),
        "single-block tail": int(((rows > 64) & ((rows - 1) % 64 < 32)).sum()),
        "max": int(rows.max()) if rows.numel() else 0,
    }


@pytest.mark.skipif(
    _WORLD_SIZE not in (4, 8) or not is_cdna4(),
    reason="requires torchrun with four or eight gfx950 GPUs",
)
@pytest.mark.parametrize("profile_name", ("dsv41_flash", "dsv41_flash_dspark"))
def test_distributed_petit_decode_variants_bit_exact(profile_name):
    """The decode variants change no output bit.

    The decode modes (PETIT_DECODE_REGIONS, forced on here: Stage1 reading
    the router's ids and weights instead of copies of them and quantizing
    the BF16 rows it pushes instead of a separate quantize launch; stage
    two's tickets in the stage-1 launch, each behind its own block's stage-1
    tiles, eight-wave stage-1 tiles taking one block by two W2 tiles a
    ticket; the dispatch's producer blocks pushing one row a wave, each row
    loaded ahead of the previous row's stores; stages one and two computing
    only the logical 2,304 intermediate columns of the zero-padded 2,560) and
    the shared W2 options (PETIT_SHARE_W2_REGIONS, forced on here: the fused
    eight-wave tickets take two blocks of one expert and load W2 once for
    both, and each fused ticket's weight loads are cached for an expert with
    several blocks, non-temporal for a lone one) must equal the default path
    bit for bit: eager,
    deferred routes, a captured graph replayed at (1, 1) and as a padded
    decode replay with the live pair. Served decode shapes (466 and 582 rows a
    rank, the mean live and DP-maximum rows of r2-trace5) are drawn from the
    recorded decode load, with dense random weights (every product nonzero)
    and with the sparse weights of the exact reference, which the default and
    the variants must also pass. The inputs include an all-zero row, an
    all-zero 32-value group and a row scaled by 2^-100, which the quantizer
    encodes specially.
    """
    profile = _PROFILES[profile_name]
    ws = _WORLD_SIZE
    if ws not in profile.world_sizes:
        pytest.skip(f"{profile_name} is not registered for EP{ws}")
    module = _petit_launch_module()
    rank, device = _rank_device()
    plan, layers = _variant_layers(profile, ws, rank, device)
    pair = petit.gluon_petit_live_requests(device)
    capacity = _capacity(profile, ws)
    # name: (the decode modes forced on)
    f12pdli = (True,)
    variants = {
        "default": (False,),
        # The served set f12pdli (r5-trace4): the decode modes.
        "decode_modes": f12pdli,
    }
    # ... and the shared W2 options forced (off above): the fused eight-wave
    # tickets of two blocks of one expert sharing W2, and each fused ticket's
    # weight-load cache policy from its expert's block count (the served set
    # since r6-w2).
    variants = {name: value + (False,) for name, value in variants.items()}
    variants["f12pdli_w2_wp"] = f12pdli + (True,)
    # PETIT_DECODE_VARIANTS=a,b,... runs only those variants beside "default".
    selected = os.environ.get("PETIT_DECODE_VARIANTS", "")
    if selected:
        names = [n for n in selected.split(",") if n]
        assert set(names) <= set(variants), sorted(set(names) - set(variants))
        variants = {n: v for n, v in variants.items() if n == "default" or n in names}
    print(f"[decode-variants] {profile_name} variants {','.join(variants)}")
    initial = (
        module.kDecodeModesForced,
        module.kShareW2Forced,
    )
    per_request = _DECODE_ROWS_PER_REQUEST
    served_live = [78, 97, 60, 91, 85, 97, 70, 64][:ws]

    try:
        cases = [
            ("served-466", [466] * ws, None),
            ("served-582", [582] * ws, 97),
            ("mixed", [1, 33, 64, 65, 0, 97, 466, 582][:ws], None),
        ]
        if ws == 4:
            # EP8's served rows an expert at EP4, where stage one's tile has
            # eight waves (the fused stage two's two-tile tickets).
            cases.append(("served-ep4-1164", [1164] * ws, None))
        for case, counts, padded_requests in cases:
            count = counts[rank]
            values = torch.arange(count * profile.hidden, device=device)
            x = (
                ((((values * 13 + rank * 7) % 127) - 63).float() * 4.0)
                .reshape(count, profile.hidden)
                .to(torch.bfloat16)
            )
            if count >= 3:
                x[0] = 0
                x[1, 96:128] = 0
                x[2] = (x[2].float() * 2.0**-100).to(torch.bfloat16)
            ids, weights = _served_decode_routing(count, rank, profile, device, 0)
            bins = _stage2_tickets(ids, profile, ws, rank)
            print(f"[decode-variants] rank {rank} {profile_name} {case} {bins}")
            for kind, layer in layers.items():
                outputs, persistent = {}, {}
                workspace = petit._get_workspace(
                    device, layer._moe_backend_state.profile
                )
                for name, (decode, share) in variants.items():
                    module.kDecodeModesForced = decode
                    module.kShareW2Forced = share
                    if count:
                        # The variant takes its path at this count.
                        solution = workspace.config._solution_id_for_tokens(count)
                        assert module.MegaMoEDecodeModes(solution, count) == decode
                        assert module.MegaMoEStage2Tile(solution, count) == (
                            "fused" if decode else "m32"
                        )
                        assert module.MegaMoEPipelinedDispatch(solution, count) == (
                            decode
                        )
                        # The shared-W2 tickets need the fused eight-wave tile.
                        assert module.MegaMoEStage2ShareW2(solution, count) == (
                            share
                            and decode
                            and module.MegaMoEStage1Tile(solution, count) == "m64_w8"
                        )
                        assert module.MegaMoEWeightPolicy(solution, count) == (
                            share and decode
                        )
                        # The weights are padded from the logical 2,304 columns
                        # to 2,560; the decode modes compute the 2,304 only.
                        assert workspace.config.logical_inter_dim == 2304
                        assert module.MegaMoEComputeInterDim(
                            solution, count, workspace.config.logical_inter_dim
                        ) == (2304 if decode else 0)
                        direct_inputs = petit._direct_route_inputs(
                            petit._slice_inputs(workspace.inputs, count), ids, weights
                        )
                        assert direct_inputs is not None
                        assert petit._fused_quant_tokens(
                            x[:count], count, profile.hidden
                        )

                    def call(rows, ids_now, weights_now, do_finalize=True):
                        out = kernel_moe_apply(
                            plan,
                            x[:rows],
                            layer,
                            x.new_empty((rows, 0)),
                            topk_weights=weights_now[:rows],
                            topk_ids=ids_now[:rows],
                            num_tokens_global=sum(counts),
                            max_num_tokens_per_gpu=max(counts),
                            do_finalize=do_finalize,
                            low_latency=None,
                            overlap_fn=None,
                            shared_input=None,
                            shared_weight=None,
                            shared_out=None,
                            routing_staged=False,
                        )
                        return out if do_finalize else out[0]

                    result = {
                        "eager": call(count, ids, weights).clone(),
                        "routes": call(count, ids, weights, False).clone(),
                    }
                    torch.cuda.synchronize()
                    dist.barrier()
                    graph = torch.cuda.CUDAGraph()
                    graph_ids, graph_weights = ids.clone(), weights.clone()
                    with torch.cuda.graph(graph):
                        captured = call(count, graph_ids, graph_weights)
                    graph.replay()
                    result["replay"] = captured.clone()
                    persistent[name] = _writes_persistent_rows(captured, device)
                    if padded_requests is not None:
                        live = served_live[rank]
                        pair[0].fill_(live)
                        pair[1].fill_(padded_requests)
                        try:
                            graph.replay()
                            result["padded-replay"] = captured.clone()
                        finally:
                            pair.fill_(1)
                        result["live-eager"] = call(
                            live * per_request, ids, weights
                        ).clone()
                    torch.cuda.synchronize()
                    dist.barrier()
                    del graph
                    outputs[name] = result
                base = outputs["default"]

                def check():
                    for name in variants:
                        for key, value in outputs[name].items():
                            torch.testing.assert_close(
                                value, base[key], atol=0, rtol=0, msg=f"{name} {key}"
                            )
                        got = outputs[name]
                        torch.testing.assert_close(
                            got["replay"], got["eager"], atol=0, rtol=0
                        )
                        if padded_requests is not None:
                            live_rows = served_live[rank] * per_request
                            torch.testing.assert_close(
                                got["padded-replay"][:live_rows],
                                got["live-eager"],
                                atol=0,
                                rtol=0,
                            )
                            filler = got["padded-replay"][live_rows:]
                            if persistent[name]:
                                # The persistent output rows launch no
                                # zeroing: the filler rows keep what the
                                # full replay just before wrote there.
                                torch.testing.assert_close(
                                    filler,
                                    got["replay"][live_rows:],
                                    atol=0,
                                    rtol=0,
                                )
                            else:
                                assert torch.count_nonzero(filler) == 0
                    assert torch.isfinite(base["eager"]).all()
                    if kind == "sparse" and count:
                        expected = _reference(x, ids, weights, profile)
                        for name in variants:
                            torch.testing.assert_close(
                                outputs[name]["eager"], expected, atol=2e-6, rtol=8e-3
                            )

                _check_all_ranks(device, check)
                dist.barrier()
    finally:
        (
            module.kDecodeModesForced,
            module.kShareW2Forced,
        ) = initial
    assert pair.tolist() == [1, 1]


@pytest.mark.skipif(
    _WORLD_SIZE not in (4, 8) or not is_cdna4(),
    reason="requires torchrun with four or eight gfx950 GPUs",
)
@pytest.mark.parametrize("profile_name", ("dsv41_flash",))
def test_distributed_petit_prompt_logical_width_bit_exact(profile_name):
    """The prompt rows' logical width changes no output bit.

    Calls of more than 1,024 rows a rank, which the decode modes leave to
    main's kernels, computing only the logical 2,304 intermediate columns of
    the zero-padded 2,560 (PETIT_PROMPT_LOGICAL_WIDTH_REGIONS, forced on
    here: 9 stage-1 tiles a block and 9 stage-2 K steps, stage two in its own
    launch) must equal main's kernels bit for bit, reduced and as routes,
    with dense random weights and with the sparse weights of the exact
    reference, which both must also pass; ranks of one call may differ in
    rows and so in width (a rank at 1,024 rows or fewer takes the decode
    modes' table at EP8, main's at EP4).
    """
    profile = _PROFILES[profile_name]
    ws = _WORLD_SIZE
    if ws not in profile.world_sizes:
        pytest.skip(f"{profile_name} is not registered for EP{ws}")
    module = _petit_launch_module()
    rank, device = _rank_device()
    plan, layers = _variant_layers(profile, ws, rank, device)
    capacity = _capacity(profile, ws)
    initial = (module.kDecodeModesForced, module.kPromptLogicalWidthForced)

    try:
        module.kDecodeModesForced = None
        cases = [
            ("prompt-1025", [1025] * ws),
            ("prompt-4096", [4096] * ws),
            ("mixed", [4096, 1025, 0, 1164, 466, 2048, 1, 3000][:ws]),
        ]
        for case, counts in cases:
            count = counts[rank]
            assert max(counts) <= capacity, (case, capacity)
            values = torch.arange(count * profile.hidden, device=device)
            x = (
                ((((values * 13 + rank * 7) % 127) - 63).float() * 4.0)
                .reshape(count, profile.hidden)
                .to(torch.bfloat16)
            )
            if count >= 3:
                x[0] = 0
                x[1, 96:128] = 0
                x[2] = (x[2].float() * 2.0**-100).to(torch.bfloat16)
            ids, weights = _routing(count, rank, profile, ws, device)
            for kind, layer in layers.items():
                outputs = {}
                workspace = petit._get_workspace(
                    device, layer._moe_backend_state.profile
                )
                assert workspace.config.logical_inter_dim == 2304
                for name, forced in (("main", False), ("logical_width", True)):
                    module.kPromptLogicalWidthForced = forced
                    if count > 1024:
                        solution = workspace.config._solution_id_for_tokens(count)
                        assert not module.MegaMoEDecodeModes(solution, count)
                        assert module.MegaMoEStage2Tile(solution, count) == "m32"
                        assert module.MegaMoEComputeInterDim(
                            solution, count, workspace.config.logical_inter_dim
                        ) == (2304 if forced else 0)

                    def call(do_finalize=True):
                        out = kernel_moe_apply(
                            plan,
                            x,
                            layer,
                            x.new_empty((count, 0)),
                            topk_weights=weights,
                            topk_ids=ids,
                            num_tokens_global=sum(counts),
                            max_num_tokens_per_gpu=max(counts),
                            do_finalize=do_finalize,
                            low_latency=None,
                            overlap_fn=None,
                            shared_input=None,
                            shared_weight=None,
                            shared_out=None,
                            routing_staged=False,
                        )
                        return out if do_finalize else out[0]

                    outputs[name] = {
                        "eager": call().clone(),
                        "routes": call(False).clone(),
                    }
                    torch.cuda.synchronize()
                    dist.barrier()
                base = outputs["main"]

                def check():
                    for key, value in outputs["logical_width"].items():
                        torch.testing.assert_close(
                            value, base[key], atol=0, rtol=0, msg=f"{case} {key}"
                        )
                    assert torch.isfinite(base["eager"]).all()
                    if kind == "sparse" and count:
                        expected = _reference(x, ids, weights, profile)
                        for name in outputs:
                            torch.testing.assert_close(
                                outputs[name]["eager"], expected, atol=2e-6, rtol=8e-3
                            )

                _check_all_ranks(device, check)
                dist.barrier()
    finally:
        module.kDecodeModesForced, module.kPromptLogicalWidthForced = initial


@pytest.mark.skipif(
    _WORLD_SIZE not in (4, 8) or not is_cdna4(),
    reason="requires torchrun with four or eight gfx950 GPUs",
)
@pytest.mark.parametrize("profile_name", ("dsv41_flash",))
def test_distributed_petit_prompt_stage2_bit_exact(profile_name):
    """The prompt rows' stage two changes no output bit.

    Calls of more than 1,024 rows a rank, which the decode modes leave to
    main's kernels, running their separate stage-2 launch with batched
    route-output stores on a resident grid of 4 CTAs a CU at 4 waves an EU
    (PETIT_PROMPT_STAGE2_REGIONS, forced on here), must equal main's stage
    two bit for bit, reduced and as routes, with dense random weights and with
    the sparse weights of the exact reference, which both must also pass; at
    the padded width and at the prompt rows' logical width; ranks of one call
    may differ in rows and so in stage two (a rank at 1,024 rows or fewer takes
    the decode modes' table at EP8, main's at EP4).
    """
    profile = _PROFILES[profile_name]
    ws = _WORLD_SIZE
    if ws not in profile.world_sizes:
        pytest.skip(f"{profile_name} is not registered for EP{ws}")
    module = _petit_launch_module()
    rank, device = _rank_device()
    plan, layers = _variant_layers(profile, ws, rank, device)
    capacity = _capacity(profile, ws)
    initial = (
        module.kDecodeModesForced,
        module.kPromptLogicalWidthForced,
        module.kPromptStage2Forced,
    )

    try:
        module.kDecodeModesForced = None
        cases = [
            ("prompt-1025", [1025] * ws),
            ("prompt-4096", [4096] * ws),
            ("mixed", [4096, 1025, 0, 1164, 466, 2048, 1, 3000][:ws]),
        ]
        for case, counts in cases:
            count = counts[rank]
            assert max(counts) <= capacity, (case, capacity)
            values = torch.arange(count * profile.hidden, device=device)
            x = (
                ((((values * 13 + rank * 7) % 127) - 63).float() * 4.0)
                .reshape(count, profile.hidden)
                .to(torch.bfloat16)
            )
            if count >= 3:
                x[0] = 0
                x[1, 96:128] = 0
                x[2] = (x[2].float() * 2.0**-100).to(torch.bfloat16)
            ids, weights = _routing(count, rank, profile, ws, device)
            for kind, layer in layers.items():
                workspace = petit._get_workspace(
                    device, layer._moe_backend_state.profile
                )
                for width in (False, True):
                    module.kPromptLogicalWidthForced = width
                    outputs = {}
                    for name, forced in (("main", False), ("prompt_stage2", True)):
                        module.kPromptStage2Forced = forced
                        if count > 1024:
                            solution = workspace.config._solution_id_for_tokens(count)
                            assert not module.MegaMoEDecodeModes(solution, count)
                            assert module.MegaMoEStage2Tile(solution, count) == "m32"
                            assert module.MegaMoEPromptStage2(solution, count) is forced

                        def call(do_finalize=True):
                            out = kernel_moe_apply(
                                plan,
                                x,
                                layer,
                                x.new_empty((count, 0)),
                                topk_weights=weights,
                                topk_ids=ids,
                                num_tokens_global=sum(counts),
                                max_num_tokens_per_gpu=max(counts),
                                do_finalize=do_finalize,
                                low_latency=None,
                                overlap_fn=None,
                                shared_input=None,
                                shared_weight=None,
                                shared_out=None,
                                routing_staged=False,
                            )
                            return out if do_finalize else out[0]

                        outputs[name] = {
                            "eager": call().clone(),
                            "routes": call(False).clone(),
                        }
                        torch.cuda.synchronize()
                        dist.barrier()
                    base = outputs["main"]

                    def check():
                        for key, value in outputs["prompt_stage2"].items():
                            torch.testing.assert_close(
                                value,
                                base[key],
                                atol=0,
                                rtol=0,
                                msg=f"{case} {kind} width={width} {key}",
                            )
                        assert torch.isfinite(base["eager"]).all()
                        if kind == "sparse" and count:
                            expected = _reference(x, ids, weights, profile)
                            for name in outputs:
                                torch.testing.assert_close(
                                    outputs[name]["eager"],
                                    expected,
                                    atol=2e-6,
                                    rtol=8e-3,
                                )

                    _check_all_ranks(device, check)
                    dist.barrier()
    finally:
        (
            module.kDecodeModesForced,
            module.kPromptLogicalWidthForced,
            module.kPromptStage2Forced,
        ) = initial


@pytest.mark.skipif(
    _WORLD_SIZE not in (4, 8) or not is_cdna4(),
    reason="requires torchrun with four or eight gfx950 GPUs",
)
@pytest.mark.parametrize("profile_name", ("dsv41_flash",))
def test_distributed_petit_prompt_combine_bit_exact(profile_name):
    """The prompt rows' combine changes no output bit.

    Calls of more than 1,024 rows a rank, which the decode modes leave to
    main's kernels, running their combine on every CU with unrolled route
    reads (PETIT_PROMPT_COMBINE_REGIONS, forced on here), must equal main's
    combine bit for bit, reduced and as routes, with dense random weights and
    with the sparse weights of the exact reference, which both must also
    pass; with main's stage two and P6s2's (PETIT_PROMPT_STAGE2_REGIONS), and
    with main's BF16 route rows and P6r's 8-bit ones
    (PETIT_PROMPT_ROUTE_I8_REGIONS), the pair compared with the same stage
    two and the same rows. Ranks of one call may differ in rows and so in
    combine (a rank at 1,024 rows or fewer takes the decode modes' fused
    launch and main's combine at EP8, an empty rank main's combine), and the
    calls alternate the two combines, whose grid syncs share one counter.
    """
    profile = _PROFILES[profile_name]
    ws = _WORLD_SIZE
    if ws not in profile.world_sizes:
        pytest.skip(f"{profile_name} is not registered for EP{ws}")
    module = _petit_launch_module()
    rank, device = _rank_device()
    plan, layers = _variant_layers(profile, ws, rank, device)
    capacity = _capacity(profile, ws)
    initial = (
        module.kDecodeModesForced,
        module.kPromptStage2Forced,
        module.kPromptRouteI8Forced,
        module.kPromptCombineForced,
    )

    try:
        module.kDecodeModesForced = None
        cases = [
            ("prompt-1025", [1025] * ws),
            ("prompt-4096", [4096] * ws),
            ("mixed", [4096, 1025, 0, 1164, 466, 2048, 1, 3000][:ws]),
        ]
        for case, counts in cases:
            count = counts[rank]
            assert max(counts) <= capacity, (case, capacity)
            values = torch.arange(count * profile.hidden, device=device)
            x = (
                ((((values * 13 + rank * 7) % 127) - 63).float() * 4.0)
                .reshape(count, profile.hidden)
                .to(torch.bfloat16)
            )
            if count >= 3:
                x[0] = 0
                x[1, 96:128] = 0
                x[2] = (x[2].float() * 2.0**-100).to(torch.bfloat16)
            ids, weights = _routing(count, rank, profile, ws, device)
            for kind, layer in layers.items():
                workspace = petit._get_workspace(
                    device, layer._moe_backend_state.profile
                )
                for stage2, route_i8 in itertools.product((False, True), repeat=2):
                    module.kPromptStage2Forced = stage2
                    module.kPromptRouteI8Forced = route_i8
                    outputs = {}
                    for name, forced in (("main", False), ("prompt_combine", True)):
                        module.kPromptCombineForced = forced
                        if count > 1024:
                            solution = workspace.config._solution_id_for_tokens(count)
                            assert not module.MegaMoEDecodeModes(solution, count)
                            assert module.MegaMoEPromptStage2(solution, count) is stage2
                            assert module.MegaMoEPromptRouteI8(solution, count) is (
                                route_i8
                            )
                            assert module.MegaMoEPromptCombine(solution, count) is (
                                forced
                            )

                        def call(do_finalize=True):
                            out = kernel_moe_apply(
                                plan,
                                x,
                                layer,
                                x.new_empty((count, 0)),
                                topk_weights=weights,
                                topk_ids=ids,
                                num_tokens_global=sum(counts),
                                max_num_tokens_per_gpu=max(counts),
                                do_finalize=do_finalize,
                                low_latency=None,
                                overlap_fn=None,
                                shared_input=None,
                                shared_weight=None,
                                shared_out=None,
                                routing_staged=False,
                            )
                            return out if do_finalize else out[0]

                        outputs[name] = {
                            "eager": call().clone(),
                            "routes": call(False).clone(),
                        }
                        torch.cuda.synchronize()
                        dist.barrier()
                    base = outputs["main"]
                    label = f"{case} {kind} stage2={stage2} route_i8={route_i8}"

                    def check():
                        for key, value in outputs["prompt_combine"].items():
                            torch.testing.assert_close(
                                value,
                                base[key],
                                atol=0,
                                rtol=0,
                                msg=f"{label} {key}",
                            )
                        assert torch.isfinite(base["eager"]).all(), label
                        if kind == "sparse" and count and not route_i8:
                            expected = _reference(x, ids, weights, profile)
                            for name in outputs:
                                torch.testing.assert_close(
                                    outputs[name]["eager"],
                                    expected,
                                    atol=2e-6,
                                    rtol=8e-3,
                                )

                    _check_all_ranks(device, check)
                    dist.barrier()
    finally:
        (
            module.kDecodeModesForced,
            module.kPromptStage2Forced,
            module.kPromptRouteI8Forced,
            module.kPromptCombineForced,
        ) = initial


def _route_output_module():
    """Petit's route-output module (the 8-bit format's host references)."""
    petit._import_petit_kernel()
    import lib.moe.rocm.ops.mega_moe.route_output as route_output

    return route_output


@pytest.mark.skipif(
    _WORLD_SIZE not in (4, 8) or not is_cdna4(),
    reason="requires torchrun with four or eight gfx950 GPUs",
)
@pytest.mark.parametrize("profile_name", ("dsv41_flash",))
def test_distributed_petit_prompt_route_i8(profile_name):
    """8-bit route returns at prompt rows against main's BF16 returns.

    With PETIT_PROMPT_ROUTE_I8_REGIONS forced on, a rank whose call has more
    than 1,024 rows (which the decode modes leave to the separate stage two)
    gets its routes back as offset INT8 with an E8M0 scale a 32 columns; every
    other rank (the decode modes' fused stage two at 1,024 rows or fewer at
    EP8, an empty rank) gets main's BF16 rows, though its peers' and its own
    stage two are built to return 8-bit rows. Checked against main's kernels
    in the same process, reduced and as routes, with dense random weights and
    the sparse weights of the exact reference, with and without the prompt
    rows' stage two (P6s2):
    - a decode or empty rank's outputs equal main's bit for bit;
    - a prompt rank's routes equal main's BF16 routes quantized and
      dequantized by the host reference (RouteI8QuantizeReference /
      RouteI8DequantizeReference) bit for bit, and its reduced output their
      FP32 sum in top-k order (RouteI8CombineReference) bit for bit, with
      power-of-two route weights so that main's weighted BF16 rows are its
      routes times the weights exactly;
    - the tolerance against main's output: within the routes' half steps
      (RouteI8ErrorBound) and one BF16 rounding; for the sparse weights also
      against the exact reference, at main's tolerance plus that bound.
    Rows with an FP32-subnormal value (where the device may flush) are left
    to the tolerance checks; at least 99 % of a rank's rows (less 2) are
    checked bit for bit.
    """
    profile = _PROFILES[profile_name]
    ws = _WORLD_SIZE
    if ws not in profile.world_sizes:
        pytest.skip(f"{profile_name} is not registered for EP{ws}")
    module = _petit_launch_module()
    route_output = _route_output_module()
    rank, device = _rank_device()
    plan, layers = _variant_layers(profile, ws, rank, device)
    capacity = _capacity(profile, ws)
    initial = (
        module.kDecodeModesForced,
        module.kPromptStage2Forced,
        module.kPromptRouteI8Forced,
    )

    def bf16_ulp(value):
        magnitude = value.float().abs().clamp_min(2.0**-126)
        return torch.exp2(torch.floor(torch.log2(magnitude)) - 7)

    try:
        module.kDecodeModesForced = None
        cases = [
            ("prompt-1025", [1025] * ws),
            ("prompt-4096", [4096] * ws),
            ("mixed", [4096, 1025, 0, 1164, 466, 2048, 1, 3000][:ws]),
        ]
        for case, counts in cases:
            count = counts[rank]
            assert max(counts) <= capacity, (case, capacity)
            values = torch.arange(count * profile.hidden, device=device)
            x = (
                ((((values * 13 + rank * 7) % 127) - 63).float() * 4.0)
                .reshape(count, profile.hidden)
                .to(torch.bfloat16)
            )
            if count >= 3:
                x[0] = 0
                x[1, 96:128] = 0
                x[2] = (x[2].float() * 2.0**-20).to(torch.bfloat16)
            ids, _ = _routing(count, rank, profile, ws, device)
            token = torch.arange(count, device=device)[:, None]
            route = torch.arange(profile.top_k, device=device)[None, :]
            # Powers of two: main's weighted BF16 rows are its unweighted
            # routes times the weights exactly.
            weights = torch.exp2(-(1 + (token + 2 * route) % 3).float()).contiguous()
            for kind, layer in layers.items():
                for stage2 in (False, True):
                    module.kPromptStage2Forced = stage2
                    outputs = {}
                    selected = False
                    for name, forced in (("main", False), ("route_i8", True)):
                        module.kPromptRouteI8Forced = forced
                        workspace = petit._get_workspace(
                            device, layer._moe_backend_state.profile
                        )
                        if count:
                            solution = workspace.config._solution_id_for_tokens(count)
                            decoding = module.MegaMoEDecodeModes(solution, count)
                            selected = module.MegaMoEPromptRouteI8(solution, count)
                            assert selected is (forced and not decoding)
                            assert module.MegaMoERouteI8Capable(solution) is forced

                        def call(do_finalize=True):
                            out = kernel_moe_apply(
                                plan,
                                x,
                                layer,
                                x.new_empty((count, 0)),
                                topk_weights=weights,
                                topk_ids=ids,
                                num_tokens_global=sum(counts),
                                max_num_tokens_per_gpu=max(counts),
                                do_finalize=do_finalize,
                                low_latency=None,
                                overlap_fn=None,
                                shared_input=None,
                                shared_weight=None,
                                shared_out=None,
                                routing_staged=False,
                            )
                            return out if do_finalize else out[0]

                        outputs[name] = {
                            "eager": call().clone(),
                            "routes": call(False).clone(),
                        }
                        torch.cuda.synchronize()
                        dist.barrier()
                    main, r8 = outputs["main"], outputs["route_i8"]

                    def check():
                        label = f"{case} {kind} stage2={stage2} rows={count}"
                        assert torch.isfinite(main["eager"]).all(), label
                        assert torch.isfinite(r8["eager"]).all(), label
                        if not selected:
                            for key, value in r8.items():
                                torch.testing.assert_close(
                                    value, main[key], atol=0, rtol=0, msg=label
                                )
                            return
                        routes = main["routes"].reshape(
                            count, profile.top_k, profile.hidden
                        )
                        weighted = (routes.float() * weights[..., None]).to(
                            torch.bfloat16
                        )
                        normal = (
                            ~(
                                (weighted.float().abs() < 2.0**-126)
                                & (weighted.float() != 0)
                            )
                            .flatten(1)
                            .any(dim=1)
                        )
                        normal &= (
                            ~(
                                (routes.float().abs() < 2.0**-126)
                                & (routes.float() != 0)
                            )
                            .flatten(1)
                            .any(dim=1)
                        )
                        # Almost every row is checked bit for bit.
                        assert int(normal.sum()) >= 0.99 * count - 2, label
                        q, e = route_output.RouteI8QuantizeReference(routes)
                        expected_routes = route_output.RouteI8DequantizeReference(
                            q, e
                        ).to(torch.bfloat16)
                        got_routes = r8["routes"].reshape(routes.shape)
                        torch.testing.assert_close(
                            got_routes[normal],
                            expected_routes[normal],
                            atol=0,
                            rtol=0,
                            msg=label + " routes",
                        )
                        expected = route_output.RouteI8CombineReference(weighted)
                        torch.testing.assert_close(
                            r8["eager"][normal],
                            expected[normal],
                            atol=0,
                            rtol=0,
                            msg=label + " reduced",
                        )
                        bound = route_output.RouteI8ErrorBound(weighted)
                        limit = (
                            bound * (1 + 2.0**-10)
                            + bf16_ulp(r8["eager"])
                            + bf16_ulp(main["eager"])
                        )
                        diff = (r8["eager"].float() - main["eager"].float()).abs()
                        assert bool((diff <= limit).all()), (
                            label,
                            float((diff - limit).max()),
                        )
                        if kind == "sparse":
                            exact = _reference(x, ids, weights, profile).float()
                            far = (r8["eager"].float() - exact).abs()
                            assert bool(
                                (far <= limit + 2e-6 + 8e-3 * exact.abs()).all()
                            ), (label, float((far - limit).max()))

                    _check_all_ranks(device, check)
                    dist.barrier()
    finally:
        (
            module.kDecodeModesForced,
            module.kPromptStage2Forced,
            module.kPromptRouteI8Forced,
        ) = initial


# P6r-d's rows as the EP8 screen timed them (r2-scr3): the target's two
# geometries at 4,096-32,768 rows a rank.
_ROUTE_I8_SCREENED_ROWS = 4096, 32768


@pytest.mark.skipif(
    _WORLD_SIZE != 8 or not is_cdna4(),
    reason="requires torchrun with eight gfx950 GPUs",
)
@pytest.mark.parametrize("profile_name", ("dsv41_flash",))
def test_distributed_petit_prompt_route_i8_round(profile_name):
    """8-bit route returns built per round (P6r-d), with the rows on.

    PETIT_PROMPT_ROUTE_I8_REGIONS holds the screened rows (4,096-32,768 rows
    a rank of the target's two geometries) and the switch is unset; every
    rank passes the round's per-rank counts' maximum (max_num_tokens_per_gpu)
    as the dispatch does. Against main's kernels (the switch's "0") in the
    same process, with and without the prompt rows' stage two (P6s2):
    - a round mixing a rank in the rows with decode-sized and empty ranks:
      every rank's stage two (the fused one at decode rows) is built capable
      and only the rank in the rows flags its rows; that rank's output is
      within P6r's tolerance of main's (the routes' half steps,
      RouteI8ErrorBound, and a BF16 rounding of each), every other rank's
      equals main's bit for bit;
    - a decode-only round and a prompt-carrying round whose calls are all
      below the rows: every rank launches main's kernels (the Kernels
      keywords main passes, no route_i8_capable) and its output equals
      main's bit for bit;
    - startup's compile (kernel_warmup) with the rows on compiles every Petit
      kernel these rounds launch: none compiles while they run.
    """
    profile = _PROFILES[profile_name]
    ws = _WORLD_SIZE
    if ws not in profile.world_sizes:
        pytest.skip(f"{profile_name} is not registered for EP{ws}")
    module = _petit_launch_module()
    route_output = _route_output_module()
    rank, device = _rank_device()
    plan = _make_plan(profile, ws)
    layer = _TestMoeLayer(profile, ws, device)
    _weights(layer, profile, rank, ws)
    _dense_weights(layer, rank)
    kernel_moe_process_weights(plan, layer)
    capacity = _capacity(profile, ws)
    if capacity < _ROUTE_I8_SCREENED_ROWS[0]:
        pytest.skip(f"{profile_name} holds {capacity} rows a rank at EP{ws}")
    workspace = petit._get_workspace(device, layer._moe_backend_state.profile)
    table = module.PETIT_PROMPT_ROUTE_I8_REGIONS
    screened = module.RegionTable(
        name=table.name,
        switch=table.switch,
        rows=tuple(
            module.RegionRow(
                impl="route_i8",
                platform="gfx950",
                model="*",
                layout="ep8",
                rows=module.Span(*_ROUTE_I8_SCREENED_ROWS),
                shape=shape,
                evidence="test_distributed_petit_prompt_route_i8_round",
            )
            for shape in ((384, 6, 5120, 2560), (416, 6, 5120, 2560))
        ),
        forced_impl=table.forced_impl,
    )
    adapter_class = module.MegaMoESolutionAdapter
    kernels = adapter_class.Kernels
    initial = (
        module.kDecodeModesForced,
        module.kPromptStage2Forced,
        module.kPromptRouteI8Forced,
    )
    keywords = []

    def recorded_kernels(self, *args, **kwargs):
        keywords.append(dict(kwargs))
        return kernels(self, *args, **kwargs)

    def bf16_ulp(value):
        magnitude = value.float().abs().clamp_min(2.0**-126)
        return torch.exp2(torch.floor(torch.log2(magnitude)) - 7)

    lo = _ROUTE_I8_SCREENED_ROWS[0]
    cases = (
        ("mixed", [lo, 64, 466, 0, 1, 1024, 64, 466][:ws]),
        ("decode", [64, 466, 1024, 1, 0, 64, 466, 1024][:ws]),
        ("prompt-below", [lo - 1, 2048, 1025, 466, 0, 64, 3000, 1164][:ws]),
    )
    inputs = {}
    for case, counts in cases:
        count = counts[rank]
        values = torch.arange(count * profile.hidden, device=device)
        x = (
            ((((values * 13 + rank * 7) % 127) - 63).float() * 4.0)
            .reshape(count, profile.hidden)
            .to(torch.bfloat16)
        )
        ids, _ = _routing(count, rank, profile, ws, device)
        token = torch.arange(count, device=device)[:, None]
        route = torch.arange(profile.top_k, device=device)[None, :]
        # Powers of two: main's weighted BF16 rows are its unweighted routes
        # times the weights exactly.
        weights = torch.exp2(-(1 + (token + 2 * route) % 3).float()).contiguous()
        inputs[case] = counts, x, ids, weights

    def call(case, do_finalize=True):
        counts, x, ids, weights = inputs[case]
        out = kernel_moe_apply(
            plan,
            x,
            layer,
            x.new_empty((counts[rank], 0)),
            topk_weights=weights,
            topk_ids=ids,
            num_tokens_global=sum(counts),
            max_num_tokens_per_gpu=max(counts),
            do_finalize=do_finalize,
            low_latency=None,
            overlap_fn=None,
            shared_input=None,
            shared_weight=None,
            shared_out=None,
            routing_staged=False,
        )
        out = out if do_finalize else out[0]
        torch.cuda.synchronize()
        dist.barrier()
        return out.clone()

    compiled = []
    previous = triton.knobs.runtime.jit_cache_hook

    def cache_hook(**kwargs):
        if kwargs["fn"].name in _PETIT_KERNELS | {"MegaMoEStage12"}:
            compiled.append((kwargs["fn"].name, kwargs["key"]))
        return previous(**kwargs) if previous is not None else None

    try:
        module.PETIT_PROMPT_ROUTE_I8_REGIONS = screened
        adapter_class.Kernels = recorded_kernels
        module.kDecodeModesForced = None
        for stage2 in (False, True):
            module.kPromptStage2Forced = stage2
            # Startup's compile with the rows on (the switch unset).
            module.kPromptRouteI8Forced = None
            workspace.variants_compiled = False
            with kernel_warmup(enabled=True):
                call("decode")
            assert workspace.variants_compiled
            outputs = {}
            triton.knobs.runtime.jit_cache_hook = cache_hook
            try:
                for case, _ in cases:
                    del keywords[:]
                    outputs[case, "rows"] = call(case)
                    outputs[case, "rows-keywords"] = list(keywords)
            finally:
                triton.knobs.runtime.jit_cache_hook = previous
            label = f"stage2={stage2} rank={rank}"
            _check_all_ranks(device, lambda: _no_compiles(compiled, label))
            module.kPromptRouteI8Forced = False
            for case, _ in cases:
                del keywords[:]
                outputs[case, "main"] = call(case)
                outputs[case, "main-keywords"] = list(keywords)
            outputs["mixed", "main-routes"] = call("mixed", do_finalize=False)

            def check():
                for case, counts in cases:
                    count = counts[rank]
                    in_rows = lo <= count <= _ROUTE_I8_SCREENED_ROWS[1]
                    tag = f"{case} {label} rows={count}"
                    main, rows = outputs[case, "main"], outputs[case, "rows"]
                    main_kw = outputs[case, "main-keywords"]
                    rows_kw = outputs[case, "rows-keywords"]
                    assert rows_kw and len(rows_kw) == len(main_kw), tag
                    assert torch.isfinite(rows).all(), tag
                    if case != "mixed":
                        # main's kernels and outputs
                        assert rows_kw == main_kw, tag
                        assert not any("route_i8_capable" in k for k in rows_kw)
                        torch.testing.assert_close(rows, main, atol=0, rtol=0, msg=tag)
                        continue
                    # every rank's stage two capable, the rank in the rows flagged
                    assert all(k.get("route_i8_capable") for k in rows_kw), tag
                    assert all(bool(k.get("route_i8")) is in_rows for k in rows_kw)
                    stripped = [
                        {
                            k: v
                            for k, v in kw.items()
                            if k not in ("route_i8", "route_i8_capable")
                        }
                        for kw in rows_kw
                    ]
                    assert stripped == main_kw, tag
                    if not in_rows:
                        torch.testing.assert_close(rows, main, atol=0, rtol=0, msg=tag)
                        continue
                    _, _, _, weights = inputs[case]
                    routes = outputs[case, "main-routes"].reshape(
                        count, profile.top_k, profile.hidden
                    )
                    weighted = (routes.float() * weights[..., None]).to(torch.bfloat16)
                    bound = route_output.RouteI8ErrorBound(weighted)
                    limit = bound * (1 + 2.0**-10) + bf16_ulp(rows) + bf16_ulp(main)
                    diff = (rows.float() - main.float()).abs()
                    assert bool((diff <= limit).all()), (
                        tag,
                        float((diff - limit).max()),
                    )

            _check_all_ranks(device, check)
            dist.barrier()
    finally:
        triton.knobs.runtime.jit_cache_hook = previous
        adapter_class.Kernels = kernels
        module.PETIT_PROMPT_ROUTE_I8_REGIONS = table
        (
            module.kDecodeModesForced,
            module.kPromptStage2Forced,
            module.kPromptRouteI8Forced,
        ) = initial
        workspace.variants_compiled = False


def _no_compiles(compiled, label):
    assert not compiled, f"{label} compiled Petit kernels in serving: {compiled}"


@pytest.mark.skipif(
    _WORLD_SIZE not in (4, 8) or not is_cdna4(),
    reason="requires torchrun with four or eight gfx950 GPUs",
)
@pytest.mark.parametrize("profile_name", ("dsv41_flash",))
def test_distributed_petit_prompt_stage1_m128_bit_exact(profile_name):
    """The prompt rows' 128-row stage-1 tile changes no output bit.

    Calls of more than 1,024 rows a rank, which the decode modes leave to
    main's kernels, running stage one on 128-row by 128-column tickets
    claimed by XCD and column tile (PETIT_PROMPT_STAGE1_M128_REGIONS, forced
    on here) and stage two waiting for its 128-column tiles, must equal
    main's 64-row tiles bit for bit, reduced and as routes, with dense
    random weights and with the sparse weights of the exact reference, which
    both must also pass (with BF16 returns); at the padded width and at the
    prompt rows' logical width; with P6s2's stage two and P6r's 8-bit
    returns off and on (each the same in both runs); ranks of one call may
    differ in rows and so in tile (a rank at 1,024 rows or fewer takes the
    decode modes' table at EP8, main's 64-row tile at EP4). The 4,096-row
    case holds more than 16 blocks of 128 rows a rank (whole claim groups)
    and the 1,025-row case fewer than 128 rows an expert (one partial block).
    """
    profile = _PROFILES[profile_name]
    ws = _WORLD_SIZE
    if ws not in profile.world_sizes:
        pytest.skip(f"{profile_name} is not registered for EP{ws}")
    module = _petit_launch_module()
    rank, device = _rank_device()
    plan, layers = _variant_layers(profile, ws, rank, device)
    capacity = _capacity(profile, ws)
    initial = (
        module.kDecodeModesForced,
        module.kPromptLogicalWidthForced,
        module.kPromptStage2Forced,
        module.kPromptRouteI8Forced,
        module.kPromptStage1M128Forced,
    )

    try:
        module.kDecodeModesForced = None
        cases = [
            ("prompt-1025", [1025] * ws),
            ("prompt-4096", [4096] * ws),
            ("mixed", [4096, 1025, 0, 1164, 466, 2048, 1, 3000][:ws]),
        ]
        settings = [
            (width, stage2, route_i8)
            for width in (False, True)
            for stage2, route_i8 in ((False, False), (True, True))
        ]
        for case, counts in cases:
            count = counts[rank]
            assert max(counts) <= capacity, (case, capacity)
            values = torch.arange(count * profile.hidden, device=device)
            x = (
                ((((values * 13 + rank * 7) % 127) - 63).float() * 4.0)
                .reshape(count, profile.hidden)
                .to(torch.bfloat16)
            )
            if count >= 3:
                x[0] = 0
                x[1, 96:128] = 0
                x[2] = (x[2].float() * 2.0**-100).to(torch.bfloat16)
            ids, weights = _routing(count, rank, profile, ws, device)
            for kind, layer in layers.items():
                workspace = petit._get_workspace(
                    device, layer._moe_backend_state.profile
                )
                for width, stage2, route_i8 in settings:
                    module.kPromptLogicalWidthForced = width
                    module.kPromptStage2Forced = stage2
                    module.kPromptRouteI8Forced = route_i8
                    outputs = {}
                    for name, forced in (("main", False), ("m128", True)):
                        module.kPromptStage1M128Forced = forced
                        if count > 1024:
                            solution = workspace.config._solution_id_for_tokens(count)
                            assert not module.MegaMoEDecodeModes(solution, count)
                            assert module.MegaMoEStage1Tile(solution, count) == "m64_w8"
                            assert (
                                module.MegaMoEPromptStage1M128(solution, count)
                                is forced
                            )
                            assert module.MegaMoEPromptStage2(solution, count) is stage2
                            assert (
                                module.MegaMoEPromptRouteI8(solution, count) is route_i8
                            )

                        def call(do_finalize=True):
                            out = kernel_moe_apply(
                                plan,
                                x,
                                layer,
                                x.new_empty((count, 0)),
                                topk_weights=weights,
                                topk_ids=ids,
                                num_tokens_global=sum(counts),
                                max_num_tokens_per_gpu=max(counts),
                                do_finalize=do_finalize,
                                low_latency=None,
                                overlap_fn=None,
                                shared_input=None,
                                shared_weight=None,
                                shared_out=None,
                                routing_staged=False,
                            )
                            return out if do_finalize else out[0]

                        outputs[name] = {
                            "eager": call().clone(),
                            "routes": call(False).clone(),
                        }
                        torch.cuda.synchronize()
                        dist.barrier()
                    base = outputs["main"]
                    tag = f"{case} {kind} width={width} ps2={stage2} r8={route_i8}"

                    def check():
                        for key, value in outputs["m128"].items():
                            torch.testing.assert_close(
                                value, base[key], atol=0, rtol=0, msg=f"{tag} {key}"
                            )
                        assert torch.isfinite(base["eager"]).all()
                        if kind == "sparse" and count and not route_i8:
                            expected = _reference(x, ids, weights, profile)
                            for name in outputs:
                                torch.testing.assert_close(
                                    outputs[name]["eager"],
                                    expected,
                                    atol=2e-6,
                                    rtol=8e-3,
                                )

                    _check_all_ranks(device, check)
                    dist.barrier()
    finally:
        (
            module.kDecodeModesForced,
            module.kPromptLogicalWidthForced,
            module.kPromptStage2Forced,
            module.kPromptRouteI8Forced,
            module.kPromptStage1M128Forced,
        ) = initial


_EARLY_STAGE2_SETS = ((2, 7), (8, 4), (2, 16))


def _early_stage2_switches(module):
    return (
        module.kDecodeModesForced,
        module.kPromptLogicalWidthForced,
        module.kPromptStage2Forced,
        module.kPromptRouteI8Forced,
        module.kPromptStage1M128Forced,
        module.kPromptCombineForced,
        module.kPromptEarlyStage2Forced,
        module.kPromptEarlyStage2Set,
    )


def _set_early_stage2_switches(module, values):
    (
        module.kDecodeModesForced,
        module.kPromptLogicalWidthForced,
        module.kPromptStage2Forced,
        module.kPromptRouteI8Forced,
        module.kPromptStage1M128Forced,
        module.kPromptCombineForced,
        module.kPromptEarlyStage2Forced,
        module.kPromptEarlyStage2Set,
    ) = values


def _wait_or_hang(event, seconds: float, what: str) -> None:
    """Poll ``event`` until it completes, failing as a hang after ``seconds``
    (a launch whose CTAs wait on work no CTA will do never completes)."""
    deadline = time.monotonic() + seconds
    while not event.query():
        if time.monotonic() > deadline:
            raise AssertionError(f"{what}: not complete after {seconds} s (hang)")
        time.sleep(0.01)


@pytest.mark.skipif(
    _WORLD_SIZE not in (4, 8) or not is_cdna4(),
    reason="requires torchrun with four or eight gfx950 GPUs",
)
@pytest.mark.parametrize("profile_name", ("dsv41_flash", "dsv41_flash_r32"))
def test_distributed_petit_prompt_early_stage2_bit_exact(profile_name):
    """The prompt rows' early stage two changes no output bit.

    Calls of more than 1,024 rows a rank, which the decode modes leave to
    main's kernels, running stage-two tickets inside the stage-1 launch
    (MegaMoEStage1Early: early CTAs past P/16 of the stage-1 tickets, every
    CTA past its stage one while the rank's stage one runs) and the rest in
    the claimed stage-2 launch (PETIT_PROMPT_EARLY_STAGE2_REGIONS, forced on
    here, with three early sets: the reference's (2, 7), a small set (8, 4)
    and the tail only (2, 16)), must equal main's three launches bit for
    bit, reduced and as routes, with dense random weights and with the
    sparse weights of the exact reference, which both must also pass (with
    BF16 returns); with P6s2's stage two, P6r's 8-bit returns, P6f-1's
    combine and P6f-3's 128-row stage-1 tile off and on (each the same in
    both runs); ranks of one call may differ in rows (a rank at 1,024 rows or
    fewer takes the decode modes at EP8, an empty rank none). The 16,384-row
    case gives every CTA many stage-two tickets inside the stage-1 launch.
    """
    profile = _PROFILES[profile_name]
    ws = _WORLD_SIZE
    if ws not in profile.world_sizes:
        pytest.skip(f"{profile_name} is not registered for EP{ws}")
    module = _petit_launch_module()
    rank, device = _rank_device()
    plan, layers = _variant_layers(profile, ws, rank, device)
    capacity = _capacity(profile, ws)
    initial = _early_stage2_switches(module)

    try:
        module.kDecodeModesForced = None
        module.kPromptLogicalWidthForced = False
        cases = [
            ("prompt-1025", [1025] * ws),
            ("prompt-4096", [4096] * ws),
            ("prompt-16384", [16384] * ws),
            ("mixed", [4096, 1025, 0, 1164, 466, 2048, 1, 3000][:ws]),
        ]
        # (P6s2, P6r, P6f-3, P6f-1)
        settings = (
            (False, False, False, False),
            (True, True, False, True),
            (True, True, True, True),
            (False, False, True, False),
        )
        for case, counts in cases:
            count = counts[rank]
            assert max(counts) <= capacity, (case, capacity)
            values = torch.arange(count * profile.hidden, device=device)
            x = (
                ((((values * 13 + rank * 7) % 127) - 63).float() * 4.0)
                .reshape(count, profile.hidden)
                .to(torch.bfloat16)
            )
            if count >= 3:
                x[0] = 0
                x[1, 96:128] = 0
                x[2] = (x[2].float() * 2.0**-100).to(torch.bfloat16)
            ids, weights = _routing(count, rank, profile, ws, device)
            for kind, layer in layers.items():
                if case == "prompt-16384" and kind == "sparse":
                    continue
                for stage2, route_i8, m128, combine in settings:
                    module.kPromptStage2Forced = stage2
                    module.kPromptRouteI8Forced = route_i8
                    module.kPromptStage1M128Forced = m128
                    module.kPromptCombineForced = combine
                    outputs = {}
                    runs = [("main", False, None)] + [
                        (f"es2-{k}-{p}", True, (k, p)) for k, p in _EARLY_STAGE2_SETS
                    ]
                    for name, forced, early_set in runs:
                        module.kPromptEarlyStage2Forced = forced
                        if early_set is not None:
                            module.kPromptEarlyStage2Set = early_set
                        if count > 1024:
                            workspace = petit._get_workspace(
                                device, layer._moe_backend_state.profile
                            )
                            solution = workspace.config._solution_id_for_tokens(count)
                            assert not module.MegaMoEDecodeModes(solution, count)
                            assert (
                                module.MegaMoEPromptEarlyStage2(solution, count)
                                is forced
                            )
                            assert module.MegaMoEPromptStage2(solution, count) is stage2
                            assert (
                                module.MegaMoEPromptRouteI8(solution, count) is route_i8
                            )
                            assert (
                                module.MegaMoEPromptStage1M128(solution, count) is m128
                            )
                            assert (
                                module.MegaMoEPromptCombine(solution, count) is combine
                            )

                        def call(do_finalize=True):
                            out = kernel_moe_apply(
                                plan,
                                x,
                                layer,
                                x.new_empty((count, 0)),
                                topk_weights=weights,
                                topk_ids=ids,
                                num_tokens_global=sum(counts),
                                max_num_tokens_per_gpu=max(counts),
                                do_finalize=do_finalize,
                                low_latency=None,
                                overlap_fn=None,
                                shared_input=None,
                                shared_weight=None,
                                shared_out=None,
                                routing_staged=False,
                            )
                            return out if do_finalize else out[0]

                        outputs[name] = {
                            "eager": call().clone(),
                            "routes": call(False).clone(),
                        }
                        done = torch.cuda.Event()
                        done.record()
                        _wait_or_hang(done, 300.0, f"{case} {kind} {name}")
                        dist.barrier()
                    base = outputs["main"]
                    tag = (
                        f"{case} {kind} ps2={stage2} r8={route_i8} m128={m128} "
                        f"pc={combine}"
                    )

                    def check():
                        for name, output in outputs.items():
                            for key, value in output.items():
                                torch.testing.assert_close(
                                    value,
                                    base[key],
                                    atol=0,
                                    rtol=0,
                                    msg=f"{tag} {name} {key}",
                                )
                        assert torch.isfinite(base["eager"]).all()
                        if kind == "sparse" and count and not route_i8:
                            expected = _reference(x, ids, weights, profile)
                            for name in outputs:
                                torch.testing.assert_close(
                                    outputs[name]["eager"],
                                    expected,
                                    atol=2e-6,
                                    rtol=8e-3,
                                )

                    _check_all_ranks(device, check)
                    dist.barrier()
    finally:
        _set_early_stage2_switches(module, initial)


@pytest.mark.skipif(
    _WORLD_SIZE not in (4, 8) or not is_cdna4(),
    reason="requires torchrun with four or eight gfx950 GPUs",
)
@pytest.mark.parametrize("profile_name", ("dsv41_flash", "dsv41_flash_r32"))
def test_distributed_petit_prompt_early_stage2_many_launches(profile_name):
    """The early stage two neither hangs nor drifts over many launches.

    Its waits all sit inside the stage-1 launch (stage-two tickets behind
    their blocks' stage-1 tiles, early CTAs leaving stage one, the done count
    the claimed stage-2 launch resets), so a missed reset or a stranded
    ticket would show as a launch that never completes or a later call that
    differs. Here, with the reference's early set and P6s2, P6r, P6f-1 and
    P6f-3 on: 64 eager calls back to back with no synchronization between
    them, then a CUDA graph of 8 calls captured and replayed 32 times; every
    stream point must complete within its limit (else: a hang), and every
    output equal the main path's eager output bit for bit.
    """
    profile = _PROFILES[profile_name]
    ws = _WORLD_SIZE
    if ws not in profile.world_sizes:
        pytest.skip(f"{profile_name} is not registered for EP{ws}")
    module = _petit_launch_module()
    rank, device = _rank_device()
    plan = _make_plan(profile, ws)
    layer = _TestMoeLayer(profile, ws, device)
    _weights(layer, profile, rank, ws)
    _dense_weights(layer, rank)
    kernel_moe_process_weights(plan, layer)
    initial = _early_stage2_switches(module)
    counts = [4096, 1025, 0, 1164, 466, 2048, 1, 3000][:ws]
    count = counts[rank]
    values = torch.arange(count * profile.hidden, device=device)
    x = (
        ((((values * 13 + rank * 7) % 127) - 63).float() * 4.0)
        .reshape(count, profile.hidden)
        .to(torch.bfloat16)
    )
    ids, weights = _routing(count, rank, profile, ws, device)

    def call():
        return kernel_moe_apply(
            plan,
            x,
            layer,
            x.new_empty((count, 0)),
            topk_weights=weights,
            topk_ids=ids,
            num_tokens_global=sum(counts),
            max_num_tokens_per_gpu=max(counts),
            do_finalize=True,
            low_latency=None,
            overlap_fn=None,
            shared_input=None,
            shared_weight=None,
            shared_out=None,
            routing_staged=False,
        )

    try:
        module.kDecodeModesForced = None
        module.kPromptLogicalWidthForced = False
        module.kPromptStage2Forced = True
        module.kPromptRouteI8Forced = True
        module.kPromptStage1M128Forced = True
        module.kPromptCombineForced = True
        module.kPromptEarlyStage2Forced = False
        expected = call().clone()
        torch.cuda.synchronize()
        dist.barrier()
        module.kPromptEarlyStage2Forced = True
        module.kPromptEarlyStage2Set = module.kPromptEarlyStage2DefaultSet
        eager = [call() for _ in range(64)]
        done = torch.cuda.Event()
        done.record()
        _wait_or_hang(done, 600.0, "64 eager calls")
        dist.barrier()
        for i, out in enumerate(eager):
            torch.testing.assert_close(out, expected, atol=0, rtol=0, msg=f"eager {i}")
        del eager
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = [call() for _ in range(8)]
        for replay in range(32):
            graph.replay()
            done = torch.cuda.Event()
            done.record()
            _wait_or_hang(done, 120.0, f"graph replay {replay}")
            for i, out in enumerate(captured):
                torch.testing.assert_close(
                    out, expected, atol=0, rtol=0, msg=f"replay {replay} call {i}"
                )
        dist.barrier()
    finally:
        _set_early_stage2_switches(module, initial)


@pytest.mark.skipif(
    _WORLD_SIZE != 8
    or not is_cdna4()
    or os.environ.get("TOKENSPEED_PETIT_SHARE_INPUT") != "1",
    reason="requires eight gfx950 GPUs with TOKENSPEED_PETIT_SHARE_INPUT=1",
)
def test_distributed_petit_share_input(monkeypatch):
    """Check the receive arena, wire bytes, routes and reduced rows across epochs."""
    module = _petit_launch_module()
    route_output = _route_output_module()
    profile = _PROFILES["dsv41_flash_r32"]
    rank, device = _rank_device()
    layer = _TestMoeLayer(profile, 8, device)
    _weights(layer, profile, rank, 8)
    plan = _make_plan(profile, 8)
    kernel_moe_process_weights(plan, layer)
    workspace = petit._get_workspace(device, layer._moe_backend_state.profile)
    config = workspace.config
    assert module.MegaMoEShareInput(config._solution_id)
    layout = module._MegaMoESolution(config._solution_id).Workspace
    raw = workspace.heap.local_tensor().view(torch.uint8)
    slot = layout.kRankSymBufferBase + rank * layout.kSlotStride
    arena = slot + layout.kL1TokenBufferSlotOffset
    guard = raw[arena + 8 * 32768 * 2720 :][:2720]
    done = torch.cuda.Event()

    def select(enabled):
        monkeypatch.setattr(module, "kShareInputForced", enabled)
        config.check_input_protocol()
        assert module.MegaMoEShareInput(config._solution_id) is enabled

    def wait(label):
        done.record()
        _wait_or_hang(done, 180, label)

    # An unequal setting is rejected on every rank, before a kernel runs.
    with pytest.raises(RuntimeError, match="Inconsistent Petit"):
        select(rank != 7)

    for counts in (
        [0, 1, 31, 32, 33, 255, 256, 468],
        [511, 512, 1024, 1025, 4095, 4096, 16383, 16384],
        [32768, 4096, 1025, 468, 64, 1, 0, 0],
        [32768] * 8,
        [33] * 8,
    ):
        count = counts[rank]
        x = torch.arange(count * 5120, device=device, dtype=torch.int32).view(
            count, 5120
        )
        x = (((x * 13 + rank * 7) % 127 - 63) * 4).to(torch.bfloat16)
        x[:1].zero_()
        x[:, 96:128].zero_()
        token = torch.arange(count, device=device, dtype=torch.int32)[:, None]
        route = torch.arange(6, device=device, dtype=torch.int32)[None, :]
        if counts == [32768] * 8:
            # Maximum destination load and last shared row on rank seven.
            ids = 364 + (token * 6 + route) % 52
        elif counts == [33] * 8:
            ids, _ = _routing(count, rank, profile, 8, device)
        else:
            destinations = torch.tensor(
                [0, 0, 1, 2, 2, 4], device=device, dtype=torch.int32
            )
            ids = ((destinations + token + rank) % 8) * 52 + (token * 6 + route) % 52
        weights = torch.exp2(-(1 + (token + 2 * route) % 3).float())
        flagged = count >= 4096
        width = 5280 if flagged else 10240
        offset = slot + layout.kRouteOutputSlotOffset
        wire = raw[offset : offset + count * 6 * 10240].view(count, 6, 10240)[
            :, :, :width
        ]

        def call(finalize):
            out = kernel_moe_apply(
                plan,
                x,
                layer,
                x.new_empty((count, 0)),
                topk_weights=weights,
                topk_ids=ids,
                num_tokens_global=sum(counts),
                max_num_tokens_per_gpu=max(counts),
                do_finalize=finalize,
                low_latency=None,
                overlap_fn=None,
                shared_input=None,
                shared_weight=None,
                shared_out=None,
                routing_staged=False,
            )
            return out if finalize else out[0]

        select(False)
        if max(counts) <= 468:
            x.neg_()
            opposite = call(True).clone()
            x.neg_()
        expected = call(True).clone()
        routes = call(False).clone()
        wait("control")
        original = wire.clone()
        counters = _send_counts(layer, device, count)
        expected_counts = _expert_counts(ids, 416)
        assert torch.equal(counters, expected_counts[:, None].expand(-1, 2))
        if max(counts) >= 4096:
            # Obtain the unweighted BF16 rows before the existing I8 codec.
            with monkeypatch.context() as patch:
                patch.setattr(module, "kPromptRouteI8Forced", False)
                bf16 = call(False).clone().view(count, 6, 5120)
                wait("BF16 reference")
            if flagged:
                for start in range(0, count, 256):
                    rows = slice(start, start + 256)
                    q, e = route_output.RouteI8QuantizeReference(bf16[rows])
                    assert torch.equal(original[rows], torch.cat((q, e), dim=-1))
                    weighted = (bf16[rows].float() * weights[rows, :, None]).to(
                        torch.bfloat16
                    )
                    assert torch.equal(
                        expected[rows], route_output.RouteI8CombineReference(weighted)
                    )
        elif count:
            torch.testing.assert_close(
                expected, _reference(x, ids, weights, profile), atol=2e-6, rtol=8e-3
            )

        select(True)
        guard.fill_(0xA5)
        if counts == [32768] * 8:
            raw[arena : arena + 8 * 32768 * 2720].fill_(0xA5)
        dist.barrier()
        actual = call(True).clone()
        got_routes = call(False).clone()
        wait("shared")
        assert torch.equal(wire, original)
        assert torch.equal(expected.view(torch.uint8), actual.view(torch.uint8))
        assert torch.equal(routes.view(torch.uint8), got_routes.view(torch.uint8))
        assert torch.equal(counters, _send_counts(layer, device, count))
        assert bool((guard == 0xA5).all())
        if counts == [32768] * 8:
            # All eight sources sent their last token to rank seven.
            packed = torch.cat(
                (workspace.inputs.tokens[-1], workspace.inputs.scales[-1])
            )
            peers = [torch.empty_like(packed) for _ in range(8)]
            dist.all_gather(peers, packed)
            if rank == 7:
                for source, row in enumerate(peers):
                    end = arena + (source + 1) * 32768 * 2720
                    assert torch.equal(raw[end - 2720 : end], row)
            else:
                assert bool((raw[arena : arena + 8 * 32768 * 2720] == 0xA5).all())
        if max(counts) <= 468:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = call(True)
            # Alternate short eager launches with graph replay. Check every
            # result without a host synchronization between generations.
            bad = torch.zeros((), device=device, dtype=torch.bool)
            for i in range(1500 if counts == [33] * 8 else 2):
                graph.replay()
                bad.logical_or_((captured != expected).any())
                x.neg_()
                bad.logical_or_((call(True) != opposite).any())
                x.neg_()
                if i % 100 == 99:
                    wait(f"replay {i}")
            wait("replay")
            assert not bad.item()
        dist.barrier()


_ready_tiles_devices = pytest.mark.skipif(
    _WORLD_SIZE != 8
    or not is_cdna4()
    or os.environ.get("TOKENSPEED_PETIT_READY_TILES") != "1"
    or os.environ.get("TOKENSPEED_PETIT_SHARE_INPUT", "0") != "0",
    reason="requires eight gfx950 GPUs with ready tiles and ordinary input dispatch",
)


@_ready_tiles_devices
def test_distributed_petit_ready_tiles_prompt(monkeypatch):
    _check_prompt_or_decode(monkeypatch, prompt=True)


@_ready_tiles_devices
def test_distributed_petit_ready_tiles_decode(monkeypatch):
    _check_prompt_or_decode(monkeypatch, prompt=False)


@_ready_tiles_devices
def test_distributed_petit_ready_tiles_movement():
    _check_rebalance_replay("dsv41_flash_r32", ready_tiles=True, n16=False)


@pytest.mark.skipif(
    _WORLD_SIZE != 8
    or not is_cdna4()
    or os.environ.get("TOKENSPEED_PETIT_FUSED_PROMPT") != "1"
    or os.environ.get("TOKENSPEED_PETIT_SHARE_INPUT", "0") != "0"
    or "TOKENSPEED_PETIT_READY_TILES" in os.environ,
    reason="experiment requires eight gfx950 GPUs and only fused prompt forced",
)
def test_distributed_petit_fused_prompt_ep8(monkeypatch):
    _check_prompt_or_decode(monkeypatch, prompt=True, fused=True)


def _check_prompt_or_decode(monkeypatch, *, prompt, fused=False):
    module = _petit_launch_module()
    profile = _PROFILES["dsv41_flash_r32"]
    rank, device = _rank_device()
    layer = _TestMoeLayer(profile, 8, device)
    _weights(layer, profile, rank, 8)
    plan = _make_plan(profile, 8)
    kernel_moe_process_weights(plan, layer)
    workspace = petit._get_workspace(device, layer._moe_backend_state.profile)
    config = workspace.config
    if not fused:
        monkeypatch.setattr(module, "kFusedPromptForced", False)
    switch = "kFusedPromptForced" if fused else "kReadyTilesForced"
    assert module.kFusedPromptForced if fused else module.kReadyTilesForced
    assert not module.MegaMoEShareInput(config._solution_id)
    if fused:
        # These words are written by the running experiment grid only.
        layout = module._MegaMoESolution(config._solution_id).Workspace
        raw = workspace.heap.local_tensor().view(torch.uint8)
        start = layout.kLocalOffsetBase
        kernel = module.FusedPrompt
        counters = raw[start + kernel.kEntry : start + kernel.kReturned + 4].view(
            torch.int32
        )
        entry = counters[0].item()

    def check_grid(ids, launches):
        nonlocal entry
        entry += launches * 256
        sent = _expert_counts(ids, 416)
        dist.all_reduce(sent)
        tiles = ((sent.view(8, 52)[rank] + 127) // 128).sum().item()
        batches = max(1, (ids.shape[0] * 6 + 2047) // 2048)
        assert counters.tolist() == [
            entry,
            entry // 256,
            batches + 256,
            batches,
            96 + 256,
            tiles,
            (tiles * 10 << 9) + 256,
        ]

    pair = petit.gluon_petit_live_requests(device)
    done = torch.cuda.Event()

    def wait(label):
        done.record()
        _wait_or_hang(done, 180, label)

    if fused:
        cases = [[32768] * 8, [26934] * 8]
    elif prompt:
        cases = [[32768] * 8, [26934] * 8, [32768, 4096, 1025, 468, 33, 1, 0, 0]]
    else:
        cases = [[n] * 8 for n in (426, 468, 486, 510, 522, 558, 594, 636)]
    for counts in cases:
        n = counts[rank]
        solution = config._solution_id_for_tokens(n)
        x = torch.arange(n * profile.hidden, dtype=torch.int32, device=device).view(
            n, profile.hidden
        )
        x = (((x * 13 + rank * 7) % 127 - 63) * 4).to(torch.bfloat16)
        ids, weights = _routing(n, rank, profile, 8, device)
        if counts == [32768] * 8 or counts == [468] * 8:
            # All six destinations on rank seven, seven empty receive pools.
            ids = 364 + ids % 52
        flagged = n >= 4096
        assert module.MegaMoEPromptRouteI8(solution, n) is flagged

        def call(finalize=True):
            result = kernel_moe_apply(
                plan,
                x,
                layer,
                x.new_empty((n, 0)),
                topk_weights=weights,
                topk_ids=ids,
                num_tokens_global=sum(counts),
                max_num_tokens_per_gpu=max(counts),
                do_finalize=finalize,
                low_latency=None,
                overlap_fn=None,
                shared_input=None,
                shared_weight=None,
                shared_out=None,
                routing_staged=False,
            )
            return result if finalize else result[0]

        monkeypatch.setattr(module, switch, False)
        assert not module.MegaMoEFusedPrompt(solution, n)
        assert not module.MegaMoEReadyTiles(solution, n)
        if fused:
            # Include an all-zero group and retain the actual control bytes.
            # Equal decoded rows alone could hide a wrong zero-group exponent.
            x[:1].zero_()
            slot = layout.kRankSymBufferBase + rank * layout.kSlotStride
            offset = slot + layout.kRouteOutputSlotOffset
            wire = raw[offset : offset + n * 6 * 10240].view(n, 6, 10240)[:, :, :5280]
        expected = call().clone()
        if fused:
            weighted_wire = wire.clone()
        routes = call(False).clone()
        if fused:
            deferred_wire = wire.clone()
            torch.bitwise_not(weighted_wire, out=wire)
        wait("control")
        _check_weighted_prompt(x, ids, weights, profile, expected, flagged)
        if not prompt:
            x.neg_()
            opposite = call().clone()
            x.neg_()
            wait("refreshed control")
        if fused:
            assert counters[0].item() == entry
        monkeypatch.setattr(module, switch, True)
        assert module.MegaMoEFusedPrompt(solution, n) is fused
        assert module.MegaMoEReadyTiles(solution, n) is (not fused and n >= 256)
        dist.barrier()
        if rank == 7:
            time.sleep(0.1)
        actual = call().clone()
        wait(f"{switch} reduced")
        if fused:
            assert torch.equal(wire, weighted_wire)
            torch.bitwise_not(deferred_wire, out=wire)
        got_routes = call(False).clone()
        wait(f"{switch} routes")
        if fused:
            assert torch.equal(wire, deferred_wire)
            del weighted_wire, deferred_wire
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        assert torch.equal(got_routes.view(torch.uint8), routes.view(torch.uint8))
        sent = _send_counts(layer, device, n)
        assert torch.equal(sent, _expert_counts(ids, 416)[:, None].expand(-1, 2))
        if fused:
            check_grid(ids, 2)
        if fused and n == 26934:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = call()
            # Replay different routes in the same heap. Reverse all inputs
            # together so the bitwise control reverses along with them.
            for tensor in (x, ids, weights, expected):
                tensor.copy_(tensor.flip(0))
            try:
                for live in ((0, 1, 31, 32, 33, 127, 129, n)[rank], 0, n):
                    pair[0].fill_(live)
                    pair[1].fill_(n)
                    graph.replay()
                    graph.replay()
                    wait("fused prompt experiment replay")
                    check_grid(ids[:live], 2)
                    assert torch.equal(
                        captured[:live].view(torch.uint8),
                        expected[:live].view(torch.uint8),
                    )
                    assert torch.isfinite(captured).all()
                    if not _writes_persistent_rows(captured, device):
                        assert torch.count_nonzero(captured[live:]) == 0
                    sent = _send_counts(layer, device, n)
                    assert torch.equal(
                        sent, _expert_counts(ids[:live], 416)[:, None].expand(-1, 2)
                    )
            finally:
                pair.fill_(1)
            del graph
        if not prompt:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = call()
            bad = torch.zeros((), device=device, dtype=torch.bool)
            for i in range(128):
                x.neg_()
                graph.replay()
                target = opposite if i % 2 == 0 else expected
                bad.logical_or_(
                    (captured.view(torch.uint8) != target.view(torch.uint8)).any()
                )
            wait("repeated replay")
            assert not bad.item()
            # Reuse the graph with an empty source and uneven live requests,
            # then grow back to the full pool without recapturing.
            live = (0, 1, 2, 5, 7, 31, n // 6 - 1, n // 6)[rank]
            pair[0].fill_(live)
            pair[1].fill_(n // 6)
            try:
                graph.replay()
                graph.replay()
                wait("padded replay")
                torch.testing.assert_close(
                    captured[: 6 * live], expected[: 6 * live], atol=0, rtol=0
                )
                assert torch.isfinite(captured).all()
                if not _writes_persistent_rows(captured, device):
                    assert torch.count_nonzero(captured[6 * live :]) == 0
                sent = _send_counts(layer, device, n)
                assert torch.equal(
                    sent,
                    _expert_counts(ids[: 6 * live], 416)[:, None].expand(-1, 2),
                )
            finally:
                pair.fill_(1)
            graph.replay()
            wait("full replay")
            assert torch.equal(captured.view(torch.uint8), expected.view(torch.uint8))
            del graph
        dist.barrier()


def _check_weighted_prompt(x, ids, weights, profile, expected, flagged):
    if not len(x):
        return
    products = _route_reference(x, ids, profile)
    for start in range(0, len(x), 256):
        rows = slice(start, start + 256)
        weighted = (products[rows] * weights[rows, :, None]).to(torch.bfloat16)
        if flagged:
            reference = _route_output_module().RouteI8CombineReference(weighted)
        else:
            total = torch.zeros_like(weighted[:, 0], dtype=torch.float32)
            for slot in range(profile.top_k):
                total.add_(weighted[:, slot])
            reference = total.to(torch.bfloat16)
        torch.testing.assert_close(expected[rows], reference, atol=0, rtol=0)


@pytest.mark.skipif(
    _WORLD_SIZE != 8
    or not is_cdna4()
    or any(name.startswith("TOKENSPEED_PETIT_") for name in os.environ),
    reason="requires eight gfx950 GPUs with Petit defaults",
)
def test_distributed_petit_production_prompt_ep8(monkeypatch):
    """Mixed prompt, decoder and idle ranks on one live, rebalanced heap."""
    _check_prompt_placement(monkeypatch, experiment=False)


_ep8_share_input_off = pytest.mark.skipif(
    _WORLD_SIZE != 8
    or not is_cdna4()
    or os.environ.get("TOKENSPEED_PETIT_SHARE_INPUT") != "0"
    or any(
        name.startswith("TOKENSPEED_PETIT_") and name != "TOKENSPEED_PETIT_SHARE_INPUT"
        for name in os.environ
    ),
    reason="requires eight gfx950 GPUs with only Petit input sharing forced off",
)


@_ep8_share_input_off
def test_distributed_petit_common_prompt_ep8(monkeypatch):
    """EXPERIMENT: compare off, local and common launches across a live move."""
    _check_prompt_placement(monkeypatch, experiment=True)


def _assert_exact(actual, expected, *context):
    for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
        assert torch.equal(got, want), (*context, index)


def _ep8_placement(rt, profile, rank, device):
    first = _slot_experts(384, 416, 8, seed=20261223)
    moe, placement = _placed_petit_layer(
        rt, profile, 384, first, rank, 8, device, 32768, capacity=32768
    )
    return first, moe, placement


def _prepare_ep8_move(rt, first, target, tensors, placement, rank):
    updater = rt.ExpertLocationUpdater(
        placement,
        {0: tensors},
        process_group=dist.new_group(list(range(8))),
        peer_ranks=tuple(range(8)),
        ep_rank=rank,
        all_to_all_ep=True,
        num_groups=None,
        num_nodes=1,
    )
    updater.prewarm()
    moves = rt.plan_slot_moves(
        first, target, ep_rank=rank, ep_rank_nodes=(0,) * 8, num_local=52
    )
    assert moves.recv
    return updater, moves


def _move_prompt_slots(rt, first, state, layer, placement, rank):
    # Move every slot to its next rank. Check actual packed W2 bytes at
    # nonzero locations without constructing another layer or weight layout.
    target = first.roll(52)
    tensors = state.slot_tensors()
    assert len(tensors) == 4
    assert layer.w13_weight is None and layer.w2_weight is None
    assert layer.w13_weight_scale is None and layer.w2_weight_scale is None
    pointers = [
        t.data_ptr()
        for t in (
            *tensors,
            placement.logical_to_all_physical_map,
            placement.logical_to_all_physical_map_num_valid,
        )
    ]

    def weight_sample():
        row = state.w2_weight.view(52, -1)[0]
        indices = row.nonzero().flatten()[:32]
        return torch.stack((indices, row[indices].long()))

    sample = weight_sample()
    samples = [torch.empty_like(sample) for _ in range(8)]
    dist.all_gather(samples, sample)
    updater, moves = _prepare_ep8_move(rt, first, target, tensors, placement, rank)
    updater.apply((0,), target[None, :], {0: moves})
    _wait_or_hang(torch.cuda.current_stream().record_event(), 180, "prompt move")
    assert torch.equal(placement.physical_to_logical_map_cpu[0], target)
    assert pointers == [
        t.data_ptr()
        for t in (
            *state.slot_tensors(),
            placement.logical_to_all_physical_map,
            placement.logical_to_all_physical_map_num_valid,
        )
    ]
    assert torch.equal(weight_sample(), samples[(rank - 1) % 8])
    assert not torch.equal(samples[rank], samples[(rank - 1) % 8])


def _check_prompt_placement(monkeypatch, *, experiment, joint_runtime=None):
    rt = _rebalance_runtime()
    rank, device = _rank_device()
    profile = _PROFILES["dsv41_flash_r32"]
    logical = _PROFILES["dsv41_flash"]
    first, moe, placement = _ep8_placement(rt, profile, rank, device)
    layer = moe.experts.layer
    state = layer._moe_backend_state
    workspace = petit._get_workspace(device, state.profile)
    config = workspace.config
    assert (config.max_tokens_per_rank, config.logical_inter_dim) == (32768, 2304)
    module = _petit_launch_module()
    assert module.kFusedPromptForced is None and not module.kCommonPrompt
    assert not module.MegaMoEShareInput(config._solution_id)
    assert config.route_i8_round_rows() == 4096
    layout = module._MegaMoESolution(config._solution_id).Workspace
    raw = workspace.heap.local_tensor().view(torch.uint8)
    slot = layout.kRankSymBufferBase + rank * layout.kSlotStride
    offset = slot + layout.kRouteOutputSlotOffset
    returned = raw[offset : offset + layout.kRouteOutputBytes].view(32768, 6, 10240)
    pair = petit.gluon_petit_live_requests(device)

    def words(start, count):
        return raw[start : start + count * 4].view(torch.int32)

    entries = words(layout.DirectPushEntryCountOffset(rank, 0), 256)
    counters = words(layout.kLocalOffsetBase + module.FusedPrompt.kEntry, 7)
    epoch = entries[0].item()
    entry = counters[0].item()

    def check_dispatch(slots, fused, repeats=1):
        nonlocal epoch, entry
        epoch += repeats
        parity = epoch & 1
        expected = (epoch + 1) // 2 * 8
        sent = _expert_counts(slots, 416)
        assert torch.equal(placement.physical_load[0], sent * repeats)
        assert torch.equal(_send_counts(layer, device, len(slots))[:, parity], sent)
        dist.all_reduce(sent)
        assert entries.tolist() == [epoch] * 256
        assert words(layout.DirectPushEpochGateOffset(rank), 1).item() == epoch
        assert (
            words(layout.DirectPushLaunchReadyOffset(rank, 0), 8).tolist()
            == [epoch] * 8
        )
        assert words(layout.XGpuEpochSignalOffset(rank, 0), 8).tolist() == [epoch] * 8
        for start in (
            layout.DirectPushCountDoneOffset(rank, parity, 0),
            layout.DirectPushPlanReadyOffset(rank, parity, 0),
        ):
            assert words(start, 8).tolist() == [expected] * 8
        if fused:
            entry += 256 * repeats
            batches = max(1, (len(slots) * 6 + 2047) // 2048)
            tiles = ((sent.view(8, 52)[rank] + 127) // 128).sum().item()
            assert counters.tolist() == [
                entry,
                entry // 256,
                batches + 256,
                batches,
                352,
                tiles,
                (10 * tiles << 9) + 256,
            ]
        else:
            assert counters[0].item() == entry
        # Finish reading peer words before any rank can publish the next epoch.
        dist.barrier()

        return sent.view(8, 52)[rank]

    if joint_runtime is not None:
        return _joint_prompt_rounds(
            monkeypatch,
            joint_runtime,
            moe,
            placement,
            first,
            workspace,
            layout,
            raw,
            slot,
            returned,
            check_dispatch,
        )

    arms = ("local", "common") if experiment else ("local",)

    def prepare(counts, step, *, hot=False, packed=False, stale=False):
        n = counts[rank]
        solution = config._solution_id_for_tokens(n)
        fused = 26934 <= n <= 32768
        flagged = n >= 4096
        assert module.MegaMoEFusedPrompt(solution, n) is fused
        assert module.MegaMoEPromptRouteI8(solution, n) is flagged
        assert not module.MegaMoEReadyTiles(solution, n)
        assert config.round_capable(max(counts)) is (max(counts) >= 4096)
        ids, weights = _routing(n, rank + step, logical, 8, device)
        if hot:
            # Only rank seven receives, even when it contributes zero rows.
            singles = torch.bincount(first)[first] == 1
            targets = first[364:][singles[364:]].to(device)
            ids[:] = targets[:6]
            if rank == 0:
                for k, size in enumerate((31, 32, 33, 127, 128, 129)):
                    ids[-size:, k] = targets[6 + k]
        if packed:
            ids = ids.long()
        x = torch.arange(n * profile.hidden, dtype=torch.int32, device=device).view(
            n, profile.hidden
        )
        x = (((x * 13 + rank * 7 + step) % 127 - 63) * 4).to(torch.bfloat16)
        x[:1].zero_()

        minimum = None if stale else min(counts)

        def forward():
            result = moe._forward_routed_experts(
                x,
                rt.StandardTopKOutput(weights, ids, None),
                sum(counts),
                max(counts),
                True,
                min_num_tokens_per_gpu=minimum,
                low_latency=None,
                x_quantized=None,
                routing_staged=False,
            )
            # The placed benchmark supplies the real shared MLP. Keep the
            # addition and its consumer inside each graph here.
            summed = result + x
            return (result, summed, summed.neg()), moe.experts.slot_ids

        def compare(replays=None, live=n):
            wire = returned[:live, :, : 5280 if flagged else 10240]
            with monkeypatch.context() as patch:
                patch.setattr(module, "kFusedPromptForced", False)
                placement.physical_load.zero_()
                control, control_ids = forward()
                expected = tuple(t[:live].clone() for t in control)
                control_ids = control_ids[:live].clone()
                _wait_or_hang(
                    torch.cuda.current_stream().record_event(), 180, "prompt control"
                )
                check_dispatch(control_ids, False)
                weighted = wire.clone()
            for arm in arms:
                common = arm == "common"
                with monkeypatch.context() as patch:
                    patch.setattr(module, "kCommonPrompt", common)
                    torch.bitwise_not(weighted, out=wire)
                    placement.physical_load.zero_()
                    actual, slots = (forward if replays is None else replays[arm])()
                    _wait_or_hang(
                        torch.cuda.current_stream().record_event(), 180, f"prompt {arm}"
                    )
                    selected = fused and (
                        not common or (minimum is not None and minimum >= 26934)
                    )
                    check_dispatch(slots[:live], selected)
                assert torch.equal(slots[:live], control_ids)
                assert torch.equal(
                    placement.physical_to_logical_map[0][control_ids.long()], ids[:live]
                )
                assert torch.equal(wire, weighted)
                for got, want in zip(actual, expected, strict=True):
                    assert torch.equal(
                        got[:live].view(torch.uint8), want.view(torch.uint8)
                    )
                assert torch.isfinite(actual[0]).all()
                if replays is not None:
                    assert torch.count_nonzero(actual[0][live:]) == 0
                    assert torch.equal(actual[1][live:], x[live:])
                    assert torch.equal(actual[2][live:], -x[live:])
                dist.barrier()
            _check_weighted_prompt(
                x[:live], ids[:live], weights[:live], profile, expected[0], flagged
            )
            dist.barrier()
            return control_ids, (*expected, weighted)

        compare()

        def capture_arm(arm):
            graph = torch.cuda.CUDAGraph()
            with monkeypatch.context() as patch:
                patch.setattr(module, "kCommonPrompt", arm == "common")
                with torch.cuda.graph(graph):
                    result = forward()

            def replay():
                for tensor in result[0]:
                    tensor.fill_(float("nan"))
                graph.replay()
                return result

            return replay

        def capture():
            replays = {arm: capture_arm(arm) for arm in arms}

            def check(live):
                pair[0].fill_(live)
                pair[1].fill_(n)
                try:
                    with placement.load_rows.local_replay(n, live):
                        return compare(replays, live)
                finally:
                    pair.fill_(1)

            for tensor in (x, ids, weights):
                tensor.copy_(tensor.flip(0))
            return check, replays

        return compare, capture

    mixed = (30549, 30585, 30705, 30609, 30633, 656, 15141, 12964)
    if experiment:
        # Rank-ordered full extents from uneven prompt calls, four to eight
        # eligible peers. The short vector is a decoder stress case.
        for step, rows in enumerate(
            (
                (8940, 32768, 24613, 25246, 25646, 32768, 32768, 32768),
                (20714, 32768, 32768, 16375, 32768, 32768, 32768, 17421),
                (32768, 32739, 32768, 11984, 25464, 32768, 32768, 32768),
                (32768, 20527, 32768, 32768, 32768, 32768, 32768, 32768),
                (32768, 32768, 32768, 32768, 32768, 31476, 32768, 32768),
                (1114, 2072, 1370, 1352, 1608, 1736, 2170, 896),
            )
        ):
            prepare(rows, step)
        prepare((32768,) * 8, 6, stale=True)
        prepare((26934,) * 8, 7)
        mixed = (26933,) + (32768,) * 7
    for shift in range(8):
        prepare(mixed[shift:] + mixed[:shift], shift)
    prepare((32768, 26934, 26933, 4096, 4095, 656, 1, 0), 8, hot=True)
    prepare((0, 1, 255, 256, 511, 512, 1024, 1025), 9, packed=True)
    _, capture = prepare((456,) * 8, 10)
    decoder, replay_decoder = capture()
    decoder((0, 1, 31, 32, 33, 127, 128, 129)[rank])
    decoder(0)
    counts = (656, 26934, 32768, 1024, 4096, 16383, 16384, 30705)
    if experiment:
        counts = mixed
        all_rows = (26934,) + counts[1:]
        prepare(all_rows, 10, hot=True)
        _, capture = prepare(all_rows, 11)
        eligible, replay_eligible = capture()
        eligible_before, full_before = eligible(all_rows[rank])
    eager, capture = prepare(counts, 11)
    prompt, replay_prompt = capture()
    n = counts[rank]
    before, mixed_before = prompt(n)
    decoder(6 * (40, 46, 70, 51, 56, 73, 74, 76)[rank])

    _move_prompt_slots(rt, first, state, layer, placement, rank)
    after, mixed_after = prompt(n)
    if experiment:
        eligible_after, full_after = eligible(all_rows[rank])
        assert not torch.equal(eligible_before, eligible_after)
        for old, new in zip(
            mixed_before + full_before, mixed_after + full_after, strict=True
        ):
            assert torch.equal(old.view(torch.uint8), new.view(torch.uint8))
        eligible((0, 1, 31, 32, 33, 127, 128, 129)[rank])
        eligible(0)
    assert not torch.equal(before, after)
    assert torch.equal(eager()[0], after)
    decoder((0, 1, 31, 32, 33, 127, 128, 129)[rank])
    prompt((0, 1, 31, 32, 33, 127, 128, 129)[rank])
    prompt(0)
    _, expected_prompt = prompt(n)
    _, expected_decoder = decoder(456)

    # Consecutive graph launches with no host or rank barrier, including
    # both epoch parities and both directions of the common decision.
    sequence = [(replay_prompt, expected_prompt), (replay_prompt, expected_prompt)]
    if experiment:
        _, expected_full = eligible(all_rows[rank])
        sequence.extend(
            ((replay_eligible, expected_full), (replay_prompt, expected_prompt))
        )
    sequence.append((replay_decoder, expected_decoder))
    mismatch = torch.zeros((), device=device, dtype=torch.bool)
    for arm in arms:
        for _ in range(3):
            for replays, expected in sequence:
                weighted = expected[-1]
                wire = returned[: len(weighted), :, : weighted.shape[-1]]
                torch.bitwise_not(weighted, out=wire)
                outputs, _ = replays[arm]()
                for got, want in zip((*outputs, wire), expected, strict=True):
                    mismatch.logical_or_(
                        (got.view(torch.uint8) != want.view(torch.uint8)).any()
                    )
        _wait_or_hang(
            torch.cuda.current_stream().record_event(), 180, "prompt transitions"
        )
        epoch += 3 * len(sequence)
        if arm == "local" and n >= 26934:
            entry += 3 * (3 if experiment else 2) * 256
        if experiment:
            entry += 3 * 256
        assert not mismatch.item()
        assert entries.tolist() == [epoch] * 256
        assert counters[0].item() == entry
        dist.barrier()


@pytest.fixture
def joint_runtime():
    """The distributed integration is optional on kernel-only installations."""
    return _rebalance_runtime(), pytest.importorskip(
        "tokenspeed.runtime.models.deepseek_v41"
    )


def _joint_fixture(rt, model, device, rank):
    quant = model.v41_mxfp8_config(
        rt.v4.Fp8Config.from_config(
            dict(
                quant_method="fp8",
                activation_scheme="dynamic",
                weight_block_size=[32, 32],
                scale_fmt="ue8m0",
            )
        )
    )
    dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device(device):
            mlp = rt.v4.GatedMLP.tensor_parallel(
                hidden_size=5120,
                intermediate_size=2304,
                activation=rt.v4.gated_activation("silu", 10.0),
                tp_rank=0,
                tp_size=1,
                tp_group=None,
                reduce_results=False,
                fusions=(),
                quant_config=quant,
                prefix="model.layers.0.ffn.shared_experts",
            )
    finally:
        torch.set_default_dtype(dtype)
    gen = torch.Generator(device=device).manual_seed(1234 + rank)
    for linear in (mlp.gate_up_proj, mlp.down_proj):
        w = linear.weight
        w.data.copy_(torch.randn(w.shape, device=device, generator=gen) * 0.5)
        scale = linear.weight_scale_inv.data.view(torch.uint8)
        scale.copy_(
            torch.randint(
                119, 124, scale.shape, device=device, generator=gen, dtype=torch.uint8
            )
        )
        linear.quant_method.process_weights_after_loading(linear)
    return mlp


def _joint_received(raw, layout, slot, counts):
    # Route indexing uses atomics. Compare live rows by source and route,
    # never by an incidental ordering within an expert.
    local = raw[layout.kLocalOffsetBase :]
    index = []
    start = 0
    for count in counts.tolist():
        index.extend(range(start, start + count))
        start += (count + 31) // 32 * 32
    rows = torch.tensor(index, device=raw.device, dtype=torch.long)
    meta = slot + layout.kTokenMetadataSlotOffset
    route, source = (
        raw[meta : meta + start * 8].view(torch.int32).view(start, 2)[rows].unbind(1)
    )
    key = source.long() * 32768 * 6 + route
    order = key.argsort()
    rows = rows[order]
    assert key.unique().numel() == len(index)

    def read(offset, stride, width):
        return local[offset : offset + start * stride].view(start, stride)[rows, :width]

    arena = slot + layout.kL1TokenBufferSlotOffset
    incoming = raw[arena : arena + start * 2720].view(start, 2720)[rows]
    return (
        key[order],
        incoming,
        read(layout.L2TokenBufferOffset(0), 1280, 1152),
        read(layout.L2ScaleBufferOffset(), layout.kL2ScaleCols, 72),
    )


@_ep8_share_input_off
@torch.no_grad()
def test_distributed_petit_joint_decode_ep8(monkeypatch, joint_runtime):
    """EXPERIMENT. Replay the actual model fork and join through HC post."""
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import joint_decode as dense

    rt, model = joint_runtime
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    if not dist.is_initialized():
        dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    rank = dist.get_rank()
    profile = _PROFILES["dsv41_flash_r32"]
    logical = _PROFILES["dsv41_flash"]
    first, moe, placement = _ep8_placement(rt, profile, rank, device)
    moe.shared_experts = _joint_fixture(rt, model, device, rank)
    moe.stream_fork = rt.v4.StreamFork(torch.cuda.Stream(device))
    monkeypatch.setattr(_PetitExperts, "overlaps_shared_experts", True, raising=False)
    monkeypatch.setattr(
        _PetitExperts, "supports_deferred_cuda_finalize", False, raising=False
    )
    layer = moe.experts.layer
    state = layer._moe_backend_state
    workspace = petit._get_workspace(device, state.profile)
    pair = petit.gluon_petit_live_requests(device)
    mod = _petit_launch_module()
    layout = mod._MegaMoESolution(workspace.config._solution_id).Workspace
    raw = workspace.heap.local_tensor().view(torch.uint8)
    slot = layout.kRankSymBufferBase + rank * layout.kSlotStride
    offset = slot + layout.kRouteOutputSlotOffset
    wire = raw[offset : offset + layout.kRouteOutputBytes].view(32768, 6, 10240)

    def words(start, count):
        return raw[start : start + count * 4].view(torch.int32)

    epochs = words(layout.DirectPushEntryCountOffset(rank, 0), 256)
    private = words(layout.kLocalOffsetBase + mod.JointDecode.kEntry, 1)
    epoch, entries = epochs[0].item(), private.item()
    launches, codec, branches = [], [], []
    normal = moe._normal_expert_rows

    def observe_rows(*args, **kwargs):
        pair = normal(*args, **kwargs)
        branches.extend(pair)
        return pair

    monkeypatch.setattr(moe, "_normal_expert_rows", observe_rows)

    class Observe:
        def __init__(self, kernel, name):
            self.kernel, self.name = kernel, name

        def __getitem__(self, grid):
            def call(*args, **kwargs):
                launches.append(
                    (self.name, grid, torch.cuda.current_stream().cuda_stream)
                )
                if self.name == "MegaMoEStage12Combine":
                    assert (
                        args[-1].kJointDecode
                        and args[-1].DecodeCombine.kReducers == 256
                    )
                return self.kernel[grid](*args, **kwargs)

            return call

    for owner, name in (
        (mod, "MegaMoEStage12"),
        (mod, "MegaMoECombine"),
        (mod, "MegaMoEStage12Combine"),
        (dense, "joint_decode_projection"),
    ):
        monkeypatch.setattr(owner, name, Observe(getattr(owner, name), name))

    quant, act, shared = (
        model.v41_quantize_fp8,
        model.silu_and_mul_quantize_fp8_group32,
        rt.v4.joint_decode_shared,
    )

    def input_codes(x):
        result = quant(x)
        codec.extend(result)
        return result

    def activation(x, limit):
        result = act(x, limit)
        codec.extend((x, *result))
        return result

    def projected(*args):
        result = shared(*args)
        codec.extend(result[1])
        return result

    monkeypatch.setattr(model, "v41_quantize_fp8", input_codes)
    monkeypatch.setattr(model, "silu_and_mul_quantize_fp8_group32", activation)
    monkeypatch.setattr(rt.v4, "joint_decode_shared", projected)

    def wait(label):
        _wait_or_hang(
            torch.cuda.current_stream().record_event(), 180, f"EXPERIMENT {label}"
        )

    def case(n, hot):
        nonlocal epoch, entries
        ids, weights = _routing(n, rank, logical, 8, device)
        if hot:
            single = first[torch.bincount(first)[first] == 1]
            ids[:] = single[:6].to(device)
            for i, length in enumerate((31, 32, 33, 63, 64, 65)):
                if rank == 0:
                    ids[-length:, i] = single[6 + i].item()
        x = torch.arange(n * 5120, device=device, dtype=torch.int32).view(n, 5120)
        x = (((x * 13 + rank * 7) % 127 - 63) * 4).to(torch.bfloat16)
        x[0].zero_()
        residual = x[:, None].repeat(1, 4, 1)
        post = torch.tensor([1.0, -0.5, 0.25, 0.125], device=device).repeat(n, 1)
        comb = torch.eye(4, device=device).repeat(n, 1, 1)
        monkeypatch.setattr(
            moe,
            "_compute_topk_output",
            lambda *_: rt.StandardTopKOutput(weights, ids, None),
        )
        graphs = {}

        def forward(arm):
            launches.clear()
            codec.clear()
            branches.clear()
            added, other = moe._forward_normal(
                x,
                None,
                n * 8,
                n,
                split_shared=False,
                out=None,
                shared_x_quantized=None,
                min_num_tokens_per_gpu=n,
            )
            assert other is None
            routed, branch = branches
            mixed = model.v41_hc_post(added, residual, post, comb)
            assert len(codec) == 5
            names = [name for name, _, _ in launches]
            routed_names = (
                ["MegaMoEStage12Combine"]
                if arm in ("routed", "joint")
                else ["MegaMoEStage12", "MegaMoECombine"]
            )
            projections = ["joint_decode_projection"] * 2
            assert names == (
                routed_names + projections
                if arm == "joint"
                else projections + routed_names if arm == "shared" else routed_names
            )
            if arm in ("joint", "shared"):
                assert [
                    g for name, g, _ in launches if name == "joint_decode_projection"
                ] == [(((n + 63) // 64) * 36,), (((n + 95) // 96) * 40,)]
                assert len({stream for _, _, stream in launches}) == (
                    1 if arm == "joint" else 2
                )
            return (moe.experts.slot_ids, routed, *codec, branch, added, mixed)

        def run(arm, live, replay, *, repeat=1):
            nonlocal epoch, entries
            selected = arm if 432 <= n <= 498 and n % 6 == 0 else "off"
            with rt.v4.joint_decode_experiment(arm, n, [moe.shared_experts]) as mode:
                assert mode == selected
                placement.physical_load.zero_()
                pair[0].fill_(live)
                pair[1].fill_(n)
                with placement.load_rows.local_replay(n, live):
                    if replay:
                        graph, outputs = graphs[arm]
                        for tensor in outputs:
                            tensor.view(torch.uint8).fill_(255)
                        if rank == n // 6 % 8:
                            time.sleep(0.05)
                        for _ in range(repeat):
                            graph.replay()
                    else:
                        outputs = forward(mode)
                    wait((arm, n, live))
                epoch += repeat
                entries += 256 * repeat * int(mode in ("joint", "routed"))
                assert epochs.tolist() == [epoch] * 256 and private.item() == entries
                assert (
                    words(layout.DirectPushLaunchReadyOffset(rank, 0), 8).tolist()
                    == [epoch] * 8
                )
                for start in (
                    layout.DirectPushCountDoneOffset(rank, epoch & 1, 0),
                    layout.DirectPushPlanReadyOffset(rank, epoch & 1, 0),
                ):
                    assert words(start, 8).tolist() == [(epoch + 1) // 2 * 8] * 8
                assert (
                    words(layout.XGpuEpochSignalOffset(rank, 0), 8).tolist()
                    == [epoch] * 8
                )
                assert words(layout.kLocalOffsetBase + 8, 2).tolist() == [0, 0]
                slots, routed = outputs[:2]
                sent = _expert_counts(slots[:live], 416)
                assert torch.equal(placement.physical_load[0], sent * repeat)
                assert torch.equal(_send_counts(layer, device, n)[:, epoch & 1], sent)
                assert torch.equal(
                    placement.physical_to_logical_map[0][slots[:live].long()],
                    ids[:live],
                )
                assert torch.count_nonzero(routed[live:].view(torch.uint8)) == 0
                assert all(torch.isfinite(t).all() for t in (routed, *outputs[-3:]))
                assert torch.equal(outputs[8], routed + outputs[7])
                assert torch.equal(
                    outputs[9],
                    (
                        residual.float()
                        + post[:, :, None] * outputs[8][:, None].float()
                    ).bfloat16(),
                )
                dist.all_reduce(sent)
                received = _joint_received(raw, layout, slot, sent.view(8, 52)[rank])
                result = tuple(
                    t.contiguous().view(torch.uint8).clone()
                    for t in (*outputs, wire[:live], *received)
                )
                if arm == "off":
                    _check_weighted_prompt(
                        x[:live],
                        ids[:live],
                        weights[:live],
                        logical,
                        routed[:live],
                        False,
                    )
                pair.fill_(1)
                wait("snapshot")
                dist.barrier()
                return result

        def compare(live, replay, repeat=1):
            expected = run("off", live, replay, repeat=repeat)
            for arm in ("routed", "shared", "joint"):
                torch.bitwise_not(expected[10], out=wire[:live])
                dist.barrier()
                got = run(arm, live, replay, repeat=repeat)
                _assert_exact(got, expected, rank, n, live, arm)
            return expected

        compare(n, False)
        for arm in ("off", "routed", "shared", "joint"):
            with rt.v4.joint_decode_experiment(arm, n, [moe.shared_experts]) as mode:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    outputs = forward(mode)
                graphs[arm] = graph, outputs
        for t in (x, ids, weights):
            t.copy_(t.flip(0))
        eager = run("off", n, False)
        full = compare(n, True)
        _assert_exact(full, eager, rank, n, "eager/replay")
        live = (
            (426, 426, 318, 468, 234, 354, 228, 378)[rank]
            if n == 468
            else (0, 6, 30, 36, 60, 66, n - 6, n)[rank]
        )
        compare(live, True)
        if hot:
            compare(6, True)
            compare(0, True)
        if n == 468 and not hot:
            target = first.roll(52)
            tensors = state.slot_tensors()
            pointers = [t.data_ptr() for t in tensors]
            updater, moves = _prepare_ep8_move(
                rt, first, target, tensors, placement, rank
            )
            updater.apply((0,), target[None, :], {0: moves})
            wait("move")
            assert [t.data_ptr() for t in state.slot_tensors()] == pointers
            assert torch.equal(placement.physical_to_logical_map_cpu[0], target)
            moved = compare(n, True, repeat=3)
            assert not torch.equal(full[0], moved[0])
            for a, b in zip(full[1:11], moved[1:11], strict=True):
                assert torch.equal(a, b)
        print(
            f"EXPERIMENT rank={rank} padded={n} hot={hot} epoch={epoch} joint_entries={entries}",
            flush=True,
        )

    try:
        for n in (
            426,
            431,
            432,
            438,
            444,
            450,
            456,
            462,
            469,
            474,
            480,
            486,
            492,
            498,
            499,
            504,
            468,
        ):
            case(n, False)
            if n in (432, 450, 468, 498):
                case(n, True)
    finally:
        pair.fill_(1)


def test_joint_decode_experiment_model_scope(monkeypatch, joint_runtime):
    """Exercise the real shared module and branch order without a device."""
    from tokenspeed_kernel.ops.moe import joint_decode
    from tokenspeed_kernel.platform import Platform

    rt, model = joint_runtime
    moe = rt.v4.DeepseekV4MoE.__new__(rt.v4.DeepseekV4MoE)
    torch.nn.Module.__init__(moe)
    mlp = moe.shared_experts = _joint_fixture(rt, model, torch.device("cpu"), 0)
    moe.use_gluon_petit = True
    moe.experts = SimpleNamespace(
        overlaps_shared_experts=True, supports_deferred_cuda_finalize=False
    )
    moe.stream_fork = rt.v4.StreamFork(None)
    monkeypatch.setattr(Platform, "get", lambda: SimpleNamespace(is_cdna4=True))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    weight = mlp.gate_up_proj.weight.view(torch.uint8)
    original = weight.clone()
    calls = []
    x = torch.ones((468, 1), dtype=torch.bfloat16)
    monkeypatch.setattr(moe, "_compute_topk_output", lambda *_: None)

    def routed(*args, **kwargs):
        calls.append("routed")
        return x

    def packed(*args):
        calls.append("packed")
        return x, ()

    def shared(*args):
        calls.append("shared")
        return x

    monkeypatch.setattr(moe, "_forward_routed_experts", routed)
    monkeypatch.setattr(rt.v4, "joint_decode_shared", packed)
    monkeypatch.setattr(mlp, "forward", shared)
    for arm, order in (
        ("off", ["shared", "routed"]),
        ("routed", ["shared", "routed"]),
        ("shared", ["packed", "routed"]),
        ("joint", ["routed", "packed"]),
    ):
        calls.clear()
        with rt.v4.joint_decode_experiment(arm, 468, [mlp]):
            assert torch.equal(weight, original) == ("packed" not in order)
            added, _ = moe._forward_normal(
                x, None, 8 * 468, 468, False, None, None, min_num_tokens_per_gpu=468
            )
            assert calls == order and torch.equal(added, x + x)
        assert joint_decode.selected(468) == "off" and torch.equal(weight, original)
    with pytest.raises(ValueError, match="exclusive"), rt.v4.joint_decode_experiment(
        "joint", 468, [mlp, mlp]
    ):
        pass
    assert joint_decode.selected(468) == "off" and torch.equal(weight, original)
    with pytest.raises(ValueError, match="uniform"), rt.v4.joint_decode_experiment(
        "joint", 468, [mlp]
    ):
        moe._forward_normal(
            x, None, 8 * 468, 468, False, None, None, min_num_tokens_per_gpu=462
        )
    with rt.v4.joint_decode_experiment("joint", 469, [mlp]) as mode:
        assert mode == "off" and torch.equal(weight, original)


def test_joint_prompt_model_scope(monkeypatch, joint_runtime):
    """EXPERIMENT. Run the model with CPU substitutes for the device operations."""
    from tokenspeed_kernel.platform import Platform

    rt, model = joint_runtime
    moe = rt.v4.DeepseekV4MoE.__new__(rt.v4.DeepseekV4MoE)
    torch.nn.Module.__init__(moe)
    mlp = moe.shared_experts = _joint_fixture(rt, model, torch.device("cpu"), 0)
    moe.use_gluon_petit = True
    moe.experts = SimpleNamespace(
        overlaps_shared_experts=True, supports_deferred_cuda_finalize=False
    )
    moe.stream_fork = rt.v4.StreamFork(None)
    monkeypatch.setattr(Platform, "get", lambda: SimpleNamespace(is_cdna4=True))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    module = _petit_launch_module()
    monkeypatch.setattr(module, "kFusedPromptForced", None)
    monkeypatch.setattr(module, "kPromptRouteI8Forced", None)
    monkeypatch.setattr(module, "kShareInputForced", False)
    config = petit._megamoe_config(petit._DSV41_FLASH_R32_PROFILE, 8, 32768)
    original = [
        p.weight.view(torch.uint8).clone() for p in (mlp.gate_up_proj, mlp.down_proj)
    ]
    calls = []
    x = torch.full((26934, 1), 1.0, dtype=torch.bfloat16)
    out = torch.empty_like(x)

    def router(*_):
        calls.append("router")

    def routed(*args, **kwargs):
        calls.append("routed")
        return x

    def shared(*args):
        calls.append("shared")
        return x

    def fused(layer, hidden, codes, rows, dst):
        calls.append("down+add")
        assert rows is x and dst is out
        return torch.add(x, rows, out=dst), ()

    monkeypatch.setattr(moe, "_compute_topk_output", router)
    monkeypatch.setattr(moe, "_forward_routed_experts", routed)
    monkeypatch.setattr(rt.v4, "joint_prompt_shared", fused)
    monkeypatch.setattr(mlp, "forward", shared)
    for common, low in ((True, 26933), (True, 26934), (False, 26933)):
        for arm in ("unchanged", "prologue", "shared", "joint"):
            calls.clear()
            enabled = low >= 26934 or not common
            ordered = enabled and arm in ("shared", "joint")
            with rt.v4.joint_prompt_experiment(
                arm, config, len(x), low, 32768, [mlp], common=common
            ) as mode:
                assert mode == (arm if enabled else "unchanged")
                result, other = moe._forward_normal(
                    x, None, 230000, 32768, False, out, None, min_num_tokens_per_gpu=low
                )
                assert result is out and other is None and torch.equal(result, x + x)
                assert calls == (
                    ["router", "routed", "down+add"]
                    if ordered
                    else ["router", "shared", "routed"]
                )
                if ordered:
                    with pytest.raises(
                        RuntimeError, match="Cannot nest"
                    ), rt.v4.joint_decode_experiment("joint", 468, [mlp]):
                        pass
                    with pytest.raises(ValueError, match="prompt round"):
                        moe._forward_normal(
                            x,
                            None,
                            230000,
                            32768,
                            False,
                            out,
                            None,
                            min_num_tokens_per_gpu=low - 1,
                        )
            for p, before in zip(
                (mlp.gate_up_proj, mlp.down_proj), original, strict=True
            ):
                assert torch.equal(p.weight.view(torch.uint8), before)


@_ep8_share_input_off
@torch.no_grad()
def test_distributed_petit_joint_prompt_ep8(monkeypatch, joint_runtime):
    """EXPERIMENT. Qualify the four prompt arms under both selection policies."""
    _check_prompt_placement(monkeypatch, experiment=True, joint_runtime=joint_runtime)


def _joint_prompt_rounds(
    monkeypatch,
    runtime,
    moe,
    placement,
    first,
    workspace,
    layout,
    raw,
    slot,
    returned,
    check_dispatch,
):
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import joint_prompt as dense

    rt, model = runtime
    rank, device = dist.get_rank(), raw.device
    module = _petit_launch_module()
    logical = _PROFILES["dsv41_flash"]
    pair = petit.gluon_petit_live_requests(device)
    layer = moe.experts.layer
    mlp = moe.shared_experts = _joint_fixture(rt, model, device, rank)
    moe.stream_fork = rt.v4.StreamFork(torch.cuda.Stream(device))
    monkeypatch.setattr(_PetitExperts, "overlaps_shared_experts", True, raising=False)
    monkeypatch.setattr(
        _PetitExperts, "supports_deferred_cuda_finalize", False, raising=False
    )
    launches, values = [], {}
    arms = ("unchanged", "prologue", "shared", "joint")

    class Observe:
        def __init__(self, owner, name):
            self.name, self.kernel = name, getattr(owner, name)

        def __getitem__(self, grid):
            def call(*args, **kwargs):
                name = self.name
                stream = torch.cuda.current_stream().cuda_stream
                if name == "joint_prompt_projection":
                    assert kwargs["num_warps"] == 4 and not kwargs["enable_fp_fusion"]
                    if args[4] is not None:
                        assert args[4] is values["routed"]
                        if diagnostic:
                            # Also run the ordinary specialization without this store.
                            values["down"] = torch.empty_like(args[4])
                            args = (*args[:6], values["down"], *args[7:])
                    launches.append((name, grid, stream, None))
                else:
                    kernel = args[-1]
                    assert kwargs["num_warps"] == kernel.kNumWarps
                    launches.append((name, grid, stream, kernel))
                return self.kernel[grid](*args, **kwargs)

            return call

    for name in ("Stage1", "Stage2", "Stage12", "Stage12Combine", "Combine"):
        monkeypatch.setattr(module, "MegaMoE" + name, Observe(module, "MegaMoE" + name))
    monkeypatch.setattr(
        dense, "joint_prompt_projection", Observe(dense, "joint_prompt_projection")
    )

    def observe(owner, name, key):
        original = getattr(owner, name)

        def record(*args, **kwargs):
            if key == "down":
                assert not launches
                assert torch.cuda.current_stream() == moe.stream_fork.aux_stream
            result = original(*args, **kwargs)
            if key == "projection":
                values["codec"] = result[1]
            elif key == "input":
                values["input"] = result
            elif key == "activation":
                values["codec"] = (*values["input"], args[0], *result)
            else:
                values[key] = result
            return result

        monkeypatch.setattr(owner, name, record)

    observe(moe, "_forward_routed_experts", "routed")
    observe(moe, "_forward_shared_experts", "down")
    observe(model, "v41_quantize_fp8", "input")
    observe(model, "silu_and_mul_quantize_fp8_group32", "activation")
    observe(rt.v4, "joint_prompt_shared", "projection")

    def wait(label):
        _wait_or_hang(
            torch.cuda.current_stream().record_event(), 180, f"EXPERIMENT {label}"
        )

    def case(name, extents, counts, common, *, hot=False, move=False):
        nonlocal diagnostic
        n = extents[rank]
        minimum = min(counts) if extents == counts else None
        maximum = max(counts)
        fused = n >= 26934 and (
            not common or (minimum is not None and minimum >= 26934)
        )
        flagged = n >= 4096
        ids, weights = _routing(n, rank, logical, 8, device)
        if hot:
            # Make the idle rank receive everything, leaving other destinations empty.
            single = first[364:][torch.bincount(first)[first[364:]] == 1]
            ids[:] = single[:6].to(device)
            if rank == 0:
                for i, length in enumerate((1, 32, 33, 65, 97, 129)):
                    ids[-length:, i] = single[6 + i].item()
        x = torch.arange(n * 5120, device=device, dtype=torch.int32).view(n, 5120)
        x = (((x * 13 + rank * 7) % 127 - 63) * 4).bfloat16()
        x[:1].zero_()
        residual = x[:, None].repeat(1, 4, 1)
        post = torch.tensor([1.0, -0.5, 0.25, 0.125], device=device).repeat(n, 1)
        comb = torch.eye(4, device=device).repeat(n, 1, 1)
        out = torch.empty_like(x)
        monkeypatch.setattr(
            moe,
            "_compute_topk_output",
            lambda *_: rt.StandardTopKOutput(weights, ids, None),
        )
        graphs = {}

        def scope(arm):
            return rt.v4.joint_prompt_experiment(
                arm, workspace.config, n, minimum, maximum, [mlp], common=common
            )

        def forward(mode):
            launches.clear()
            values.clear()
            added, other = moe._forward_normal(
                x,
                None,
                sum(counts),
                maximum,
                False,
                out,
                None,
                min_num_tokens_per_gpu=minimum,
            )
            assert other is None and added is out
            ordered = mode in ("shared", "joint")
            first_kernel = launches[0][-1]
            assert isinstance(first_kernel, module.JointPrompt) == (
                mode in ("prologue", "joint")
            )
            assert isinstance(first_kernel, module.FusedPrompt) == fused
            assert first_kernel.TokenDispatch.kSourceRankFlags == (int(flagged) << 31)
            if fused:
                expected = [("MegaMoEStage12Combine", (256,))]
                assert first_kernel.kStage1TileCount == first_kernel.kK256Tiles == 9
            else:
                if 0 < n <= 1024:
                    expected = [("MegaMoEStage12", (256,))]
                else:
                    expected = [
                        ("MegaMoEStage1", (256,)),
                        ("MegaMoEStage2", (1024 if n >= 16384 else 1280,)),
                    ]
                expected.append(("MegaMoECombine", (256 if n > 1024 else 128,)))
            writer = first_kernel if first_kernel.kFuseStage2 else launches[1][-1]
            assert writer.kRouteI8Capable == (maximum >= 4096)
            if ordered:
                expected.extend(
                    ("joint_prompt_projection", (((n + 127) // 128) * cols,))
                    for cols in (36, 40)
                )
            assert [(op, grid) for op, grid, _, _ in launches] == expected
            assert {stream for _, _, stream, _ in launches} == {
                torch.cuda.current_stream().cuda_stream
            }
            mixed = model.v41_hc_post(added, residual, post, comb) if n else residual
            codec = values.get("codec", ())
            assert len(codec) == (5 if n else 0)
            return (
                moe.experts.slot_ids,
                values["routed"],
                added,
                mixed,
                *codec,
                values.get("down"),
            )

        def run(arm, live, replay, repeats=1):
            with scope(arm) as mode:
                assert mode == (arm if fused else "unchanged")
                placement.physical_load.zero_()
                if replay and n:
                    pair[0].fill_(live)
                    pair[1].fill_(n)
                with placement.load_rows.local_replay(n, live):
                    if replay:
                        graph, outputs = graphs[arm]
                        for t in outputs:
                            if t is not None:
                                t.view(torch.uint8).fill_(255)
                        if rank == (live + 3) % 8:
                            time.sleep(0.05)
                        # Across the move switch prologues without changing
                        # the shared layout or inserting a rank barrier.
                        if repeats == 3:
                            alternate, middle = graphs[arms[arms.index(arm) ^ 1]]
                            graph.replay()
                            first_sum = outputs[2].clone()
                            first_mix = outputs[3].clone()
                            alternate.replay()
                            middle_sum = middle[2].clone()
                            middle_mix = middle[3].clone()
                        graph.replay()
                    else:
                        outputs = forward(mode)
                    wait((name, common, arm, live, replay))
                pair.fill_(1)
                slots, routed, added, mixed = outputs[:4]
                if repeats == 3:
                    for result in (first_sum, middle_sum):
                        assert torch.equal(added, result)
                    for result in (first_mix, middle_mix):
                        assert torch.equal(mixed, result)
                counts_here = check_dispatch(slots[:live], fused, repeats)
                assert torch.equal(
                    placement.physical_to_logical_map[0][slots[:live].long()],
                    ids[:live],
                )
                assert torch.count_nonzero(routed[live:].view(torch.uint8)) == 0
                assert all(torch.isfinite(t).all() for t in (routed, added, mixed))
                down = outputs[-1]
                if down is not None:
                    assert torch.equal(added, routed + down)
                assert torch.equal(
                    mixed,
                    (
                        residual.float() + post[:, :, None] * added[:, None].float()
                    ).bfloat16(),
                )
                if arm == "unchanged" and (diagnostic or live < n):
                    _check_weighted_prompt(
                        x[:live],
                        ids[:live],
                        weights[:live],
                        logical,
                        routed[:live],
                        flagged,
                    )
                incoming = _joint_received(raw, layout, slot, counts_here)
                wire = returned[:live, :, : 5280 if flagged else 10240]
                result = tuple(
                    None if t is None else t.contiguous().view(torch.uint8).clone()
                    for t in (*outputs, wire, *incoming)
                )
                wait("snapshot")
                dist.barrier()
                return result

        def compare(live, replay, repeats=1):
            frozen = [t.clone() for t in (x, ids, weights, residual, post, comb)]
            expected = run("unchanged", live, replay, repeats)
            for arm in arms[1:]:
                wire = returned[:live, :, : 5280 if flagged else 10240]
                torch.bitwise_not(expected[-5], out=wire)
                dist.barrier()
                actual = run(arm, live, replay, repeats)
                for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
                    if i == len(actual) - 6 and a is None:
                        assert not n or (
                            not diagnostic and fused and arm in ("shared", "joint")
                        )
                    else:
                        assert torch.equal(a, b), (name, rank, common, arm, live, i)
                for t, before in zip(
                    (x, ids, weights, residual, post, comb), frozen, strict=True
                ):
                    assert torch.equal(t, before)
            return expected

        diagnostic = True
        compare(n, False)
        diagnostic = False
        # Warm the exact (no snapshot) down kernel before capture.
        compare(n, False)
        for arm in arms:
            with scope(arm) as mode:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    outputs = forward(mode)
                graphs[arm] = graph, outputs
        for t in (x, ids, weights):
            t.copy_(t.flip(0))
        diagnostic = True
        eager = compare(n, False)
        diagnostic = False
        full = compare(n, True)
        for a, b in zip(eager, full, strict=True):
            assert (a is None and b is None) or torch.equal(a, b)
        short = min(n, (0, 1, 31, 32, 33, 65, 97, 129)[rank])
        compare(short, True)
        if hot:
            compare(0, True)
        if move:
            _move_prompt_slots(
                rt, first, layer._moe_backend_state, layer, placement, rank
            )
            moved = compare(n, True, repeats=3)
            assert not torch.equal(full[0], moved[0])
            for a, b in zip(full[1:-4], moved[1:-4], strict=True):
                assert torch.equal(a, b)
            compare(n, False)
            compare(short, True)
            compare(0, True)
        print(f"EXPERIMENT {name=} {rank=} {common=} {n=} {fused=} {move=}", flush=True)

    diagnostic = False
    vectors = json.loads(os.environ.get("EXPERIMENT_PROMPT_VECTORS", "[]"))
    try:
        for common in (False, True):
            for name, extents, counts in vectors:
                case(name, extents, counts, common, hot=name == "idle")
            for n in (26933, 26934, 26935, 32767, 32768):
                case(str(n), [n] * 8, [n] * 8, common, hot=n == 32767)
            if not vectors:
                mixed = [32768, 26934, 26933, 4096, 4095, 656, 1, 0]
                case("idle", mixed, mixed, common, hot=True)
        eligible = [26934, 26935, 32767, 32768] * 2
        case("move", eligible, eligible, True, move=True)
        case("decode", [468] * 8, [468] * 8, True)
        case("return", eligible, eligible, True)
    finally:
        pair.fill_(1)


def _residual_decoder(rt, model, moe, rank, index):
    layer = model.DeepseekV41DecoderLayer.__new__(model.DeepseekV41DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.comm_manager = model.CommManager(
        mapping=rt.Mapping(
            rank=rank, world_size=8, attn_tp_size=1, attn_dp_size=8, moe_ep_size=8
        ),
        layer_id=index,
        is_moe=True,
        prev_is_moe=True,
        dense_batch_invariant=False,
        query_sharded=False,
    )
    layer.ffn = moe
    moe.owns_ep_communication = True
    return layer


def _residual_context(model, counts, n, *, decode, decoder, mixed):
    layout = pytest.importorskip("tokenspeed.runtime.execution.output_layout")
    mode = model.ForwardMode
    return model.ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=n // 6 if decode else 1,
        num_extends=int(not decode),
        input_num_tokens=n,
        global_num_tokens=counts,
        collective_num_tokens=n if decoder else None,
        all_decode_or_idle=decode,
        forward_mode=mode.DECODE if decode else (mode.MIXED if mixed else mode.EXTEND),
        output_layout=(
            layout.ForwardOutputLayout(0, 0, n // 6, 6)
            if decode
            else layout.ForwardOutputLayout(1, 1, 0, 1)
        ),
        global_decode_graph_rows=n if decode else None,
    )


@pytest.mark.parametrize(
    "n,decode,decoder,selected",
    [
        (426, True, False, False),
        (432, True, False, True),
        (468, True, True, True),
        (469, True, False, False),
        (498, True, False, True),
        (504, True, False, False),
        (468, False, False, False),
        (26933, False, False, False),
        (26934, False, False, True),
        (32768, False, False, True),
        (30000, False, True, False),
        (0, False, False, False),
    ],
)
def test_petit_residual_scope(monkeypatch, joint_runtime, n, decode, decoder, selected):
    """Keep the decoder's count and staging checks in front of the split."""
    rt, model = joint_runtime
    moe = rt.v4.DeepseekV4MoE.__new__(rt.v4.DeepseekV4MoE)
    torch.nn.Module.__init__(moe)
    moe.use_gluon_petit, moe.use_mega_moe = True, False
    moe.shared_experts = torch.nn.Identity()
    moe.experts = SimpleNamespace(
        overlaps_shared_experts=True, supports_deferred_cuda_finalize=False
    )
    layer = _residual_decoder(rt, model, moe, 0, 9)
    counts = [n] * 8 if decode else [n, 0] + [32768] * 6
    ctx = _residual_context(
        model, counts, n, decode=decode, decoder=decoder, mixed=True
    )
    x = torch.empty(n, 5120, dtype=torch.bfloat16, device="meta")
    routed = torch.tensor([1.0], dtype=x.dtype)
    shared = torch.tensor([0.006], dtype=x.dtype)

    def rows(hidden, mask, total, maximum, **kwargs):
        assert hidden is x and total == sum(counts) and maximum == max(counts)
        assert kwargs["min_num_tokens_per_gpu"] == (None if decoder else min(counts))
        return routed, shared

    monkeypatch.setattr(moe, "_normal_expert_rows", rows)

    def call(allow=True, staging=None):
        return layer._forward_ffn(
            x, None, ctx, defer_reduce=False, staging=staging, allow_local_post=allow
        )

    assert torch.equal(call(), routed + shared)
    with model.petit_residual_experiment():
        result = call()
        if selected:
            assert result[0] is routed and result[1] is shared
        else:
            assert torch.equal(result, routed + shared)
        assert torch.equal(call(False), routed + shared)
        with monkeypatch.context() as other:
            other.setattr(moe.experts, "overlaps_shared_experts", False)
            assert torch.equal(call(), routed + shared)
        with monkeypatch.context() as other:
            other.setattr(moe, "use_gluon_petit", False)
            other.setattr(moe, "forward", lambda *a, **kw: routed + shared)
            assert torch.equal(call(), routed + shared)
        with pytest.raises(ValueError, match="Pre-staged"):
            call(staging=object())
        with pytest.raises(ValueError, match="cannot defer"):
            layer._forward_ffn(
                x, None, ctx, defer_reduce=True, staging=None, allow_local_post=True
            )
        with monkeypatch.context() as capture:
            capture.setattr(model, "is_breakable_capture_active", lambda: True)
            assert torch.equal(call(), routed + shared)
    assert torch.equal(call(), routed + shared)


@contextmanager
def _residual_dispatch(expected, pending, *, probe):
    """Verify the actual submitted post and optionally expose its rounded tile."""
    from tokenspeed_kernel_amd.ops.gfx950 import mhc

    seen = []
    projections = []
    rounded = (
        torch.full_like(pending.x, float("nan"))
        if probe and pending.addend is not None
        else None
    )

    class Submission:
        def __init__(self, name, kernel, position):
            self.name, self.kernel, self.position = name, kernel, position

        def __getitem__(self, grid):
            def submit(*args, **kwargs):
                if self.name == "finish":
                    assert args[0] is projections[0] and kwargs["QUANT"]
                    seen.append(self.name)
                    return self.kernel[grid](*args, **kwargs)
                if self.name == "shifted":
                    projections.append(args[8])
                assert args[self.position] is pending.x
                assert kwargs.get("addend") is pending.addend
                assert kwargs.get("rounded") is None
                if self.name == "mega":
                    assert kwargs["QUANT"]
                if rounded is not None:
                    kwargs["rounded"] = rounded
                seen.append(self.name)
                return self.kernel[grid](*args, **kwargs)

            return submit

    with pytest.MonkeyPatch.context() as patch:
        for name, key, position in (
            ("mega", "gluon_mega_mhc_gfx950", 2),
            ("shifted", "gluon_mhc_shifted_post_pre_norm_gfx950", 0),
            ("post", "gluon_mhc_post_gfx950", 0),
            ("finish", "gluon_mhc_shifted_post_pre_norm_finish_gfx950", 0),
            ("finish", "gluon_mhc_shifted_finish_decode_gfx950", 0),
        ):
            patch.setattr(mhc, key, Submission(name, getattr(mhc, key), position))
        yield rounded
    assert seen == ([expected, "finish"] if expected == "shifted" else [expected]), (
        expected,
        seen,
    )


def _residual_post(model, pending, residual, pre, hc, norm, *, boundary, final, config):
    """Complete the attention input with the model's own post and FP8 join."""
    if boundary:
        residual = pending.finish(residual)
        if final:
            return residual, model._v41_hc_input(residual, pre, norm), (), None
        x = mixes = quant = None
    else:
        residual, x, mixes, quant = model._v41_hc_post_pre(
            residual,
            pre,
            pending,
            hc_weights=hc,
            packed_weight=None,
            norm=norm,
            hc_norm_eps=config["rms_norm_eps"],
            hc_eps=config["hc_eps"],
            sinkhorn_iters=config["hc_sinkhorn_iters"],
            prefer_overlap=False,
            quantize_fp8=True,
            fp8_staging=None,
        )
    if x is None:
        x, codes, scales = model._v41_hc_input_fp8(residual, pre, norm)
        quant = model.MXFP8Rows(codes, scales, "rowwise")
    assert quant is not None and quant.codes is not None and quant.scales is not None
    return residual, x, mixes or (), quant


@pytest.mark.skipif(_WORLD_SIZE != 8 or not is_cdna4(), reason="requires EP8 gfx950")
@torch.no_grad()
def test_distributed_petit_residual_decode_ep8(monkeypatch, joint_runtime):
    _check_residual(monkeypatch, joint_runtime, decode=True)


@pytest.mark.skipif(_WORLD_SIZE != 8 or not is_cdna4(), reason="requires EP8 gfx950")
@torch.no_grad()
def test_distributed_petit_residual_prompt_ep8(monkeypatch, joint_runtime):
    _check_residual(monkeypatch, joint_runtime, decode=False)


def _check_residual(monkeypatch, runtime, *, decode):
    rt, model = runtime
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if not dist.is_initialized():
        dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    first, moe, placement = _ep8_placement(
        rt, _PROFILES["dsv41_flash_r32"], rank, device
    )
    moe.shared_experts = _joint_fixture(rt, model, device, rank)
    moe.stream_fork = rt.v4.StreamFork(torch.cuda.Stream(device))
    moe.experts.overlaps_shared_experts = True
    moe.experts.supports_deferred_cuda_finalize = False
    layer = _residual_decoder(rt, model, moe, rank, 9)
    state = moe.experts.layer._moe_backend_state
    workspace = petit._get_workspace(device, state.profile)
    mod = _petit_launch_module()
    layout = mod._MegaMoESolution(workspace.config._solution_id).Workspace
    raw = workspace.heap.local_tensor().view(torch.uint8)
    slot = layout.kRankSymBufferBase + rank * layout.kSlotStride
    offset = slot + layout.kRouteOutputSlotOffset
    wire = raw[offset : offset + layout.kRouteOutputBytes].view(32768, 6, 10240)
    epochs = raw[layout.DirectPushEntryCountOffset(rank, 0) :][:1024].view(torch.int32)
    epoch = epochs[0].item()
    counts = (
        [468] * 8
        if decode
        else [32768, 26934, 26933, 30000, 32767, 32768, 26935, 31000]
    )
    n = counts[rank]
    ctx = _residual_context(
        model, counts, n, decode=decode, decoder=False, mixed=not decode
    )
    ids, weights = _routing(n, rank, _PROFILES["dsv41_flash"], 8, device)
    monkeypatch.setattr(
        moe,
        "_compute_topk_output",
        lambda *_: rt.StandardTopKOutput(weights, ids, None),
    )
    gen = torch.Generator(device=device).manual_seed(14100 + rank)
    x = torch.randn(n, 5120, dtype=torch.bfloat16, device=device, generator=gen)
    residual = x[:, None].repeat(1, 4, 1)
    pre = torch.full((n, 4), 0.25, device=device)
    post = torch.full_like(pre, 1.5)
    comb = torch.eye(4, device=device).repeat(n, 1, 1)
    fn = torch.randn(24, 20480, device=device, generator=gen) * 0.01
    hc = (
        model.prepare_mhc_shifted_weight(fn),
        torch.ones(3, device=device),
        torch.zeros(24, device=device),
    )
    norm = SimpleNamespace(weight=torch.ones_like(x[0]), variance_epsilon=1e-20)
    cfg = dict(rms_norm_eps=1e-20, hc_eps=1e-6, hc_sinkhorn_iters=20)
    pair = petit.gluon_petit_live_requests(device)
    original = moe._normal_expert_rows
    terms = []

    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        terms[:] = result
        return result

    monkeypatch.setattr(moe, "_normal_expert_rows", observe)

    def forward(reader):
        result = layer._forward_ffn(
            x, None, ctx, defer_reduce=False, staging=None, allow_local_post=True
        )
        selected = reader and (decode or n >= 26934)
        assert isinstance(result, tuple) == selected
        a, b = result if selected else (result, None)
        if selected:
            assert a is terms[0] and b is terms[1]
        pending = model.V41HCPost(a, post, comb, None, b)
        with _residual_dispatch(
            "mega" if decode else "shifted", pending, probe=True
        ) as rounded:
            mixed, y, mixes, quant = _residual_post(
                model,
                pending,
                residual,
                pre,
                hc,
                norm,
                boundary=False,
                final=False,
                config=cfg,
            )
        assert len(mixes) == 3
        return (
            moe.experts.slot_ids,
            *terms,
            rounded if selected else a,
            mixed,
            y,
            *mixes,
            quant.codes,
            quant.scales,
        )

    graphs = {}

    def compare(live, *, replay):
        nonlocal epoch
        pair[0].fill_(live)
        pair[1].fill_(n)
        for reader in (False, True):
            with (
                model.petit_residual_experiment() if reader else nullcontext()
            ), placement.load_rows.local_replay(n, live):
                placement.physical_load.zero_()
                if reader:
                    torch.bitwise_not(expected[-1], out=wire[:live, :, :width])
                dist.barrier()
                if replay:
                    graph, outputs = graphs[reader]
                    for t in outputs:
                        t.view(torch.uint8).fill_(255)
                    if rank == 3:
                        time.sleep(0.05)
                    graph.replay()
                else:
                    outputs = forward(reader)
                _wait_or_hang(
                    torch.cuda.current_stream().record_event(),
                    180,
                    "EXPERIMENT residual",
                )
                epoch += 1
                assert epochs.tolist() == [epoch] * 256
                slots, routed, shared, added = outputs[:4]
                sends = _expert_counts(slots[:live], 416)
                assert torch.equal(placement.physical_load[0], sends)
                assert torch.equal(
                    _send_counts(moe.experts.layer, device, n)[:, epoch & 1], sends
                )
                assert torch.equal(
                    placement.physical_to_logical_map[0][slots.long()], ids
                )
                assert torch.count_nonzero(routed[live:].view(torch.uint8)) == 0
                assert torch.equal(
                    added.view(torch.uint8), (routed + shared).view(torch.uint8)
                )
                assert all(torch.isfinite(t).all() for t in outputs[1:-2])
                width = 10240 if decode else 5280
                actual = tuple(
                    t.contiguous().view(torch.uint8)
                    for t in (*outputs, wire[:live, :, :width])
                )
                if reader:
                    _assert_exact(actual, expected, rank, live)
                else:
                    expected = tuple(t.clone() for t in actual)
                dist.barrier()
        return expected

    try:
        compare(n, replay=False)
        for reader in (False, True):
            graph = torch.cuda.CUDAGraph()
            with (
                model.petit_residual_experiment() if reader else nullcontext()
            ), placement.load_rows.local_replay(n, n), torch.cuda.graph(graph):
                graphs[reader] = graph, forward(reader)
        x.neg_()
        ids.copy_(ids.flip(0))
        weights.copy_(weights.flip(0))
        before = compare(n, replay=True)
        if decode:
            compare([426, 426, 318, 468, 234, 354, 228, 378][rank], replay=True)
        _move_prompt_slots(rt, first, state, moe.experts.layer, placement, rank)
        after = compare(n, replay=True)
        assert not torch.equal(before[0], after[0])
        for a, b in zip(before[1:], after[1:], strict=True):
            assert torch.equal(a, b)
    finally:
        pair.fill_(1)


@pytest.mark.parametrize(
    "n,expected",
    [
        (426, "mega"),
        (468, "mega"),
        (504, "mega"),
        (1536, "shifted"),
        (26933, "shifted"),
        (32768, "shifted"),
    ],
)
def test_petit_residual_dispatch(monkeypatch, joint_runtime, n, expected):
    """Keep the real model, registration, prepared dispatcher and JIT arguments."""
    from tokenspeed_kernel_amd.ops.gfx950 import mhc

    _, model = joint_runtime

    class DeviceRows(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    class NoLaunch:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: None

    for name in (
        "gluon_mega_mhc_gfx950",
        "gluon_mhc_shifted_post_pre_norm_gfx950",
        "gluon_mhc_shifted_post_pre_norm_finish_gfx950",
        "gluon_mhc_shifted_finish_decode_gfx950",
    ):
        monkeypatch.setattr(mhc, name, NoLaunch())
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(multi_processor_count=256),
    )
    monkeypatch.setattr(
        mhc, "_mega_mhc_counters", lambda _: torch.empty(1536, dtype=torch.int32)
    )
    x = torch.empty(n, 5120, dtype=torch.bfloat16).as_subclass(DeviceRows)
    residual = torch.empty(n, 4, 5120, dtype=x.dtype)
    pre = torch.empty(n, 4)
    hc = torch.empty(4, 24, 20480, dtype=x.dtype), torch.empty(3), torch.empty(24)
    norm = SimpleNamespace(
        weight=torch.empty(5120, dtype=x.dtype), variance_epsilon=1e-20
    )
    for addend in (None, torch.empty_like(x)):
        pending = model.V41HCPost(x, pre, torch.empty(n, 4, 4), None, addend)
        with _residual_dispatch(expected, pending, probe=False):
            _, y, mixes, quant = _residual_post(
                model,
                pending,
                residual,
                pre,
                hc,
                norm,
                boundary=False,
                final=False,
                config=dict(rms_norm_eps=1e-20, hc_eps=1e-6, hc_sinkhorn_iters=20),
            )
        assert len(mixes) == 3 and y.shape == quant.codes.shape == x.shape
        assert quant.scales.shape == (n, 160)


@pytest.mark.skipif(
    _WORLD_SIZE != 8
    or not is_cdna4()
    or os.environ.get("TOKENSPEED_DSV41_REFERENCE_MIXED") != "1",
    reason="reference mixed EXPERIMENT requires eight gfx950 GPUs and opt-in",
)
@torch.no_grad()
def test_distributed_reference_mixed_ep8():
    """EXPERIMENT: compare large-input dispatch through combine to sparse math."""
    from amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8.reference import (
        dequant_mxfp8,
        quantize_mxfp8,
    )
    from tokenspeed_kernel.ops.moe import amd_reference_mixed as ref

    def quantize(value, *, input_quantization):
        return dequant_mxfp8(*quantize_mxfp8(value))

    rank, device = _rank_device()
    profile = _PROFILES["dsv41_flash"]
    group = dist.new_group(backend="gloo")
    layer = _TestMoeLayer(profile, 8, device)
    _weights(layer, profile, rank, 8)
    plan = _make_plan(profile, 8)
    plan["reference_mixed"] = True
    kernel_moe_process_weights(plan, layer)
    slots = layer._moe_backend_state.decode_slots
    views = ref.expert_views(slots)
    runtime = ref.prepare_runtime(group, views, 2)
    gen = torch.Generator(device=device).manual_seed(1234 + rank)
    bias = torch.arange(profile.experts, device=device, dtype=torch.float32) * 1e-5
    for step, maximum in enumerate((1025, 32768, 1025)):
        # Each rank reverses its local slots in place, then restores them.
        if step:
            for bank in layer._moe_backend_state.slot_tensors():
                bank.copy_(bank.flip(0))
        n = (0, 6, 192, 1024, maximum, maximum - 1, 0, 1)[rank]
        x = torch.randn(
            n, profile.hidden, dtype=torch.bfloat16, device=device, generator=gen
        )
        # The gate is a rectangular identity. Use its actual top-k for both paths.
        score = torch.nn.functional.softplus(x[:, : profile.experts].float()).sqrt()
        logical = (score + bias).topk(profile.top_k).indices
        picked = score.gather(1, logical)
        weights = picked * (1.5 / picked.sum(1, keepdim=True))
        ids = logical if step != 1 else logical // 48 * 48 + 47 - logical % 48
        mixed = ref.MixedLayer(runtime, step % 2, views, None)
        actual = mixed.routed(x, weights, ids, maximum)

        def check():
            assert actual.shape == x.shape and actual.dtype == torch.bfloat16
            assert torch.isfinite(actual).all()
            if not n:
                return
            sample = torch.arange(0, n, max(n // 32, 1), device=device)
            sample[-1] = n - 1
            routes = _route_reference(
                x[sample], logical[sample], profile, quantize=quantize
            )
            expected = (routes * weights[sample, :, None]).bfloat16().float().sum(1)
            cosine = torch.nn.functional.cosine_similarity(
                actual[sample].float(), expected.bfloat16().float()
            )
            assert cosine.min() >= 0.9999, cosine.min()

        _check_all_ranks(device, check)
    dist.destroy_process_group(group)


@pytest.mark.skipif(
    _WORLD_SIZE != 8 or not is_cdna4(), reason="requires eight gfx950 GPUs"
)
@pytest.mark.parametrize("profile_name", ("dsv41_flash", "dsv41_flash_dspark"))
@torch.no_grad()
def test_distributed_petit_n16_ep8(profile_name):
    """Mixed, idle and fallback calls must match the displaced padded kernels."""
    rank, device = _rank_device()
    profile = _PROFILES[profile_name]
    plan = _make_plan(profile, 8)
    layers = []
    for n16 in (False, True):
        layer = _TestMoeLayer(profile, 8, device)
        _dense_weights(layer, rank)
        kernel_moe_process_weights(dict(plan, ep8_decode=n16), layer)
        state = layer._moe_backend_state
        assert len(state.slot_tensors()) == 4
        assert bool(state.decode_slots) == n16
        layers.append(layer)
    for counts in ([1, 33, 64, 65, 0, 97, 466, 1100], [640] * 8, [4096] * 8):
        n = counts[rank]
        x = _decode_combine_rows(n, rank, profile, device)
        ids, weights = _served_decode_routing(n, rank, profile, device, 0)

        def run(layer):
            return _decode_combine_apply(
                plan, layer, x, ids, weights, counts, n
            ).clone()

        def compare(actual, expected):
            assert torch.isfinite(actual).all()
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

        expected, actual = map(run, layers)
        _check_all_ranks(device, lambda: compare(actual, expected))
        if n == 640:
            visits = torch.zeros((), device=device)
            for finalize in (False, True):

                def overlap(layer):
                    return _decode_combine_apply(
                        plan,
                        layer,
                        x,
                        ids,
                        weights,
                        counts,
                        n,
                        finalize,
                        lambda: visits.add_(1),
                    ).clone()

                original, packed = map(overlap, layers)
                _check_all_ranks(device, lambda: compare(packed, original))
            assert visits.item() == 4
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run(layers[1])
        for _ in range(2):
            for layer in layers:
                for bank in layer._moe_backend_state.slot_tensors():
                    bank.copy_(bank.roll(1, 0))
            x.neg_()
            expected = run(layers[0])
            graph.replay()
            _check_all_ranks(device, lambda: compare(captured, expected))
