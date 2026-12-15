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
before/after comparison; PETIT_MAX_TOKENS_PER_RANK then sizes every workspace like
the other checkout's (see _capacity). Local fixtures are independent of benchmark
timing scope. Normal single-process pytest skips the GPU test.
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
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
    # DeepSeek V4.1 Flash's 384 experts with 32 redundant slots (416, EP8
    # only): a replicated placement's layer.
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
# A replicated profile's logical experts: the routes it serves are drawn and
# checked as this profile's.
_LOGICAL_PROFILE = {"dsv41_flash_r32": "dsv41_flash"}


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
    """The per-rank token capacity this test sizes the profile's workspace to.

    The largest a server may size it to, or PETIT_MAX_TOKENS_PER_RANK, at most
    that, when set: an earlier checkout's largest capacity makes the capacity
    cases send the same token counts on both, for an exact before/after
    comparison through PETIT_OUTPUT_DIR.
    """
    largest = gluon_petit_capacity(
        profile.experts,
        profile.top_k,
        profile.hidden,
        profile.logical_intermediate,
        ep_size,
    ).max_tokens_per_rank
    requested = os.environ.get("PETIT_MAX_TOKENS_PER_RANK")
    if requested is None:
        return largest
    assert 0 < int(requested) <= largest, (
        f"PETIT_MAX_TOKENS_PER_RANK={requested}: {profile.name} at EP{ep_size} "
        f"fits at most {largest} tokens per rank"
    )
    return int(requested)


def _make_plan(profile: _BenchmarkProfile, ep_size: int) -> dict:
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
        persistent_max_num_tokens_per_gpu=_capacity(profile, ep_size),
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


def _route_reference(x, ids, profile):
    """Each selected expert's BF16 output, ``[tokens, top_k, hidden]`` in FP32."""
    xq = _quantized_reference(x, input_quantization=True)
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
        hidden = _quantized_reference(hidden, input_quantization=False)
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
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    rank = dist.get_rank()
    device = torch.device("cuda", local_rank)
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


# vLLM's DEP8 DeepSeek V4.1 Flash takes 32,768-token prefill steps per GPU.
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
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    rank = dist.get_rank()
    device = torch.device("cuda", local_rank)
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
    {
        "MegaMoEStage1",
        "MegaMoEStage2",
        "MegaMoECombine",
        "MegaMoEStage12",
        "MegaMoEStage12Combine",
    }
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
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    rank = dist.get_rank()
    device = torch.device("cuda", local_rank)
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
        torch.cuda.synchronize()
        dist.barrier()
        return out

    run([16] * ws, do_finalize=True)
    assert not workspace.variants_compiled, "compiled outside startup warmup"
    with kernel_warmup(enabled=True):
        run([16] * ws, do_finalize=True)
    assert workspace.variants_compiled
    counts = workspace.config.variant_token_counts()
    expected = {
        "dsv41_flash": (0, 1, 2, 480, 481, 512, 513, 1008, 1009),
        "dsv41_flash_dspark": (0, 1, 2, 12, 16, 24, 32, 352, 353, 704, 705),
    }
    launch = _petit_launch_module()
    # The decode modes are on by default for DSv4.1 Flash at 8 ranks
    # (DecodeModesDefault), off elsewhere, unless their variables are set.
    default = launch.DecodeModesDefault(
        ws, workspace.config.model_dim, workspace.config.inter_dim
    )
    if launch.kStage2M64MaxTokens or any(
        default if bound is None else bound
        for bound in (
            launch.kFusedStage2MaxTokens,
            launch.kPipelinedDispatchMaxTokens,
            launch.kLogicalInterMaxTokens,
        )
    ):
        # TOKENSPEED_PETIT_STAGE2_M64 names its paired calls' variants too: the
        # count classes split at its bound and between 0 rows and paired rows
        # (16 is the first paired count in 0's Triton class); likewise
        # TOKENSPEED_PETIT_FUSED_STAGE2's fused calls,
        # TOKENSPEED_PETIT_PIPELINED_DISPATCH's pipelined ones and
        # TOKENSPEED_PETIT_LOGICAL_INTER's logical-width ones.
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
        for count in sorted({*counts, 848, 849, 1023, 1024, capacity - 1, capacity}):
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
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    rank = dist.get_rank()
    device = torch.device("cuda", local_rank)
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
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    rank = dist.get_rank()
    device = torch.device("cuda", local_rank)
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


def _all_ranks(check, device) -> None:
    """Run ``check`` on every rank and fail every rank when any rank's check
    fails (its own AssertionError on that rank, a count of the others on the
    rest), so no rank proceeds to the next collective alone."""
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


def _replicated_slots(experts: int, slots: int, ws: int) -> torch.Tensor:
    """A seeded replicated placement: the logical expert of each of ``slots``
    slots (rank-major). The ``slots - experts`` replicas go to the experts
    hottest in the recorded decode load, D'Hondt-style (the hottest takes
    the most), and the whole is shuffled, so some replicas share a rank."""
    load = torch.tensor(_SERVED_DECODE_SLOT_WEIGHTS, dtype=torch.float64)
    load = load.view(-1, experts).sum(dim=0)
    count = torch.ones(experts, dtype=torch.int64)
    for _ in range(slots - experts):
        count[int(torch.argmax(load / count))] += 1
    logical = torch.repeat_interleave(torch.arange(experts), count)
    order = torch.randperm(slots, generator=torch.Generator().manual_seed(20261214))
    return logical[order].to(torch.int32)


def _route_logits(ids: torch.Tensor, experts: int) -> torch.Tensor:
    """FP32 router logits whose sqrt-softplus top-k (no bias) is ``ids`` in
    their order: each route's expert above every other, in descending rank."""
    rows, top_k = ids.shape
    logits = torch.full((rows, experts), -8.0, device=ids.device)
    rank = torch.arange(top_k, device=ids.device, dtype=torch.float32)
    logits.scatter_(1, ids.long(), (8.0 - rank).expand(rows, -1).contiguous())
    return logits


def _route_topk(logits: torch.Tensor, top_k: int, route_remap=None):
    """The router's top-k of ``logits`` as DeepseekV4TopK calls moe_topk
    (renormalized, FP32 weights), with ``route_remap`` mapping its ids to
    Petit's slots in the same launch."""
    from tokenspeed_kernel.ops.moe import moe_topk

    extra = {} if route_remap is None else {"route_remap": route_remap}
    return moe_topk(logits, top_k, "sqrt_softplus", "topk", True, 1.0, **extra)


def _replica_tables(slot_experts: torch.Tensor, experts: int, device):
    """``ExpertDispatch`` of a placement (each logical expert's slots)."""
    from tokenspeed_kernel.ops.moe import ExpertDispatch

    count = torch.bincount(slot_experts.long(), minlength=experts)
    replicas = torch.full((experts, int(count.max())), -1, dtype=torch.int32)
    for expert in range(experts):
        found = (slot_experts == expert).nonzero().flatten().to(torch.int32)
        replicas[expert, : found.numel()] = found
    return ExpertDispatch(
        replicas.to(device).contiguous(), count.to(torch.int32).to(device)
    )


@pytest.mark.skipif(
    _WORLD_SIZE not in (4, 8) or not is_cdna4(),
    reason="requires torchrun with four or eight gfx950 GPUs",
)
@pytest.mark.parametrize(
    "profile_name", ("dsv41_flash", "dsv41_flash_dspark", "dsv41_flash_r32")
)
def test_distributed_petit_permuted_placement_equals_trivial(profile_name):
    """A static expert permutation, or a placement with replicas, changes no
    output bit.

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

    With TOKENSPEED_DSV41_ROUTER_FUSED_REMAP=1 (``_ROUTER``) the placed layer's
    routes come from the router's top-k (router logits whose top-k is the
    drawn routes) writing the slots in its own launch (moe_topk's
    ``route_remap``: the replica tables and salt, or the permutation's map as
    a one-column table), captured into the graph with Petit; those slots
    must equal the separate mapping's and the weights the plain top-k's, bit
    for bit, and both layers take those weights.

    ``dsv41_flash_r32``: DeepSeek V4.1 Flash's 384 experts placed on 416
    slots with 32 replicas of its hottest experts (``--ep-num-redundant-experts
    32``). Replicas hold identical weights and each route takes one replica
    (``dispatch_topk_ids_hashed``, vLLM's per-route hash, as
    ``DeepseekV4MoE.replica_dispatch`` serves it; the launch's ids equal its
    tensor-op form), so the replicated layer equals the trivial 384-expert
    layer bit for bit too; the served decode shapes (466 and 582 rows a rank
    under the recorded decode load) are among its cases.
    """
    from tokenspeed_kernel.ops.moe import (
        ExpertDispatch,
        dispatch_topk_ids_hashed,
        replica_hash_salt,
    )

    placed_profile = _PROFILES[profile_name]
    profile = _PROFILES[_LOGICAL_PROFILE.get(profile_name, profile_name)]
    replicated = placed_profile is not profile
    ws = _WORLD_SIZE
    if ws not in placed_profile.world_sizes:
        pytest.skip(f"{profile_name} is not registered for EP{ws}")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    rank = dist.get_rank()
    device = torch.device("cuda", local_rank)
    local_experts = profile.experts // ws
    placed_local = placed_profile.experts // ws
    if replicated:
        # The same replicated placement on every rank (seeded).
        perm = _replicated_slots(profile.experts, placed_profile.experts, ws)
        assert torch.bincount(perm.long()).max() > 1
        tables = _replica_tables(perm, profile.experts, device)
        salt = replica_hash_salt(3, rank)
        slot_of = None
    else:
        # The same permutation on every rank (a seeded CPU generator).
        perm = torch.randperm(
            profile.experts, generator=torch.Generator().manual_seed(20261206)
        ).to(torch.int32)
        assert (perm != torch.arange(profile.experts, dtype=torch.int32)).any()
        slot_of = torch.empty_like(perm)
        slot_of[perm.long()] = torch.arange(profile.experts, dtype=torch.int32)
        slot_of = slot_of.to(device)
    route_remap = None
    if _ROUTER.fused_remap:
        # The layer's route_remap (deepseek_v41_moe.static_route_remap).
        route_remap = (
            (tables, salt)
            if replicated
            else (
                ExpertDispatch(
                    slot_of.unsqueeze(1),
                    torch.ones(profile.experts, dtype=torch.int32, device=device),
                ),
                0,
            )
        )
    layers, plans = {}, {}
    for name, slot_experts, layer_profile in (
        ("trivial", None, profile),
        ("placed", perm, placed_profile),
    ):
        layers[name] = _TestMoeLayer(layer_profile, ws, device)
        _weights(layers[name], layer_profile, rank, ws, slot_experts=slot_experts)
        plans[name] = _make_plan(layer_profile, ws)
        kernel_moe_process_weights(plans[name], layers[name])
    # The workspace build created the device's (live, padded) pair eagerly:
    # the placed call below is captured before any eager Petit call, and a
    # pair first created inside that capture would hold uninitialized counts
    # for the eager calls after it (test_gluon_petit_live_rows.py).
    live_rows_pairs = sys.modules["lib.moe.rocm.mega_moe"]._live_rows_pairs
    assert live_rows_pairs[device].tolist() == [1, 1]

    cases = [
        ("uneven", {8: [0, 1, 15, 16, 31, 32, 63, 64], 4: [0, 1, 12, 24]}[ws]),
        ("balanced", [256] * ws),
        ("stage1_m64_w4", [640] * ws),
        ("one_busy", [1024] + [0] * (ws - 1)),
    ]
    if replicated:
        # The served decode shapes under the recorded decode load (a served
        # decode step's mean live and DP-maximum rows a rank).
        cases += [("served-466", [466] * ws), ("served-582", [582] * ws)]
    for case, counts in cases:
        count = counts[rank]
        x = torch.empty((count, profile.hidden), device=device, dtype=torch.bfloat16)
        ids, weights = _routing(count, rank, profile, ws, device)
        slots = torch.empty_like(ids)
        logits = torch.empty((count, profile.experts), device=device)

        def refresh(step):
            values = torch.arange(x.numel(), device=device).reshape(x.shape)
            x.copy_((((values * 13 + rank * 7 + step * 17) % 127) - 63).float() * 4.0)
            if case.startswith("served"):
                new_ids, new_weights = _served_decode_routing(
                    count, rank, profile, device, step
                )
            else:
                new_ids, new_weights = _routing(count, rank + step, profile, ws, device)
            if step and not case.startswith("served"):
                # Every route on one rank's logical experts (trivially one
                # destination; the permutation spreads them).
                new_ids = (new_ids % local_experts) + (step % ws) * local_experts
            ids.copy_(new_ids)
            weights.copy_(new_weights)
            if route_remap is not None:
                # The router's top-k of logits selecting these routes; both
                # layers take its weights.
                logits.copy_(_route_logits(ids, profile.experts))
                plain_weights, plain_ids = _route_topk(logits, profile.top_k)
                assert torch.equal(plain_ids, ids)
                weights.copy_(plain_weights)
            if replicated:
                # The served launch, checked against its tensor-op form.
                chosen = dispatch_topk_ids_hashed(ids, tables, salt)
                assert torch.equal(
                    chosen, dispatch_topk_ids_hashed(ids, tables, salt, tensor_ops=True)
                )
                assert torch.equal(perm.to(device)[chosen.long()], ids)
                slots.copy_(chosen)
            else:
                slots.copy_(slot_of[ids.long()])
            if route_remap is not None:
                # The fused launch's slots and weights equal the mapping's.
                fused_weights, fused_slots = _route_topk(
                    logits, profile.top_k, route_remap
                )
                assert torch.equal(fused_slots, slots)
                assert torch.equal(fused_weights, weights)

        def run(name, topk_ids, topk_weights=None):
            return kernel_moe_apply(
                plans[name],
                x,
                layers[name],
                x.new_empty((count, 0)),
                topk_weights=weights if topk_weights is None else topk_weights,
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
        def run_placed():
            if route_remap is None:
                return run("placed", slots)
            # The router's top-k writing the slots, then Petit.
            fused_weights, fused_slots = _route_topk(
                logits, profile.top_k, route_remap
            )
            return run("placed", fused_slots, fused_weights)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run_placed()
        for step in (0, 1, 2):
            refresh(step)
            trivial = run("trivial", ids).clone()
            placed = run_placed().clone()
            graph.replay()
            replayed = captured.clone()
            torch.cuda.synchronize()
            moved = int((slots // placed_local != ids // local_experts).sum())
            diff = (
                (placed.float() - trivial.float()).abs().max().item() if count else 0.0
            )
            # This rank's routes per destination rank under the placement.
            sent = torch.bincount(slots.flatten().long() // placed_local, minlength=ws)
            print(
                f"[placement] rank {rank} {profile_name} {case} step {step} "
                f"rows {count} routes moved {moved} max|placed-trivial| {diff} "
                f"sent {sent.tolist()}"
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

            _all_ranks(check, device)
            dist.barrier()
        del graph
        torch.cuda.synchronize()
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
@pytest.mark.parametrize("profile_name", ("dsv41_flash", "dsv41_flash_dspark"))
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
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    rank = dist.get_rank()
    device = torch.device("cuda", local_rank)
    layer = _TestMoeLayer(profile, ws, device)
    _weights(layer, profile, rank, ws)
    plan = _make_plan(profile, ws)
    kernel_moe_process_weights(plan, layer)
    pair = petit.gluon_petit_live_requests(device)
    assert pair.tolist() == [1, 1]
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
        # A served DEP8 step: 77.6 live of a DP maximum of 97.0 requests a rank.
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
                # output); at (1, 1) they are the experts' outputs.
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

            _all_ranks(check, device)
            dist.barrier()
        del graphs, graph
        torch.cuda.synchronize()
        dist.barrier()
    assert pair.tolist() == [1, 1]


# A recorded decode load of DeepSeek V4.1 Flash's layer 10 (TokenSpeed's
# expert-load records of an AgentX hour, decode-only steps, summed over the 8
# DP ranks) under that hour's plan-2d placement: each physical slot's
# routes, scaled to 1-9999. Slot 81 takes 2.6 % of every route and rank 0's
# slots almost none, so served decode counts give experts of 0, 1-32, 33-64
# and several hundred rows on one rank.
_SERVED_DECODE_SLOT_WEIGHTS = (
    5, 5, 5, 5, 1, 2, 1, 1, 2, 1, 1, 1, 1, 1, 3, 1,
    7, 3, 5, 2, 1, 6, 1, 5, 1, 2, 7, 1, 4, 1, 1, 2,
    8, 3, 6615, 1, 7, 3, 1, 1, 6, 1, 1, 4, 3, 2, 1, 1,
    9, 130, 19, 390, 7, 171, 156, 196, 254, 10, 67, 328, 21, 213, 479, 117,
    38, 7, 9, 9, 14, 52, 137, 33, 14, 141, 29, 424, 67, 10, 26, 95,
    496, 9999, 18, 27, 243, 61, 290, 84, 101, 22, 468, 108, 221, 115, 9, 20,
    96, 241, 59, 27, 20, 347, 937, 18, 105, 95, 528, 38, 174, 11, 1039, 1057,
    75, 14, 45, 8, 1326, 66, 417, 114, 1385, 21, 38, 72, 740, 990, 61, 25,
    225, 289, 155, 127, 22, 202, 39, 965, 2459, 54, 584, 30, 40, 316, 93, 109,
    289, 140, 99, 583, 83, 24, 18, 180, 38, 25, 141, 72, 403, 62, 1538, 112,
    161, 16, 23, 139, 148, 10, 80, 85, 26, 33, 10, 493, 212, 42, 310, 6223,
    70, 181, 142, 48, 388, 214, 107, 52, 877, 494, 32, 670, 275, 30, 330, 114,
    32, 1173, 1566, 693, 17, 341, 73, 2021, 159, 61, 19, 39, 12, 47, 85, 44,
    517, 2319, 421, 190, 118, 95, 141, 112, 197, 237, 148, 128, 35, 134, 1449, 29,
    69, 190, 75, 612, 16, 147, 10, 314, 28, 69, 12, 112, 157, 1389, 44, 16,
    80, 597, 561, 697, 146, 51, 79, 132, 71, 311, 18, 1701, 123, 115, 271, 102,
    113, 88, 881, 13, 158, 24, 1540, 23, 72, 20, 207, 14, 839, 22, 350, 138,
    20, 415, 4, 200, 564, 48, 59, 26, 240, 370, 3493, 209, 43, 577, 37, 53,
    195, 40, 299, 23, 41, 230, 81, 1419, 1201, 179, 247, 113, 310, 27, 672, 74,
    31, 2893, 71, 169, 64, 122, 131, 381, 1, 57, 34, 771, 20, 10, 135, 18,
    288, 318, 143, 44, 14, 165, 426, 366, 31, 1403, 278, 38, 39, 105, 17, 2182,
    39, 2, 656, 34, 959, 182, 9, 374, 20, 388, 19, 574, 151, 773, 3, 73,
    97, 92, 17, 231, 204, 27, 302, 74, 226, 22, 14, 1015, 1645, 53, 140, 264,
    47, 40, 838, 184, 41, 48, 334, 11, 65, 107, 62, 453, 1353, 126, 2821, 726,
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


# Petit's switches as the GPU tests set them, by field: the attribute each
# switch's variable is read into at import, in the launch module ("launch",
# lib.moe.rocm.mega_moe) or in TokenSpeed's caller ("caller", gluon.py).
_PETIT_SWITCHES = {
    "m64_rows": ("launch", "kStage2M64MaxTokens"),  # STAGE2_M64 row bound
    "direct": ("caller", "_PETIT_DIRECT_ROUTES"),  # DIRECT_ROUTES
    "fused": ("caller", "_PETIT_FUSED_QUANT"),  # FUSED_QUANT row bound
    "fused12": ("launch", "kFusedStage2MaxTokens"),  # FUSED_STAGE2 row bound
    "combine": ("launch", "kFusedCombine"),  # FUSED_COMBINE (1 or 2)
    "pipelined": ("launch", "kPipelinedDispatchMaxTokens"),  # PIPELINED_DISPATCH
    "logical": ("launch", "kLogicalInterMaxTokens"),  # LOGICAL_INTER row bound
    "finish": ("launch", "kFinishCombine"),  # FUSED_COMBINE=2
    "zero": ("launch", "kCombineZeroFiller"),  # COMBINE_ZERO_FILLER
    "share": ("launch", "kStage2ShareW2MaxTokens"),  # STAGE2_SHARE_W2 row bound
    "ahead": ("launch", "kPushListsAheadMaxTokens"),  # PUSH_LISTS_AHEAD row bound
    "policy": ("launch", "kWeightPolicyMaxTokens"),  # WEIGHT_POLICY row bound
    "reducers": ("launch", "kCombineReducers"),  # COMBINE_REDUCERS count
    # Not Petit's: TokenSpeed's router (TOKENSPEED_DSV41_ROUTER_FUSED_REMAP).
    "fused_remap": ("router", "fused_remap"),
}
# TOKENSPEED_DSV41_ROUTER_FUSED_REMAP, read from the environment as
# DeepseekV4MoE reads it when a layer is built: the tests that route through
# the router's top-k (the permuted placement test, the soak) then take Petit's
# slot ids from the top-k's own launch (moe_topk's route_remap) and put Petit
# on the top-k's stream with the shared expert's work forked beside it.
_ROUTER = SimpleNamespace(
    fused_remap=os.environ.get("TOKENSPEED_DSV41_ROUTER_FUSED_REMAP", "0") == "1"
)


def _switch_owners(module) -> dict:
    return {"launch": module, "caller": petit, "router": _ROUTER}


def _switches(module, fields=tuple(_PETIT_SWITCHES)) -> dict:
    """The current values of the named switch fields (all by default)."""
    owners = _switch_owners(module)
    return {
        field: getattr(owners[_PETIT_SWITCHES[field][0]], _PETIT_SWITCHES[field][1])
        for field in fields
    }


def _set_switches(module, values: dict) -> dict:
    """Set the switch fields ``values`` names; return their previous values
    (which ``_set_switches`` restores)."""
    previous = _switches(module, tuple(values))
    owners = _switch_owners(module)
    for field, value in values.items():
        owner, name = _PETIT_SWITCHES[field]
        setattr(owners[owner], name, value)
    return previous


def _decode_variants(capacity: int) -> dict:
    """test_distributed_petit_decode_variants_bit_exact's variants: name ->
    every field of _PETIT_SWITCHES ("default" every switch off, each other
    variant its fields on top). Row bounds take ``capacity`` (every call)."""
    c = capacity
    off = dict(
        m64_rows=0,
        direct=False,
        fused=0,
        fused12=0,
        combine=False,
        pipelined=0,
        logical=0,
        finish=False,
        zero=False,
        share=0,
        ahead=0,
        policy=0,
        reducers=0,
        # The router's (these variants' routes are precomputed: no effect).
        fused_remap=False,
    )
    # The served decode set f12pdli, and the fused combine with vLLM's
    # finish handoff (TOKENSPEED_PETIT_FUSED_COMBINE=2).
    f12pdli = dict(direct=True, fused=c, fused12=c, pipelined=c, logical=c)
    finish = dict(f12pdli, combine=True, finish=True)
    on = {
        "default": {},
        "stage2_m64": dict(m64_rows=c),
        "direct_routes": dict(direct=True),
        "fused_quant": dict(fused=c),
        "all": dict(m64_rows=c, direct=True, fused=c),
        "fused_stage2": dict(fused12=c),
        "fused_combine": dict(fused12=c, combine=True),
        "fused_all": dict(m64_rows=c, direct=True, fused=c, fused12=c, combine=True),
        "pipelined_dispatch": dict(pipelined=c),
        "pipelined_p3": dict(direct=True, fused=c, pipelined=c),
        "pipelined_fused_p3": dict(direct=True, fused=c, fused12=c, pipelined=c),
        "logical_inter": dict(logical=c),
        "logical_stage2_m64": dict(m64_rows=c, logical=c),
        "logical_fused_combine": dict(fused12=c, combine=True, logical=c),
        "logical_pipelined_fused_p3": f12pdli,
        "fused_finish": dict(fused12=c, combine=True, finish=True),
        "f12pdli_finish": finish,
        "zero_filler": dict(zero=True),
        "fused_combine_zero": dict(fused12=c, combine=True, zero=True),
        "f12pdli_zero": dict(f12pdli, zero=True),
        "f12pdli_finish_zero": dict(finish, zero=True),
        "f12pdli_w2": dict(f12pdli, share=c),
        "f12pdli_zero_w2": dict(f12pdli, zero=True, share=c),
        "f12pdli_finish_zero_w2": dict(finish, zero=True, share=c),
        "f12pdli_zero_la": dict(f12pdli, zero=True, ahead=c),
        "f12pdli_zero_w2_la": dict(f12pdli, zero=True, share=c, ahead=c),
        "f12pdli_zero_wp": dict(f12pdli, zero=True, policy=c),
        "f12pdli_zero_w2_wp": dict(f12pdli, zero=True, share=c, policy=c),
        "f12pdli_finish_zero_w2_wp": dict(finish, zero=True, share=c, policy=c),
        "f12pdli_finish_zero_w2_r128": dict(finish, zero=True, share=c, reducers=128),
    }
    return {name: {**off, **fields} for name, fields in on.items()}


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
    """The opt-in decode variants change no output bit.

    TOKENSPEED_PETIT_STAGE2_M64 (stage 2 pairing an expert's adjacent 32-row
    blocks, so W2 streams once per 64 rows), TOKENSPEED_PETIT_DIRECT_ROUTES
    (Stage1 reads the router's ids and weights instead of copies of them) and
    TOKENSPEED_PETIT_FUSED_QUANT (Stage1's dispatch quantizes the BF16 rows it
    pushes instead of a separate quantize launch) and TOKENSPEED_PETIT_FUSED_STAGE2
    (stage two's tickets in the stage-1 launch, each behind its own block's
    stage-1 tiles; eight-wave stage-1 tiles take one block by two W2 tiles a
    ticket) with or without TOKENSPEED_PETIT_FUSED_COMBINE (the combine in
    that launch too: one launch a layer; =2 with vLLM's finish handoff:
    write-through returns and a per-rank finish signal from the rank's last
    CTA, no grid barrier) and TOKENSPEED_PETIT_PIPELINED_DISPATCH
    (the dispatch's producer blocks push one row a wave, each row loaded
    ahead of the previous row's stores) and TOKENSPEED_PETIT_LOGICAL_INTER
    (stages one and two compute only the logical 2,304 intermediate columns
    of the zero-padded 2,560) and TOKENSPEED_PETIT_COMBINE_ZERO_FILLER (the
    combine, its own launch or fused, zeroes a padded replay's filler rows
    instead of TokenSpeed's zeroing launch) and TOKENSPEED_PETIT_STAGE2_SHARE_W2
    (the fused eight-wave tickets take two blocks of one expert and load W2
    once for both) and TOKENSPEED_PETIT_PUSH_LISTS_AHEAD (the pipelined
    dispatch's producers push their lists back to back, the next list's first
    loads ahead of the current list's drain) and TOKENSPEED_PETIT_WEIGHT_POLICY
    (each fused ticket's weight loads cached for an expert with several
    blocks, non-temporal for a lone one) and TOKENSPEED_PETIT_COMBINE_REDUCERS
    (the finish handoff's CTAs from 128 up leave after their tickets; 128
    wait and reduce), alone and together, must equal the
    default path bit for bit: eager,
    deferred routes, a captured graph replayed at (1, 1) and as a padded
    decode replay with the live pair. Served decode shapes (466 and 582 rows a
    rank, a served decode step's mean live and DP-maximum rows) are drawn from the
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
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    rank = dist.get_rank()
    device = torch.device("cuda", local_rank)
    plan = _make_plan(profile, ws)
    layers = {}
    for kind in ("sparse", "dense"):
        layer = _TestMoeLayer(profile, ws, device)
        _weights(layer, profile, rank, ws)
        if kind == "dense":
            _dense_weights(layer, rank)
        kernel_moe_process_weights(plan, layer)
        layers[kind] = layer
    pair = petit.gluon_petit_live_requests(device)
    capacity = _capacity(profile, ws)
    variants = _decode_variants(capacity)
    # PETIT_DECODE_VARIANTS=a,b,... runs only those variants beside "default".
    selected = os.environ.get("PETIT_DECODE_VARIANTS", "")
    if selected:
        names = [n for n in selected.split(",") if n]
        assert set(names) <= set(variants), sorted(set(names) - set(variants))
        variants = {
            n: v for n, v in variants.items() if n == "default" or n in names
        }
    print(f"[decode-variants] {profile_name} variants {','.join(variants)}")
    initial = _switches(module)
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
                outputs = {}
                workspace = petit._get_workspace(device, layer._moe_backend_state.profile)
                for name, switches in variants.items():
                    _set_switches(module, switches)
                    v = SimpleNamespace(**switches)
                    assert petit._import_petit_kernel().ops.mega_moe_combine_zero_filler() == v.zero
                    if count:
                        # The variant takes its path at this count.
                        solution = workspace.config._solution_id_for_tokens(count)
                        assert module.MegaMoEStage2Tile(solution, count) == (
                            (
                                "fused_finish"
                                if v.finish
                                else "fused_combine" if v.combine else "fused"
                            )
                            if v.fused12
                            else "m64" if v.m64_rows else "m32"
                        )
                        assert module.MegaMoEPipelinedDispatch(solution, count) == bool(
                            v.pipelined
                        )
                        # The shared-W2 tickets need the fused eight-wave tile.
                        assert module.MegaMoEStage2ShareW2(solution, count) == (
                            bool(v.share)
                            and bool(v.fused12)
                            and module.MegaMoEStage1Tile(solution, count) == "m64_w8"
                        )
                        assert module.MegaMoEPushListsAhead(solution, count) == (
                            bool(v.ahead) and bool(v.pipelined)
                        )
                        assert module.MegaMoEWeightPolicy(solution, count) == (
                            bool(v.policy) and bool(v.fused12)
                        )
                        assert module._MegaMoESolution(solution).CombineReducers(
                            count
                        ) == (v.reducers if v.finish and v.fused12 else 0)
                        # The weights are padded from the logical 2,304 columns
                        # to 2,560; the switch computes the 2,304 only.
                        assert workspace.config.logical_inter_dim == 2304
                        assert module.MegaMoEComputeInterDim(
                            solution, count, workspace.config.logical_inter_dim
                        ) == (2304 if v.logical else 0)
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
                        torch.testing.assert_close(got["replay"], got["eager"], atol=0, rtol=0)
                        if padded_requests is not None:
                            live_rows = served_live[rank] * per_request
                            torch.testing.assert_close(
                                got["padded-replay"][:live_rows],
                                got["live-eager"],
                                atol=0,
                                rtol=0,
                            )
                            assert torch.count_nonzero(got["padded-replay"][live_rows:]) == 0
                    assert torch.isfinite(base["eager"]).all()
                    if kind == "sparse" and count:
                        expected = _reference(x, ids, weights, profile)
                        for name in variants:
                            torch.testing.assert_close(
                                outputs[name]["eager"], expected, atol=2e-6, rtol=8e-3
                            )

                _all_ranks(check, device)
                dist.barrier()
    finally:
        _set_switches(module, initial)
    assert pair.tolist() == [1, 1]


# The soak's switch sets (fields of _PETIT_SWITCHES): the served Petit
# switches f12 and those plus TOKENSPEED_PETIT_PIPELINED_DISPATCH (pd), at the
# served row bound 1024, and pd with the combine fused into the launch (pdc:
# TOKENSPEED_PETIT_FUSED_COMBINE's, whose environment value 2 gives the finish
# handoff). Switches the soak does not set, such as
# TOKENSPEED_PETIT_LOGICAL_INTER and TOKENSPEED_PETIT_COMBINE_ZERO_FILLER, keep
# their environment values.
_SOAK_F12 = dict(m64_rows=0, direct=True, fused=1024, fused12=1024, combine=False)
_SOAK_VARIANTS = {
    "f12": dict(_SOAK_F12, pipelined=0),
    "pd": dict(_SOAK_F12, pipelined=1024),
    "pdc": dict(_SOAK_F12, combine=True, pipelined=1024),
}
# Padded rows a rank of the soak's captured graphs (6 rows a request): decode
# graphs on both producer geometries (cta192 below 512 rows, cta56 from 512) and
# both stage-1 tiles, and one past the switches' 1,024 rows (the default
# two-launch path in the same collective as the other ranks' fused launches).
_SOAK_PADDED_ROWS = (96, 300, 468, 516, 600, 1200)
_SOAK_PACKET_TYPES = {1: "INVALID", 2: "KERNEL_DISPATCH", 3: "BARRIER_AND", 4: "AGENT_DISPATCH", 5: "BARRIER_OR"}


def _soak_packets(rocgdb_queues: str, packets: int) -> tuple[list[str], list[tuple]]:
    """rocgdb -ex commands that read up to ``packets`` AQL packets from each HSA
    queue's read index (from an ``info queues`` listing), and their keys. With
    PETIT_SOAK_DUMP_BEFORE=n, n packets before the read index too (a queue's
    read index can lag the packets its processor already consumed)."""
    import re

    before = int(os.environ.get("PETIT_SOAK_DUMP_BEFORE", "0"))
    commands, keys = [], []
    pattern = re.compile(
        r"AMDGPU Queue (\S+) \(QID (\d+)\)\s+HSA\s+(\d+)\s+(\d+)\s+(\d+)\s+(0x[0-9a-f]+)"
    )
    for match in pattern.finditer(rocgdb_queues):
        name, _, read, write, size, address = match.groups()
        read, write, slots = int(read), int(write), int(size) // 64
        first = max(0, read - before) if write > read else read
        for index in range(first, min(read + packets, write)):
            slot = index % slots
            commands += ["-ex", f"x/16xw {int(address, 16) + slot * 64:#x}"]
            keys.append((name, index))
    return commands, keys


def _soak_decode_packets(text: str, keys: list[tuple]) -> tuple[list[str], list[int]]:
    """Decode the ``x/16xw`` dumps of _soak_packets: one line a packet (type,
    barrier bit, kernel object or dependency signals) and the signal handles."""
    import re

    words = [int(w, 16) for w in re.findall(r"\t(0x[0-9a-f]{8})", text)]
    lines, signals = [], []
    for index, key in enumerate(keys):
        packet = words[index * 16 : index * 16 + 16]
        if len(packet) < 16:
            break
        header = packet[0] & 0xFFFF
        kind = _SOAK_PACKET_TYPES.get(header & 0xFF, f"type{header & 0xFF}")
        barrier = (header >> 8) & 1
        quads = [packet[2 * i] | (packet[2 * i + 1] << 32) for i in range(8)]
        if kind == "KERNEL_DISPATCH":
            detail = (
                f"grid {packet[3]}x{packet[4]}x{packet[5]} "
                f"kernel_object {quads[4]:#x} completion {quads[7]:#x}"
            )
        elif kind in ("BARRIER_AND", "BARRIER_OR"):
            deps = [q for q in quads[1:6] if q]
            signals += deps
            detail = f"deps {[hex(d) for d in deps]} completion {quads[7]:#x}"
        elif quads[3] == 0x7FFFFFFFFFFFFFFF and quads[1]:
            # An AMD barrier-value packet (hipStreamWaitEvent across queues),
            # also once its header reads INVALID (consumed): signal, value,
            # mask, condition (2: less than), completion.
            signals.append(quads[1])
            if quads[7]:
                signals.append(quads[7])
            detail = (
                f"barrier-value signal {quads[1]:#x} value {quads[2]} cond {packet[8]} "
                f"completion {quads[7]:#x}"
            )
        elif packet[1] & 0xFFFF and packet[3]:
            # A consumed kernel dispatch (header INVALID): workgroup, grid,
            # private and group segment bytes, kernel object, completion.
            if quads[7]:
                signals.append(quads[7])
            detail = (
                f"dispatch wg {packet[1] & 0xFFFF} grid {packet[3]} private {packet[6]} "
                f"group {packet[7]} kernel_object {quads[4]:#x} completion {quads[7]:#x}"
            )
        else:
            detail = " ".join(f"{w:#010x}" for w in packet)
        lines.append(f"queue {key[0]} packet {key[1]}: {kind} barrier={barrier} {detail}")
    return lines, signals


def _soak_words(module, rank: int) -> list[tuple[str, int, int]]:
    """(label, address, words) of the Petit protocol words of this rank's
    workspaces (one per profile), read by the soak's stall dump: the rank's
    control record (dispatch entry counts per CTA, the epoch signals from each
    source, count-done, plan-ready, the epoch gate, launch-ready), the head of
    its local area (grid-sync and finish counters, work heads), and the other
    ranks' entry counts as this rank maps them."""
    words = []
    for (_, profile), workspace in sorted(
        petit._workspace_cache.items(), key=lambda item: str(item[0][1].name)
    ):
        adapter = module._MegaMoESolution(workspace.config._solution_id)
        W = adapter.Workspace
        base = workspace.inputs.expert_ids.data_ptr() - (
            W.kLocalOffsetBase + W.InputTokenTopKExpertIDOffset()
        )
        name = profile.name
        sms = W.Layout.kNumSMs
        words += [
            (f"{name} entry-count[0..{sms})", base + W.DirectPushEntryCountOffset(rank, 0), sms),
            (f"{name} epoch-signal[src 0..8)", base + W.XGpuEpochSignalOffset(rank, 0), W.kNumRanks),
            (
                f"{name} count-done[parity][src]",
                base + W.DirectPushCountDoneOffset(rank, 0, 0),
                2 * W.kNumRanks,
            ),
            (
                f"{name} plan-ready[parity][dst]",
                base + W.DirectPushPlanReadyOffset(rank, 0, 0),
                2 * W.kNumRanks,
            ),
            (f"{name} gate, launch-ready[src]", base + W.DirectPushEpochGateOffset(rank), 1 + W.kNumRanks),
            (f"{name} local grid-sync slots", base + W.kLocalOffsetBase, 8),
            (
                f"{name} local work heads[set][shard]",
                base + W.kLocalOffsetBase + W.DirectPushWorkHeadOffset(0, 0),
                W.kDirectWorkHeadBytes // 4,
            ),
        ]
        # Every rank's entry counts, read through this rank's mapping of their
        # control records: a rank whose own process the debugger cannot attach
        # to still shows which of its CTAs entered the call.
        words += [
            (f"{name} rank {peer} entry-count[0..{sms})", base + W.DirectPushEntryCountOffset(peer, 0), sms)
            for peer in range(W.kNumRanks)
            if peer != rank
        ]
    return words


def _soak_waves(text: str) -> tuple[list[str], str | None, list[tuple[int, str]]]:
    """Summarize rocgdb ``info threads``: waves a dispatch, their workgroups and
    program counters; also the id of a wave thread (for device memory reads) and
    one wave per frequent PC."""
    import re
    from collections import Counter, defaultdict

    wave = re.compile(
        r"^\*?\s*(\d+)\s+AMDGPU Wave (\d+):(\d+):(\d+):(\d+) \((\d+),(\d+),(\d+)\)/(\d+).*?(0x[0-9a-f]+) in (\S+)"
    )
    per_dispatch, groups, pcs, sample = Counter(), defaultdict(set), Counter(), {}
    first = None
    for line in text.splitlines():
        m = wave.match(line)
        if not m:
            continue
        tid, agent, queue, dispatch, _, gx, _, _, _, pc, fn = m.groups()
        key = f"{agent}:{queue}:{dispatch} {fn}"
        per_dispatch[key] += 1
        groups[key].add(int(gx))
        pcs[(key, pc)] += 1
        sample.setdefault((key, pc), tid)
        first = first or tid
    lines = []
    for key, n in sorted(per_dispatch.items()):
        g = groups[key]
        lines.append(
            f"waves {key}: {n} waves, {len(g)} workgroups (x {min(g)}..{max(g)})"
        )
    top = pcs.most_common(12)
    for (key, pc), n in top:
        lines.append(f"  pc {key} {pc}: {n} waves")
    return lines, first, [(int(sample[(key, pc)]), pc) for (key, pc), _ in top[:6]]


def _soak_dump(
    dump_dir: str, rank: int, peer: int, peer_pid: int, note: str, words=()
) -> None:
    """A hung soak's evidence of one peer rank: py-spy (Python and native),
    rocgdb's queues and dispatches, the first AQL packets after each queue's read
    index decoded, and the values of the signals those barriers wait on; with
    PETIT_SOAK_DUMP_WAVES=1 also the resident waves by dispatch and program
    counter, the code at the most frequent ones, and ``words`` (the peer's
    Petit protocol words, _soak_words) read in a wave's address space."""
    import subprocess

    def run(cmd, timeout=180):
        try:
            done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            return done.stdout + done.stderr
        except Exception as exc:  # noqa: BLE001 - evidence, never a failure
            return f"{cmd[0]} failed: {exc!r}\n"

    path = Path(dump_dir) / f"stall-rank{peer}-by-rank{rank}.txt"
    gdb = ["rocgdb", "-p", str(peer_pid), "-batch", "-nx"]
    # Line-buffered: a dump cut short by the step's timeout keeps what it read.
    with open(path, "w", buffering=1) as out:
        out.write(note + "\n")
        # KFD's count of the peer's resident waves per GPU (cu_occupancy), sampled
        # before any debugger attach suspends its queues.
        for stats in sorted(Path(f"/sys/class/kfd/kfd/proc/{peer_pid}").glob("stats_*")):
            try:
                samples = [(stats / "cu_occupancy").read_text().strip() for _ in range(3)]
            except OSError as exc:
                samples = [repr(exc)]
            out.write(f"cu_occupancy {stats.name}: {' '.join(samples)}\n")
        out.write(run(["py-spy", "dump", "--native", "--pid", str(peer_pid)]))
        queues = run(gdb + ["-ex", "info agents", "-ex", "info queues", "-ex", "info dispatches"])
        out.write(queues)
        commands, keys = _soak_packets(queues, 8)
        if commands:
            text = run(gdb + commands)
            lines, signals = _soak_decode_packets(text, keys)
            out.write("\n".join(lines) + "\n")
            if signals:
                # amd_signal_t: kind at +0, value at +8 (int64).
                signals = list(dict.fromkeys(signals))
                values = run(gdb + [a for s in signals for a in ("-ex", f"x/2gx {s:#x}")])
                out.write("signals (kind, value):\n" + values)
        if os.environ.get("PETIT_SOAK_DUMP_WAVES", "0") == "1":
            threads = run(gdb + ["-ex", "info threads"], timeout=400)
            lines, first, sample = _soak_waves(threads)
            out.write("waves:\n" + "\n".join(lines) + "\n")
            if first is None:
                out.write("no wave thread: " + threads[-2000:] + "\n")
            else:
                cmds = ["-ex", f"thread {first}"]
                for label, address, count in words:
                    cmds += ["-ex", f"echo word {label} at {address:#x}\\n", "-ex", f"x/{count}xw {address:#x}"]
                for tid, pc in sample:
                    cmds += ["-ex", f"thread {tid}", "-ex", f"echo code at {pc}\\n", "-ex", f"x/24i {int(pc, 16) - 64:#x}"]
                out.write(run(gdb + cmds, timeout=400))
    (Path(dump_dir) / f"done-rank{rank}").touch()


@pytest.mark.skipif(
    _WORLD_SIZE not in (4, 8)
    or not is_cdna4()
    or float(os.environ.get("PETIT_SOAK_SECONDS", "0") or 0) <= 0,
    reason="PETIT_SOAK_SECONDS > 0 under torchrun with four or eight gfx950 GPUs",
)
@pytest.mark.parametrize("variant", tuple(_SOAK_VARIANTS))
def test_distributed_petit_graph_soak(variant):
    """Replay served-shaped decode graphs for PETIT_SOAK_SECONDS and report a hang.

    Each rank captures one graph per padded size of _SOAK_PADDED_ROWS, each of
    PETIT_SOAK_LAYERS (default 43) MoE calls of DeepSeek V4.1 Flash on a forked
    stream beside a BF16 GEMM on the capturing stream (the shared expert's
    branch, as a served graph puts Petit on its own hardware queue), then 3 calls
    of the DSpark draft's layer. Every replay, each rank independently draws its
    graph, its live requests (0 to all) and its routing (the recorded decode
    load, or one hot expert in every row, which the pipelined dispatch splits
    over producers), so one collective mixes geometries, tiles, idle ranks and
    the unswitched path past 1,024 rows; two replays are in flight between host
    syncs. Every PETIT_SOAK_CHECK (even) replays every
    call of the replay must equal its first call bit for bit. A rank without a
    finished replay for PETIT_SOAK_STALL seconds (default 180) dumps a peer's
    stacks, queues and pending AQL packets to PETIT_SOAK_DUMP_DIR and exits 3.

    With TOKENSPEED_DSV41_ROUTER_FUSED_REMAP=1 (``_ROUTER``) each target call of a
    captured graph is served as that switch serves it: the shared expert's
    branch forks before the router, the router's top-k (router logits whose
    top-k is the drawn routes) writes Petit's slots in its own launch on the
    capturing stream (the replicated target's tables and salt; without a
    placement no remap), and Petit follows it there while the GEMM runs on the
    forked stream.
    """
    import random
    import threading
    import time

    # PETIT_SOAK_SECONDS_<VARIANT> (e.g. PETIT_SOAK_SECONDS_PD) overrides it for one variant.
    seconds = float(
        os.environ.get(f"PETIT_SOAK_SECONDS_{variant.upper()}") or os.environ["PETIT_SOAK_SECONDS"]
    )
    layers_per_graph = int(os.environ.get("PETIT_SOAK_LAYERS", "43"))
    check_every = int(os.environ.get("PETIT_SOAK_CHECK", "50"))
    stall_after = float(os.environ.get("PETIT_SOAK_STALL", "180"))
    seed = int(os.environ.get("PETIT_SOAK_SEED", "0"))
    dump_dir = os.environ.get("PETIT_SOAK_DUMP_DIR", os.getcwd())
    # Separations: PETIT_SOAK_ROWS (comma list) replaces the padded sizes,
    # PETIT_SOAK_MIN_LIVE raises each draw's live requests to at least that,
    # PETIT_SOAK_FORK=0 runs the MoE on the capturing stream (no fork).
    padded_sizes = tuple(
        int(r) for r in os.environ.get("PETIT_SOAK_ROWS", "").split(",") if r
    ) or _SOAK_PADDED_ROWS
    min_live = int(os.environ.get("PETIT_SOAK_MIN_LIVE", "0"))
    fork = os.environ.get("PETIT_SOAK_FORK", "1") != "0"
    # Served prefill-carrying steps (opt-in): PETIT_SOAK_EAGER is the share of
    # iterations (decided alike on every rank, as a served step's eager or
    # graph phase is) that run an eager step instead of a graph replay: as
    # many target calls as a graph and the draft's 3, each rank drawing its
    # own rows a call from PETIT_SOAK_EAGER_ROWS (target) and
    # PETIT_SOAK_EAGER_DRAFT_ROWS (draft), 0 rows (the two-launch path's empty
    # rank) and prefill-sized calls past the fused bound included, with the
    # shared expert's GEMM on the auxiliary stream beside the routed experts
    # on the main stream, as a served eager forward forks it.
    # PETIT_SOAK_EAGER_PER_STEP=1 draws a rank's rows once a step (a served
    # step's rows), else once a call.
    eager_share = float(os.environ.get("PETIT_SOAK_EAGER", "0") or 0)
    eager_per_step = os.environ.get("PETIT_SOAK_EAGER_PER_STEP", "0") == "1"
    # PETIT_SOAK_EAGER_SKEW=<cycles> (opt-in, eager steps): before each eager
    # target call a rank, by its own draws, spins up to that many GPU cycles
    # on the main stream (it arrives late to the collective) or on the
    # auxiliary stream beside the call (a CU held while the launch starts).
    eager_skew = int(os.environ.get("PETIT_SOAK_EAGER_SKEW", "0") or 0)
    # Served prefill-carrying steps as the CED model runs them (opt-in):
    # PETIT_SOAK_PREFILL is the share of iterations (decided alike on every
    # rank) that replay an encoder graph of 20 target calls at the first of
    # PETIT_SOAK_PREFILL_ROWS (default 2048, past the fused bound), make one
    # eager narrowing call (each rank's rows from PETIT_SOAK_EAGER_ROWS: 0,
    # fused and past the bound), then replay a decoder graph of 19 target
    # calls and the draft's 3 at the second (default 36), each graph with
    # each rank's own live rows (0 included) in the (live, padded) pair.
    prefill_share = float(os.environ.get("PETIT_SOAK_PREFILL", "0") or 0)
    prefill_rows = tuple(
        int(r) for r in os.environ.get("PETIT_SOAK_PREFILL_ROWS", "2048,36").split(",") if r
    )
    eager_rows = tuple(
        int(r)
        for r in os.environ.get(
            "PETIT_SOAK_EAGER_ROWS", "0,1,36,200,255,256,700,1024,1025,4096,32768"
        ).split(",")
        if r
    )
    eager_draft_rows = tuple(
        int(r)
        for r in os.environ.get(
            "PETIT_SOAK_EAGER_DRAFT_ROWS", "0,1,6,50,255,256,600,1023"
        ).split(",")
        if r
    )
    # PETIT_SOAK_TARGET=dsv41_flash_r32 (opt-in): the target's layers hold
    # 416 slots, a replicated placement of its 384 experts (_replicated_slots),
    # and every drawn route takes a replica as DeepseekV4MoE.replica_dispatch
    # serves it (dispatch_topk_ids_hashed, the layer's salt on this rank).
    target_name = os.environ.get("PETIT_SOAK_TARGET", "dsv41_flash")
    module = _petit_launch_module()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group("nccl", timeout=timedelta(minutes=10))
    rank, ws = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", local_rank)
    pids = [None] * ws
    dist.all_gather_object(pids, os.getpid())
    initial = _set_switches(module, _SOAK_VARIANTS[variant])
    pair = petit.gluon_petit_live_requests(device)
    target, draft = _PROFILES[target_name], _PROFILES["dsv41_flash_dspark"]
    routed = {"target": _PROFILES[_LOGICAL_PROFILE.get(target_name, target_name)], "draft": draft}
    to_slots = {"draft": lambda ids: ids}
    route_remap = None  # the target's, under _ROUTER.fused_remap
    slot_experts = None
    if routed["target"] is target:
        to_slots["target"] = lambda ids: ids
    else:
        from tokenspeed_kernel.ops.moe import dispatch_topk_ids_hashed, replica_hash_salt

        slot_experts = _replicated_slots(routed["target"].experts, target.experts, ws)
        tables = _replica_tables(slot_experts, routed["target"].experts, device)
        salt = replica_hash_salt(3, rank)
        to_slots["target"] = lambda ids: dispatch_topk_ids_hashed(ids, tables, salt)
        if _ROUTER.fused_remap:
            route_remap = (tables, salt)
        if rank == 0:
            print(f"[soak] {variant} target {target_name}: {target.experts} slots, "
                  f"replicas {torch.bincount(slot_experts.long()).tolist()}", flush=True)
    per_request = _DECODE_ROWS_PER_REQUEST
    state = {"replay": 0, "time": time.monotonic(), "last": None, "armed": False}

    def watchdog():
        while True:
            time.sleep(5)
            if state["armed"] and time.monotonic() - state["time"] > stall_after:
                peer = (rank + 1) % ws
                note = (
                    f"[soak] {variant} rank {rank} stalled after replay {state['replay']} "
                    f"(last: {state['last']}) at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}; "
                    f"dumping rank {peer} pid {pids[peer]}"
                )
                print(note, flush=True)
                _soak_dump(dump_dir, rank, peer, pids[peer], note, words[peer])
                deadline = time.monotonic() + 600
                while time.monotonic() < deadline and len(
                    list(Path(dump_dir).glob("done-rank*"))
                ) < ws:
                    time.sleep(2)
                os._exit(3)

    try:
        layer_set = {}
        for name, profile in (("target", target), ("draft", draft)):
            layer = _TestMoeLayer(profile, ws, device)
            _weights(
                layer, profile, rank, ws,
                slot_experts=slot_experts if profile is not routed[name] else None,
            )
            _dense_weights(layer, rank)
            plan = _make_plan(profile, ws)
            kernel_moe_process_weights(plan, layer)
            layer_set[name] = (profile, plan, layer)
        gemm_b = torch.randn((target.hidden, 512), device=device).to(torch.bfloat16)

        def moe(name, x, ids, weights, rows_global, rows_max):
            _, plan, layer = layer_set[name]
            return kernel_moe_apply(
                plan,
                x,
                layer,
                x.new_empty((x.shape[0], 0)),
                topk_weights=weights,
                topk_ids=ids,
                num_tokens_global=rows_global,
                max_num_tokens_per_gpu=rows_max,
                do_finalize=True,
                low_latency=None,
                overlap_fn=None,
                shared_input=None,
                shared_weight=None,
                shared_out=None,
                routing_staged=False,
            )

        def inputs(profile, rows, salt):
            values = torch.arange(rows * profile.hidden, device=device)
            return (
                ((((values * 13 + rank * 7 + salt) % 127) - 63).float() * 4.0)
                .reshape(rows, profile.hidden)
                .to(torch.bfloat16)
            )

        def bank(name, rows):
            # The routed (logical) profile draws; each route then takes its slot.
            profile = routed[name]
            draws = [_served_decode_routing(rows, rank, profile, device, s) for s in (0, 1, 2)]
            ids, weights = _served_decode_routing(rows, rank, profile, device, 3)
            if rows:
                # Every row routes to one hot expert (its last slot where the
                # draw lacks it), the top-k staying distinct.
                hot = (rank * 7) % profile.experts
                has_hot = (ids == hot).any(dim=1)
                ids[:, -1] = torch.where(has_hot, ids[:, -1], torch.full_like(ids[:, -1], hot))
            draws.append((ids.contiguous(), weights))
            if name == "target" and _ROUTER.fused_remap:
                # The router's logits for the draw (its slots and weights are
                # the fused top-k's, in the graph).
                return [
                    (
                        to_slots[name](i).contiguous(),
                        w,
                        _route_logits(i, profile.experts),
                    )
                    for i, w in draws
                ]
            return [(to_slots[name](i).contiguous(), w) for i, w in draws]

        graphs = []
        side = torch.cuda.Stream(device)
        prefill_graphs = {}
        captures = [(r, layers_per_graph, 3, None) for r in padded_sizes]
        if prefill_share > 0:
            captures += [(prefill_rows[0], 20, 0, "enc"), (prefill_rows[1], 19, 3, "dec")]
        for padded_rows, n_target, n_draft, stage in captures:
            draft_rows = max(padded_rows // per_request, 1)
            g = {
                "rows": padded_rows,
                "requests": padded_rows // per_request,
                "x": inputs(target, padded_rows, 0),
                "dx": inputs(draft, draft_rows, 1),
                "bank": bank("target", padded_rows),
                "dbank": bank("draft", draft_rows),
            }
            g["ids"], g["weights"] = (t.clone() for t in g["bank"][0][:2])
            g["dids"], g["dweights"] = (t.clone() for t in g["dbank"][0])
            if _ROUTER.fused_remap:
                g["logits"] = g["bank"][0][2].clone()
            rows_max = max(padded_sizes)

            def body(g=g, rows_max=rows_max, n_target=n_target, n_draft=n_draft):
                outs, sink = [], None
                main = torch.cuda.current_stream(device)
                for _ in range(n_target):
                    if fork and _ROUTER.fused_remap:
                        # The fork before the router; the top-k writing the
                        # slots and Petit on the capturing stream.
                        side.wait_stream(main)
                        weights, ids = _route_topk(
                            g["logits"], target.top_k, route_remap
                        )
                        with torch.cuda.stream(side):
                            shared = g["x"] @ gemm_b
                        outs.append(
                            moe(
                                "target",
                                g["x"],
                                ids,
                                weights,
                                g["rows"] * ws,
                                rows_max,
                            )
                        )
                        main.wait_stream(side)
                        sink = shared if sink is None else sink + shared
                        continue
                    if not fork:
                        outs.append(
                            moe("target", g["x"], g["ids"], g["weights"], g["rows"] * ws, rows_max)
                        )
                        shared = g["x"] @ gemm_b
                        sink = shared if sink is None else sink + shared
                        continue
                    side.wait_stream(main)
                    with torch.cuda.stream(side):
                        outs.append(
                            moe("target", g["x"], g["ids"], g["weights"], g["rows"] * ws, rows_max)
                        )
                    shared = g["x"] @ gemm_b
                    sink = shared if sink is None else sink + shared
                    main.wait_stream(side)
                for _ in range(n_draft):
                    outs.append(
                        moe("draft", g["dx"], g["dids"], g["dweights"], g["dx"].shape[0] * ws, rows_max)
                    )
                return outs, sink

            body()  # compile every kernel of the graph, eagerly, on every rank
            torch.cuda.synchronize()
            dist.barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                g["outs"], g["sink"] = body()
            g["graph"] = graph
            if stage is None:
                graphs.append(g)
            else:
                prefill_graphs[stage] = g
            torch.cuda.synchronize()
            dist.barrier()
            if rank == 0:
                print(f"[soak] {variant} captured {padded_rows} rows a rank {stage or ''}", flush=True)
        eager_inputs = {}
        prefill_steps = 0
        if eager_share > 0 or prefill_share > 0:

            def eager_input(name, rows):
                key = (name, rows)
                if key not in eager_inputs:
                    profile = layer_set[name][0]
                    ids, weights = _served_decode_routing(
                        rows, rank, routed[name], device, 5 + rows % 7
                    )
                    ids = to_slots[name](ids).contiguous()
                    eager_inputs[key] = (inputs(profile, rows, 2), ids, weights)
                return eager_inputs[key]

            def eager_step(target_rows, draft_rows, skew=0):
                main = torch.cuda.current_stream(device)
                for rows in target_rows:
                    x, ids, weights = eager_input("target", rows)
                    if skew and rng.random() < 0.3:
                        torch.cuda._sleep(rng.randrange(skew))
                    side.wait_stream(main)
                    with torch.cuda.stream(side):
                        if skew and rng.random() < 0.3:
                            torch.cuda._sleep(rng.randrange(skew))
                        shared = x @ gemm_b
                    out = moe("target", x, ids, weights, rows * ws, max(eager_rows))
                    main.wait_stream(side)
                    out.add_(shared[:, :1].to(out.dtype))
                for rows in draft_rows:
                    x, ids, weights = eager_input("draft", rows)
                    moe("draft", x, ids, weights, rows * ws, max(eager_draft_rows))

            # Compile every eager variant on every rank before the watchdog:
            # each row count once, the same on every rank.
            for rows in eager_rows:
                eager_step((rows,), ())
            for rows in eager_draft_rows:
                eager_step((), (rows,))
            torch.cuda.synchronize()
            dist.barrier()
            if rank == 0:
                print(f"[soak] {variant} eager steps compiled: target {eager_rows} draft {eager_draft_rows}", flush=True)
        shared_rng = random.Random(seed * 7919 + 104729)
        eager_steps = 0
        words = [None] * ws
        try:
            own_words = _soak_words(module, rank)
        except Exception as exc:  # noqa: BLE001 - dump evidence, never a failure
            print(f"[soak] rank {rank} protocol words unavailable: {exc!r}", flush=True)
            own_words = []
        dist.all_gather_object(words, own_words)
        if rank == 0:
            print(f"[soak] protocol words of rank 0: {own_words}", flush=True)
        threading.Thread(target=watchdog, daemon=True).start()
        rng = random.Random(seed * 7919 + rank)
        start = time.monotonic()
        last_print, replays, calls, checks, hot_replays, idle_replays = start, 0, 0, 0, 0, 0
        per_size = {r: 0 for r in padded_sizes}
        state["armed"] = True
        while True:
            # Every rank stops after the same replay: rank 0's clock decides.
            stop = (
                torch.tensor([int(time.monotonic() - start >= seconds)], device=device)
                if replays % 200 == 0
                else None
            )
            if stop is not None:
                dist.broadcast(stop, 0)
                if int(stop.item()):
                    break
            if prefill_share > 0 and shared_rng.random() < prefill_share:
                state["last"] = ("prefill",)
                for stage, narrow in (("enc", True), ("dec", False)):
                    g = prefill_graphs[stage]
                    live = rng.choice((0, g["rows"], rng.randint(0, g["rows"])))
                    pair[0].fill_(live)
                    pair[1].fill_(g["rows"])
                    g["graph"].replay()
                    pair.fill_(1)
                    if narrow:
                        eager_step([rng.choice(eager_rows)], [], eager_skew)
                replays += 1
                prefill_steps += 1
                calls += 43
                if replays % 2 == 0:
                    torch.cuda.synchronize()
                    state["replay"], state["time"] = replays, time.monotonic()
                continue
            if eager_share > 0 and shared_rng.random() < eager_share:
                if eager_per_step:
                    target_rows = [rng.choice(eager_rows)] * layers_per_graph
                    draft_rows = [rng.choice(eager_draft_rows)] * 3
                else:
                    target_rows = [rng.choice(eager_rows) for _ in range(layers_per_graph)]
                    draft_rows = [rng.choice(eager_draft_rows) for _ in range(3)]
                state["last"] = ("eager", target_rows[-1], draft_rows)
                eager_step(target_rows, draft_rows, eager_skew)
                replays += 1
                eager_steps += 1
                calls += layers_per_graph + 3
                if replays % 2 == 0:
                    torch.cuda.synchronize()
                    state["replay"], state["time"] = replays, time.monotonic()
                continue
            g = graphs[rng.randrange(len(graphs))]
            live = rng.choice((0, g["requests"], rng.randint(0, g["requests"])))
            live = max(live, min(min_live, g["requests"]))
            choice = rng.randrange(len(g["bank"]))
            g["ids"].copy_(g["bank"][choice][0])
            g["weights"].copy_(g["bank"][choice][1])
            if _ROUTER.fused_remap:
                g["logits"].copy_(g["bank"][choice][2])
            g["dids"].copy_(g["dbank"][choice][0])
            g["dweights"].copy_(g["dbank"][choice][1])
            pair[0].fill_(live)
            pair[1].fill_(g["requests"])
            state["last"] = (g["rows"], live, g["requests"], choice)
            g["graph"].replay()
            pair.fill_(1)
            replays += 1
            calls += layers_per_graph + 3
            per_size[g["rows"]] += 1
            hot_replays += int(choice == 3)
            idle_replays += int(live == 0)
            if replays % 2:
                # Two replays in flight a sync, as a served step is enqueued
                # before the previous one's result is read.
                continue
            torch.cuda.synchronize()
            state["replay"], state["time"] = replays, time.monotonic()
            if replays % check_every == 0:
                first, draft_first = g["outs"][0], g["outs"][layers_per_graph]
                for out in g["outs"][1:layers_per_graph]:
                    torch.testing.assert_close(out, first, atol=0, rtol=0, equal_nan=True)
                for out in g["outs"][layers_per_graph + 1 :]:
                    torch.testing.assert_close(out, draft_first, atol=0, rtol=0, equal_nan=True)
                checks += 1
            if rank == 0 and time.monotonic() - last_print >= 60:
                last_print = time.monotonic()
                print(
                    f"[soak] {variant} {time.strftime('%H:%M:%SZ', time.gmtime())} "
                    f"{last_print - start:.0f}s replays {replays} calls {calls}",
                    flush=True,
                )
        state["armed"] = False
        torch.cuda.synchronize()
        dist.barrier()
        print(
            f"[soak] {variant} rank {rank} done {time.monotonic() - start:.0f}s replays {replays} "
            f"calls {calls} checks {checks} hot {hot_replays} idle {idle_replays} per-size {per_size}"
            f" eager {eager_steps} prefill {prefill_steps}",
            flush=True,
        )
    finally:
        state["armed"] = False
        _set_switches(module, initial)
