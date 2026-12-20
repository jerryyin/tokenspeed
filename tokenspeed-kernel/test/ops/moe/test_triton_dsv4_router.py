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

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from tokenspeed_kernel.numerics.torch.quantization import dequantize_mxfp4
from tokenspeed_kernel.ops.moe import moe_apply, moe_plan, moe_process_weights, moe_topk
from tokenspeed_kernel.selection import NoKernelFoundError
from utils import kernel_supported

_TOPK_KERNELS = [
    "triton_sqrt_softplus_topk",
    pytest.param(
        "gluon_sqrt_softplus_topk_gfx1250",
        marks=pytest.mark.skipif(
            not kernel_supported("gluon_sqrt_softplus_topk_gfx1250"),
            reason="requires AMD CDNA5",
        ),
    ),
]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("weights_dtype", [torch.float32, torch.bfloat16])
def test_router_reuses_compilation_across_token_counts(
    weights_dtype: torch.dtype,
) -> None:
    from tokenspeed_kernel.ops.moe._triton import sqrt_softplus_topk
    from utils import assert_no_triton_compile

    def run(tokens):
        logits = (torch.arange(256, device="cuda", dtype=torch.float32) / 256).repeat(
            tokens, 1
        )
        weights, ids = moe_topk(
            logits,
            top_k=6,
            score_function="sqrt_softplus",
            selection_method="topk",
            renormalize=True,
            routed_scaling_factor=2.5,
            topk_weights_dtype=weights_dtype,
            override="triton_sqrt_softplus_topk",
        )
        scores = F.softplus(logits).sqrt()
        expected_weights, expected_ids = scores.topk(6, dim=-1)
        expected_weights = (
            expected_weights / expected_weights.sum(dim=-1, keepdim=True) * 2.5
        ).to(weights_dtype)
        torch.testing.assert_close(ids.long(), expected_ids, atol=0, rtol=0)
        torch.testing.assert_close(
            weights,
            expected_weights,
            atol=1e-6,
            rtol=8e-3 if weights_dtype == torch.bfloat16 else 2e-6,
        )

    run(1)
    with assert_no_triton_compile(sqrt_softplus_topk._sqrt_softplus_topk_kernel):
        for tokens in (2, 17, 32, 65):
            run(tokens)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("kind", ["plain", "bias", "hash"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("renormalize", [False, True])
@pytest.mark.parametrize("scaling_factor", [1.0, 2.5])
@pytest.mark.parametrize("weights_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("kernel", _TOPK_KERNELS)
def test_router_matches_reference(
    kernel: str,
    kind: str,
    dtype: torch.dtype,
    renormalize: bool,
    scaling_factor: float,
    weights_dtype: torch.dtype,
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(35)
    # Non-contiguous logits also cover a prefill batch beyond the gfx950 specialization.
    logits = torch.randn((17, 768), device="cuda", dtype=dtype, generator=generator)[
        :, ::2
    ]
    logits[0] = torch.linspace(-100, 100, 384, device="cuda").to(dtype)
    bias = (
        torch.randn((384,), device="cuda", dtype=torch.float32, generator=generator)
        if kind == "bias"
        else None
    )
    table = (
        torch.stack(
            [
                torch.randperm(384, device="cuda", generator=generator)[:6]
                for _ in range(20)
            ]
        ).to(torch.int32)
        if kind == "hash"
        else None
    )
    input_ids = (
        torch.arange(17, device="cuda", dtype=torch.int64)
        if table is not None
        else None
    )
    weights, ids = moe_topk(
        logits,
        top_k=6,
        score_function="sqrt_softplus",
        selection_method="hash" if kind == "hash" else "topk",
        renormalize=renormalize,
        routed_scaling_factor=scaling_factor,
        topk_weights_dtype=weights_dtype,
        correction_bias=bias,
        hash_indices_table=table,
        input_ids=input_ids,
        override=kernel,
    )
    expected_scores = F.softplus(logits.float()).sqrt()
    expected_ids = (
        table[input_ids].long()
        if table is not None
        else (expected_scores if bias is None else expected_scores + bias).argsort(
            dim=-1, descending=True, stable=True
        )[:, :6]
    )
    expected_weights = expected_scores.gather(1, expected_ids)
    if renormalize:
        expected_weights /= expected_weights.sum(-1, keepdim=True).clamp_min(
            torch.finfo(torch.float32).tiny
        )
    torch.testing.assert_close(ids.long(), expected_ids)
    expected_weights = (expected_weights * scaling_factor).to(weights_dtype)
    torch.testing.assert_close(
        weights,
        expected_weights,
        atol=1e-6,
        rtol=8e-3 if weights_dtype == torch.bfloat16 else 2e-6,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("experts", [256, 384])
@pytest.mark.parametrize("tokens", [1, 16, 17, 256])
def test_fused_router_matches_logits_path(experts: int, tokens: int) -> None:
    torch.manual_seed(experts + tokens)
    x = torch.randn(tokens, 4096, device="cuda").bfloat16()
    gate = (torch.randn(experts, 4096, device="cuda") * 0.05).bfloat16()
    bias = torch.randn(experts, device="cuda")
    args = dict(
        top_k=6,
        score_function="sqrt_softplus",
        selection_method="topk",
        renormalize=True,
        routed_scaling_factor=1.5,
        correction_bias=bias,
    )
    try:
        weights, ids = moe_topk(None, hidden_states=x, gate_weight=gate, **args)
    except NoKernelFoundError:
        pytest.skip("no fused router kernel on this platform")
    expected_weights, expected_ids = moe_topk(
        x.float() @ gate.float().T, override="triton_sqrt_softplus_topk", **args
    )
    torch.testing.assert_close(ids, expected_ids, atol=0, rtol=0)
    torch.testing.assert_close(weights, expected_weights, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(
    not kernel_supported("gluon_router_sqrt_softplus_topk_gfx1250"),
    reason="requires AMD CDNA5",
)
def test_gfx1250_fused_router_reuses_compilation_across_token_counts() -> None:
    from tokenspeed_kernel_amd.ops.gfx1250.moe import router_gemv, sqrt_softplus_topk
    from utils import assert_no_triton_compile

    torch.manual_seed(0)
    gate = (torch.randn(384, 4096, device="cuda") * 0.05).bfloat16()
    bias = torch.randn(384, device="cuda")

    def run(tokens):
        moe_topk(
            None,
            hidden_states=torch.randn(tokens, 4096, device="cuda").bfloat16(),
            gate_weight=gate,
            top_k=6,
            score_function="sqrt_softplus",
            selection_method="topk",
            renormalize=True,
            routed_scaling_factor=1.5,
            correction_bias=bias,
            override="gluon_router_sqrt_softplus_topk_gfx1250",
        )

    run(1)
    with assert_no_triton_compile(
        router_gemv.gluon_router_sqrt_softplus_topk_gemv_gfx1250,
        sqrt_softplus_topk.gluon_sqrt_softplus_topk_gfx1250,
    ):
        for tokens in (2, 17, 96, 256):
            run(tokens)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("weights_dtype", [torch.float32, torch.bfloat16])
def test_router_ties_and_graph_replay(weights_dtype: torch.dtype) -> None:
    logits = torch.zeros((2, 256), device="cuda", dtype=torch.float32)

    def run():
        return moe_topk(
            logits,
            top_k=6,
            score_function="sqrt_softplus",
            selection_method="topk",
            renormalize=True,
            routed_scaling_factor=1.0,
            topk_weights_dtype=weights_dtype,
            override="triton_sqrt_softplus_topk",
        )

    weights, ids = run()
    torch.testing.assert_close(
        ids, torch.arange(6, device="cuda", dtype=torch.int32).repeat(2, 1)
    )
    torch.testing.assert_close(weights, torch.full_like(weights, 1 / 6))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    logits.copy_(
        torch.arange(512, device="cuda", dtype=torch.float32).reshape(2, 256) / 32
    )
    graph.replay()
    eager = run()
    for actual, expected in zip(captured, eager, strict=True):
        torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("kernel", _TOPK_KERNELS)
def test_router_nan_logits_keep_expert_ids_in_range(
    kernel: str, with_bias: bool
) -> None:
    logits = torch.full(
        (80, 256),
        float("nan"),
        device="cuda",
        dtype=torch.float32,
    )
    bias = (
        torch.zeros((256,), device="cuda", dtype=torch.float32) if with_bias else None
    )

    def run() -> torch.Tensor:
        _, ids = moe_topk(
            logits,
            top_k=6,
            score_function="sqrt_softplus",
            selection_method="topk",
            renormalize=True,
            routed_scaling_factor=1.0,
            correction_bias=bias,
            override=kernel,
        )
        return ids

    expected = torch.arange(
        6,
        device="cuda",
        dtype=torch.int32,
    ).repeat(80, 1)
    torch.testing.assert_close(run(), expected)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("tokens", [1, 17])
def test_router_to_mxfp4_experts(tokens: int) -> None:
    """Exercise DSv4's BF16-input, concatenated-weight, clipped SwiGLU path."""
    generator = torch.Generator(device="cuda").manual_seed(95)
    experts, hidden, intermediate, top_k = 8, 128, 64, 6
    x = torch.randn(
        (tokens, hidden), device="cuda", dtype=torch.bfloat16, generator=generator
    )
    logits = torch.randn(
        (tokens, experts), device="cuda", dtype=torch.float32, generator=generator
    )
    bias = torch.randn(
        (experts,), device="cuda", dtype=torch.float32, generator=generator
    )
    weights = torch.nn.Module()
    for name, rows, cols in (
        ("w13", 2 * intermediate, hidden),
        ("w2", hidden, intermediate),
    ):
        setattr(
            weights,
            f"{name}_weight",
            torch.randint(
                0,
                256,
                (experts, rows, cols // 2),
                device="cuda",
                dtype=torch.uint8,
                generator=generator,
            ),
        )
        setattr(
            weights,
            f"{name}_weight_scale",
            torch.full(
                (experts, rows, cols // 32), 123, device="cuda", dtype=torch.uint8
            ),
        )
    weights.top_k = top_k
    weights.ep_size = 1
    weights.activation = "swiglu"
    weights.w13_input_layout = "concatenated"
    weights.swiglu_arg = SimpleNamespace(alpha=1.0, limit=0.75)
    weights.swiglu_beta = 0.0
    plan = moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="swiglu",
        requires_deferred_finalize=False,
        routing_mode="precomputed_topk",
        a2a_backend=None,
        ep_size=1,
        ispp=intermediate,
        fp8_scale_block_shape=None,
        internal_activation_dtype="input",
        with_bias=False,
        deepep_mode=None,
        deepep_low_latency_max_num_tokens_per_gpu=None,
        solution="triton",
        hidden=None,
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    assert plan["apply_kernel_name"] == "triton_mxfp4_precomputed_moe_apply"
    moe_process_weights(plan, weights)
    w13 = dequantize_mxfp4(weights.w13_weight, weights.w13_weight_scale, group_size=32)
    w2 = dequantize_mxfp4(weights.w2_weight, weights.w2_weight_scale, group_size=32)

    def run() -> torch.Tensor:
        route_weights, route_ids = moe_topk(
            logits,
            top_k=top_k,
            score_function="sqrt_softplus",
            selection_method="topk",
            renormalize=True,
            routed_scaling_factor=1.0,
            correction_bias=bias,
        )
        return moe_apply(
            plan,
            x,
            weights,
            logits,
            topk_weights=route_weights,
            topk_ids=route_ids,
            num_tokens_global=None,
            max_num_tokens_per_gpu=None,
            do_finalize=True,
            low_latency=None,
            overlap_fn=None,
            shared_input=None,
            shared_weight=None,
            shared_out=None,
            routing_staged=False,
        )

    def reference() -> torch.Tensor:
        scores = F.softplus(logits).sqrt()
        route_ids = (scores + bias).argsort(dim=-1, descending=True, stable=True)[
            :, :top_k
        ]
        route_weights = scores.gather(1, route_ids)
        route_weights /= route_weights.sum(-1, keepdim=True)
        expected = torch.zeros_like(x, dtype=torch.float32)
        for expert in range(experts):
            token_ids, routes = torch.where(route_ids == expert)
            gate, up = F.linear(x[token_ids].float(), w13[expert].float()).chunk(
                2, dim=-1
            )
            activation = (
                F.silu(gate.clamp_max(0.75)) * up.clamp(-0.75, 0.75)
            ).bfloat16()
            output = F.linear(activation.float(), w2[expert].float()).bfloat16()
            expected.index_add_(
                0, token_ids, output.float() * route_weights[token_ids, routes, None]
            )
        return expected.to(x.dtype)

    torch.testing.assert_close(run(), reference(), atol=4e-3, rtol=1e-2)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    x.mul_(1.25)
    logits.neg_()
    graph.replay()
    torch.testing.assert_close(captured, reference(), atol=4e-3, rtol=1e-2)


def test_topk_priority_from_env() -> None:
    """TOKENSPEED_SQRT_SOFTPLUS_TOPK_PRIORITY: unset or empty is 0 (the
    hardware default), 0-3 as given, anything else refused."""
    from tokenspeed_kernel.ops.moe._triton.sqrt_softplus_topk import (
        TOPK_PRIORITY_ENV,
        topk_priority_from_env,
    )

    assert topk_priority_from_env({}) == 0
    assert topk_priority_from_env({TOPK_PRIORITY_ENV: ""}) == 0
    for value in range(4):
        assert topk_priority_from_env({TOPK_PRIORITY_ENV: str(value)}) == value
    for bad in ("4", "-1", "high", "1.0"):
        with pytest.raises(ValueError, match=TOPK_PRIORITY_ENV):
            topk_priority_from_env({TOPK_PRIORITY_ENV: bad})


def test_topk_num_warps_from_env() -> None:
    """TOKENSPEED_SQRT_SOFTPLUS_TOPK_WARPS: unset or empty is 1 (one wave a
    token, the default), 4 the four-wave launch before it, anything else
    refused; the launcher's default is the value read at import."""
    import inspect
    import os

    from tokenspeed_kernel.ops.moe._triton.sqrt_softplus_topk import (
        TOPK_NUM_WARPS,
        TOPK_NUM_WARPS_ENV,
        topk_num_warps_from_env,
        triton_sqrt_softplus_topk,
    )

    assert TOPK_NUM_WARPS_ENV == "TOKENSPEED_SQRT_SOFTPLUS_TOPK_WARPS"
    assert topk_num_warps_from_env({}) == 1
    assert topk_num_warps_from_env({TOPK_NUM_WARPS_ENV: ""}) == 1
    assert topk_num_warps_from_env({TOPK_NUM_WARPS_ENV: "1"}) == 1
    assert topk_num_warps_from_env({TOPK_NUM_WARPS_ENV: "4"}) == 4
    for bad in ("0", "2", "8", "four"):
        with pytest.raises(ValueError, match=TOPK_NUM_WARPS_ENV):
            topk_num_warps_from_env({TOPK_NUM_WARPS_ENV: bad})
    assert TOPK_NUM_WARPS == topk_num_warps_from_env(os.environ)
    default = inspect.signature(triton_sqrt_softplus_topk).parameters["num_warps"]
    assert default.default == TOPK_NUM_WARPS


def _bits(t: torch.Tensor) -> torch.Tensor:
    """A tensor's raw bits, so NaNs compare equal to the same NaN."""
    return t.view({4: torch.int32, 2: torch.int16}[t.element_size()])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("tokens", [1, 7, 425, 2048, 22408])
@pytest.mark.parametrize("kind", ["plain", "bias", "hash", "bias-remap"])
@pytest.mark.parametrize("renormalize", [False, True])
@pytest.mark.parametrize("weights_dtype", [torch.float32, torch.bfloat16])
def test_router_one_wave_matches_four_waves_bit_for_bit(
    tokens: int, kind: str, renormalize: bool, weights_dtype: torch.dtype
) -> None:
    """The top-k on one wave a token (TOPK_NUM_WARPS) writes the ids, weights,
    scores and replica slots the four-wave launch wrote, bit for bit, on
    random logits and on rows of ties, NaN, +-inf and values past softplus's
    threshold."""
    from tokenspeed_kernel.ops.moe import replica_hash_salt
    from tokenspeed_kernel.ops.moe._triton.sqrt_softplus_topk import (
        TOPK_NUM_WARPS,
        triton_sqrt_softplus_topk,
    )

    assert TOPK_NUM_WARPS == 1
    generator = torch.Generator(device="cuda").manual_seed(tokens + len(kind))
    logits = torch.randn(
        (tokens, 384), device="cuda", dtype=torch.float32, generator=generator
    )
    special = [
        torch.zeros(384, device="cuda"),  # every expert tied
        torch.linspace(-100, 100, 384, device="cuda"),
        torch.full((384,), 25.0, device="cuda"),  # tied past the threshold
        torch.where(
            torch.arange(384, device="cuda") % 7 == 0,
            torch.tensor(float("nan"), device="cuda"),
            torch.tensor(1.0, device="cuda"),
        ),
        torch.where(
            torch.arange(384, device="cuda") % 5 == 0,
            torch.tensor(float("inf"), device="cuda"),
            torch.tensor(float("-inf"), device="cuda"),
        ),
    ]
    for row, values in enumerate(special[: max(tokens - 1, 0)]):
        logits[row + 1] = values
    bias = (
        torch.randn((384,), device="cuda", dtype=torch.float32, generator=generator)
        * 0.01
        if kind.startswith("bias")
        else None
    )
    table = input_ids = None
    if kind == "hash":
        table = torch.stack(
            [
                torch.randperm(384, device="cuda", generator=generator)[:6]
                for _ in range(64)
            ]
        ).to(torch.int32)
        input_ids = torch.randint(
            0, 64, (tokens,), device="cuda", generator=generator, dtype=torch.int64
        )
    route_remap = None
    if kind == "bias-remap":
        # 384 experts on 416 slots: the first 32 hold a second replica.
        replicas = torch.full((384, 2), -1, dtype=torch.int32, device="cuda")
        slots = torch.randperm(416, device="cuda", generator=generator).to(torch.int32)
        replicas[:, 0] = slots[:384]
        replicas[:32, 1] = slots[384:]
        counts = torch.ones(384, dtype=torch.int32, device="cuda")
        counts[:32] = 2
        route_remap = (replicas, counts, replica_hash_salt(5, 3))
    args = (
        logits,
        6,
        renormalize,
        bias,
        table,
        input_ids,
        True,
        1.5,
        weights_dtype,
        route_remap,
    )
    weights, ids, scores = triton_sqrt_softplus_topk(*args)
    weights4, ids4, scores4 = triton_sqrt_softplus_topk(*args, num_warps=4)
    assert torch.equal(ids, ids4)
    assert torch.equal(_bits(weights), _bits(weights4))
    assert torch.equal(_bits(scores), _bits(scores4))
    # The raised wave priority (s_setprio on AMD) changes no bit either.
    weightsp, idsp, scoresp = triton_sqrt_softplus_topk(*args, priority=3)
    assert torch.equal(ids, idsp)
    assert torch.equal(_bits(weights), _bits(weightsp))
    assert torch.equal(_bits(scores), _bits(scoresp))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("splits", [1, 4, 5, 8, 10])
@pytest.mark.parametrize("tokens", [1, 470, 1024])
@pytest.mark.parametrize("kind", ["bias", "bias-remap"])
def test_router_partials_match_their_ordered_sum_bit_for_bit(
    splits: int, tokens: int, kind: str
) -> None:
    """FP32 split-K partials [splits, tokens, experts] (a split-K router
    GEMM's output) route as the logits they sum to when added in slice order
    (slice 0, then + slice 1, ...): the same ids, weights and replica slots,
    bit for bit, as the 2-D launch on that sum, at any wave priority."""
    from tokenspeed_kernel.ops.moe import replica_hash_salt
    from tokenspeed_kernel.ops.moe._triton.sqrt_softplus_topk import (
        triton_sqrt_softplus_topk,
    )

    generator = torch.Generator(device="cuda").manual_seed(splits * 7 + tokens)
    partials = torch.randn(
        (splits, tokens, 384), device="cuda", dtype=torch.float32, generator=generator
    )
    ordered = partials[0].clone()
    for split in range(1, splits):
        ordered += partials[split]
    bias = (
        torch.randn((384,), device="cuda", dtype=torch.float32, generator=generator)
        * 0.01
    )
    route_remap = None
    if kind == "bias-remap":
        replicas = torch.full((384, 2), -1, dtype=torch.int32, device="cuda")
        slots = torch.randperm(416, device="cuda", generator=generator).to(torch.int32)
        replicas[:, 0] = slots[:384]
        replicas[:32, 1] = slots[384:]
        counts = torch.ones(384, dtype=torch.int32, device="cuda")
        counts[:32] = 2
        route_remap = (replicas, counts, replica_hash_salt(5, 3))
    rest = (6, True, bias, None, None, False, 1.5, torch.float32, route_remap)
    expected_weights, expected_ids, _ = triton_sqrt_softplus_topk(ordered, *rest)
    for priority in (0, 3):
        weights, ids, _ = triton_sqrt_softplus_topk(partials, *rest, priority=priority)
        assert torch.equal(ids, expected_ids)
        assert torch.equal(_bits(weights), _bits(expected_weights))
    # A strided slice view (the partials of a larger buffer) reads the same.
    wide = torch.zeros((splits, tokens + 3, 384), device="cuda", dtype=torch.float32)
    wide[:, :tokens] = partials
    weights, ids, _ = triton_sqrt_softplus_topk(wide[:, :tokens], *rest)
    assert torch.equal(ids, expected_ids)
    with pytest.raises(ValueError, match="float32"):
        triton_sqrt_softplus_topk(partials.bfloat16(), *rest)
    with pytest.raises(ValueError, match="scores"):
        triton_sqrt_softplus_topk(partials, *rest[:5], True, *rest[6:])
