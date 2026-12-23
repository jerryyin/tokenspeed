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

import contextlib
import math
from collections.abc import Collection, Iterator
from types import SimpleNamespace

import torch
from tokenspeed_kernel.benchmark.graph import PreparedInvocation
from tokenspeed_kernel.benchmark.harness import (
    BenchmarkCaseError,
    BenchmarkRequest,
    BenchmarkStatus,
    PreparedBenchmark,
)
from tokenspeed_kernel.ops import moe as moe_ops
from tokenspeed_kernel.platform import PlatformInfo
from tokenspeed_kernel.registry import KernelRegistry, KernelSpec, load_builtin_kernels
from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import (
    FormatSignature,
    dense_format_signature,
    dense_tensor_format,
    format_signature,
)

__all__ = [
    "prepare_latent_expert_shared",
    "prepare_latent_input",
    "prepare_moe_apply",
    "prepare_routed_input_scale_rmsnorm_sum",
    "prepare_sigmoid_bias_topk",
    "prepare_dispatch_hashed",
    "prepare_softmax_topk",
    "prepare_topk",
]


_IMPLEMENTED_MODEL_PROFILES = frozenset(
    {
        "dsv41_flash_tp4",
        "glm53_flash_tp4",
        "glm53_tp4",
        "glm53_tp8",
        "kimi_k3_tp8",
        "muse_spark_tp4",
        "muse_spark_tp8",
        "qwen38_flash_tp1",
        "qwen38_flash_tp2",
    }
)
_IMPLEMENTED_INPUT_DTYPES = {
    "bfloat16": torch.bfloat16,
}
_IMPLEMENTED_ROUTER_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}
_IMPLEMENTED_SCORE_FUNCTIONS = frozenset({"sqrt_softplus"})
_IMPLEMENTED_ROUTING_WEIGHT_DTYPES = {
    "float32": torch.float32,
}
_IMPLEMENTED_WEIGHT_FORMATS = {
    "fp8": torch.float8_e4m3fn,
    "mxfp4": torch.uint8,
    # Unquantized expert weights in the BF16 input dtype.
    "unquant": torch.bfloat16,
}
_IMPLEMENTED_ACTIVATIONS = frozenset({"silu", "situ", "swiglu"})
_IMPLEMENTED_ROUTING_MODES = frozenset({"precomputed_topk"})
_IMPLEMENTED_ROUTE_SCOPES = frozenset({"global", "local"})
_IMPLEMENTED_ROUTE_DISTRIBUTIONS = frozenset({"router"})
_IMPLEMENTED_TOKEN_COUNT_SCOPES = frozenset({"global", "local"})
_IMPLEMENTED_INTERNAL_ACTIVATION_DTYPES = frozenset({"input", "mxfp4"})
_IMPLEMENTED_FP8_BLOCK_SHAPES = frozenset({(128, 128)})
_MXFP4_GROUP_SIZE = 32
# Muse Spark's pre-expert norm stores its gain as a deviation from one.
_PREQUANTIZED_NORM_WEIGHT_OFFSET = 1.0
_PREQUANTIZED_NORM_EPS = 1e-5


def _implemented_value(
    name: str,
    value: object,
    implemented: Collection[object],
):
    if value not in implemented:
        accepted = ", ".join(str(item) for item in sorted(implemented))
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            f"Implemented MoE {name} values: {accepted}",
        )
    return value


def _parse_dtype(
    name: str,
    value: object,
    implemented: dict[str, torch.dtype],
) -> torch.dtype:
    dtype_name = _implemented_value(name, value, implemented)
    return implemented[dtype_name]


def _parse_weight_dtype(value: object) -> tuple[str, torch.dtype]:
    name = _implemented_value("weight_dtype", value, _IMPLEMENTED_WEIGHT_FORMATS)
    return name, _IMPLEMENTED_WEIGHT_FORMATS[name]


def _parse_block_shape(value: object) -> tuple[int, int]:
    block_shape = tuple(value)
    return _implemented_value(
        "fp8_scale_block_shape",
        block_shape,
        _IMPLEMENTED_FP8_BLOCK_SHAPES,
    )


def _validate_request_options(
    request: BenchmarkRequest, validated: bool = False
) -> None:
    if not validated and request.parameters.get("validation") is not None:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "MoE benchmark correctness validation is not implemented yet",
        )
    if request.solution is not None or request.registration is not None:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "MoE benchmarks exercise normal kernel selection",
        )


def _generator(seed: int) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(seed)


def _randn(
    shape: tuple[int, ...],
    *,
    generator: torch.Generator,
    dtype: torch.dtype,
) -> torch.Tensor:
    return torch.randn(shape, device="cuda", dtype=dtype, generator=generator)


def _selected_spec(
    request: BenchmarkRequest,
    platform: PlatformInfo,
    signature: FormatSignature,
    traits: dict[str, object],
) -> KernelSpec:
    try:
        selected = select_kernel(
            request.family,
            request.mode,
            signature,
            platform=platform,
            traits=traits,
        )
    except NoKernelFoundError as error:
        raise BenchmarkCaseError(
            BenchmarkStatus.NOT_APPLICABLE,
            str(error),
        ) from error

    spec = KernelRegistry.get().get_by_name(selected.name)
    if spec is None:
        raise BenchmarkCaseError(
            BenchmarkStatus.REGISTRATION_MISSING,
            f"Selected registration {selected.name!r} is not available",
        )
    return spec


def _correction_bias(
    experts: int,
    *,
    device: torch.device | str,
) -> torch.Tensor:
    return torch.linspace(
        -0.05,
        0.05,
        experts,
        dtype=torch.float32,
        device=device,
    )


def _routing_tensors(
    *,
    tokens: int,
    experts: int,
    topk: int,
    routed_scaling_factor: float,
    normalize_topk_weights: bool,
    router_logits_dtype: torch.dtype,
    weights_dtype: torch.dtype,
    generator: torch.Generator,
    expert_start: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    router_logits = _randn(
        (tokens, experts),
        generator=generator,
        dtype=router_logits_dtype,
    )
    topk_weights, topk_ids = moe_ops.moe_topk(
        router_logits,
        topk,
        score_function="sigmoid",
        selection_method="topk",
        renormalize=normalize_topk_weights,
        routed_scaling_factor=routed_scaling_factor,
        correction_bias=_correction_bias(experts, device=router_logits.device),
        topk_weights_dtype=weights_dtype,
        bias_space="score",
    )
    if expert_start:
        topk_ids = topk_ids + expert_start
    return router_logits, topk_weights.contiguous(), topk_ids.contiguous()


def _intermediate_per_partition(intermediate_size: int, tp_size: int) -> int:
    if intermediate_size % tp_size:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "MoE intermediate_size must be divisible by tp_size",
        )
    return intermediate_size // tp_size


def _num_local_experts(num_experts: int, ep_size: int) -> int:
    if num_experts % ep_size:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "MoE num_experts must be divisible by ep_size",
        )
    return num_experts // ep_size


def _fp8_weight_shapes(
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
    block_shape: tuple[int, int],
) -> dict[str, tuple[int, ...]]:
    block_n, block_k = block_shape
    return {
        "w13": (
            num_local_experts,
            2 * intermediate_size_per_partition,
            hidden_size,
        ),
        "w13_scale": (
            num_local_experts,
            math.ceil((2 * intermediate_size_per_partition) / block_n),
            math.ceil(hidden_size / block_k),
        ),
        "w2": (
            num_local_experts,
            hidden_size,
            intermediate_size_per_partition,
        ),
        "w2_scale": (
            num_local_experts,
            math.ceil(hidden_size / block_n),
            math.ceil(intermediate_size_per_partition / block_k),
        ),
    }


def _zero_fp8(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    return torch.empty(shape, dtype=dtype, device="cuda").zero_()


def _ones(shape: tuple[int, ...]) -> torch.Tensor:
    return torch.ones(shape, dtype=torch.float32, device="cuda")


def _noop_weight_loader(*args: object, **kwargs: object) -> None:
    """Synthetic benchmark weights are already loaded and have no checkpoint."""


def _make_fp8_weights(
    *,
    num_experts: int,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
    block_shape: tuple[int, int],
    weight_dtype: torch.dtype,
    activation: str,
    swiglu_limit: float | None,
    ep_rank: int,
    ep_size: int,
) -> SimpleNamespace:
    shapes = _fp8_weight_shapes(
        num_local_experts=num_local_experts,
        hidden_size=hidden_size,
        intermediate_size_per_partition=intermediate_size_per_partition,
        block_shape=block_shape,
    )
    swiglu_arg = (
        SimpleNamespace(alpha=1.0, limit=swiglu_limit)
        if activation == "swiglu"
        else None
    )
    w13_weight = _zero_fp8(shapes["w13"], weight_dtype)
    w2_weight = _zero_fp8(shapes["w2"], weight_dtype)
    w13_weight.weight_loader = _noop_weight_loader
    w2_weight.weight_loader = _noop_weight_loader
    return SimpleNamespace(
        w13_weight=w13_weight,
        w13_weight_scale_inv=_ones(shapes["w13_scale"]),
        w2_weight=w2_weight,
        w2_weight_scale_inv=_ones(shapes["w2_scale"]),
        w13_weight_bias=None,
        w2_weight_bias=None,
        activation=activation,
        swiglu_arg=swiglu_arg,
        swiglu_beta=None,
        w13_input_layout="concatenated",
        ep_rank=ep_rank,
        ep_size=ep_size,
        num_experts=num_experts,
        num_local_experts=num_local_experts,
    )


def _make_unquant_weights(
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
    weight_dtype: torch.dtype,
    activation: str,
    swiglu_limit: float | None,
    situ_beta: float | None,
    situ_linear_beta: float | None,
    ep_rank: int,
    ep_size: int,
) -> SimpleNamespace:
    swiglu_arg = (
        SimpleNamespace(alpha=1.0, limit=swiglu_limit)
        if activation == "swiglu"
        else None
    )
    return SimpleNamespace(
        w13_weight=torch.zeros(
            (num_local_experts, 2 * intermediate_size_per_partition, hidden_size),
            dtype=weight_dtype,
            device="cuda",
        ),
        w2_weight=torch.zeros(
            (num_local_experts, hidden_size, intermediate_size_per_partition),
            dtype=weight_dtype,
            device="cuda",
        ),
        w13_weight_bias=None,
        w2_weight_bias=None,
        activation=activation,
        activation_situ_beta=situ_beta,
        activation_situ_linear_beta=situ_linear_beta,
        swiglu_arg=swiglu_arg,
        swiglu_beta=None,
        w13_input_layout="concatenated",
        ep_rank=ep_rank,
        ep_size=ep_size,
        num_local_experts=num_local_experts,
    )


def _mxfp4_weight_shapes(
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
) -> dict[str, tuple[int, ...]]:
    if hidden_size % 2 or intermediate_size_per_partition % 2:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "MoE MXFP4 packed dimensions must be even",
        )
    if (
        hidden_size % _MXFP4_GROUP_SIZE
        or intermediate_size_per_partition % _MXFP4_GROUP_SIZE
    ):
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            f"MoE MXFP4 dimensions must be divisible by group size {_MXFP4_GROUP_SIZE}",
        )
    return {
        "w13": (
            num_local_experts,
            2 * intermediate_size_per_partition,
            hidden_size // 2,
        ),
        "w13_scale": (
            num_local_experts,
            2 * intermediate_size_per_partition,
            hidden_size // _MXFP4_GROUP_SIZE,
        ),
        "w2": (
            num_local_experts,
            hidden_size,
            intermediate_size_per_partition // 2,
        ),
        "w2_scale": (
            num_local_experts,
            hidden_size,
            intermediate_size_per_partition // _MXFP4_GROUP_SIZE,
        ),
    }


def _make_mxfp4_weights(
    *,
    num_experts: int,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
    activation: str,
    swiglu_limit: float | None,
    situ_beta: float | None,
    situ_linear_beta: float | None,
    ep_rank: int,
    ep_size: int,
) -> SimpleNamespace:
    shapes = _mxfp4_weight_shapes(
        num_local_experts=num_local_experts,
        hidden_size=hidden_size,
        intermediate_size_per_partition=intermediate_size_per_partition,
    )
    swiglu_arg = (
        SimpleNamespace(alpha=1.0, limit=swiglu_limit)
        if activation == "swiglu"
        else None
    )
    return SimpleNamespace(
        w13_weight=torch.zeros(shapes["w13"], dtype=torch.uint8, device="cuda"),
        w13_weight_scale=torch.full(
            shapes["w13_scale"], 127, dtype=torch.uint8, device="cuda"
        ),
        w2_weight=torch.zeros(shapes["w2"], dtype=torch.uint8, device="cuda"),
        w2_weight_scale=torch.full(
            shapes["w2_scale"], 127, dtype=torch.uint8, device="cuda"
        ),
        activation=activation,
        activation_situ_beta=situ_beta,
        activation_situ_linear_beta=situ_linear_beta,
        swiglu_arg=swiglu_arg,
        swiglu_beta=None,
        w13_input_layout="concatenated",
        ep_rank=ep_rank,
        ep_size=ep_size,
        num_experts=num_experts,
        num_local_experts=num_local_experts,
        quant_config=None,
        # Mirrors the runtime layer field: no fused shared expert.
        _moe_backend_state=None,
    )


def _prepare_routed_weights(
    *,
    weight_dtype_name: str,
    weight_dtype: torch.dtype,
    input_dtype: torch.dtype,
    activation: str,
    routing_mode: str,
    ep_size: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
    num_experts: int,
    num_local_experts: int,
    top_k: int,
    ep_rank: int,
    swiglu_limit: float | None,
    situ_beta: float | None,
    situ_linear_beta: float | None,
    block_shape: tuple[int, int] | None,
    internal_activation_dtype: str,
    requires_deferred_finalize: bool,
) -> tuple[dict, SimpleNamespace]:
    from tokenspeed_kernel.ops import moe as moe_ops

    plan = moe_ops.moe_plan(
        weight_dtype=weight_dtype_name,
        input_dtype=input_dtype,
        activation=activation,
        requires_deferred_finalize=requires_deferred_finalize,
        routing_mode=routing_mode,
        a2a_backend="none",
        ep_size=ep_size,
        ispp=intermediate_size_per_partition,
        hidden=hidden_size,
        num_experts=num_experts,
        top_k=top_k,
        swiglu_form="standard" if activation == "swiglu" else None,
        activation_clamped=swiglu_limit is not None,
        expert_id_repeats=False,
        fp8_scale_block_shape=block_shape,
        internal_activation_dtype=internal_activation_dtype,
        with_bias=False,
        fast_math=False,
        combine_order="rank",
        features=frozenset(),
        solution=None,
    )
    if weight_dtype_name == "fp8":
        assert block_shape is not None
        weights = _make_fp8_weights(
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            block_shape=block_shape,
            weight_dtype=weight_dtype,
            activation=activation,
            swiglu_limit=swiglu_limit,
            ep_rank=ep_rank,
            ep_size=ep_size,
        )
    elif weight_dtype_name == "unquant":
        weights = _make_unquant_weights(
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            weight_dtype=weight_dtype,
            activation=activation,
            swiglu_limit=swiglu_limit,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            ep_rank=ep_rank,
            ep_size=ep_size,
        )
    else:
        weights = _make_mxfp4_weights(
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            activation=activation,
            swiglu_limit=swiglu_limit,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            ep_rank=ep_rank,
            ep_size=ep_size,
        )
    moe_ops.moe_process_weights(plan, weights)
    return plan, weights


def _latent_expert_shared_weights(
    weights: SimpleNamespace,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    try:
        return (
            weights.w13_weight,
            weights.w13_weight_scale,
            weights.w2_weight,
            weights.w2_weight_scale,
        )
    except AttributeError as error:
        raise BenchmarkCaseError(
            BenchmarkStatus.NOT_APPLICABLE,
            "Selected MoE weight preprocessing is not compatible with the joint "
            "latent-expert/shared operation",
        ) from error


def prepare_sigmoid_bias_topk(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare one biased sigmoid top-k router benchmark."""

    _validate_request_options(request)
    parameters = request.parameters
    model_profile = _implemented_value(
        "model_profile",
        parameters["model_profile"],
        _IMPLEMENTED_MODEL_PROFILES,
    )
    tokens = parameters["tokens"]
    experts = parameters["num_experts"]
    topk = parameters["topk"]
    router_logits_dtype = _parse_dtype(
        "router_logits_dtype",
        parameters["router_logits_dtype"],
        _IMPLEMENTED_ROUTER_DTYPES,
    )
    weights_dtype = _parse_dtype(
        "weights_dtype",
        parameters["weights_dtype"],
        _IMPLEMENTED_ROUTING_WEIGHT_DTYPES,
    )
    routed_scaling_factor = float(parameters["routed_scaling_factor"])
    normalize_topk_weights = parameters["normalize_topk_weights"]

    load_builtin_kernels()
    signature = format_signature(router_logits=dense_tensor_format(router_logits_dtype))
    spec = _selected_spec(
        request,
        platform,
        signature,
        {"tokens": tokens, "experts": experts, "topk": topk},
    )
    generator = _generator(request.seed)
    router_logits = _randn(
        (tokens, experts),
        generator=generator,
        dtype=router_logits_dtype,
    )
    correction_bias = _correction_bias(experts, device=router_logits.device)

    def invoke() -> object:
        return moe_ops.moe_topk(
            router_logits,
            topk,
            score_function="sigmoid",
            selection_method="topk",
            renormalize=normalize_topk_weights,
            routed_scaling_factor=routed_scaling_factor,
            correction_bias=correction_bias,
            topk_weights_dtype=weights_dtype,
            bias_space="score",
        )

    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(invoke=invoke),
        parameters={
            "model_profile": model_profile,
            "tokens": tokens,
            "num_experts": experts,
            "topk": topk,
            "router_logits_dtype": str(router_logits_dtype).removeprefix("torch."),
            "weights_dtype": str(weights_dtype).removeprefix("torch."),
            "routed_scaling_factor": routed_scaling_factor,
            "normalize_topk_weights": normalize_topk_weights,
        },
        validation=None,
    )


def prepare_softmax_topk(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare one softmax top-k router benchmark.

    Covers the ``moe.softmax_topk`` registrations used by Qwen3.5/3.8-style
    routers: a softmax over the router logits, top-k selection, and optional
    renormalization over the selected experts.
    """

    _validate_request_options(request)
    parameters = request.parameters
    model_profile = _implemented_value(
        "model_profile",
        parameters["model_profile"],
        _IMPLEMENTED_MODEL_PROFILES,
    )
    tokens = parameters["tokens"]
    experts = parameters["num_experts"]
    topk = parameters["topk"]
    router_logits_dtype = _parse_dtype(
        "router_logits_dtype",
        parameters["router_logits_dtype"],
        _IMPLEMENTED_ROUTER_DTYPES,
    )
    normalize_topk_weights = parameters["normalize_topk_weights"]

    load_builtin_kernels()
    signature = format_signature(router_logits=dense_tensor_format(router_logits_dtype))
    spec = _selected_spec(
        request,
        platform,
        signature,
        {"tokens": tokens, "experts": experts, "topk": topk},
    )
    router_logits = _randn(
        (tokens, experts),
        generator=_generator(request.seed),
        dtype=router_logits_dtype,
    )

    def invoke() -> object:
        return moe_ops.moe_topk(
            router_logits,
            topk,
            "softmax",
            "topk",
            normalize_topk_weights,
            1.0,
        )

    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(invoke=invoke),
        parameters={
            "model_profile": model_profile,
            "tokens": tokens,
            "num_experts": experts,
            "topk": topk,
            "router_logits_dtype": str(router_logits_dtype).removeprefix("torch."),
            "normalize_topk_weights": normalize_topk_weights,
        },
        validation=None,
    )


def _hashed_replica_dispatch(
    experts: int,
    redundant_experts: int,
    seed: int,
    device: torch.device | str,
) -> moe_ops.ExpertDispatch:
    """A placement's replica tables: ``experts + redundant_experts`` slots,
    ``redundant_experts`` seeded experts holding a second replica, every slot
    at a seeded position (DeepSeek V4.1 Flash at EP8: 384 experts, 32
    redundant, 416 slots). Only the tables' shape and values matter to the
    replica choice's cost; its hash reads no load."""
    if not 0 <= redundant_experts <= experts:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "redundant_experts must be in [0, num_experts]",
        )
    host = torch.Generator().manual_seed(seed)
    hot = torch.randperm(experts, generator=host)[:redundant_experts]
    slot_expert = torch.cat([torch.arange(experts), hot])
    slot_expert = slot_expert[torch.randperm(slot_expert.numel(), generator=host)]
    width = 2 if redundant_experts else 1
    replicas = torch.full((experts, width), -1, dtype=torch.int32)
    num_replicas = torch.zeros(experts, dtype=torch.int32)
    for slot, expert in enumerate(slot_expert.tolist()):
        replicas[expert, num_replicas[expert]] = slot
        num_replicas[expert] += 1
    return moe_ops.ExpertDispatch(
        replicas.to(device).contiguous(), num_replicas.to(device).contiguous()
    )


def _route_remap(
    parameters: dict,
    experts: int,
    seed: int,
    device: torch.device | str,
) -> tuple[moe_ops.ExpertDispatch, int] | None:
    """``moe_topk``'s ``route_remap`` of a case with ``redundant_experts``
    (the served placement's per-route replica choice, salted as layer
    ``replica_layer`` of source rank ``replica_rank``), else None."""
    redundant = parameters.get("redundant_experts")
    if redundant is None:
        return None
    dispatch = _hashed_replica_dispatch(experts, int(redundant), seed, device)
    if not hasattr(moe_ops, "replica_hash_salt"):
        raise BenchmarkCaseError(
            BenchmarkStatus.NOT_APPLICABLE,
            "redundant_experts needs moe.replica_hash_salt (the hashed replica "
            "dispatch), which this tree does not have",
        )
    salt = moe_ops.replica_hash_salt(
        int(parameters.get("replica_layer", 5)),
        int(parameters.get("replica_rank", 0)),
    )
    return dispatch, salt


def _remap_parameters(parameters: dict) -> dict:
    """The replica parameters a case gave, as its result records them."""
    if parameters.get("redundant_experts") is None:
        return {}
    return {
        "redundant_experts": int(parameters["redundant_experts"]),
        "replica_layer": int(parameters.get("replica_layer", 5)),
        "replica_rank": int(parameters.get("replica_rank", 0)),
    }


# ``moe.topk``'s served neighbours (DeepSeek V4.1 Flash at DEP8): the router
# gate ``dsv4_linear_fp32`` (hidden 5120 -> the experts, FP32 logits) before
# the top-k on the calling stream, and the shared expert's gate/up MXFP8 GEMM
# (``[tokens, 5120] x [4608, 5120]``, 1 x 32 E8M0 scales) that
# ``TOKENSPEED_DSV41_SHARED_JOIN_MAIN`` (on by default) forks onto the
# auxiliary stream before the router, so it runs beside the gate and the top-k.
_ROUTER_HIDDEN = 5120
_SHARED_GATE_UP = (4608, 5120)
_IMPLEMENTED_BESIDE = frozenset({"none", "shared_gate_up"})
# ``gate`` (false, true or "splitk"): the served route's GEMM (true:
# ``dsv4_linear_fp32``, hipBLASLt on gfx950) or the gfx950 split-K router
# GEMM ("splitk"), whose FP32 partials
# the top-k sums (``gluon_router_splitk_sqrt_softplus_topk_gfx950``'s two
# launches; ``gate_config`` "BMxBNxBKxKI[xWAVES[xXCD]]" forces its tile).
# ``shared_quantize`` with ``beside`` shared_gate_up: where the shared
# expert's input quantize (BF16 x to group-32 E4M3 / UE8M0, the gate/up
# linear's own) runs: "none" (the GEMM reads ready codes), "side" (on the
# side stream before the GEMM, as served), "main" (on the calling stream
# before the fork, so the side GEMM starts with the gate GEMM) or
# "after_topk" (on the side stream at the fork, and the GEMM then waits for
# the router's top-k: nothing of the shared expert's GEMM beside the top-k).
# The bench builds "main" and "after_topk" itself: the model serves only
# "side" (no TOKENSPEED_DSV41_SHARED_QUANT_MAIN or _SHARED_AFTER_TOPK switch).
_IMPLEMENTED_SHARED_QUANTIZE = frozenset({"none", "side", "main", "after_topk"})


def _gate_config(value: object) -> tuple[int, ...] | None:
    """``gate_config`` "BMxBNxBKxKI[xWAVES[xXCD]]" as four to six ints (None
    when absent; XCD 0 or 1, the per-XCD row slabs)."""
    if value is None:
        return None
    try:
        config = tuple(int(v) for v in str(value).split("x"))
    except ValueError:
        config = ()
    if len(config) not in (4, 5, 6) or min(config[:5]) < 1 or min(config) < 0:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "gate_config must be BLOCK_MxBLOCK_NxBLOCK_KxK_ITERS[xWAVES[xXCD]], "
            f"got {value!r}",
        )
    return config


@contextlib.contextmanager
def _topk_launch(num_warps: int | None, priority: int | None) -> Iterator[None]:
    """The Triton sqrt-softplus top-k launched on ``num_warps`` waves a token
    at wave priority ``priority`` for the scope (its ``num_warps`` and
    ``priority`` defaults, which ``moe_topk`` does not pass; the ids and
    weights are the same bits at any count and priority); None keeps the
    served value."""
    launch = {
        k: int(v)
        for k, v in (("num_warps", num_warps), ("priority", priority))
        if v is not None
    }
    if not launch:
        yield
        return
    from tokenspeed_kernel.ops.moe._triton import sqrt_softplus_topk as topk_mod

    fn = topk_mod.triton_sqrt_softplus_topk
    saved = dict(fn.__kwdefaults__ or {})
    absent = sorted(set(launch) - set(saved))
    if absent:
        raise BenchmarkCaseError(
            BenchmarkStatus.NOT_APPLICABLE,
            f"topk_{absent[0]} needs triton_sqrt_softplus_topk's {absent[0]!r} "
            "launch option, which this tree does not have",
        )
    fn.__kwdefaults__ = {**saved, **launch}
    try:
        yield
    finally:
        fn.__kwdefaults__ = saved


def _topk_neighbours(
    request: BenchmarkRequest,
    platform: PlatformInfo,
    tokens: int,
    experts: int,
    device: torch.device | str,
    layers: int = 1,
) -> tuple[list | None, list | None, dict]:
    """``moe.topk``'s ``gate`` and ``beside`` (served neighbours, above), one
    a layer with its own inputs and weights: the gate's calls returning the
    logits the top-k then reads (None without ``gate``), the side stream's
    calls (None for ``beside`` ``none``), and the parameters the result
    records."""
    parameters = request.parameters
    gate = parameters.get("gate", False)
    if not any(gate is value or gate == value for value in ("splitk", True, False)):
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            f"Implemented MoE gate values: false, true, splitk (got {gate!r})",
        )
    gate_config = _gate_config(parameters.get("gate_config"))
    if gate_config is not None and gate != "splitk":
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE, "gate_config needs gate splitk"
        )
    beside = _implemented_value(
        "beside", parameters.get("beside", "none"), _IMPLEMENTED_BESIDE
    )
    shared_quantize = _implemented_value(
        "shared_quantize",
        parameters.get("shared_quantize", "none"),
        _IMPLEMENTED_SHARED_QUANTIZE,
    )
    if shared_quantize != "none" and beside != "shared_gate_up":
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE, "shared_quantize needs beside shared_gate_up"
        )
    recorded: dict = {}
    gate_calls = side_calls = None
    if gate:
        from tokenspeed_kernel.ops import gemm as gemm_ops

        host = torch.Generator().manual_seed(request.seed + 11)

        def gate_call_of(x: torch.Tensor, w: torch.Tensor):
            if gate == "splitk":
                return lambda: _splitk_gate(x, w, gate_config)
            return lambda: gemm_ops.dsv4_linear_fp32(x, w)

        gate_calls = []
        for _ in range(layers):
            x = torch.randn((tokens, _ROUTER_HIDDEN), generator=host).to(
                device, torch.bfloat16
            )
            w = (torch.randn((experts, _ROUTER_HIDDEN), generator=host) * 0.02).to(
                device, torch.bfloat16
            )
            gate_calls.append(gate_call_of(x, w))
        recorded["gate"] = gate
        if gate_config is not None:
            recorded["gate_config"] = "x".join(map(str, gate_config))
    if beside == "shared_gate_up":
        from tokenspeed_kernel.benchmark.generators import gemm as gemm_generators

        n, k = _SHARED_GATE_UP
        sides = [
            gemm_generators.prepare_mm(
                BenchmarkRequest(
                    family="gemm",
                    mode="mm",
                    parameters={
                        "M": tokens,
                        "N": n,
                        "K": k,
                        "quant": "mxfp8",
                        "block_size": [1, 32],
                        "out_dtype": "bfloat16",
                    },
                    solution=None,
                    registration=None,
                    cold_cache=request.cold_cache,
                    seed=request.seed + 13 + layer,
                ),
                platform,
            )
            for layer in range(layers)
        ]
        side_calls = [side.invocation.invoke for side in sides]
        recorded["beside"] = beside
        recorded["beside_registration"] = sides[0].registration.name
        if shared_quantize != "none":
            side_calls = [
                _with_shared_quantize(call, tokens, k, device, shared_quantize)
                for call in side_calls
            ]
            recorded["shared_quantize"] = shared_quantize
    return gate_calls, side_calls, recorded


def _splitk_gate(x: torch.Tensor, w: torch.Tensor, config) -> torch.Tensor:
    """The gfx950 split-K router GEMM's FP32 partials of ``x @ w.T``, over
    the gate's shuffled copy as the fused split-K router reads it."""
    from tokenspeed_kernel_amd.ops.gfx950.moe import (
        launch_gluon_router_splitk_gemm_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.router_gemv import (
        shuffled_router_gate,
    )

    return launch_gluon_router_splitk_gemm_gfx950(
        x, w, config, weight_shuffled=shuffled_router_gate(w)
    )


def _with_shared_quantize(
    gemm_call, tokens: int, hidden: int, device, where: str
) -> tuple:
    """The side GEMM with the shared expert's input quantize ahead of it:
    ``(main_call, side_call, after_topk_call)``, the quantize
    (``quantize_fp8`` group-32 UE8M0 of a BF16 [tokens, hidden] row block, the
    gate/up linear's own) in ``main_call`` (``where`` "main") or in front of
    the GEMM in ``side_call`` ("side"); "after_topk": the quantize is
    ``side_call`` and the GEMM ``after_topk_call``, which the side stream
    issues once the top-k is done. Its codes are not the GEMM's input (the
    GEMM keeps its seeded codes): the launches and their order are the
    served ones."""
    from tokenspeed_kernel.ops.quantization import quantize_fp8

    x = torch.randn((tokens, hidden), device=device).to(torch.bfloat16)

    def quantize():
        return quantize_fp8(
            x, granularity="token_group", group_size=32, scale_encoding="ue8m0"
        )

    if where == "main":
        return quantize, gemm_call, None
    if where == "after_topk":
        return None, quantize, gemm_call

    def side():
        quantize()
        return gemm_call()

    return None, side, None


def prepare_topk(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare one biased top-k router benchmark for a non-sigmoid score.

    Covers the ``moe.topk`` registrations, such as DeepSeek V4's
    sqrt-softplus routing, with a per-expert correction bias. With
    ``redundant_experts`` the call also takes ``route_remap``: the returned
    ids are the slots of a placement with that many redundant experts, each
    route's replica chosen by ``dispatch_topk_ids_hashed``'s hash, as a
    Gluon Petit layer under ``TOKENSPEED_DSV41_ROUTER_FUSED_REMAP`` routes
    (the top-k kernels that take it write them in their own launch).

    As served beside its neighbours (``_topk_neighbours``): ``gate`` runs the
    router gate GEMM first and the top-k on its logits; ``beside``
    ``"shared_gate_up"`` forks the shared expert's gate/up MXFP8 GEMM onto a
    side stream before them and joins it after the top-k (one captured graph
    of two streams, as ``TOKENSPEED_DSV41_SHARED_JOIN_MAIN`` orders a decode
    layer); ``topk_num_warps`` launches the Triton top-k on that many waves a
    token (4: the earlier launch) and
    ``topk_priority`` at that wave priority (AMD s_setprio, 0-3).
    ``gate`` "splitk" runs the gfx950 split-K router GEMM instead
    (``gate_config`` "BMxBNxBKxKI[xWAVES[xXCD]]" forces its tile) and the top-k sums its
    partials; ``shared_quantize`` puts the shared expert's input quantize on
    the side stream before the GEMM ("side", as served) or on the calling
    stream before the fork ("main").
    ``layers`` repeats the call that many times in one invocation, each
    repetition with its own logits, gate and side weights (a decode pass's
    MoE layers): HIP replays a captured graph with a few forks on one
    hardware queue, so only a graph with a fork a layer for many layers (as
    the served pass) runs the side stream beside the top-k.

    ``validation`` (``runs``, ``atol``, ``rtol``; default 1, 1e-7, 1e-6) checks
    the top-k of fresh logits against the portable Triton top-k, as the gfx950
    top-k's tests do: the ids sorted per token exactly, the weights per
    expert within the tolerance (``routing_topk``). Not with
    ``redundant_experts``, ``layers`` or the split-K gate.
    """

    _validate_request_options(request, validated=True)
    parameters = request.parameters
    model_profile = _implemented_value(
        "model_profile",
        parameters["model_profile"],
        _IMPLEMENTED_MODEL_PROFILES,
    )
    score_function = _implemented_value(
        "score_function",
        parameters["score_function"],
        _IMPLEMENTED_SCORE_FUNCTIONS,
    )
    validation_config = _topk_validation_config(parameters)
    tokens = parameters["tokens"]
    experts = parameters["num_experts"]
    topk = parameters["topk"]
    router_logits_dtype = _parse_dtype(
        "router_logits_dtype",
        parameters["router_logits_dtype"],
        _IMPLEMENTED_ROUTER_DTYPES,
    )
    routed_scaling_factor = float(parameters["routed_scaling_factor"])
    normalize_topk_weights = parameters["normalize_topk_weights"]

    load_builtin_kernels()
    signature = format_signature(router_logits=dense_tensor_format(router_logits_dtype))
    spec = _selected_spec(
        request,
        platform,
        signature,
        {
            "tokens": tokens,
            "experts": experts,
            "top_k": topk,
            "renormalize": normalize_topk_weights,
            "routing_kind": "bias",
            "score_function": score_function,
        },
    )
    generator = _generator(request.seed)
    layers = int(parameters.get("layers", 1))
    if layers < 1:
        raise BenchmarkCaseError(BenchmarkStatus.INVALID_CASE, "layers must be >= 1")
    layer_logits = [
        _randn(
            (tokens, experts),
            generator=generator,
            dtype=router_logits_dtype,
        )
        for _ in range(layers)
    ]
    router_logits = layer_logits[0]
    correction_bias = _correction_bias(experts, device=router_logits.device)
    route_remap = _route_remap(parameters, experts, request.seed, router_logits.device)
    remap_kwargs = {} if route_remap is None else {"route_remap": route_remap}
    num_warps = parameters.get("topk_num_warps")
    priority = parameters.get("topk_priority")
    if (num_warps is not None or priority is not None) and (
        spec.name != "triton_sqrt_softplus_topk"
    ):
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "topk_num_warps and topk_priority need triton_sqrt_softplus_topk, "
            f"selected {spec.name!r}",
        )
    gate_calls, side_calls, neighbours = _topk_neighbours(
        request, platform, tokens, experts, router_logits.device, layers
    )
    side_stream = torch.cuda.Stream() if side_calls is not None else None

    def route(logits: torch.Tensor) -> object:
        with _topk_launch(num_warps, priority):
            if logits.ndim == 3:
                # The split-K gate's partials: the top-k sums them on load, as
                # gluon_router_splitk_sqrt_softplus_topk_gfx950 launches it.
                from tokenspeed_kernel.ops.moe._triton import sqrt_softplus_topk

                remap = (
                    None
                    if route_remap is None
                    else (
                        route_remap[0].replicas,
                        route_remap[0].num_replicas,
                        int(route_remap[1]),
                    )
                )
                return sqrt_softplus_topk.triton_sqrt_softplus_topk(
                    logits,
                    topk,
                    normalize_topk_weights,
                    correction_bias,
                    None,
                    None,
                    False,
                    routed_scaling_factor,
                    torch.float32,
                    route_remap=remap,
                )[:2]
            return moe_ops.moe_topk(
                logits,
                topk,
                score_function,
                "topk",
                normalize_topk_weights,
                routed_scaling_factor,
                correction_bias=correction_bias,
                **remap_kwargs,
            )

    def invoke() -> object:
        main = torch.cuda.current_stream() if side_stream is not None else None
        for layer in range(layers):
            side = side_calls[layer] if side_calls is not None else None
            after_topk = None
            if isinstance(side, tuple):
                # shared_quantize: "main" quantizes before the fork;
                # "after_topk" holds the GEMM back until the top-k is done.
                before_fork, side, after_topk = side
                if before_fork is not None:
                    before_fork()
            if side_stream is not None:
                # The fork before the router: the side stream's GEMM may start
                # with the gate (as the shared expert's branch, issued after
                # the router on the host, waits only on the fork).
                side_stream.wait_stream(main)
            logits = (
                gate_calls[layer]() if gate_calls is not None else layer_logits[layer]
            )
            out = route(logits)
            if side_stream is not None:
                with torch.cuda.stream(side_stream):
                    side()
                    if after_topk is not None:
                        side_stream.wait_stream(main)
                        after_topk()
                main.wait_stream(side_stream)
        return out

    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(invoke=invoke),
        parameters={
            "model_profile": model_profile,
            "score_function": score_function,
            "tokens": tokens,
            "num_experts": experts,
            "topk": topk,
            "router_logits_dtype": str(router_logits_dtype).removeprefix("torch."),
            "routed_scaling_factor": routed_scaling_factor,
            "normalize_topk_weights": normalize_topk_weights,
            **_remap_parameters(parameters),
            **({} if num_warps is None else {"topk_num_warps": int(num_warps)}),
            **({} if priority is None else {"topk_priority": int(priority)}),
            **({} if layers == 1 else {"layers": layers}),
            **neighbours,
            **(
                {"validation": validation_config}
                if validation_config is not None
                else {}
            ),
        },
        validation=_topk_validation(
            validation_config,
            parameters,
            route,
            lambda seed: _randn(
                (tokens, experts),
                generator=_generator(seed),
                dtype=router_logits_dtype,
            ),
            lambda logits: _reference_topk(
                logits,
                topk,
                normalize_topk_weights,
                correction_bias,
                routed_scaling_factor,
            ),
            request.seed,
        ),
    )


def _topk_validation_config(parameters: dict) -> dict | None:
    raw = parameters.get("validation")
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) - {"runs", "atol", "rtol"}:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE, "topk validation takes runs, atol and rtol"
        )
    if (
        parameters.get("redundant_experts") is not None
        or int(parameters.get("layers", 1)) != 1
        or parameters.get("gate") == "splitk"
    ):
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "topk validation takes one layer's plain top-k: not with "
            "redundant_experts, layers or the split-K gate",
        )
    runs = raw.get("runs", 1)
    if not isinstance(runs, int) or isinstance(runs, bool) or runs < 1:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE, "topk validation runs must be positive"
        )
    return {
        "runs": runs,
        "atol": float(raw.get("atol", 1e-7)),
        "rtol": float(raw.get("rtol", 1e-6)),
    }


def _reference_topk(logits, topk, renormalize, bias, routed_scaling_factor):
    """The portable Triton sqrt-softplus top-k, the gfx950 top-k tests' oracle."""
    from tokenspeed_kernel.ops.moe._triton.sqrt_softplus_topk import (
        triton_sqrt_softplus_topk,
    )

    weights, ids, _ = triton_sqrt_softplus_topk(
        logits.contiguous(),
        topk,
        renormalize,
        bias,
        None,
        None,
        False,
        routed_scaling_factor,
        torch.float32,
    )
    return weights, ids


def _topk_validation(config, parameters, route, logits_for, reference, seed):
    if config is None:
        return None
    from tokenspeed_kernel.benchmark.harness import (
        PreparedValidation,
        ValidationInvocation,
    )
    from tokenspeed_kernel.benchmark.validation import OutputValidationSpec

    def prepare_run(run_index: int) -> ValidationInvocation:
        logits = logits_for(seed + run_index + 1)
        return ValidationInvocation(
            candidate=lambda: (tuple(route(logits)[:2]),),
            reference=lambda: (reference(logits),),
        )

    return PreparedValidation(
        output_specs=(
            OutputValidationSpec(
                "routing_topk", {"atol": config["atol"], "rtol": config["rtol"]}
            ),
        ),
        runs=config["runs"],
        prepare_run=prepare_run,
    )


def _validate_routing_topk(spec, data):
    """Top-k routes as the gfx950 top-k tests compare them: each token's ids
    sorted are equal; the weights gathered in that order agree within
    ``atol``/``rtol`` (kernels may order equal-choice slots differently)."""
    from tokenspeed_kernel.benchmark.validation import ValidationOutcome

    worst = 0.0
    for run, datum in enumerate(data):
        weights, ids = datum.actual
        expected_weights, expected_ids = datum.expected
        ids_sorted, order = ids.long().sort(dim=1)
        expected_sorted, expected_order = expected_ids.long().sort(dim=1)
        if not torch.equal(ids_sorted, expected_sorted):
            bad = int((ids_sorted != expected_sorted).any(dim=1).nonzero()[0])
            return ValidationOutcome(False, f"run={run} token={bad} ids differ")
        got = weights.float().gather(1, order)
        want = expected_weights.float().gather(1, expected_order)
        diff = (got - want).abs()
        bound = float(spec.kwargs["atol"]) + float(spec.kwargs["rtol"]) * want.abs()
        if bool((diff > bound).any()):
            return ValidationOutcome(
                False, f"run={run} max weight gap {float(diff.max()):.3e}"
            )
        worst = max(worst, float(diff.max()) if diff.numel() else 0.0)
    return ValidationOutcome(True, f"runs={len(data)} max_weight_gap={worst:.3e}")


def _register_routing_topk_validator() -> None:
    from tokenspeed_kernel.benchmark.validation import set_output_validator

    set_output_validator("routing_topk", _validate_routing_topk)


_register_routing_topk_validator()


def prepare_dispatch_hashed(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare one per-route hashed replica choice (``dispatch_topk_ids_hashed``).

    The launch a Gluon Petit layer with redundant experts runs between the
    router's top-k and the MoE (``deepseek_v41_moe.py``
    ``_forward_routed_experts``): ``tokens x topk`` seeded distinct logical
    ids mapped onto the slots of a placement with ``redundant_experts``
    redundant experts (``_hashed_replica_dispatch``), salted as layer
    ``replica_layer`` of source rank ``replica_rank``.
    """

    _validate_request_options(request)
    parameters = request.parameters
    model_profile = _implemented_value(
        "model_profile",
        parameters["model_profile"],
        _IMPLEMENTED_MODEL_PROFILES,
    )
    tokens = int(parameters["tokens"])
    experts = int(parameters["num_experts"])
    topk = int(parameters["topk"])
    if parameters.get("redundant_experts") is None:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "moe.dispatch_hashed needs redundant_experts",
        )
    generator = _generator(request.seed)
    scores = _randn((tokens, experts), generator=generator, dtype=torch.float32)
    topk_ids = scores.topk(topk, dim=1).indices.to(torch.int32).contiguous()
    dispatch, salt = _route_remap(parameters, experts, request.seed, scores.device)
    spec = KernelSpec(
        name="triton_dispatch_topk_ids_hashed",
        family="moe",
        mode="dispatch_hashed",
        solution="triton",
    )

    def invoke() -> object:
        return moe_ops.dispatch_topk_ids_hashed(topk_ids, dispatch, salt)

    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(invoke=invoke),
        parameters={
            "model_profile": model_profile,
            "tokens": tokens,
            "num_experts": experts,
            "topk": topk,
            **_remap_parameters(parameters),
        },
        validation=None,
    )


def prepare_moe_apply(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare one precomputed-routing MoE apply benchmark.

    ``do_finalize`` false returns the unweighted per-route outputs for the
    caller to normalize and reduce, and ``prequantized_input`` true hands the
    kernel MXFP4 rows the producer already normalized and quantized, as Muse
    Spark does. Omitting them benchmarks a finalized apply of BF16 input.
    """

    _validate_request_options(request)
    parameters = request.parameters
    model_profile = _implemented_value(
        "model_profile",
        parameters["model_profile"],
        _IMPLEMENTED_MODEL_PROFILES,
    )
    tokens = parameters["tokens"]
    hidden_size = parameters["hidden_size"]
    intermediate_size = parameters["intermediate_size"]
    num_experts = parameters["num_experts"]
    topk = parameters["topk"]
    tp_size = parameters["tp_size"]
    ep_size = parameters["ep_size"]
    ep_rank = parameters["ep_rank"]
    input_dtype = _parse_dtype(
        "input_dtype",
        parameters["input_dtype"],
        _IMPLEMENTED_INPUT_DTYPES,
    )
    router_logits_dtype = _parse_dtype(
        "router_logits_dtype",
        parameters["router_logits_dtype"],
        _IMPLEMENTED_ROUTER_DTYPES,
    )
    weight_dtype_name, weight_dtype = _parse_weight_dtype(parameters["weight_dtype"])
    block_shape = (
        _parse_block_shape(parameters["fp8_scale_block_shape"])
        if weight_dtype_name == "fp8"
        else None
    )
    activation = _implemented_value(
        "activation",
        parameters["activation"],
        _IMPLEMENTED_ACTIVATIONS,
    )
    swiglu_limit = None
    if activation == "swiglu":
        swiglu_limit = float(parameters["swiglu_limit"])
    situ_beta = None
    situ_linear_beta = None
    if activation == "situ":
        if weight_dtype_name != "mxfp4":
            raise BenchmarkCaseError(
                BenchmarkStatus.INVALID_CASE,
                "MoE SiTU apply benchmarks require MXFP4 weights",
            )
        situ_beta = float(parameters["activation_situ_beta"])
        linear_beta = parameters["activation_situ_linear_beta"]
        situ_linear_beta = None if linear_beta is None else float(linear_beta)
    routing_mode = _implemented_value(
        "routing_mode",
        parameters["routing_mode"],
        _IMPLEMENTED_ROUTING_MODES,
    )
    route_scope = _implemented_value(
        "route_scope",
        parameters["route_scope"],
        _IMPLEMENTED_ROUTE_SCOPES,
    )
    route_distribution = _implemented_value(
        "route_distribution",
        parameters["route_distribution"],
        _IMPLEMENTED_ROUTE_DISTRIBUTIONS,
    )
    token_count_scope = _implemented_value(
        "token_count_scope",
        parameters["token_count_scope"],
        _IMPLEMENTED_TOKEN_COUNT_SCOPES,
    )
    token_partition_count = tp_size * ep_size
    routed_scaling_factor = float(parameters["routed_scaling_factor"])
    normalize_topk_weights = parameters["normalize_topk_weights"]
    internal_activation_dtype = _implemented_value(
        "internal_activation_dtype",
        parameters["internal_activation_dtype"],
        _IMPLEMENTED_INTERNAL_ACTIVATION_DTYPES,
    )
    do_finalize = parameters.get("do_finalize", True)
    prequantized_input = parameters.get("prequantized_input", False)
    if type(do_finalize) is not bool or type(prequantized_input) is not bool:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "MoE do_finalize and prequantized_input must be boolean",
        )
    if prequantized_input and weight_dtype_name != "mxfp4":
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "MoE prequantized input requires MXFP4 weights",
        )
    intermediate_size_per_partition = _intermediate_per_partition(
        intermediate_size,
        tp_size,
    )
    expected_local_experts = _num_local_experts(num_experts, ep_size)
    num_local_experts = parameters["num_local_experts"]
    if num_local_experts != expected_local_experts:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "MoE num_local_experts must match num_experts / ep_size",
        )
    if route_scope == "local" and topk > num_local_experts:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "MoE topk exceeds the selected expert pool",
        )

    load_builtin_kernels()
    plan, weights = _prepare_routed_weights(
        weight_dtype_name=weight_dtype_name,
        weight_dtype=weight_dtype,
        input_dtype=input_dtype,
        activation=activation,
        routing_mode=routing_mode,
        ep_size=ep_size,
        hidden_size=hidden_size,
        intermediate_size_per_partition=intermediate_size_per_partition,
        num_experts=num_experts,
        num_local_experts=num_local_experts,
        top_k=topk,
        ep_rank=ep_rank,
        swiglu_limit=swiglu_limit,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        block_shape=block_shape,
        internal_activation_dtype=internal_activation_dtype,
        # Like Muse Spark's deferring layers, so kernels that only defer qualify.
        requires_deferred_finalize=not do_finalize,
    )
    spec = KernelRegistry.get().get_by_name(plan["apply_kernel_name"])
    if spec is None:
        raise BenchmarkCaseError(
            BenchmarkStatus.REGISTRATION_MISSING,
            f"Selected registration {plan['apply_kernel_name']!r} is not available",
        )
    if not do_finalize and not plan["supports_deferred_finalize"]:
        raise BenchmarkCaseError(
            BenchmarkStatus.NOT_APPLICABLE,
            f"Selected registration {spec.name!r} cannot defer finalization",
        )
    if prequantized_input and not plan["supports_prequantized_input"]:
        raise BenchmarkCaseError(
            BenchmarkStatus.NOT_APPLICABLE,
            f"Selected registration {spec.name!r} cannot take prequantized input",
        )

    generator = _generator(request.seed)
    hidden_states = _randn(
        (tokens, hidden_size),
        generator=generator,
        dtype=input_dtype,
    )
    x_quantized = None
    if prequantized_input:
        from tokenspeed_kernel.ops.quantization import rmsnorm_mxfp4_quant

        # The producer's fused norm and quantize runs once, outside the timing.
        x_quantized = rmsnorm_mxfp4_quant(
            hidden_states,
            torch.zeros(hidden_size, dtype=input_dtype, device="cuda"),
            _PREQUANTIZED_NORM_EPS,
            _PREQUANTIZED_NORM_WEIGHT_OFFSET,
        )
    route_experts = num_local_experts if route_scope == "local" else num_experts
    expert_start = ep_rank * num_local_experts if route_scope == "local" else 0
    router_logits, topk_weights, topk_ids = _routing_tensors(
        tokens=tokens,
        experts=route_experts,
        topk=topk,
        routed_scaling_factor=routed_scaling_factor,
        normalize_topk_weights=normalize_topk_weights,
        router_logits_dtype=router_logits_dtype,
        weights_dtype=torch.float32,
        generator=generator,
        expert_start=expert_start,
    )

    def invoke() -> object:
        return moe_ops.moe_apply(
            plan,
            hidden_states,
            weights,
            router_logits,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            num_tokens_global=(
                tokens * ep_size if token_count_scope == "local" else tokens
            ),
            max_num_tokens_per_gpu=(
                tokens
                if token_count_scope == "local"
                else math.ceil(tokens / token_partition_count)
            ),
            do_finalize=do_finalize,
            x_quantized=x_quantized,
            routing_staged=False,
        )

    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(invoke=invoke),
        parameters={
            "model_profile": model_profile,
            "tokens": tokens,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "intermediate_size_per_partition": intermediate_size_per_partition,
            "num_experts": num_experts,
            "num_local_experts": num_local_experts,
            "topk": topk,
            "tp_size": tp_size,
            "ep_size": ep_size,
            "ep_rank": ep_rank,
            "input_dtype": str(input_dtype).removeprefix("torch."),
            "router_logits_dtype": str(router_logits_dtype).removeprefix("torch."),
            "weight_dtype": weight_dtype_name,
            "activation": activation,
            "swiglu_limit": swiglu_limit,
            "activation_situ_beta": situ_beta,
            "activation_situ_linear_beta": situ_linear_beta,
            "routing_mode": routing_mode,
            "route_scope": route_scope,
            "route_distribution": route_distribution,
            "token_count_scope": token_count_scope,
            "routed_scaling_factor": routed_scaling_factor,
            "normalize_topk_weights": normalize_topk_weights,
            "do_finalize": do_finalize,
            "prequantized_input": prequantized_input,
            "fp8_scale_block_shape": block_shape,
            "mxfp4_group_size": (
                _MXFP4_GROUP_SIZE if weight_dtype_name == "mxfp4" else None
            ),
            "topk_generation": "sigmoid_bias_topk",
        },
        validation=None,
    )


def _packed_projection_weights(
    *,
    hidden_size: int,
    num_experts: int,
    latent_size: int,
    shared_size: int,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = num_experts + latent_size + 2 * shared_size
    packed = torch.zeros((rows, hidden_size), dtype=dtype, device="cuda")
    router_weight = packed.narrow(0, 0, num_experts)
    routed_weight = packed.narrow(0, num_experts, latent_size)
    shared_gate_up_weight = packed.narrow(
        0,
        num_experts + latent_size,
        2 * shared_size,
    )
    return router_weight, routed_weight, shared_gate_up_weight


def prepare_latent_input(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare one packed latent-MoE input-projection benchmark."""

    _validate_request_options(request)
    parameters = request.parameters
    model_profile = _implemented_value(
        "model_profile",
        parameters["model_profile"],
        _IMPLEMENTED_MODEL_PROFILES,
    )
    tokens = parameters["tokens"]
    hidden_size = parameters["hidden_size"]
    num_experts = parameters["num_experts"]
    latent_size = parameters["latent_size"]
    shared_size = parameters["shared_size"]
    input_dtype = _parse_dtype(
        "input_dtype",
        parameters["input_dtype"],
        _IMPLEMENTED_INPUT_DTYPES,
    )
    situ_beta = float(parameters["activation_situ_beta"])
    linear_beta = parameters["activation_situ_linear_beta"]
    situ_linear_beta = None if linear_beta is None else float(linear_beta)

    generator = _generator(request.seed)
    hidden_states = _randn(
        (tokens, hidden_size),
        generator=generator,
        dtype=input_dtype,
    )
    router_weight, routed_weight, shared_gate_up_weight = _packed_projection_weights(
        hidden_size=hidden_size,
        num_experts=num_experts,
        latent_size=latent_size,
        shared_size=shared_size,
        dtype=input_dtype,
    )

    load_builtin_kernels()
    from tokenspeed_kernel.ops.moe import (
        REGION_ALIGNMENT,
        latent_moe_input_projections,
        packed_projection_weight_view,
    )

    signature = format_signature(
        hidden_states=dense_tensor_format(hidden_states.dtype),
        router_weight=dense_tensor_format(router_weight.dtype),
        routed_weight=dense_tensor_format(routed_weight.dtype),
        shared_gate_up_weight=dense_tensor_format(shared_gate_up_weight.dtype),
    )
    weights = (router_weight, routed_weight, shared_gate_up_weight)
    weights_packed = packed_projection_weight_view(*weights) is not None and all(
        weight.shape[0] % REGION_ALIGNMENT == 0 for weight in weights
    )
    traits = {
        "tokens": tokens,
        "hidden_size": hidden_size,
        "num_experts": num_experts,
        "latent_size": latent_size,
        "shared_size": shared_size,
        "inputs_contiguous": all(tensor.is_contiguous() for tensor in weights),
        "weights_packed": weights_packed,
        "hidden_size_multiple_64": hidden_size % 64 == 0,
    }
    spec = _selected_spec(request, platform, signature, traits)

    def invoke() -> object:
        return latent_moe_input_projections(
            hidden_states,
            router_weight,
            routed_weight,
            shared_gate_up_weight,
            gate_clamp=situ_beta,
            up_clamp=situ_linear_beta,
        )

    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(invoke=invoke),
        parameters={
            "model_profile": model_profile,
            "tokens": tokens,
            "hidden_size": hidden_size,
            "num_experts": num_experts,
            "latent_size": latent_size,
            "shared_size": shared_size,
            "input_dtype": str(input_dtype).removeprefix("torch."),
            "activation_situ_beta": situ_beta,
            "activation_situ_linear_beta": situ_linear_beta,
            "weights_packed": weights_packed,
        },
        validation=None,
    )


def prepare_latent_expert_shared(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare one joint latent routed-expert and shared-projection benchmark."""

    _validate_request_options(request)
    parameters = request.parameters
    model_profile = _implemented_value(
        "model_profile",
        parameters["model_profile"],
        _IMPLEMENTED_MODEL_PROFILES,
    )
    tokens = parameters["tokens"]
    latent_size = parameters["latent_size"]
    intermediate_size = parameters["intermediate_size"]
    num_experts = parameters["num_experts"]
    num_local_experts = parameters["num_local_experts"]
    topk = parameters["topk"]
    ep_size = parameters["ep_size"]
    ep_rank = parameters["ep_rank"]
    shared_size = parameters["shared_size"]
    output_size = parameters["output_size"]
    if ep_rank >= ep_size or num_local_experts * ep_size != num_experts:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "Latent MoE EP placement must evenly cover the global experts",
        )
    input_dtype = _parse_dtype(
        "input_dtype",
        parameters["input_dtype"],
        _IMPLEMENTED_INPUT_DTYPES,
    )
    router_logits_dtype = _parse_dtype(
        "router_logits_dtype",
        parameters["router_logits_dtype"],
        _IMPLEMENTED_ROUTER_DTYPES,
    )
    situ_beta = float(parameters["activation_situ_beta"])
    linear_beta = parameters["activation_situ_linear_beta"]
    situ_linear_beta = None if linear_beta is None else float(linear_beta)
    routed_scaling_factor = float(parameters["routed_scaling_factor"])
    normalize_topk_weights = parameters["normalize_topk_weights"]

    generator = _generator(request.seed)
    hidden_states = _randn(
        (tokens, latent_size),
        generator=generator,
        dtype=input_dtype,
    )
    _router_logits, topk_weights, topk_ids = _routing_tensors(
        tokens=tokens,
        experts=num_experts,
        topk=topk,
        routed_scaling_factor=routed_scaling_factor,
        normalize_topk_weights=normalize_topk_weights,
        router_logits_dtype=router_logits_dtype,
        weights_dtype=torch.float32,
        generator=generator,
        expert_start=0,
    )
    load_builtin_kernels()
    _plan, weights = _prepare_routed_weights(
        weight_dtype_name="mxfp4",
        weight_dtype=torch.uint8,
        input_dtype=input_dtype,
        activation="situ",
        routing_mode="precomputed_topk",
        ep_size=ep_size,
        hidden_size=latent_size,
        intermediate_size_per_partition=intermediate_size,
        num_experts=num_experts,
        num_local_experts=num_local_experts,
        top_k=topk,
        ep_rank=ep_rank,
        swiglu_limit=None,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        block_shape=None,
        internal_activation_dtype="input",
        requires_deferred_finalize=False,
    )
    w13_weight, w13_scale, w2_weight, w2_scale = _latent_expert_shared_weights(weights)
    shared_input = _randn(
        (tokens, shared_size),
        generator=generator,
        dtype=input_dtype,
    )
    shared_weight = torch.zeros(
        (output_size, shared_size), dtype=input_dtype, device="cuda"
    )
    routed_out = torch.empty_like(hidden_states)
    shared_out = torch.empty((tokens, output_size), dtype=input_dtype, device="cuda")
    expert_start = ep_rank * num_local_experts

    signature = format_signature(
        hidden_states=dense_tensor_format(hidden_states.dtype),
        w13_weight=dense_tensor_format(w13_weight.dtype),
        w13_scale=dense_tensor_format(w13_scale.dtype),
        w2_weight=dense_tensor_format(w2_weight.dtype),
        w2_scale=dense_tensor_format(w2_scale.dtype),
        topk_weights=dense_tensor_format(topk_weights.dtype),
        topk_ids=dense_tensor_format(topk_ids.dtype),
        shared_input=dense_tensor_format(shared_input.dtype),
        shared_weight=dense_tensor_format(shared_weight.dtype),
        routed_out=dense_tensor_format(routed_out.dtype),
        shared_out=dense_tensor_format(shared_out.dtype),
    )
    weights_are_linear = w13_weight.ndim != 6
    processed_intermediate_size = (
        w2_weight.shape[-1] * 2 if weights_are_linear else w13_weight.shape[1] * 8
    )
    traits = {
        "tokens": tokens,
        "latent_size": latent_size,
        "topk": topk,
        "num_local_experts": w13_weight.shape[0],
        "intermediate_size": processed_intermediate_size,
        "shared_size": shared_size,
        "output_size": output_size,
        "linear_weights": weights_are_linear,
        "inputs_contiguous": all(
            tensor.is_contiguous()
            for tensor in (
                hidden_states,
                w13_weight,
                w13_scale,
                w2_weight,
                w2_scale,
                topk_weights,
                topk_ids,
                shared_input,
                shared_weight,
                routed_out,
                shared_out,
            )
        ),
    }
    spec = _selected_spec(request, platform, signature, traits)

    from tokenspeed_kernel.ops.moe import latent_moe_expert_shared

    def reset() -> None:
        routed_out.zero_()
        shared_out.zero_()

    def invoke() -> object:
        return latent_moe_expert_shared(
            hidden_states,
            w13_weight,
            w13_scale,
            w2_weight,
            w2_scale,
            topk_weights,
            topk_ids,
            shared_input,
            shared_weight,
            activation_clamp=situ_beta,
            linear_clamp=situ_linear_beta,
            expert_start=expert_start,
            w13_interleaved=weights.w13_input_layout == "interleaved",
            routed_out=routed_out,
            shared_out=shared_out,
        )

    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(invoke=invoke, reset=reset),
        parameters={
            "model_profile": model_profile,
            "tokens": tokens,
            "latent_size": latent_size,
            "intermediate_size": intermediate_size,
            "num_experts": num_experts,
            "num_local_experts": num_local_experts,
            "topk": topk,
            "ep_size": ep_size,
            "ep_rank": ep_rank,
            "expert_start": expert_start,
            "shared_size": shared_size,
            "output_size": output_size,
            "input_dtype": str(input_dtype).removeprefix("torch."),
            "router_logits_dtype": str(router_logits_dtype).removeprefix("torch."),
            "weight_dtype": "mxfp4",
            "mxfp4_group_size": _MXFP4_GROUP_SIZE,
            "activation": "situ",
            "activation_situ_beta": situ_beta,
            "activation_situ_linear_beta": situ_linear_beta,
            "route_scope": "global",
            "route_distribution": "router",
            "routed_scaling_factor": routed_scaling_factor,
            "normalize_topk_weights": normalize_topk_weights,
            "topk_generation": "sigmoid_bias_topk",
        },
        validation=None,
    )


def prepare_routed_input_scale_rmsnorm_sum(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare one per-route RMSNorm and weighted top-k reduction.

    Muse Spark normalizes each complete expert route ``[tokens, topk,
    hidden_size]`` with the post-expert norm before the route-weighted sum,
    so this runs once per MoE layer after the routes are reduced across ranks.
    """

    _validate_request_options(request)
    parameters = request.parameters
    model_profile = _implemented_value(
        "model_profile",
        parameters["model_profile"],
        _IMPLEMENTED_MODEL_PROFILES,
    )
    tokens = parameters["tokens"]
    topk = parameters["topk"]
    hidden_size = parameters["hidden_size"]
    input_dtype = _parse_dtype(
        "input_dtype",
        parameters["input_dtype"],
        _IMPLEMENTED_INPUT_DTYPES,
    )
    eps = float(parameters["eps"])
    weight_offset = float(parameters["weight_offset"])

    load_builtin_kernels()
    spec = _selected_spec(
        request,
        platform,
        dense_format_signature(("routes",), (input_dtype,)),
        {},
    )
    generator = _generator(request.seed)
    routes = _randn((tokens, topk, hidden_size), generator=generator, dtype=input_dtype)
    route_weights = torch.rand(
        (tokens, topk), device="cuda", dtype=torch.float32, generator=generator
    )
    route_weights = route_weights / route_weights.sum(dim=-1, keepdim=True)
    norm_weight = _randn((hidden_size,), generator=generator, dtype=input_dtype).mul_(
        0.1
    )

    def invoke() -> object:
        return moe_ops.routed_input_scale_rmsnorm_sum(
            routes,
            route_weights,
            norm_weight,
            eps,
            weight_offset,
            False,
            None,
        )

    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(invoke=invoke),
        parameters={
            "model_profile": model_profile,
            "tokens": tokens,
            "topk": topk,
            "hidden_size": hidden_size,
            "input_dtype": str(input_dtype).removeprefix("torch."),
            "eps": eps,
            "weight_offset": weight_offset,
        },
        validation=None,
    )
