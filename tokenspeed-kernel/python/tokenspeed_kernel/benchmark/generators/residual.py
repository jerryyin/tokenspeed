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

"""Benchmark generators for residual-stream operations."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
from tokenspeed_kernel.benchmark.graph import PreparedInvocation
from tokenspeed_kernel.benchmark.harness import (
    BenchmarkCaseError,
    BenchmarkRequest,
    BenchmarkStatus,
    PreparedBenchmark,
    PreparedValidation,
    ValidationInvocation,
)
from tokenspeed_kernel.benchmark.validation import OutputValidationSpec
from tokenspeed_kernel.platform import PlatformInfo
from tokenspeed_kernel.registry import KernelRegistry, KernelSpec, load_builtin_kernels
from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

__all__ = [
    "prepare_attn_res_fwd",
    "prepare_hyperconnection_mix",
    "prepare_mhc_apply_pre",
    "prepare_mhc_mixes",
    "prepare_mhc_post",
    "prepare_mhc_pre",
    "prepare_mhc_seam",
    "prepare_post_norm_residual_pre_norm",
]


_IMPLEMENTED_MODEL_PROFILES = frozenset({"kimi_k3_tp8"})
_IMPLEMENTED_MHC_MODEL_PROFILES = frozenset({"dsv41_flash_tp4"})
_IMPLEMENTED_GLM_MHC_MODEL_PROFILES = frozenset({"glm53_flash_tp4"})
# The streams and their projections are replicated, so the mix is the same
# at every TP size.
_IMPLEMENTED_HC_MIX_MODEL_PROFILES = frozenset(
    {"qwen38_flash_tp1", "qwen38_flash_tp2", "qwen4_tp1"}
)
_IMPLEMENTED_GATED_BOUNDARY_MODEL_PROFILES = frozenset(
    {"muse_spark_tp4", "muse_spark_tp8"}
)
_GATED_BOUNDARY_OUTPUTS = frozenset({"fp32_and_bf16", "bf16"})


def _invalid(message: str) -> BenchmarkCaseError:
    return BenchmarkCaseError(BenchmarkStatus.INVALID_CASE, message)


def _positive(parameters: dict[str, Any], name: str) -> int:
    value = parameters[name]
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise _invalid(f"Residual {name} must be a positive integer")
    return value


def _flag(parameters: dict[str, Any], name: str) -> bool:
    value = parameters[name]
    if not isinstance(value, bool):
        raise _invalid(f"Residual {name} must be a boolean")
    return value


def _random_tensors(
    seed: int,
    *shapes: tuple[int, ...],
) -> list[torch.Tensor]:
    """Return seeded standard-normal BF16 device tensors, one per shape."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return [
        torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
        for shape in shapes
    ]


def prepare_attn_res_fwd(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare one AttnRes mix with its fused output RMSNorm.

    The call mixes ``num_valid_blocks`` residual snapshots and the current
    residual, then applies the following RMSNorm, as Kimi K3 does before
    attention and before the MLP. Calls that append a snapshot pass the whole
    ``block_slots``-row storage, others pass only the valid snapshots.
    ``has_delta`` adds the reduced attention output into the residual first,
    in place.
    """

    _ = platform
    if request.registration is not None or request.solution is not None:
        raise _invalid(
            "attn_res_fwd selects its own kernel; AttnRes cases use normal selection"
        )
    parameters = request.parameters
    if parameters.get("validation") is not None:
        raise _invalid("AttnRes benchmark correctness validation is not implemented")
    model_profile = parameters["model_profile"]
    if model_profile not in _IMPLEMENTED_MODEL_PROFILES:
        raise _invalid(
            f"Implemented AttnRes model_profile values: "
            f"{', '.join(sorted(_IMPLEMENTED_MODEL_PROFILES))}"
        )
    if parameters["dtype"] != "bfloat16":
        raise _invalid("AttnRes dtype must be bfloat16")
    tokens = _positive(parameters, "tokens")
    hidden_size = _positive(parameters, "hidden_size")
    block_slots = _positive(parameters, "block_slots")
    num_valid_blocks = parameters["num_valid_blocks"]
    if not isinstance(num_valid_blocks, int) or isinstance(num_valid_blocks, bool):
        raise _invalid("AttnRes num_valid_blocks must be an integer")
    block_write = _flag(parameters, "block_write")
    has_delta = _flag(parameters, "has_delta")
    eps = parameters["eps"]
    if not isinstance(eps, float) or not math.isfinite(eps) or eps <= 0.0:
        raise _invalid("AttnRes eps must be a positive float")
    if not 0 <= num_valid_blocks <= block_slots - int(block_write):
        raise _invalid("AttnRes snapshots must fit block_slots")
    if num_valid_blocks == 0 and not block_write and not has_delta:
        raise _invalid("AttnRes without snapshots, a write or a delta is a plain norm")

    layer_residual, storage, res_weight, rms_weight, out_norm_weight, delta = (
        _random_tensors(
            request.seed,
            (tokens, hidden_size),
            (block_slots, tokens, hidden_size),
            (hidden_size,),
            (hidden_size,),
            (hidden_size,),
            (tokens, hidden_size),
        )
    )
    blocks = storage if block_write else storage[:num_valid_blocks]
    if not has_delta:
        delta = None
    block_write_idx = num_valid_blocks if block_write else -1

    from tokenspeed_kernel.ops import residual as residual_ops

    load_builtin_kernels()
    try:
        kernel, _ = residual_ops.select_attn_res_fwd_kernel(
            layer_residual,
            blocks,
            res_weight,
            rms_weight,
            out_norm_weight=out_norm_weight,
            output_eps=eps,
            eps=eps,
            delta=delta,
            num_valid_blocks=num_valid_blocks,
            block_write_idx=block_write_idx,
        )
    except NoKernelFoundError as error:
        raise BenchmarkCaseError(BenchmarkStatus.NOT_APPLICABLE, str(error)) from error
    spec = KernelRegistry.get().get_by_name(kernel.name)
    if spec is None:
        raise BenchmarkCaseError(
            BenchmarkStatus.REGISTRATION_MISSING,
            f"Selected registration {kernel.name!r} is not available",
        )

    # A delta is folded into the residual in place; restore it between calls.
    residual_snapshot = layer_residual.clone() if has_delta else None

    def reset() -> None:
        if residual_snapshot is not None:
            layer_residual.copy_(residual_snapshot)

    def invoke() -> object:
        return residual_ops.attn_res_fwd(
            layer_residual,
            blocks,
            res_weight,
            rms_weight,
            eps,
            out_norm_weight,
            eps,
            delta=delta,
            num_valid_blocks=num_valid_blocks,
            block_write_idx=block_write_idx,
        )

    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(invoke=invoke, reset=reset),
        parameters={
            "model_profile": model_profile,
            "tokens": tokens,
            "hidden_size": hidden_size,
            "block_slots": block_slots,
            "num_valid_blocks": num_valid_blocks,
            "block_write": block_write,
            "has_delta": has_delta,
            "eps": eps,
            "dtype": "bfloat16",
            "block_storage_rows": blocks.shape[0],
        },
        validation=None,
    )


def _mhc_common(request: BenchmarkRequest, mode: str) -> tuple[str, int, int, int]:
    """Validate the shared mHC request fields; returns profile, T, HC and H."""
    if request.registration is not None or request.solution is not None:
        raise _invalid(f"{mode} cases use normal kernel selection")
    parameters = request.parameters
    if parameters.get("validation") is not None and mode not in {
        "mhc_pre",
        "mhc_post",
        "mhc_seam",
    }:
        raise _invalid("mHC benchmark correctness validation is not implemented")
    model_profile = parameters["model_profile"]
    profiles = _IMPLEMENTED_MHC_MODEL_PROFILES
    if mode == "mhc_pre":
        profiles = _IMPLEMENTED_GLM_MHC_MODEL_PROFILES
    elif mode == "mhc_post":
        profiles = profiles | _IMPLEMENTED_GLM_MHC_MODEL_PROFILES
    if model_profile not in profiles:
        raise _invalid(
            f"Implemented mHC model_profile values: " f"{', '.join(sorted(profiles))}"
        )
    if parameters["dtype"] != "bfloat16":
        raise _invalid("mHC dtype must be bfloat16")
    return (
        model_profile,
        _positive(parameters, "tokens"),
        _positive(parameters, "hc_mult"),
        _positive(parameters, "hidden_size"),
    )


def _registered_spec(name: str):
    spec = KernelRegistry.get().get_by_name(name)
    if spec is None:
        raise BenchmarkCaseError(
            BenchmarkStatus.REGISTRATION_MISSING,
            f"Selected registration {name!r} is not available",
        )
    return spec


def _mhc_validation_config(value: object) -> dict[str, float | int] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise _invalid("mHC validation must be an object")
    unknown = sorted(set(value) - {"runs", "atol", "rtol"})
    if unknown:
        raise _invalid(f"Unknown mHC validation parameters: {', '.join(unknown)}")
    config = {"runs": value.get("runs", 1)}
    config["runs"] = _positive(config, "runs")
    # Match the existing complete-mHC numerical tests. Persistent inputs use
    # exact comparison separately, so these tolerances cannot hide mutation.
    for name in ("atol", "rtol"):
        tolerance = value.get(name, 2e-2)
        if (
            not isinstance(tolerance, (int, float))
            or isinstance(tolerance, bool)
            or not math.isfinite(tolerance)
            or tolerance < 0
        ):
            raise _invalid(f"mHC validation {name} must be finite and nonnegative")
        config[name] = float(tolerance)
    return config


def _prepare_mhc_validation(
    config: dict[str, float | int] | None,
    seed: int,
    generate_inputs: Callable[[int], tuple[torch.Tensor, ...]],
    invoke: Callable[[tuple[torch.Tensor, ...]], tuple[torch.Tensor, ...]],
    reference: Callable[[tuple[torch.Tensor, ...]], tuple[torch.Tensor, ...]],
    *,
    output_count: int,
    input_count: int,
) -> PreparedValidation | None:
    if config is None:
        return None

    def prepare_run(run_index: int) -> ValidationInvocation:
        inputs = generate_inputs(seed + run_index)
        snapshots = tuple(tensor.clone() for tensor in inputs)
        return ValidationInvocation(
            candidate=lambda: (*invoke(inputs), *inputs),
            reference=lambda: (*reference(snapshots), *snapshots),
        )

    return PreparedValidation(
        output_specs=(
            *(
                OutputValidationSpec(
                    "close", {"atol": config["atol"], "rtol": config["rtol"]}
                )
                for _ in range(output_count)
            ),
            *(
                OutputValidationSpec("close", {"atol": 0.0, "rtol": 0.0})
                for _ in range(input_count)
            ),
        ),
        runs=config["runs"],
        prepare_run=prepare_run,
    )


def prepare_mhc_pre(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare GLM's complete pre-operation, including its prenorm projection.

    The public operation computes all mixing coefficients and collapses the
    four residual streams. GLM applies output RMSNorm separately, so
    ``fused_norm`` must explicitly be false. Correctness calls and snapshots
    run outside the timed invocation.
    """

    model_profile, tokens, hc_mult, hidden_size = _mhc_common(request, "mhc_pre")
    parameters = request.parameters
    if hc_mult != 4 or hidden_size != 4096:
        raise _invalid("GLM mhc_pre requires hc_mult 4 and hidden_size 4096")
    fused_norm = _flag(parameters, "fused_norm")
    if fused_norm:
        raise _invalid("GLM mhc_pre requires separate output normalization")
    sinkhorn_iters = _positive(parameters, "sinkhorn_iters")
    epsilons = {}
    for name in ("rms_eps", "hc_eps"):
        value = parameters[name]
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise _invalid(f"mHC {name} must be finite and positive")
        epsilons[name] = float(value)
    rms_eps, hc_eps = epsilons["rms_eps"], epsilons["hc_eps"]
    validation_config = _mhc_validation_config(parameters.get("validation"))

    from tokenspeed_kernel.numerics.torch.residual import torch_mhc_pre
    from tokenspeed_kernel.ops import residual as residual_ops

    load_builtin_kernels()
    try:
        kernel = select_kernel(
            "residual",
            "mhc_pre",
            format_signature(
                residual=dense_tensor_format(torch.bfloat16),
                fn=dense_tensor_format(torch.float32),
                hc_scale=dense_tensor_format(torch.float32),
                hc_base=dense_tensor_format(torch.float32),
            ),
            platform=platform,
            traits={
                "num_tokens": tokens,
                "buffer_offsets_fit_int32": tokens * hc_mult * hidden_size < 2**31,
                "hc_mult": hc_mult,
                "hidden_size": hidden_size,
                "sinkhorn_iters": sinkhorn_iters,
            },
            override=None,
            solution=None,
        )
    except NoKernelFoundError as error:
        raise BenchmarkCaseError(BenchmarkStatus.NOT_APPLICABLE, str(error)) from error

    def generate_inputs(seed: int) -> tuple[torch.Tensor, ...]:
        (residual,) = _random_tensors(seed, (tokens, hc_mult, hidden_size))
        generator = torch.Generator(device="cuda").manual_seed(seed + 1)
        mix_width = 2 * hc_mult + hc_mult * hc_mult
        projection = torch.randn(
            (mix_width, hc_mult * hidden_size),
            device="cuda",
            dtype=torch.float32,
            generator=generator,
        ).mul_(0.01)
        scale = torch.tensor([0.7, 1.1, 0.5], device="cuda", dtype=torch.float32)
        bias = torch.randn(
            mix_width, device="cuda", dtype=torch.float32, generator=generator
        ).mul_(0.01)
        return residual, projection, scale, bias

    def invoke_inputs(inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        return residual_ops.mhc_pre(
            *inputs,
            rms_eps,
            hc_eps,
            sinkhorn_iters,
            override=None,
            solution=None,
            norm_weight=None,
            norm_eps=None,
        )

    def reference(inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        return torch_mhc_pre(*inputs, rms_eps, hc_eps, sinkhorn_iters, None, None)

    inputs = generate_inputs(request.seed)
    normalized_parameters = {
        "model_profile": model_profile,
        "tokens": tokens,
        "hidden_size": hidden_size,
        "hc_mult": hc_mult,
        "sinkhorn_iters": sinkhorn_iters,
        "rms_eps": rms_eps,
        "hc_eps": hc_eps,
        "dtype": "bfloat16",
        "fused_norm": fused_norm,
    }
    if validation_config is not None:
        normalized_parameters["validation"] = validation_config
    return PreparedBenchmark(
        registration=_registered_spec(kernel.name),
        # The operation allocates outputs and must not mutate persistent inputs.
        # No copies or reference work belong in its graph or timed interval.
        invocation=PreparedInvocation(invoke=lambda: invoke_inputs(inputs)),
        parameters=normalized_parameters,
        validation=_prepare_mhc_validation(
            validation_config,
            request.seed,
            generate_inputs,
            invoke_inputs,
            reference,
            output_count=3,
            input_count=4,
        ),
    )


def prepare_mhc_mixes(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare one mHC coefficient computation over the full residual stream.

    DeepSeek V4.1 runs this before attention and before the FFN of every layer:
    an RMS-normalized ``[T, HC*H] x [HC*H, 2*HC + HC*HC]`` projection followed
    by the sigmoid pre/post mixes and a Sinkhorn-normalized combine matrix.
    """

    model_profile, tokens, hc_mult, hidden_size = _mhc_common(request, "mhc_mixes")
    parameters = request.parameters
    if hc_mult != 4:
        raise _invalid("mhc_mixes requires hc_mult 4")
    sinkhorn_iters = _positive(parameters, "sinkhorn_iters")
    rms_eps = float(parameters["rms_eps"])
    hc_eps = float(parameters["hc_eps"])
    mix_width = 2 * hc_mult + hc_mult * hc_mult

    from tokenspeed_kernel.ops import residual as residual_ops

    load_builtin_kernels()
    try:
        kernel = select_kernel(
            "residual",
            "mhc_mixes",
            format_signature(residual=dense_tensor_format(torch.bfloat16)),
            platform=platform,
            traits=None,
            override=None,
            solution=None,
        )
    except NoKernelFoundError as error:
        raise BenchmarkCaseError(BenchmarkStatus.NOT_APPLICABLE, str(error)) from error

    (residual,) = _random_tensors(request.seed, (tokens, hc_mult, hidden_size))
    generator = torch.Generator(device="cuda").manual_seed(request.seed + 1)
    weight = torch.randn(
        (mix_width, hc_mult * hidden_size),
        device="cuda",
        dtype=torch.float32,
        generator=generator,
    ).mul_(0.01)
    scale = torch.ones(3, device="cuda", dtype=torch.float32)
    base = torch.zeros(mix_width, device="cuda", dtype=torch.float32)

    def invoke() -> object:
        return residual_ops.mhc_mixes(
            residual, weight, scale, base, rms_eps, hc_eps, sinkhorn_iters
        )

    return PreparedBenchmark(
        registration=_registered_spec(kernel.name),
        invocation=PreparedInvocation(invoke=invoke),
        parameters={
            "model_profile": model_profile,
            "tokens": tokens,
            "hc_mult": hc_mult,
            "hidden_size": hidden_size,
            "sinkhorn_iters": sinkhorn_iters,
            "rms_eps": rms_eps,
            "hc_eps": hc_eps,
            "dtype": "bfloat16",
        },
        validation=None,
    )


def prepare_mhc_apply_pre(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare one mHC collapse of the residual streams into a layer input.

    DeepSeek V4.1 collapses the streams with the previous sublayer's pre
    coefficients before attention and before the FFN of every layer, fusing
    the following RMSNorm (``fused_norm``); only the final norm uses the plain
    collapse. ``rms_eps`` is given exactly when ``fused_norm`` is set.
    """

    model_profile, tokens, hc_mult, hidden_size = _mhc_common(request, "mhc_apply_pre")
    parameters = request.parameters
    fused_norm = parameters["fused_norm"]
    if not isinstance(fused_norm, bool):
        raise _invalid("mhc_apply_pre fused_norm must be a boolean")
    rms_eps = parameters.get("rms_eps")
    if fused_norm != (rms_eps is not None):
        raise _invalid("mhc_apply_pre takes rms_eps exactly when fused_norm is set")
    if rms_eps is not None:
        rms_eps = float(rms_eps)
    from tokenspeed_kernel.ops import residual as residual_ops

    load_builtin_kernels()
    try:
        kernel = select_kernel(
            "residual",
            "mhc_apply_pre",
            format_signature(
                residual=dense_tensor_format(torch.bfloat16),
                pre=dense_tensor_format(torch.float32),
            ),
            platform=platform,
            traits={
                "buffer_offsets_fit_int32": tokens * hc_mult * hidden_size < 2**31,
                "fused_norm": fused_norm,
                "hc_mult": hc_mult,
            },
            override=None,
            solution=None,
        )
    except NoKernelFoundError as error:
        raise BenchmarkCaseError(BenchmarkStatus.NOT_APPLICABLE, str(error)) from error

    residual, norm_weight = _random_tensors(
        request.seed,
        (tokens, hc_mult, hidden_size),
        (hidden_size,),
    )
    if not fused_norm:
        norm_weight = None
    generator = torch.Generator(device="cuda").manual_seed(request.seed + 1)
    # Pre coefficients are sigmoid outputs.
    pre = torch.rand(
        (tokens, hc_mult), device="cuda", dtype=torch.float32, generator=generator
    )

    def invoke() -> object:
        return residual_ops.mhc_apply_pre(
            residual, pre, norm_weight=norm_weight, norm_eps=rms_eps
        )

    return PreparedBenchmark(
        registration=_registered_spec(kernel.name),
        invocation=PreparedInvocation(invoke=invoke),
        parameters={
            "model_profile": model_profile,
            "tokens": tokens,
            "hc_mult": hc_mult,
            "hidden_size": hidden_size,
            "fused_norm": fused_norm,
            "rms_eps": rms_eps,
            "dtype": "bfloat16",
        },
        validation=None,
    )


def prepare_mhc_post(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare one mHC post-mapping: scatter a sublayer output into the streams."""

    model_profile, tokens, hc_mult, hidden_size = _mhc_common(request, "mhc_post")
    if model_profile in _IMPLEMENTED_GLM_MHC_MODEL_PROFILES and (
        hc_mult != 4 or hidden_size != 4096
    ):
        raise _invalid("GLM mhc_post requires hc_mult 4 and hidden_size 4096")
    validation_config = _mhc_validation_config(request.parameters.get("validation"))

    from tokenspeed_kernel.numerics.torch.residual import torch_mhc_post
    from tokenspeed_kernel.ops import residual as residual_ops

    load_builtin_kernels()
    try:
        kernel = select_kernel(
            "residual",
            "mhc_post",
            format_signature(
                hidden_states=dense_tensor_format(torch.bfloat16),
                residual=dense_tensor_format(torch.bfloat16),
                post=dense_tensor_format(torch.float32),
                comb=dense_tensor_format(torch.float32),
            ),
            platform=platform,
            traits={
                "num_tokens": tokens,
                "buffer_offsets_fit_int32": tokens * hc_mult * hidden_size < 2**31,
                "hc_mult": hc_mult,
                "hidden_size": hidden_size,
            },
            override=None,
            solution=None,
        )
    except NoKernelFoundError as error:
        raise BenchmarkCaseError(BenchmarkStatus.NOT_APPLICABLE, str(error)) from error

    def generate_inputs(seed: int) -> tuple[torch.Tensor, ...]:
        hidden_states, residual = _random_tensors(
            seed,
            (tokens, hidden_size),
            (tokens, hc_mult, hidden_size),
        )
        generator = torch.Generator(device="cuda").manual_seed(seed + 1)
        post = 2.0 * torch.rand(
            (tokens, hc_mult, 1),
            device="cuda",
            dtype=torch.float32,
            generator=generator,
        )
        # Sinkhorn output is doubly stochastic; any row-normalized matrix has
        # the same cost. Preserve the existing DSV post-input distribution.
        comb = torch.rand(
            (tokens, hc_mult, hc_mult),
            device="cuda",
            dtype=torch.float32,
            generator=generator,
        )
        comb = comb / comb.sum(-1, keepdim=True)
        return hidden_states, residual, post, comb

    inputs = generate_inputs(request.seed)

    def invoke() -> object:
        return residual_ops.mhc_post(*inputs, override=None, solution=None)

    normalized_parameters = {
        "model_profile": model_profile,
        "tokens": tokens,
        "hc_mult": hc_mult,
        "hidden_size": hidden_size,
        "dtype": "bfloat16",
    }
    if validation_config is not None:
        normalized_parameters["validation"] = validation_config

    return PreparedBenchmark(
        registration=_registered_spec(kernel.name),
        invocation=PreparedInvocation(invoke=invoke),
        parameters=normalized_parameters,
        validation=_prepare_mhc_validation(
            validation_config,
            request.seed,
            generate_inputs,
            lambda values: (
                residual_ops.mhc_post(*values, override=None, solution=None),
            ),
            lambda values: (torch_mhc_post(*values),),
            output_count=1,
            input_count=4,
        ),
    )


_MHC_SEAM_CONSUMERS = ("attention", "ffn", "layer")
_MHC_SEAM_KINDS = ("unfused", "shifted")
# DeepSeek V4.1's q LoRA rank: the attention's q rows the decode pass
# normalizes and quantizes (rmsnorm_quantize_fp8_group32) between its seams.
_DSV41_Q_LORA_RANK = 1280


def mhc_seam_launches(consumer: str, repeats: int, fused_input: bool = False) -> int:
    """Kernel launches of one ``mhc_seam`` invocation on gfx950.

    A seam is ``mhc_post``, ``mhc_mixes`` (its project and reduce kernels) and
    ``mhc_apply_pre``: 4 launches; with ``fused_input`` post and apply-pre are
    one launch (``try_mhc_post_apply_pre``): 3. ``layer`` is a decode layer's
    small kernels in served order: the attention seam, the q RMSNorm + FP8
    quantize, the FFN seam and a BF16 add, 10 launches (8 with
    ``fused_input``).
    """
    if consumer not in _MHC_SEAM_CONSUMERS:
        raise ValueError(f"consumer must be one of {', '.join(_MHC_SEAM_CONSUMERS)}")
    seam = 3 if fused_input else 4
    return repeats * (2 * seam + 2 if consumer == "layer" else seam)


def mhc_seam_min_bytes(
    tokens: int, hc_mult: int, hidden_size: int, quantize: bool
) -> dict[str, int]:
    """HBM bytes of one seam, fused (inputs read and outputs written once) and
    as the 4-kernel sequence moves them.

    Fused: read the streams and the sublayer output, write the new streams and
    the BF16 layer input (+ E4M3 codes and one UE8M0 byte per 32 columns).
    Unfused: ``mhc_post`` reads streams + output and writes the new streams,
    ``mhc_mixes`` reads them again, ``mhc_apply_pre`` reads them again and
    writes the layer input (+ codes and scales). Weights ([24, 4H] FP32) and
    the coefficients (FP32 [T, 24]) are added to both.
    """
    streams = tokens * hc_mult * hidden_size * 2
    row = tokens * hidden_size * 2
    quant = tokens * hidden_size + tokens * hidden_size // 32 if quantize else 0
    weight = (2 * hc_mult + hc_mult * hc_mult) * hc_mult * hidden_size * 4
    coeff = tokens * (2 * hc_mult + hc_mult * hc_mult) * 4 * 2
    fused = streams + row + streams + row + quant + weight + coeff
    unfused = (
        (streams + row + streams) + streams + (streams + row + quant) + weight + coeff
    )
    return {"fused_bytes": fused, "unfused_bytes": unfused}


def _mhc_seam_inputs(
    seed: int, tokens: int, hc_mult: int, hidden_size: int
) -> tuple[torch.Tensor, ...]:
    mix_width = 2 * hc_mult + hc_mult * hc_mult
    hidden_states, residual, norm_weight, qr = _random_tensors(
        seed,
        (tokens, hidden_size),
        (tokens, hc_mult, hidden_size),
        (hidden_size,),
        (tokens, _DSV41_Q_LORA_RANK + 512),
    )
    generator = torch.Generator(device="cuda").manual_seed(seed + 1)
    post = 2.0 * torch.rand(
        (tokens, hc_mult, 1),
        device="cuda",
        dtype=torch.float32,
        generator=generator,
    )
    comb = torch.rand(
        (tokens, hc_mult, hc_mult),
        device="cuda",
        dtype=torch.float32,
        generator=generator,
    )
    comb = comb / comb.sum(-1, keepdim=True)
    carried_pre = torch.rand(
        (tokens, hc_mult), device="cuda", dtype=torch.float32, generator=generator
    )
    weight = torch.randn(
        (mix_width, hc_mult * hidden_size),
        device="cuda",
        dtype=torch.float32,
        generator=generator,
    ).mul_(0.01)
    scale = torch.tensor([0.7, 1.1, 0.5], device="cuda", dtype=torch.float32)
    base = torch.randn(
        mix_width, device="cuda", dtype=torch.float32, generator=generator
    ).mul_(0.01)
    return (
        hidden_states,
        residual,
        post,
        comb,
        carried_pre,
        weight,
        scale,
        base,
        norm_weight,
        qr,
    )


def _mhc_seam_reference(
    values, rms_eps, hc_eps, sinkhorn_iters
) -> tuple[torch.Tensor, ...]:
    from tokenspeed_kernel.numerics.torch.residual import (
        torch_mhc_apply_pre,
        torch_mhc_mixes,
        torch_mhc_post,
    )

    (
        hidden_states,
        residual,
        post,
        comb,
        carried_pre,
        weight,
        scale,
        base,
        norm_weight,
    ) = values[:9]
    new_residual = torch_mhc_post(hidden_states, residual, post, comb)
    pre, next_post, next_comb = torch_mhc_mixes(
        new_residual, weight, scale, base, rms_eps, hc_eps, sinkhorn_iters
    )
    x = torch_mhc_apply_pre(
        new_residual, carried_pre, norm_weight=norm_weight, norm_eps=rms_eps
    )
    return new_residual, pre, next_post, next_comb, x


def prepare_mhc_seam(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare DeepSeek V4.1's mHC seam as TokenSpeed's decode pass runs it.

    One seam at a sublayer boundary: ``mhc_post`` (the previous sublayer's
    output into the four streams), ``mhc_mixes`` of the new streams (this
    sublayer's pre/post/comb, project + reduce kernels), then
    ``mhc_apply_pre`` with the carried pre and the fused RMSNorm: for the
    ``attention`` consumer also the group-32 E4M3 codes and UE8M0 scales
    (``mhc_apply_pre_quantize_fp8``), for ``ffn`` the BF16 input only. The
    ``layer`` consumer times a decode layer's small kernels in served order
    (attention seam, q RMSNorm + FP8 quantize of ``[T, 1280]``, FFN seam,
    BF16 add of ``[T, H]``); ``repeats`` chains that many seams (or layers),
    each consuming the last one's streams and output, so one invocation holds
    ``mhc_seam_launches`` launches (a decode pass's launch count). The
    optional boolean ``fused_input`` (default false) runs post and apply-pre
    as one launch (``try_mhc_post_apply_pre``,
    ``TOKENSPEED_DSV41_MHC_POST_APPLY_PRE``) before the mixes. ``seam``
    (default ``"unfused"``, the launches above) set to ``"shifted"`` runs
    main's shifted join instead (``try_mhc_shifted_post_pre_norm``, with the
    attention consumer ``..._quantize_fp8``): post, the input RMSNorm with
    the carried pre, the codes for the attention, and the next pre/post/comb
    in one pass, on the mixer weight ``prepare_mhc_shifted_weight`` prepares
    where the device has one, as main's DEP8 seams run at the decode rows
    above 16 (attention) or 336 (FFN) and the Mix rows outside 1,537-4,095; a
    shape the join does not serve is not applicable. Validation (one seam)
    checks every output against the torch references.
    """

    model_profile, tokens, hc_mult, hidden_size = _mhc_common(request, "mhc_seam")
    parameters = request.parameters
    if hc_mult != 4:
        raise _invalid("mhc_seam requires hc_mult 4")
    consumer = parameters["consumer"]
    if consumer not in _MHC_SEAM_CONSUMERS:
        raise _invalid(
            f"mhc_seam consumer must be one of {', '.join(_MHC_SEAM_CONSUMERS)}"
        )
    repeats = _positive(parameters, "repeats")
    sinkhorn_iters = _positive(parameters, "sinkhorn_iters")
    epsilons = {}
    for name in ("rms_eps", "hc_eps"):
        value = parameters[name]
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise _invalid(f"mHC {name} must be finite and positive")
        epsilons[name] = float(value)
    rms_eps, hc_eps = epsilons["rms_eps"], epsilons["hc_eps"]
    fused_input = (
        _flag(parameters, "fused_input") if "fused_input" in parameters else False
    )
    seam_kind = parameters.get("seam", "unfused")
    if seam_kind not in _MHC_SEAM_KINDS or (seam_kind != "unfused" and fused_input):
        raise _invalid(
            f"mhc_seam seam must be one of {', '.join(_MHC_SEAM_KINDS)}, "
            "'shifted' without fused_input"
        )
    if seam_kind == "shifted" and consumer == "layer":
        raise _invalid("mhc_seam seam 'shifted' times one attention or ffn seam")
    validation_config = _mhc_validation_config(parameters.get("validation"))
    if validation_config is not None and (consumer == "layer" or repeats != 1):
        raise _invalid("mhc_seam validates one attention or ffn seam (repeats 1)")

    from tokenspeed_kernel.numerics.torch.quantization import dequantize_fp8_groups
    from tokenspeed_kernel.ops import residual as residual_ops
    from tokenspeed_kernel.ops.quantization import rmsnorm_quantize_fp8_group32

    load_builtin_kernels()
    int32_ok = tokens * hc_mult * hidden_size < 2**31
    try:
        names = [
            select_kernel(
                "residual",
                "mhc_post",
                format_signature(
                    hidden_states=dense_tensor_format(torch.bfloat16),
                    residual=dense_tensor_format(torch.bfloat16),
                    post=dense_tensor_format(torch.float32),
                    comb=dense_tensor_format(torch.float32),
                ),
                platform=platform,
                traits={
                    "num_tokens": tokens,
                    "buffer_offsets_fit_int32": int32_ok,
                    "hc_mult": hc_mult,
                    "hidden_size": hidden_size,
                },
                override=None,
                solution=None,
            ).name,
            select_kernel(
                "residual",
                "mhc_mixes",
                format_signature(residual=dense_tensor_format(torch.bfloat16)),
                platform=platform,
                traits={
                    "buffer_offsets_fit_int32": int32_ok,
                    "hidden_size": hidden_size,
                },
                override=None,
                solution=None,
            ).name,
        ]
        pre_signature = format_signature(
            residual=dense_tensor_format(torch.bfloat16),
            pre=dense_tensor_format(torch.float32),
        )
        if consumer in ("attention", "layer"):
            names.append(
                select_kernel(
                    "residual",
                    "mhc_apply_pre_fp8_group32",
                    pre_signature,
                    platform=platform,
                    traits={"buffer_offsets_fit_int32": int32_ok, "hc_mult": hc_mult},
                    override=None,
                    solution=None,
                ).name
            )
        if consumer in ("ffn", "layer"):
            names.append(
                select_kernel(
                    "residual",
                    "mhc_apply_pre",
                    pre_signature,
                    platform=platform,
                    traits={
                        "buffer_offsets_fit_int32": int32_ok,
                        "fused_norm": True,
                        "hc_mult": hc_mult,
                    },
                    override=None,
                    solution=None,
                ).name
            )
        if fused_input:
            # Post and apply-pre are one launch: keep the mixes' name only.
            names = names[1:2]
            for quantize in {"attention": (True,), "ffn": (False,)}.get(
                consumer, (True, False)
            ):
                names.append(
                    select_kernel(
                        "residual",
                        "mhc_post_apply_pre",
                        format_signature(
                            hidden_states=dense_tensor_format(torch.bfloat16),
                            residual=dense_tensor_format(torch.bfloat16),
                            post=dense_tensor_format(torch.float32),
                            comb=dense_tensor_format(torch.float32),
                            pre=dense_tensor_format(torch.float32),
                        ),
                        platform=platform,
                        traits={
                            "num_tokens": tokens,
                            "buffer_offsets_fit_int32": int32_ok,
                            "hc_mult": hc_mult,
                            "hidden_size": hidden_size,
                            "quantize": quantize,
                        },
                        override=None,
                        solution=None,
                    ).name
                )
        if seam_kind == "shifted":
            # main's join reads the mixer's prepared BF16 terms where the
            # device prepares them (gfx950), else the FP32 mixer.
            names = [
                select_kernel(
                    "residual",
                    "mhc_shifted_weight",
                    format_signature(weight=dense_tensor_format(torch.float32)),
                    platform=platform,
                    traits=None,
                    override=None,
                    solution=None,
                ).name
            ]
            names.append(
                select_kernel(
                    "residual",
                    "mhc_shifted_post_pre_norm"
                    + ("_quantize_fp8" if consumer == "attention" else ""),
                    format_signature(
                        residual=dense_tensor_format(torch.bfloat16),
                        weight=dense_tensor_format(torch.bfloat16),
                    ),
                    platform=platform,
                    traits={"buffer_offsets_fit_int32": int32_ok, "hc_mult": hc_mult},
                    override=None,
                    solution=None,
                ).name
            )
    except NoKernelFoundError as error:
        raise BenchmarkCaseError(BenchmarkStatus.NOT_APPLICABLE, str(error)) from error

    def generate_inputs(seed: int) -> tuple[torch.Tensor, ...]:
        return _mhc_seam_inputs(seed, tokens, hc_mult, hidden_size)

    def seam(values, quantize: bool) -> tuple[torch.Tensor, ...]:
        (
            hidden_states,
            residual,
            post,
            comb,
            carried_pre,
            weight,
            scale,
            base,
            norm_weight,
        ) = values[:9]
        if seam_kind == "shifted":
            join = (
                residual_ops.try_mhc_shifted_post_pre_norm_quantize_fp8
                if quantize
                else residual_ops.try_mhc_shifted_post_pre_norm
            )
            prepared = shifted_weight.get(weight.data_ptr())
            if prepared is None:
                prepared = residual_ops.prepare_mhc_shifted_weight(weight)
                prepared = weight if prepared is None else prepared
                shifted_weight[weight.data_ptr()] = prepared
            joined = join(
                hidden_states,
                residual,
                carried_pre,
                post.reshape(tokens, hc_mult),
                comb,
                prepared,
                scale,
                base,
                rms_eps,
                hc_eps,
                sinkhorn_iters,
                norm_weight,
                rms_eps,
            )
            if joined is None:
                raise BenchmarkCaseError(
                    BenchmarkStatus.NOT_APPLICABLE,
                    f"main's shifted mHC join does not serve {tokens} rows here",
                )
            new_residual, x, pre, next_post, next_comb, *codes = joined
            return (new_residual, pre, next_post, next_comb, x, *codes[:2])
        if fused_input:
            new_residual, *joined = residual_ops.try_mhc_post_apply_pre(
                hidden_states,
                residual,
                post,
                comb,
                carried_pre,
                norm_weight,
                rms_eps,
                quantize=quantize,
            )
            pre, next_post, next_comb = residual_ops.mhc_mixes(
                new_residual, weight, scale, base, rms_eps, hc_eps, sinkhorn_iters
            )
            return (new_residual, pre, next_post, next_comb, *joined)
        new_residual = residual_ops.mhc_post(
            hidden_states, residual, post, comb, override=None, solution=None
        )
        pre, next_post, next_comb = residual_ops.mhc_mixes(
            new_residual, weight, scale, base, rms_eps, hc_eps, sinkhorn_iters
        )
        if quantize:
            x, codes, scales = residual_ops.mhc_apply_pre_quantize_fp8(
                new_residual, carried_pre, norm_weight, rms_eps
            )
            return new_residual, pre, next_post, next_comb, x, codes, scales
        x = residual_ops.mhc_apply_pre(
            new_residual, carried_pre, norm_weight=norm_weight, norm_eps=rms_eps
        )
        return new_residual, pre, next_post, next_comb, x

    def invoke_inputs(values) -> object:
        values = list(values)
        out = None
        for _ in range(repeats):
            if consumer == "layer":
                parts = (("attention", True), ("ffn", False))
            else:
                parts = ((consumer, consumer == "attention"),)
            for part, quantize in parts:
                out = seam(values, quantize)
                # The next seam reads these streams, its coefficients and output.
                values[1], values[4] = out[0], out[1]
                values[2], values[3] = out[2].unsqueeze(-1), out[3]
                values[0] = out[4]
                if consumer == "layer" and part == "attention":
                    qr = values[9]
                    rmsnorm_quantize_fp8_group32(
                        qr[:, :_DSV41_Q_LORA_RANK],
                        norm_weight_q,
                        rms_eps,
                        scale_layout="canonical",
                        return_normalized=False,
                        override=None,
                        solution=None,
                    )
            if consumer == "layer":
                values[0] = values[0] + addend
        return out

    def reference(values) -> tuple[torch.Tensor, ...]:
        out = _mhc_seam_reference(values, rms_eps, hc_eps, sinkhorn_iters)
        x = out[-1]
        if consumer == "attention":
            # The E4M3 codes and scales are checked through their dequantized
            # values against the reference layer input.
            out = out + (x.float(),)
        return out

    def candidate(values) -> tuple[torch.Tensor, ...]:
        out = seam(values, consumer == "attention")
        if consumer == "attention":
            new_residual, pre, next_post, next_comb, x, codes, scales = out
            return (
                new_residual,
                pre,
                next_post.reshape(tokens, hc_mult),
                next_comb,
                x,
                dequantize_fp8_groups(codes.reshape(tokens, hidden_size), scales, 32),
            )
        new_residual, pre, next_post, next_comb, x = out
        return new_residual, pre, next_post.reshape(tokens, hc_mult), next_comb, x

    # The shifted join's prepared mixer, per mixer tensor (prepared once, as
    # the model does at load).
    shifted_weight: dict[int, torch.Tensor] = {}
    inputs = generate_inputs(request.seed)
    if seam_kind == "shifted":
        # A shape the join does not serve is found before timing.
        seam(list(inputs), consumer == "attention")
    (norm_weight_q,) = _random_tensors(request.seed + 2, (_DSV41_Q_LORA_RANK,))
    (addend,) = _random_tensors(request.seed + 3, (tokens, hidden_size))
    if consumer == "layer":
        names += ["gluon_rmsnorm_fp8_group32_ue8m0 (q)", "bf16 add"]
    composite = KernelSpec(
        name="+".join(names),
        family="residual",
        mode="mhc_seam",
        solution="gluon",
    )
    normalized_parameters = {
        "model_profile": model_profile,
        "tokens": tokens,
        "hc_mult": hc_mult,
        "hidden_size": hidden_size,
        "consumer": consumer,
        "repeats": repeats,
        "sinkhorn_iters": sinkhorn_iters,
        "rms_eps": rms_eps,
        "hc_eps": hc_eps,
        "dtype": "bfloat16",
        **({"fused_input": True} if fused_input else {}),
        **({"seam": seam_kind} if seam_kind != "unfused" else {}),
        "kernels": names,
        "launches": (
            2
            if seam_kind == "shifted"
            else mhc_seam_launches(consumer, repeats, fused_input)
        ),
        **mhc_seam_min_bytes(tokens, hc_mult, hidden_size, consumer != "ffn"),
    }
    validation = None
    if validation_config is not None:
        normalized_parameters["validation"] = validation_config
        count = 6 if consumer == "attention" else 5
        config = dict(validation_config)

        def prepare_run(run_index: int) -> ValidationInvocation:
            values = generate_inputs(request.seed + run_index)
            snapshots = tuple(t.clone() for t in values)
            return ValidationInvocation(
                candidate=lambda: candidate(values),
                reference=lambda: reference(snapshots),
            )

        specs = [
            OutputValidationSpec(
                "close", {"atol": config["atol"], "rtol": config["rtol"]}
            )
            for _ in range(count)
        ]
        if consumer == "attention":
            # E4M3 keeps 3 mantissa bits: half an ulp is 2^-4 relative.
            specs[-1] = OutputValidationSpec(
                "close", {"atol": config["atol"], "rtol": 0.0625 + config["rtol"]}
            )
        validation = PreparedValidation(
            output_specs=tuple(specs), runs=config["runs"], prepare_run=prepare_run
        )

    return PreparedBenchmark(
        registration=composite,
        invocation=PreparedInvocation(invoke=lambda: invoke_inputs(inputs)),
        parameters=normalized_parameters,
        validation=validation,
    )


def prepare_hyperconnection_mix(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare one Qwen4-style hyper-connection mix.

    The call projects the normalized ``hc_count`` residual streams down to the
    ``lowrank`` mix gate (plus ``hc_count`` inject logits when ``inject`` is
    set, as for the per-layer mixers; the final mixer has none), applies the
    gate and mixes the streams back to one ``hidden_size`` input, as
    ``GatedResidualSimple.mix`` does. Projection storage is padded once during
    preparation, matching model loading, and invocation uses its logical width.
    """

    _ = platform
    if request.registration is not None or request.solution is not None:
        raise _invalid("hyperconnection_mix cases use normal kernel selection")
    parameters = request.parameters
    if parameters.get("validation") is not None:
        raise _invalid("hyperconnection_mix correctness validation is not implemented")
    model_profile = parameters["model_profile"]
    if model_profile not in _IMPLEMENTED_HC_MIX_MODEL_PROFILES:
        raise _invalid(
            "Implemented hyperconnection_mix model_profile values: "
            f"{', '.join(sorted(_IMPLEMENTED_HC_MIX_MODEL_PROFILES))}"
        )
    if parameters["dtype"] != "bfloat16":
        raise _invalid("hyperconnection_mix dtype must be bfloat16")
    tokens = _positive(parameters, "tokens")
    hc_count = _positive(parameters, "hc_count")
    hidden_size = _positive(parameters, "hidden_size")
    lowrank = _positive(parameters, "lowrank")
    inject = _flag(parameters, "inject")
    wide = hc_count * hidden_size
    projection_rows = lowrank + (hc_count if inject else 0)

    normalized, projection_weight, up_weight = _random_tensors(
        request.seed,
        (tokens, wide),
        (projection_rows, wide),
        (wide, lowrank),
    )

    from tokenspeed_kernel.ops import residual as residual_ops

    projection_weight = residual_ops.pad_gated_residual_projection_weight(
        projection_weight, projection_rows=projection_rows
    )
    load_builtin_kernels()
    try:
        kernel, _ = residual_ops.select_gated_residual_mix_kernel(
            normalized,
            projection_weight,
            up_weight,
            hc_count,
            hidden_size,
            lowrank,
            weights_independent=True,
            override=None,
            solution=None,
        )
    except NoKernelFoundError as error:
        raise BenchmarkCaseError(BenchmarkStatus.NOT_APPLICABLE, str(error)) from error
    spec = KernelRegistry.get().get_by_name(kernel.name)
    if spec is None:
        raise BenchmarkCaseError(
            BenchmarkStatus.REGISTRATION_MISSING,
            f"Selected registration {kernel.name!r} is not available",
        )

    def invoke() -> object:
        return residual_ops.gated_residual_mix(
            normalized,
            projection_weight,
            up_weight,
            hc_count,
            hidden_size,
            lowrank,
            projection_rows=projection_rows,
            weights_independent=True,
        )

    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(invoke=invoke),
        parameters={
            "model_profile": model_profile,
            "tokens": tokens,
            "hc_count": hc_count,
            "hidden_size": hidden_size,
            "lowrank": lowrank,
            "inject": inject,
            "dtype": "bfloat16",
        },
        validation=None,
    )


def prepare_post_norm_residual_pre_norm(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare one fused decoder-layer boundary of a gated FP32 residual stream.

    The call normalizes the BF16 branch (``post_weighted`` selects an
    input-scale weight, else a weightless norm), adds it to the FP32 stream
    through the norm-preserving residual gate and, with ``pre_weighted``,
    applies the next sublayer's affine RMSNorm. ``outputs="bf16"`` runs the
    entry that returns only the BF16 next input, as Muse Spark's FFN boundary
    does on CDNA4; ``"fp32_and_bf16"`` also returns the FP32 rows its router
    reads after attention.
    """

    _ = platform
    if request.registration is not None or request.solution is not None:
        raise _invalid("post_norm_residual_pre_norm cases use normal kernel selection")
    parameters = request.parameters
    if parameters.get("validation") is not None:
        raise _invalid(
            "post_norm_residual_pre_norm correctness validation is not implemented"
        )
    model_profile = parameters["model_profile"]
    if model_profile not in _IMPLEMENTED_GATED_BOUNDARY_MODEL_PROFILES:
        raise _invalid(
            "Implemented post_norm_residual_pre_norm model_profile values: "
            f"{', '.join(sorted(_IMPLEMENTED_GATED_BOUNDARY_MODEL_PROFILES))}"
        )
    if parameters["dtype"] != "bfloat16":
        raise _invalid("post_norm_residual_pre_norm branch dtype must be bfloat16")
    tokens = _positive(parameters, "tokens")
    hidden_size = _positive(parameters, "hidden_size")
    post_weighted = _flag(parameters, "post_weighted")
    pre_weighted = _flag(parameters, "pre_weighted")
    outputs = parameters["outputs"]
    if outputs not in _GATED_BOUNDARY_OUTPUTS:
        raise _invalid(
            "post_norm_residual_pre_norm outputs must be one of: "
            f"{', '.join(sorted(_GATED_BOUNDARY_OUTPUTS))}"
        )
    scalars = {}
    for name in ("post_eps", "pre_eps", "gate_eps", "gate_temperature"):
        value = parameters[name]
        if not isinstance(value, float) or not math.isfinite(value) or value <= 0.0:
            raise _invalid(f"post_norm_residual_pre_norm {name} must be positive")
        scalars[name] = value
    weight_offset = parameters["weight_offset"]
    if not isinstance(weight_offset, float):
        raise _invalid("post_norm_residual_pre_norm weight_offset must be a float")

    branch, post_weight, pre_weight, gate = _random_tensors(
        request.seed,
        (tokens, hidden_size),
        (hidden_size,),
        (hidden_size,),
        (hidden_size,),
    )
    stream = branch.float().mul_(4.0)
    post_weight = post_weight.mul_(0.1) if post_weighted else None
    pre_weight = pre_weight.mul_(0.1) if pre_weighted else None

    from tokenspeed_kernel.ops import residual as residual_ops

    # Mirror the operation's selection traits for these operands.
    from tokenspeed_kernel.ops.residual._cute_dsl.gated_boundary import (
        cluster_boundary_supported,
    )

    load_builtin_kernels()
    alpha, beta = residual_ops.residual_gate_coefficients(
        gate, scalars["gate_temperature"], scalars["gate_eps"]
    )
    try:
        kernel = select_kernel(
            "residual",
            "post_norm_residual_pre_norm",
            format_signature(
                stream=dense_tensor_format(stream.dtype),
                branch=dense_tensor_format(branch.dtype),
            ),
            platform=platform,
            traits={
                "cluster_supported": cluster_boundary_supported(
                    stream, branch, post_weight, alpha, beta, pre_weight, None, 1
                )
            },
        )
    except NoKernelFoundError as error:
        raise BenchmarkCaseError(BenchmarkStatus.NOT_APPLICABLE, str(error)) from error
    entry = (
        residual_ops.post_norm_residual_pre_norm_bf16
        if outputs == "bf16"
        else residual_ops.post_norm_residual_pre_norm
    )

    def invoke() -> object:
        return entry(
            stream,
            branch,
            post_weight,
            scalars["post_eps"],
            weight_offset,
            alpha,
            beta,
            pre_weight,
            scalars["pre_eps"],
            weight_offset,
            False,
            None,
            1,
        )

    return PreparedBenchmark(
        registration=_registered_spec(kernel.name),
        invocation=PreparedInvocation(invoke=invoke),
        parameters={
            "model_profile": model_profile,
            "tokens": tokens,
            "hidden_size": hidden_size,
            "post_weighted": post_weighted,
            "pre_weighted": pre_weighted,
            "outputs": outputs,
            **scalars,
            "weight_offset": weight_offset,
            "dtype": "bfloat16",
            "stream_dtype": "float32",
        },
        validation=None,
    )
