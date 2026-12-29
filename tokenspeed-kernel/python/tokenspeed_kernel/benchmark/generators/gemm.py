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
import dataclasses
import functools
import math
from collections.abc import Callable, Iterator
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
from tokenspeed_kernel.numerics.inputs import get_input_generator
from tokenspeed_kernel.numerics.tolerance import get_family_tolerance
from tokenspeed_kernel.platform import PlatformInfo
from tokenspeed_kernel.registry import KernelRegistry, KernelSpec, load_builtin_kernels
from tokenspeed_kernel.selection import (
    NoKernelFoundError,
    SelectedKernel,
    ref_compatible_with_spec,
    select_kernel,
    spec_matches_shape_traits,
    spec_matches_traits,
)
from tokenspeed_kernel.signature import (
    FormatSignature,
    ScaleFormat,
    dense_format_signature,
    dense_tensor_format,
    format_signature,
    tensor_format,
)

# isort: split
import tokenspeed_kernel.numerics.gemm  # noqa: F401


def _final_build_only(parameter: str, owner: str) -> BenchmarkCaseError:
    """A case parameter whose kernel-side support (``owner``) this tree does
    not have: the final build's kernels carry it, ``main``'s do not."""
    return BenchmarkCaseError(
        BenchmarkStatus.NOT_APPLICABLE,
        f"{parameter} needs {owner}, which this tree does not have",
    )


def _dsv41_preshuffle_mode(gemm_ops) -> str:
    """``dsv41_mxfp8_preshuffle_mode()`` where the tree has it (the final
    build), else ``"none"``: a tree without it loads no preshuffled weight."""
    mode = getattr(gemm_ops, "dsv41_mxfp8_preshuffle_mode", None)
    return "none" if mode is None else mode()


__all__ = [
    "prepare_mv",
    "prepare_dense_bmm",
    "prepare_dense_mm",
    "prepare_dsv4_linear_fp32",
    "prepare_dsv41_decode_chain",
    "prepare_dsv41_prompt_chain",
    "prepare_fp8_mm",
    "prepare_grouped_bf16_projection",
    "prepare_grouped_fp8_projection",
    "prepare_grouped_mxfp8_projection_fp8",
    "prepare_linear_attnres_partials",
    "prepare_mm",
    "prepare_mxfp4_linear",
    "prepare_mxfp8_mm",
    "prepare_prepared_fp32_router_gemv",
]


_DTYPE_NAMES = {
    "bfloat16": torch.bfloat16,
}

_DEFAULT_VALIDATION_RUNS = 5
_MXFP8_DTYPE = torch.float8_e4m3fn
_MXFP8_BLOCK_SIZE = (1, 32)
_MXFP8_SCALE = ScaleFormat(
    storage_dtype=torch.uint8,
    granularity="block",
    block_shape=_MXFP8_BLOCK_SIZE,
)
_MXFP8_SIGNATURE = format_signature(
    a=tensor_format("mxfp8", _MXFP8_DTYPE, scale=_MXFP8_SCALE),
    b=tensor_format("mxfp8", _MXFP8_DTYPE, scale=_MXFP8_SCALE),
)
_FP32_BLOCK_SCALE = ScaleFormat(
    storage_dtype=torch.float32,
    granularity="block",
    block_shape=(128, 128),
)
_FP32_BLOCK_SIGNATURE = format_signature(
    a=tensor_format("mxfp8", _MXFP8_DTYPE, scale=_FP32_BLOCK_SCALE),
    b=tensor_format("mxfp8", _MXFP8_DTYPE, scale=_FP32_BLOCK_SCALE),
)
# E4M3 activations with one FP32 scale per row and weights with one per output
# channel, as the dense FP8 projections (--dense-fp8-small-m) store them.
_FP8_CHANNEL_SCALE = ScaleFormat(storage_dtype=torch.float32, granularity="channel")
_FP8_CHANNEL_SIGNATURE = format_signature(
    a=tensor_format("scaled-fp8", torch.float8_e4m3fn, scale=_FP8_CHANNEL_SCALE),
    b=tensor_format("scaled-fp8", torch.float8_e4m3fn, scale=_FP8_CHANNEL_SCALE),
)


def _positive_int(value: object, name: str) -> int:
    if not isinstance(value, int) or value <= 0:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            f"GEMM parameter {name!r} must be a positive integer",
        )
    return value


def _parse_dtype(value: object) -> torch.dtype:
    dtype = _DTYPE_NAMES.get(value) if isinstance(value, str) else None
    if dtype is None:
        supported = ", ".join(sorted(_DTYPE_NAMES))
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            f"GEMM currently supports dtype names: {supported}",
        )
    return dtype


def _tolerance(value: object, name: str) -> float:
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            f"GEMM validation parameter {name!r} must be finite and nonnegative",
        )
    return float(value)


def _parse_validation(
    value: object,
    *,
    dtype: torch.dtype,
    K: int,
) -> dict[str, float | int] | None:
    if value is None:
        return None
    unknown = sorted(set(value) - {"runs", "atol", "rtol"})
    if unknown:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            f"Unknown GEMM validation parameters: {', '.join(unknown)}",
        )

    tolerance = get_family_tolerance("gemm")(dtype, K=K)
    return {
        "runs": _positive_int(value.get("runs", _DEFAULT_VALIDATION_RUNS), "runs"),
        "atol": _tolerance(value.get("atol", tolerance.atol), "atol"),
        "rtol": _tolerance(value.get("rtol", tolerance.rtol), "rtol"),
    }


def _bmm_traits(
    batch: int,
    M: int,
    N: int,
    K: int,
    out_dtype: torch.dtype,
) -> dict[str, object]:
    return {
        "batch": batch,
        "m": M,
        "n": N,
        "k": K,
        "a_inner_stride_one": True,
        "b_n_stride_one": True,
        "out_dtype": out_dtype,
        "out_inner_stride_one": True,
    }


def _validate_exact_registration(
    request: BenchmarkRequest,
    platform: PlatformInfo,
    signature: FormatSignature,
    traits: dict[str, object],
    shape: dict[str, int],
) -> tuple[KernelSpec, SelectedKernel]:
    assert request.registration is not None
    registry = KernelRegistry.get()
    spec = registry.get_by_name(request.registration)
    if spec is None:
        raise BenchmarkCaseError(
            BenchmarkStatus.REGISTRATION_MISSING,
            f"Required registration {request.registration!r} is not available",
        )
    if (spec.family, spec.mode) != (request.family, request.mode):
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            f"Registration {spec.name!r} belongs to {spec.family}.{spec.mode}, "
            f"not {request.family}.{request.mode}",
        )
    if not spec.capability.satisfied_by(platform):
        raise BenchmarkCaseError(
            BenchmarkStatus.NOT_APPLICABLE,
            f"Registration {spec.name!r} does not support {platform.device_name}",
        )
    if not spec.supports_format_signature(signature):
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            f"Registration {spec.name!r} does not support dense BF16 inputs",
        )
    if not spec_matches_traits(spec, traits) or not spec_matches_shape_traits(
        spec, traits
    ):
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            f"Registration {spec.name!r} does not support parameters {shape}",
        )
    impl = registry.get_impl(spec.name)
    if impl is None:
        raise BenchmarkCaseError(
            BenchmarkStatus.REGISTRATION_MISSING,
            f"Registration {spec.name!r} has no callable implementation",
        )
    return spec, SelectedKernel(spec.name, impl)


def _select_registration(
    request: BenchmarkRequest,
    platform: PlatformInfo,
    signature: FormatSignature,
    traits: dict[str, object],
    shape: dict[str, int],
) -> tuple[KernelSpec, SelectedKernel]:
    if request.registration is not None:
        return _validate_exact_registration(request, platform, signature, traits, shape)

    try:
        selected = select_kernel(
            request.family,
            request.mode,
            signature,
            platform=platform,
            traits=traits,
            solution=request.solution,
        )
    except NoKernelFoundError as exc:
        raise BenchmarkCaseError(BenchmarkStatus.NOT_APPLICABLE, str(exc)) from exc

    registry = KernelRegistry.get()
    spec = registry.get_by_name(selected.name)
    if spec is None:
        raise BenchmarkCaseError(
            BenchmarkStatus.REGISTRATION_MISSING,
            f"Selected registration {selected.name!r} is not available",
        )
    return spec, selected


def _select_reference_registration(
    spec: KernelSpec,
    signature: FormatSignature,
    traits: dict[str, object],
    platform: PlatformInfo,
) -> tuple[KernelSpec, SelectedKernel]:
    registry = KernelRegistry.get()
    references = registry.get_for_operator(
        spec.family,
        spec.mode,
        platform=platform,
        format_signature=signature,
        solution="torch",
    )
    for reference in references:
        if (
            reference.name == spec.name
            or not ref_compatible_with_spec(reference, spec)
            or not spec_matches_shape_traits(reference, traits)
        ):
            continue
        implementation = registry.get_impl(reference.name)
        if implementation is not None:
            return reference, SelectedKernel(reference.name, implementation)

    raise BenchmarkCaseError(
        BenchmarkStatus.REGISTRATION_MISSING,
        f"No compatible registered reference exists for {spec.name!r}",
    )


def _dense_mm_traits(
    M: int,
    N: int,
    K: int,
    out_dtype: torch.dtype,
) -> dict[str, object]:
    return {
        "m": M,
        "n": N,
        "k": K,
        "a_inner_stride_one": True,
        "b_inner_stride_one": True,
        "out_dtype": out_dtype,
    }


def _prepare_dense_gemm(
    request: BenchmarkRequest,
    platform: PlatformInfo,
    *,
    dtype: torch.dtype,
    shape: dict[str, int],
    traits: dict[str, object],
    input_traits: dict[str, object],
    out_shape: tuple[int, ...],
    normalized_parameters: dict[str, object],
    validation_config: dict[str, float | int] | None,
    out_dtype: torch.dtype | None = None,
) -> PreparedBenchmark:
    """Prepare a dense GEMM benchmark whose registrations write into ``out``.

    ``out`` has ``out_dtype``, by default the input ``dtype``.
    """

    signature = format_signature(
        a=dense_tensor_format(dtype),
        b=dense_tensor_format(dtype),
    )

    load_builtin_kernels()
    spec, selected = _select_registration(request, platform, signature, traits, shape)

    def generate_inputs(seed: int) -> dict[str, Any]:
        generator = get_input_generator(
            request.family,
            request.mode,
            dtype=dtype,
            traits=input_traits,
            format_signature=signature,
            device="cuda",
            seed=seed,
        )
        return generator.generate(**shape)

    def prepare_invocation(
        inputs: dict[str, Any],
        kernel: Callable[..., object],
        kernel_spec: KernelSpec,
    ) -> Callable[[], torch.Tensor]:
        out = torch.empty(
            out_shape, dtype=out_dtype or dtype, device=inputs["A"].device
        )
        call_kwargs = dict(inputs)
        call_kwargs["out"] = out

        def invoke() -> torch.Tensor:
            result = kernel(**call_kwargs)
            if result is not out:
                raise RuntimeError(
                    f"Registration {kernel_spec.name!r} did not return the "
                    "prepared output buffer"
                )
            return result

        return invoke

    performance_inputs = generate_inputs(request.seed)
    performance_invoke = prepare_invocation(performance_inputs, selected, spec)

    validation: PreparedValidation | None = None
    if validation_config is not None:
        reference_spec, reference = _select_reference_registration(
            spec,
            signature,
            traits,
            platform,
        )

        def prepare_validation_run(run_index: int) -> ValidationInvocation:
            inputs = generate_inputs(request.seed + run_index + 1)
            candidate = prepare_invocation(inputs, selected, spec)
            expected = prepare_invocation(inputs, reference, reference_spec)
            return ValidationInvocation(
                candidate=lambda: (candidate(),),
                reference=lambda: (expected(),),
            )

        validation = PreparedValidation(
            output_specs=(
                OutputValidationSpec(
                    "close",
                    {
                        "atol": validation_config["atol"],
                        "rtol": validation_config["rtol"],
                    },
                ),
            ),
            runs=validation_config["runs"],
            prepare_run=prepare_validation_run,
        )

    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(
            invoke=performance_invoke,
        ),
        parameters=normalized_parameters,
        validation=validation,
    )


def prepare_dense_bmm(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare a dense BF16 batched GEMM registration benchmark."""

    allowed = {"batch", "M", "N", "K", "dtype", "validation"}
    unknown = sorted(set(request.parameters) - allowed)
    if unknown:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            f"Unknown dense gemm.bmm parameters: {', '.join(unknown)}",
        )

    batch = _positive_int(request.parameters.get("batch"), "batch")
    M = _positive_int(request.parameters.get("M"), "M")
    N = _positive_int(request.parameters.get("N"), "N")
    K = _positive_int(request.parameters.get("K"), "K")
    dtype = _parse_dtype(request.parameters.get("dtype", "bfloat16"))
    validation_config = _parse_validation(
        request.parameters.get("validation"),
        dtype=dtype,
        K=K,
    )
    normalized_parameters = {
        "batch": batch,
        "M": M,
        "N": N,
        "K": K,
        "dtype": "bfloat16",
        "a_layout": "BMK",
        "b_layout": "BNK",
        "b_n_stride_one": True,
        "out_layout": "BMN",
    }
    if validation_config is not None:
        normalized_parameters["validation"] = validation_config

    return _prepare_dense_gemm(
        request,
        platform,
        dtype=dtype,
        shape={"batch": batch, "M": M, "N": N, "K": K},
        traits=_bmm_traits(batch, M, N, K, dtype),
        input_traits={"b_n_stride_one": frozenset({True})},
        out_shape=(batch, M, N),
        normalized_parameters=normalized_parameters,
        validation_config=validation_config,
    )


def prepare_dense_mm(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare a dense BF16 GEMM registration benchmark.

    The case computes ``A @ B.T`` from K-contiguous ``A[M, K]`` and
    ``B[N, K]`` into a caller-owned ``out[M, N]``. ``out_dtype`` (default
    ``dtype``) ``"float32"`` times the FP32-output form of BF16 inputs, as
    ``torch_mm`` runs it (``torch.mm(..., out_dtype=torch.float32)``) for the
    projections that keep FP32 results (routers, compressors, a draft head).
    """

    allowed = {"M", "N", "K", "quant", "dtype", "out_dtype", "validation"}
    unknown = sorted(set(request.parameters) - allowed)
    if unknown:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            f"Unknown dense gemm.mm parameters: {', '.join(unknown)}",
        )

    M = _positive_int(request.parameters.get("M"), "M")
    N = _positive_int(request.parameters.get("N"), "N")
    K = _positive_int(request.parameters.get("K"), "K")
    if request.parameters.get("quant") != "none":
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "Dense gemm.mm requires quant='none'",
        )
    dtype = _parse_dtype(request.parameters.get("dtype"))
    out_dtype = dtype
    if "out_dtype" in request.parameters:
        if request.parameters["out_dtype"] != "float32" or dtype != torch.bfloat16:
            raise BenchmarkCaseError(
                BenchmarkStatus.INVALID_CASE,
                "Dense gemm.mm out_dtype must be 'float32', with bfloat16 inputs",
            )
        out_dtype = torch.float32
    validation_config = _parse_validation(
        request.parameters.get("validation"),
        dtype=dtype,
        K=K,
    )
    normalized_parameters: dict[str, object] = {
        "M": M,
        "N": N,
        "K": K,
        "quant": "none",
        "dtype": "bfloat16",
        "a_layout": "MK",
        "b_layout": "NK",
        "out_layout": "MN",
    }
    input_traits: dict[str, object] = {"a_layout": "MK", "b_layout": "NK"}
    if out_dtype != dtype:
        normalized_parameters["out_dtype"] = "float32"
        input_traits["out_dtype"] = frozenset({out_dtype})
    if validation_config is not None:
        normalized_parameters["validation"] = validation_config

    return _prepare_dense_gemm(
        request,
        platform,
        dtype=dtype,
        shape={"M": M, "N": N, "K": K},
        traits=_dense_mm_traits(M, N, K, out_dtype),
        input_traits=input_traits,
        out_shape=(M, N),
        normalized_parameters=normalized_parameters,
        validation_config=validation_config,
        out_dtype=out_dtype,
    )


def _mxfp8_mm_traits(
    M: int,
    N: int,
    K: int,
    out_dtype: torch.dtype,
) -> dict[str, object]:
    return {
        "m": M,
        "n": N,
        "k": K,
        "a_inner_stride_one": True,
        "b_inner_stride_one": True,
        "block_scale_layout": "canonical",
        "out_dtype": out_dtype,
        "out_inner_stride_one": True,
    }


def _parse_decode_configs_from(
    value: object, N: int, K: int, block_size: object
) -> tuple[int, int] | None:
    """``decode_configs_from``: an ``[N0, K0]`` weight shape whose tuned
    gfx950 MXFP8 decode configs the case runs ``[N, K]`` with (a benchmark-only
    alias, see ``_mxfp8_decode_configs_alias``), or None for the served ones."""
    if value is None:
        return None
    if (
        not isinstance(value, list)
        or len(value) != 2
        or not all(isinstance(v, int) and v > 0 for v in value)
    ):
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "decode_configs_from must be [N, K], two positive integers",
        )
    if tuple(value) == (N, K):
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "decode_configs_from must name another weight shape than [N, K]",
        )
    if block_size != list(_MXFP8_BLOCK_SIZE):
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "decode_configs_from applies to block_size=[1, 32] only",
        )
    return value[0], value[1]


@contextlib.contextmanager
def _mxfp8_decode_configs_alias(
    N: int, K: int, source: tuple[int, int] | None
) -> Iterator[None]:
    """Install the gfx950 MXFP8 decode GEMM's tuned configs of ``source`` for
    ``(N, K)`` while the block runs, then restore the served table.

    Benchmark only: it answers whether an existing tuned config (for example
    the TP4 sibling of a DEP8 projection, which has a 512-row bucket) beats
    the kernel the served selection picks, without changing served code.
    Selection (the registrations' problem filters) and the launch both read
    the table, so both run inside the block.
    """
    if source is None:
        yield
        return
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import decode

    table = decode._DECODE_CONFIGS
    if source not in table:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            f"decode_configs_from {list(source)} has no tuned decode configs",
        )
    with _table_entries([(table, (N, K), table[source])]):
        yield


@contextlib.contextmanager
def _table_entries(entries) -> Iterator[None]:
    """Set ``table[key] = value`` for each ``(table, key, value)`` of
    ``entries`` while the block runs, then give each key back its served
    entry (or none, where it had none): the forced-config aliases' install
    and restore."""
    missing = object()
    saved = [(table, key, table.get(key, missing)) for table, key, _ in entries]
    for table, key, value in entries:
        table[key] = value
    try:
        yield
    finally:
        for table, key, old in saved:
            if old is missing:
                table.pop(key, None)
            else:
                table[key] = old


def _parse_int_list(value: object, name: str, length: int) -> tuple[int, ...]:
    if (
        not isinstance(value, list)
        or len(value) != length
        or not all(
            isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in value
        )
    ):
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            f"{name} must be a list of {length} positive integers",
        )
    return tuple(value)


def _parse_mxfp8_forced_config(
    parameters: dict[str, object], M: int, block_size: object
) -> tuple[str, tuple[int, ...]] | None:
    """``decode_config`` or ``large_tile_config``: a config the case forces.

    ``decode_config`` is a gfx950 MXFP8 decode-kernel tuple (BLOCK_M,
    BLOCK_N, BLOCK_K, WARPS_M, WARPS_N, NUM_BUFFERS, SPLIT_K, NUM_XCDS) run
    at the bucket covering M; ``large_tile_config`` is a UE8M0 large-tile
    ``[block_m, block_n, splits]`` run at M (each side 128 or 256, or 64 and
    128 with a 64 side: the tiles ``mm.supports_native_tile`` accepts). A sweep
    times candidates through the served selection and launch without
    changing served code; see ``_mxfp8_config_alias``.
    """
    present = [
        name
        for name in ("decode_config", "large_tile_config", "decode_configs_from")
        if parameters.get(name) is not None
    ]
    if len(present) > 1:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            f"{' and '.join(present)} are mutually exclusive",
        )
    if not present or present[0] == "decode_configs_from":
        return None
    name = present[0]
    if block_size != list(_MXFP8_BLOCK_SIZE):
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            f"{name} applies to block_size=[1, 32] only",
        )
    if name == "decode_config":
        config = _parse_int_list(parameters[name], name, 8)
        if M > 1024:
            raise BenchmarkCaseError(
                BenchmarkStatus.INVALID_CASE,
                "decode_config covers at most 1,024 rows",
            )
        return name, config
    config = _parse_int_list(parameters[name], name, 3)
    # mm.supports_native_tile's rule, checked here without the AMD package.
    sides = (64, 128, 256)
    if (
        config[0] not in sides
        or config[1] not in sides
        or (min(config[:2]) == 64 and max(config[:2]) == 256)
    ):
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "large_tile_config tiles must be 128 or 256 in each dimension, "
            "or 64 and 128 with a 64 side",
        )
    if M <= 256:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "large_tile_config needs M above 256 (the decode kernel's rows)",
        )
    return name, config


# The registration each forced config must select.
_MXFP8_FORCED_REGISTRATION = {
    "decode_config": "gluon_mm_mxfp8_decode_gfx950",
    "large_tile_config": "gluon_mm_mxfp8_gfx950",
}


@contextlib.contextmanager
def _mxfp8_config_alias(
    N: int, K: int, M: int, forced: tuple[str, tuple[int, ...]] | None
) -> Iterator[None]:
    """Install a forced gfx950 MXFP8 config for ``(N, K)`` at ``M`` while the
    block runs, then restore the served tables.

    ``decode_config`` replaces the decode kernel's config of the bucket
    covering M (so the selection takes the decode kernel there);
    ``large_tile_config`` installs a one-row UE8M0 large-tile override at M
    and removes the shape's decode configs above 256 rows (so the selection
    takes the large-tile kernel there). Benchmark only. On a tree with the
    DEP8 region table (``dep8_regions``) its decode buckets of ``(N, K)`` take
    the same change, and a large-tile override runs with the DEP8 tables
    forced (``TOKENSPEED_DSV41_MXFP8_DEP8=1``'s ``FORCED``), since its entries
    apply only where those tables run.
    """
    if forced is None:
        yield
        return
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import decode
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import mm as mxfp8_mm

    try:
        from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import dep8_regions
    except ImportError:  # a tree before the region table
        dep8_regions = None

    name, config = forced
    decode_table = decode._DECODE_CONFIGS
    native_table = getattr(mxfp8_mm, "_NATIVE_TUNED_CONFIGS", None)
    if name != "decode_config" and native_table is None:
        raise _final_build_only("large_tile_config", "mm._NATIVE_TUNED_CONFIGS")
    served = dict(decode_table.get((N, K), {}))
    if name == "decode_config":
        bucket = next(bound for bound in decode.DECODE_M_BUCKETS if M <= bound)
        entries = [(decode_table, (N, K), {**served, bucket: config})]
        # The preshuffled weight's own entries take precedence: the forced
        # config replaces its bucket there too.
        preshuffled_table = getattr(decode, "_PRESHUFFLED_DECODE_CONFIGS", None)
        if preshuffled_table is not None and (N, K) in preshuffled_table:
            entries.append(
                (
                    preshuffled_table,
                    (N, K),
                    {**preshuffled_table[(N, K)], bucket: config},
                )
            )
    else:
        entries = [
            (decode_table, (N, K), {b: c for b, c in served.items() if b <= 256}),
            (native_table, (N, K), ((M, M, mxfp8_mm._NativeLaunchConfig(*config)),)),
        ]
        # A preshuffled weight's own decode buckets would take the rows too.
        preshuffled_table = getattr(decode, "_PRESHUFFLED_DECODE_CONFIGS", None)
        if preshuffled_table is not None and (N, K) in preshuffled_table:
            entries.append(
                (
                    preshuffled_table,
                    (N, K),
                    {b: c for b, c in preshuffled_table[(N, K)].items() if b <= 256},
                )
            )
    dep8_decode = (
        None if dep8_regions is None else dep8_regions.DEP8_DECODE_CONFIGS.get((N, K))
    )
    if dep8_decode is not None:
        table = dep8_regions.DEP8_DECODE_CONFIGS
        if name == "decode_config":
            bucket = next(bound for bound in decode.DECODE_M_BUCKETS if M <= bound)
            entries.append((table, (N, K), {**dep8_decode, bucket: config}))
        else:
            entries.append(
                (table, (N, K), {b: c for b, c in dep8_decode.items() if b <= 256})
            )
    # The DEP8 decode-kernel extension (TOKENSPEED_DSV41_MXFP8_DECODE_EXT):
    # a forced decode config replaces its entries' bucket too (at 513-768
    # rows it runs on the preshuffled weight where they run); a forced large
    # tile removes them, so the selection takes the large tile there.
    for ext_name in (
        "DEP8_PRESHUFFLED_DECODE_CONFIGS",
        "DEP8_EXT_DECODE_CONFIGS",
    ):
        ext_table = getattr(dep8_regions, ext_name, None)
        if ext_table is None or (N, K) not in ext_table:
            continue
        if name == "decode_config":
            bucket = next(bound for bound in decode.DECODE_M_BUCKETS if M <= bound)
            if bucket in ext_table[(N, K)]:
                entries.append(
                    (ext_table, (N, K), {**ext_table[(N, K)], bucket: config})
                )
        else:
            entries.append(
                (
                    ext_table,
                    (N, K),
                    {b: c for b, c in ext_table[(N, K)].items() if b <= 256},
                )
            )
    forced_tables = dep8_regions is not None and name != "decode_config"
    served_forced = dep8_regions.FORCED if forced_tables else None
    if forced_tables:
        dep8_regions.FORCED = True
    try:
        with _table_entries(entries):
            yield
    finally:
        if forced_tables:
            dep8_regions.FORCED = served_forced


_MXFP8_WEIGHT_PREPARATIONS = ("canonical", "served")


def served_mxfp8_weight_operands(
    kernel_name: str, weight: torch.Tensor, weight_scales: torch.Tensor
) -> dict[str, torch.Tensor]:
    """The prepared weight operands a served dense layer hands ``mm`` for the
    kernel it selected, as keyword arguments of that registration.

    A 1x32 MXFP8 linear (``Fp8LinearMethod``) prepares, at load, the
    shuffled weight scales (``prepare_shuffled_mxfp8_weight_scales``) and the
    preshuffled decode weight (``prepare_mxfp8_decode_weight``) and passes
    them as ``mm(shuffled_B_scales=..., decode_B=...)``; ``mm`` hands the
    scales to ``gluon_mm_mxfp8_gfx950`` and the weight, as ``B_preshuffled``,
    to ``gluon_mm_mxfp8_decode_gfx950``. A preparation that returns None
    (another platform, a shape without a preshuffled config) is not passed,
    as in serving. A tree without these preparations passes nothing.
    """
    from tokenspeed_kernel.ops import gemm as gemm_ops

    operands: dict[str, torch.Tensor] = {}
    if kernel_name == "gluon_mm_mxfp8_gfx950":
        prepare = getattr(gemm_ops, "prepare_shuffled_mxfp8_weight_scales", None)
        shuffled = None if prepare is None else prepare(weight, weight_scales)
        if shuffled is not None:
            operands["shuffled_B_scales"] = shuffled
    elif kernel_name == "gluon_mm_mxfp8_decode_gfx950":
        prepare = getattr(gemm_ops, "prepare_mxfp8_decode_weight", None)
        decode_weight = None if prepare is None else prepare(weight, weight_scales)
        if decode_weight is not None:
            operands["B_preshuffled"] = decode_weight
    return operands


def prepare_mxfp8_mm(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare canonical E4M3 GEMM with E8M0 K32 or FP32 block128 scales.

    ``weight_preparation`` (default ``"canonical"``: the canonical weight and
    scales alone) set to ``"served"`` also passes the selected kernel the
    prepared weight operands a served dense layer passes it
    (``served_mxfp8_weight_operands``): on gfx950 the shuffled scales to the
    large tile and the preshuffled weight to the decode kernel where it has
    preshuffled configs. The reference reads the canonical operands.
    """
    from tokenspeed_kernel.ops import gemm as gemm_ops

    allowed = {
        "M",
        "N",
        "K",
        "quant",
        "block_size",
        "out_dtype",
        "validation",
        "decode_configs_from",
        "decode_config",
        "large_tile_config",
        "weight_preparation",
    }
    unknown = sorted(set(request.parameters) - allowed)
    if unknown:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            f"Unknown MXFP8 gemm.mm parameters: {', '.join(unknown)}",
        )
    weight_preparation = request.parameters.get("weight_preparation", "canonical")
    if weight_preparation not in _MXFP8_WEIGHT_PREPARATIONS:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "MXFP8 gemm.mm weight_preparation must be one of "
            + ", ".join(_MXFP8_WEIGHT_PREPARATIONS),
        )

    M = _positive_int(request.parameters.get("M"), "M")
    N = _positive_int(request.parameters.get("N"), "N")
    K = _positive_int(request.parameters.get("K"), "K")
    if request.parameters.get("quant") != "mxfp8":
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "MXFP8 gemm.mm requires quant='mxfp8'",
        )
    block_size = request.parameters.get("block_size")
    if block_size == list(_MXFP8_BLOCK_SIZE):
        signature = _MXFP8_SIGNATURE
        scale_dtype = "uint8"
    elif block_size == [128, 128]:
        signature = _FP32_BLOCK_SIGNATURE
        scale_dtype = "float32"
    else:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "MXFP8 gemm.mm requires block_size=[1, 32] or [128, 128]",
        )
    out_dtype = _parse_dtype(request.parameters.get("out_dtype"))
    validation_config = _parse_validation(
        request.parameters.get("validation"),
        dtype=out_dtype,
        K=K,
    )

    normalized_parameters: dict[str, object] = {
        "M": M,
        "N": N,
        "K": K,
        "quant": "mxfp8",
        "value_dtype": "float8_e4m3fn",
        "scale_dtype": scale_dtype,
        "block_size": block_size,
        "out_dtype": "bfloat16",
        "a_layout": "MK",
        "b_layout": "NK",
        "scale_layout": "canonical",
        "out_layout": "MN",
    }
    if validation_config is not None:
        normalized_parameters["validation"] = validation_config
    configs_from = _parse_decode_configs_from(
        request.parameters.get("decode_configs_from"), N, K, block_size
    )
    if configs_from is not None:
        normalized_parameters["decode_configs_from"] = list(configs_from)
    forced = _parse_mxfp8_forced_config(request.parameters, M, block_size)
    if forced is not None:
        normalized_parameters[forced[0]] = list(forced[1])
    if weight_preparation != "canonical":
        if block_size != list(_MXFP8_BLOCK_SIZE):
            raise BenchmarkCaseError(
                BenchmarkStatus.INVALID_CASE,
                "MXFP8 gemm.mm weight_preparation 'served' needs block_size [1, 32]",
            )
        normalized_parameters["weight_preparation"] = weight_preparation

    @contextlib.contextmanager
    def alias() -> Iterator[None]:
        if configs_from is None and forced is None:
            yield
            return
        # The registry caches a selection per shape and traits; a case run
        # with other tables must neither reuse nor leave one behind.
        registry = KernelRegistry.get()
        registry.clear_cache()
        try:
            with _mxfp8_decode_configs_alias(N, K, configs_from):
                with _mxfp8_config_alias(N, K, M, forced):
                    yield
        finally:
            registry.clear_cache()

    # The model's load under TOKENSPEED_DSV41_MXFP8_PRESHUFFLE=1: the weight
    # the gfx950 kernels read is the preshuffled one (the reference reads the
    # row-major original, the same values).
    preshuffled = block_size == list(_MXFP8_BLOCK_SIZE) and (
        _dsv41_preshuffle_mode(gemm_ops) == "all"
    )
    if preshuffled:
        normalized_parameters["b_preshuffled"] = True
    shape = {"M": M, "N": N, "K": K}
    traits = _mxfp8_mm_traits(M, N, K, out_dtype)
    if preshuffled:
        traits["b_preshuffled"] = True
    load_builtin_kernels()
    with alias():
        spec, selected = _select_registration(
            request,
            platform,
            signature,
            traits,
            shape,
        )
    if forced is not None and spec.name != _MXFP8_FORCED_REGISTRATION[forced[0]]:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            f"{forced[0]} needs {_MXFP8_FORCED_REGISTRATION[forced[0]]!r}, "
            f"but the selection took {spec.name!r} at M={M}, N={N}, K={K}",
        )

    def generate_inputs(seed: int) -> dict[str, Any]:
        generator = get_input_generator(
            request.family,
            request.mode,
            dtype=_MXFP8_DTYPE,
            traits={
                "a_layout": "MK",
                "b_layout": "NK",
                "a_scales_layout": spec.traits.get("a_scales_layout", "k_major"),
            },
            format_signature=signature,
            device="cuda",
            seed=seed,
        )
        inputs = generator.generate(**shape)
        if scale_dtype == "uint8":
            # Match the quantized projection range used by the kernel's exact
            # correctness tests. Full-scale random FP8 values combined with large
            # UE8M0 exponents create unrealistic outputs near BF16 rounding ties.
            inputs["A"] = (inputs["A"].float() * 0.05).to(_MXFP8_DTYPE)
            inputs["B"] = (inputs["B"].float() * 0.05).to(_MXFP8_DTYPE)
            inputs["A_scales"].clamp_max_(128)
            inputs["B_scales"].clamp_max_(128)
        return inputs

    def prepare_invocation(
        inputs: dict[str, Any],
        kernel: Callable[..., object],
        kernel_spec: KernelSpec,
        *,
        validate_layout: bool,
    ) -> Callable[[], torch.Tensor]:
        A = inputs["A"]
        B = inputs["B"]
        out = torch.empty((M, N), dtype=out_dtype, device=A.device)
        reads_preshuffled = preshuffled and kernel_spec.traits.get(
            "b_preshuffled", frozenset()
        ) >= {True}
        if reads_preshuffled:
            # As the model's load: off gfx950 (or without whole 16 x 32
            # tiles) the weight stays row-major.
            preshuffled_b = B.clone()
            if gemm_ops.preshuffle_mxfp8_weight_(preshuffled_b):
                B = preshuffled_b
            else:
                reads_preshuffled = False
        if validate_layout:
            actual_traits = _mxfp8_mm_traits(M, N, K, out_dtype)
            if reads_preshuffled:
                actual_traits["b_preshuffled"] = True
            actual_traits["a_inner_stride_one"] = A.stride(-1) == 1
            actual_traits["b_inner_stride_one"] = B.stride(-1) == 1
            # The registrations' problem filters read the aliased table too.
            with alias():
                matches = spec_matches_shape_traits(
                    kernel_spec, actual_traits
                ) and spec_matches_traits(kernel_spec, actual_traits)
            if not matches:
                raise BenchmarkCaseError(
                    BenchmarkStatus.INVALID_CASE,
                    "Generated tensor layouts do not satisfy registration "
                    f"{kernel_spec.name!r}",
                )

        call_kwargs = dict(inputs)
        call_kwargs["B"] = B
        call_kwargs["out"] = out
        if weight_preparation == "served":
            call_kwargs.update(
                served_mxfp8_weight_operands(
                    kernel_spec.name, inputs["B"], inputs["B_scales"]
                )
            )

        def invoke() -> torch.Tensor:
            # The launch reads its tile config when called (eagerly and at
            # capture), so an aliased config is installed around the call.
            with alias():
                result = kernel(**call_kwargs)
            if result is not out:
                raise RuntimeError(
                    f"Registration {kernel_spec.name!r} did not return the "
                    "prepared output buffer"
                )
            return result

        return invoke

    performance_inputs = generate_inputs(request.seed)
    performance_invoke = prepare_invocation(
        performance_inputs,
        selected,
        spec,
        validate_layout=True,
    )

    validation: PreparedValidation | None = None
    if validation_config is not None:
        reference_spec, reference = _select_reference_registration(
            spec,
            signature,
            traits,
            platform,
        )

        def prepare_validation_run(run_index: int) -> ValidationInvocation:
            inputs = generate_inputs(request.seed + run_index + 1)
            candidate = prepare_invocation(
                inputs,
                selected,
                spec,
                validate_layout=True,
            )
            expected = prepare_invocation(
                inputs,
                reference,
                reference_spec,
                validate_layout=False,
            )
            return ValidationInvocation(
                candidate=lambda: (candidate(),),
                reference=lambda: (expected(),),
            )

        validation = PreparedValidation(
            output_specs=(
                OutputValidationSpec(
                    "close",
                    {
                        "atol": validation_config["atol"],
                        "rtol": validation_config["rtol"],
                    },
                ),
            ),
            runs=validation_config["runs"],
            prepare_run=prepare_validation_run,
        )

    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(
            invoke=performance_invoke,
        ),
        parameters=normalized_parameters,
        validation=validation,
    )


def prepare_fp8_mm(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare an E4M3 GEMM with per-row activation and per-channel weight scales.

    The case computes ``A @ B.T`` into a BF16 ``out[M, N]`` from E4M3 ``A[M,
    K]`` with FP32 ``[M, 1]`` row scales and the KN view of a contiguous E4M3
    ``B[N, K]`` with FP32 ``[N]`` channel scales, the operands a dense FP8
    projection (``--dense-fp8-small-m``) hands ``mm(quant="fp8")``.
    Selection uses ``mm``'s own traits for these operands.
    """

    _reject_unknown_parameters(request, {"M", "N", "K", "quant", "out_dtype"})
    M = _positive_int(request.parameters.get("M"), "M")
    N = _positive_int(request.parameters.get("N"), "N")
    K = _positive_int(request.parameters.get("K"), "K")
    if request.parameters.get("quant") != "fp8":
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "FP8 gemm.mm requires quant='fp8'",
        )
    out_dtype = _parse_dtype(request.parameters.get("out_dtype"))

    from tokenspeed_kernel.ops import gemm as gemm_ops

    generator = torch.Generator(device="cuda").manual_seed(request.seed)
    A = torch.randn(
        (M, K), device="cuda", dtype=torch.bfloat16, generator=generator
    ).to(torch.float8_e4m3fn)
    A_scales = torch.rand(
        (M, 1), device="cuda", dtype=torch.float32, generator=generator
    ).add_(0.5)
    weight = torch.randn(
        (N, K), device="cuda", dtype=torch.bfloat16, generator=generator
    ).to(torch.float8_e4m3fn)
    B = weight.t()
    B_scales = torch.rand(
        (N,), device="cuda", dtype=torch.float32, generator=generator
    ).add_(0.5)
    out = torch.empty((M, N), dtype=out_dtype, device="cuda")
    # The traits mm selects with, read from these operands.
    traits = gemm_ops._mm_traits(
        A,
        B,
        A_scales,
        B_scales,
        M=M,
        N=N,
        K=K,
        b_layout="KN",
        out=out,
        out_dtype=out_dtype,
        alpha=None,
        quant="fp8",
        block_size=None,
        enable_pdl=False,
    )
    load_builtin_kernels()
    spec, selected = _select_registration(
        request,
        platform,
        _FP8_CHANNEL_SIGNATURE,
        traits,
        {"M": M, "N": N, "K": K},
    )

    def invoke() -> torch.Tensor:
        # mm's own call of the selected kernel.
        return selected(
            A, B, A_scales, B_scales, out_dtype, alpha=None, block_size=None, out=out
        )

    return _prepared_timing(
        spec,
        invoke,
        {
            "M": M,
            "N": N,
            "K": K,
            "quant": "fp8",
            "value_dtype": "float8_e4m3fn",
            "scale_dtype": "float32",
            "out_dtype": "bfloat16",
            "a_layout": "MK",
            "a_scales": "row",
            "b_layout": "KN",
            "b_scales": "channel",
            "out_layout": "MN",
        },
    )


_MM_GENERATORS: dict[str, Callable[..., PreparedBenchmark]] = {
    "fp8": prepare_fp8_mm,
    "mxfp8": prepare_mxfp8_mm,
    "none": prepare_dense_mm,
}


def prepare_mm(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare a ``gemm.mm`` benchmark for the requested quantization.

    ``quant`` is required: ``"none"`` selects dense GEMM, ``"mxfp8"``
    selects canonical E4M3 GEMM, with the explicit ``block_size`` choosing
    E8M0 K32 or FP32 block128 scales, and ``"fp8"`` selects E4M3 GEMM with
    per-row activation and per-channel weight scales.
    """

    quant = request.parameters.get("quant")
    generator = _MM_GENERATORS.get(quant) if isinstance(quant, str) else None
    if generator is None:
        accepted = ", ".join(sorted(_MM_GENERATORS))
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            f"gemm.mm requires quant to be one of: {accepted}",
        )
    return generator(request, platform)


def _reject_unknown_parameters(request: BenchmarkRequest, allowed: set[str]) -> None:
    unknown = sorted(set(request.parameters) - allowed)
    if unknown:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            f"Unknown gemm.{request.mode} parameters: {', '.join(unknown)}",
        )


def _random_tensors(
    seed: int,
    dtype: torch.dtype,
    *shapes: tuple[int, ...],
) -> list[torch.Tensor]:
    """Return seeded standard-normal device tensors, one per shape."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return [
        torch.randn(shape, device="cuda", dtype=dtype, generator=generator)
        for shape in shapes
    ]


def _prepared_timing(
    spec: KernelSpec,
    invoke: Callable[[], torch.Tensor],
    parameters: dict[str, object],
) -> PreparedBenchmark:
    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(invoke=invoke),
        parameters=parameters,
        validation=None,
    )


def prepare_mv(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare a small-M dense GEMV benchmark computing ``x @ weight.T``."""

    _reject_unknown_parameters(request, {"M", "N", "K", "dtype"})
    M = _positive_int(request.parameters.get("M"), "M")
    N = _positive_int(request.parameters.get("N"), "N")
    K = _positive_int(request.parameters.get("K"), "K")
    dtype = _parse_dtype(request.parameters.get("dtype"))
    shape = {"M": M, "N": N, "K": K}
    signature = format_signature(
        x=dense_tensor_format(dtype),
        weight=dense_tensor_format(dtype),
    )

    load_builtin_kernels()
    spec, selected = _select_registration(
        request,
        platform,
        signature,
        {"m": M, "n": N, "k": K},
        shape,
    )

    x, weight = _random_tensors(request.seed, dtype, (M, K), (N, K))
    out = torch.empty((M, N), dtype=dtype, device=x.device)

    def invoke() -> torch.Tensor:
        return selected(x, weight, out)

    return _prepared_timing(
        spec,
        invoke,
        {
            "M": M,
            "N": N,
            "K": K,
            "dtype": "bfloat16",
            "x_layout": "MK",
            "weight_layout": "NK",
            "out_layout": "MN",
        },
    )


# UE8M0 exponents [low, high) of the generated MXFP4 weight scales (2^-3 to
# 2^0); 255 would encode NaN.
_MXFP4_SCALE_EXPONENTS = (124, 128)
_MXFP4_GROUP_SIZE = 32


def prepare_mxfp4_linear(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare a dense MXFP4 linear with dynamic MXFP4 activations.

    The case computes ``mxfp4(x) @ W.T`` into a BF16 ``out[M, N]`` from BF16
    ``x[M, K]`` and a packed E2M1 ``W[N, K/2]`` with UE8M0 ``[N, K/32]``
    scales, reordered once into the layout the selected kernel reads, as the
    dense and shared-expert projections of MXFP4 checkpoints run
    (``Mxfp4LinearMethod``). Selection uses ``mxfp4_linear``'s own traits.
    """

    _reject_unknown_parameters(request, {"M", "N", "K"})
    M = _positive_int(request.parameters.get("M"), "M")
    N = _positive_int(request.parameters.get("N"), "N")
    K = _positive_int(request.parameters.get("K"), "K")
    if K % _MXFP4_GROUP_SIZE:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            f"MXFP4 gemm.mxfp4_linear K must be a multiple of {_MXFP4_GROUP_SIZE}",
        )

    from tokenspeed_kernel.ops import gemm as gemm_ops

    load_builtin_kernels()
    # The traits prepare_mxfp4_linear selects the weight's kernel with.
    spec, selected = _select_registration(
        request,
        platform,
        gemm_ops.MXFP4_LINEAR_SIGNATURE,
        gemm_ops._mxfp4_linear_traits(N, K, None),
        {"M": M, "N": N, "K": K},
    )
    (layout,) = spec.traits["weight_layout"]

    generator = torch.Generator(device="cuda").manual_seed(request.seed)
    # Every E2M1 code is finite, so random code bytes are valid weights.
    weight = torch.randint(
        0,
        256,
        (N, K // 2),
        dtype=torch.uint8,
        device="cuda",
        generator=generator,
    )
    weight_scale = torch.randint(
        *_MXFP4_SCALE_EXPONENTS,
        (N, K // _MXFP4_GROUP_SIZE),
        dtype=torch.uint8,
        device="cuda",
        generator=generator,
    )
    # The reordering prepare_mxfp4_linear applies for this layout.
    prepared_weight = gemm_ops._prepare_mxfp4_weight_layout(layout, weight)
    x = torch.randn((M, K), dtype=torch.bfloat16, device="cuda", generator=generator)
    out = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")

    def invoke() -> torch.Tensor:
        # mxfp4_linear's own call of the selected kernel.
        return selected(x, prepared_weight, weight_scale, out=out)

    return _prepared_timing(
        spec,
        invoke,
        {
            "M": M,
            "N": N,
            "K": K,
            "x_dtype": "bfloat16",
            "activation_quant": "mxfp4",
            "weight_dtype": "mxfp4",
            "group_size": _MXFP4_GROUP_SIZE,
            "weight_layout": layout,
            "out_dtype": "bfloat16",
        },
    )


def prepare_prepared_fp32_router_gemv(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare an FP32 router GEMV computing ``(x @ weight) * multiplier``.

    The router weight is stored ``[K, N]`` and converted once to the selected
    kernel's persistent layout, as model loading does; each invocation runs
    the planned kernel over ``x[M, K]``.
    """

    if request.registration is not None:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "gemm.prepared_fp32_router_gemv selects through its plan; "
            "use solution instead of registration",
        )
    _reject_unknown_parameters(request, {"M", "N", "K", "multiplier", "dtype"})
    M = _positive_int(request.parameters.get("M"), "M")
    N = _positive_int(request.parameters.get("N"), "N")
    K = _positive_int(request.parameters.get("K"), "K")
    multiplier = request.parameters.get("multiplier")
    if not isinstance(multiplier, float) or not math.isfinite(multiplier):
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "gemm.prepared_fp32_router_gemv multiplier must be a finite float",
        )
    if request.parameters.get("dtype") != "float32":
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "gemm.prepared_fp32_router_gemv dtype must be float32",
        )

    from tokenspeed_kernel.ops import gemm as gemm_ops

    load_builtin_kernels()
    try:
        # The plan's own selection, repeated to name the timed registration.
        selected = select_kernel(
            request.family,
            request.mode,
            dense_format_signature(("x", "weight"), (torch.float32, torch.float32)),
            features=frozenset(),
            platform=platform,
            solution=request.solution,
        )
        plan = gemm_ops.fp32_router_gemv_plan(
            hidden_size=K,
            output_size=N,
            dtype=torch.float32,
            solution=request.solution,
            batch_invariant=False,
        )
    except NoKernelFoundError as exc:
        raise BenchmarkCaseError(BenchmarkStatus.NOT_APPLICABLE, str(exc)) from exc
    spec = KernelRegistry.get().get_by_name(selected.name)
    if spec is None:
        raise BenchmarkCaseError(
            BenchmarkStatus.REGISTRATION_MISSING,
            f"Selected registration {selected.name!r} is not available",
        )

    x, weight = _random_tensors(request.seed, torch.float32, (M, K), (K, N))
    prepared_weight = gemm_ops.fp32_router_gemv_process_weight(plan, weight)
    counters = gemm_ops.fp32_router_gemv_counters(N, x.device)

    def invoke() -> torch.Tensor:
        return gemm_ops.fp32_router_gemv_execute(
            plan, x, prepared_weight, multiplier, counters, False
        )

    return _prepared_timing(
        spec,
        invoke,
        {
            "M": M,
            "N": N,
            "K": K,
            "multiplier": multiplier,
            "dtype": "float32",
            "x_layout": "MK",
            "weight_layout": "KN",
            "out_layout": "MN",
        },
    )


_DSV4_LINEAR_FP32_GLUON_CONFIGS = ("served", "nearest", "derived")


def _parse_gluon_config(value: object) -> str:
    if value is None:
        return "served"
    if value not in _DSV4_LINEAR_FP32_GLUON_CONFIGS:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "gluon_config must be one of: "
            + ", ".join(_DSV4_LINEAR_FP32_GLUON_CONFIGS),
        )
    return value


@contextlib.contextmanager
def _a16w16_decode_bucket_forced(M: int, N: int, K: int, gluon_config: str):
    """Serve ``M`` rows of ``[N, K]`` with the gfx950 BF16 decode GEMM while
    the block runs, then restore the served config table.

    Benchmark only, for row counts no measured bucket covers (where the
    served dispatch falls back to ``torch.mm``): ``"nearest"`` runs the
    largest measured bucket's config, ``"derived"`` the config
    ``_derived_decode_config`` computes for the covering bucket. ``"served"``
    leaves the table alone.
    """
    if gluon_config == "served":
        yield
        return
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16 import mm as fp16_mm

    buckets = fp16_mm.DECODE_M_BUCKETS
    bucket = next((bound for bound in buckets if M <= bound), None)
    measured = fp16_mm._DECODE_CONFIGS.get((N, K))
    if bucket is None or not measured:
        raise BenchmarkCaseError(
            BenchmarkStatus.NOT_APPLICABLE,
            f"the BF16 decode GEMM has no bucket for {M} rows of [{N}, {K}] "
            f"(buckets up to {buckets[-1]}, measured {sorted(measured or {})})",
        )
    if gluon_config == "nearest":
        config = measured[max(measured)]
    else:
        config = fp16_mm._derived_decode_config(
            bucket, N, K, fp16_mm.num_cus(torch.cuda.current_device())
        )
    saved = measured.get(bucket)
    measured[bucket] = config
    try:
        yield
    finally:
        if saved is None:
            del measured[bucket]
        else:
            measured[bucket] = saved


def prepare_dsv4_linear_fp32(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare the DeepSeek V4 FP32-output projection (the MoE router gate).

    Times ``ops.gemm.dsv4_linear_fp32(x, weight)`` as the model calls it:
    BF16 ``x [M, K]`` and weight ``[N, K]``, FP32 ``[M, N]`` out, through the
    registry, so a registration that falls back inside (gfx950's Gluon decode
    GEMM outside its measured row buckets runs ``torch.mm`` on hipBLASLt) is
    timed as served. ``gluon_config`` ``"nearest"`` or ``"derived"`` instead
    forces the Gluon decode GEMM at ``M`` with the largest measured bucket's
    config or the derived one (``_a16w16_decode_bucket_forced``).
    """
    if request.registration is not None:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "gemm.dsv4_linear_fp32 times the served dispatch; "
            "use solution instead of registration",
        )
    _reject_unknown_parameters(
        request, {"M", "N", "K", "dtype", "gluon_config", "validation"}
    )
    M = _positive_int(request.parameters.get("M"), "M")
    N = _positive_int(request.parameters.get("N"), "N")
    K = _positive_int(request.parameters.get("K"), "K")
    dtype = _parse_dtype(request.parameters.get("dtype"))
    gluon_config = _parse_gluon_config(request.parameters.get("gluon_config"))
    validation_config = _parse_validation(
        request.parameters.get("validation"), dtype=torch.float32, K=K
    )

    from tokenspeed_kernel.ops import gemm as gemm_ops

    load_builtin_kernels()
    x, weight = _random_tensors(request.seed, dtype, (M, K), (N, K))
    weight.mul_(0.02)
    forced = functools.partial(_a16w16_decode_bucket_forced, M, N, K, gluon_config)
    traits = {
        "n": N,
        "bf16_gemm_aligned": N % 32 == 0 and K % 64 == 0,
        "k": K,
        "has_tokens": True,
        "hidden_inner_stride_one": True,
        "hidden_rank": 2,
        "weight_contiguous": True,
        "ll_bf16_supported": gemm_ops.ll_bf16_router_supported(x, weight, M),
    }
    try:
        # The operation's own selection, repeated to name the timed registration.
        selected = select_kernel(
            "gemm",
            "dsv4_linear_fp32",
            dense_format_signature(("hidden_states", "weight"), (dtype, dtype)),
            platform=platform,
            traits=traits,
            solution=request.solution,
        )
    except NoKernelFoundError:
        selected = None
    registry = KernelRegistry.get()
    spec = None if selected is None else registry.get_by_name(selected.name)
    if spec is None:
        raise BenchmarkCaseError(
            BenchmarkStatus.NOT_APPLICABLE,
            "no registration serves gemm.dsv4_linear_fp32 here (torch.mm fallback)",
        )

    with forced():
        pass  # refuses a forced config no decode bucket covers, before timing

    def invoke() -> torch.Tensor:
        with forced():
            return gemm_ops.dsv4_linear_fp32(x, weight, solution=request.solution)

    normalized = {
        "M": M,
        "N": N,
        "K": K,
        "dtype": "bfloat16",
        "out_dtype": "float32",
        "gluon_config": gluon_config,
        "x_layout": "MK",
        "weight_layout": "NK",
        "out_layout": "MN",
    }
    validation = None
    if validation_config is not None:
        normalized["validation"] = validation_config

        def prepare_validation_run(run_index: int) -> ValidationInvocation:
            vx, vw = _random_tensors(
                request.seed + run_index + 1, dtype, (M, K), (N, K)
            )
            vw.mul_(0.02)

            def candidate() -> tuple[torch.Tensor]:
                with forced():
                    out = gemm_ops.dsv4_linear_fp32(vx, vw, solution=request.solution)
                    return (out,)

            return ValidationInvocation(
                candidate=candidate,
                reference=lambda: (vx.float() @ vw.float().t(),),
            )

        validation = PreparedValidation(
            output_specs=(
                OutputValidationSpec(
                    "close",
                    {
                        "atol": validation_config["atol"],
                        "rtol": validation_config["rtol"],
                    },
                ),
            ),
            runs=validation_config["runs"],
            prepare_run=prepare_validation_run,
        )
    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(invoke=invoke),
        parameters=normalized,
        validation=validation,
    )


def prepare_grouped_bf16_projection(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare a grouped projection computing ``einsum('tgd,grd->tgr')``.

    ``x[M, groups, K]`` is a view whose rows are ``x_token_stride`` elements
    apart: ``groups * K`` for a contiguous activation, or more for a slice of
    padded attention heads. ``weight[groups, N, K]`` is contiguous. As in the
    models, no ``out`` buffer is passed, so the registration allocates its
    ``[M, groups, N]`` result.

    Optional parameters time the forms of the torch registration and the
    sequence DeepSeek V4.1's wo_a runs:

    - ``form``: ``"registered"`` (default) calls the selected registration;
      ``"copy"`` times ``grouped_bf16_bmm_copy`` (bmm into a contiguous result,
      then a copy into ``out``: the torch registration on AMD) and ``"direct"``
      ``grouped_bf16_bmm_direct`` (bmm written straight into the group-strided
      ``out``: the torch registration elsewhere), both into a freshly allocated
      ``out`` as the registration does.
    - ``quantize_output``: when true, the ``[M, groups * N]`` result is also
      quantized for an MXFP8 consumer (wo_b) as
      ``grouped_bf16_projection_quantize_fp8`` does: with ``form`` registered
      that operation itself (a fused registration when one serves the
      geometry, else the projection then ``quantize_fp8`` group 32 UE8M0);
      with ``copy`` or ``direct`` that form then the same ``quantize_fp8``.
    """

    _reject_unknown_parameters(
        request,
        {
            "groups",
            "M",
            "N",
            "K",
            "x_token_stride",
            "dtype",
            "form",
            "quantize_output",
            "validation",
        },
    )
    groups = _positive_int(request.parameters.get("groups"), "groups")
    M = _positive_int(request.parameters.get("M"), "M")
    N = _positive_int(request.parameters.get("N"), "N")
    K = _positive_int(request.parameters.get("K"), "K")
    x_token_stride = _positive_int(
        request.parameters.get("x_token_stride"), "x_token_stride"
    )
    if x_token_stride < groups * K:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "gemm.grouped_bf16_projection x_token_stride must be at least "
            "groups * K",
        )
    dtype = _parse_dtype(request.parameters.get("dtype"))
    form = request.parameters.get("form", "registered")
    if form not in _GROUPED_PROJECTION_FORMS:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "gemm.grouped_bf16_projection form must be one of "
            f"{', '.join(_GROUPED_PROJECTION_FORMS)}",
        )
    quantize_output = request.parameters.get("quantize_output", False)
    if not isinstance(quantize_output, bool):
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "gemm.grouped_bf16_projection quantize_output must be a boolean",
        )
    shape = {"groups": groups, "M": M, "N": N, "K": K}

    rows, weight = _random_tensors(
        request.seed, dtype, (M, x_token_stride), (groups, N, K)
    )
    x = rows[:, : groups * K].unflatten(1, (groups, K))
    signature = format_signature(
        x=dense_tensor_format(dtype),
        weight=dense_tensor_format(dtype),
    )
    # Mirror the operation's selection traits for these inputs.
    traits = {
        "batch": groups,
        "m": M,
        "n": N,
        "k": K,
        "a_inner_stride_one": x.stride(-1) == 1,
        "b_contiguous": weight.is_contiguous(),
        "b_inner_stride_one": weight.stride(-1) == 1,
        "is_cuda": x.is_cuda,
    }

    load_builtin_kernels()
    spec, selected = _select_registration(request, platform, signature, traits, shape)

    project = _grouped_projection_form(form, selected)
    if not quantize_output:

        def invoke() -> object:
            return project(x, weight)

    elif form == "registered":
        from tokenspeed_kernel.ops.gemm import grouped_bf16_projection_quantize_fp8

        def invoke() -> object:
            return grouped_bf16_projection_quantize_fp8(x, weight)

    else:
        from tokenspeed_kernel.ops.quantization import quantize_fp8

        def invoke() -> object:
            return quantize_fp8(
                project(x, weight).flatten(1),
                granularity="token_group",
                group_size=32,
                scale_encoding="ue8m0",
                enable_pdl=False,
                override=None,
                solution=None,
            )

    validation_config = _grouped_validation_config(
        request.parameters.get("validation"), quantize_output
    )
    validation = None
    if validation_config is not None:

        def prepare_validation_run(run_index: int) -> ValidationInvocation:
            run_rows, run_weight = _random_tensors(
                request.seed + run_index + 1, dtype, (M, x_token_stride), (groups, N, K)
            )
            run_x = run_rows[:, : groups * K].unflatten(1, (groups, K))
            # test_grouped_bf16_projection.py's reference: the einsum.
            return ValidationInvocation(
                candidate=lambda: (project(run_x, run_weight),),
                reference=lambda: (torch.einsum("tgd,grd->tgr", run_x, run_weight),),
            )

        validation = PreparedValidation(
            output_specs=(
                OutputValidationSpec(
                    "close",
                    {
                        "atol": validation_config["atol"],
                        "rtol": validation_config["rtol"],
                    },
                ),
            ),
            runs=validation_config["runs"],
            prepare_run=prepare_validation_run,
        )
    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(invoke=invoke),
        parameters={
            **shape,
            "x_token_stride": x_token_stride,
            "dtype": "bfloat16",
            "x_layout": "MGK",
            "weight_layout": "GNK",
            "out_layout": "MGN",
            "form": form,
            "quantize_output": quantize_output,
            **(
                {"validation": validation_config}
                if validation_config is not None
                else {}
            ),
        },
        validation=validation,
    )


def _grouped_validation_config(
    value: object, quantize_output: bool
) -> dict[str, float | int] | None:
    """``gemm.grouped_bf16_projection``'s ``validation`` (``runs``, ``atol``,
    ``rtol``; default 1, 0, 0: the torch projection is the einsum bit for bit
    in test_grouped_bf16_projection.py), BF16 output only."""
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) - {"runs", "atol", "rtol"}:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "gemm.grouped_bf16_projection validation takes runs, atol and rtol",
        )
    if quantize_output:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "gemm.grouped_bf16_projection validates the BF16 projection only "
            "(time the quantize as quantization.fp8_with_scale)",
        )
    runs = value.get("runs", 1)
    if not isinstance(runs, int) or isinstance(runs, bool) or runs < 1:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "gemm.grouped_bf16_projection validation runs must be positive",
        )
    return {
        "runs": runs,
        "atol": float(value.get("atol", 0.0)),
        "rtol": float(value.get("rtol", 0.0)),
    }


def _bool_parameter(request: BenchmarkRequest, name: str) -> bool:
    value = request.parameters.get(name, False)
    if not isinstance(value, bool):
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            f"gemm.{request.mode} {name} must be a boolean",
        )
    return value


def prepare_grouped_fp8_projection(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare DeepSeek V4.1's grouped E4M3 wo_a, ``grouped_fp8_projection``.

    ``x[M, groups, K]`` holds the E4M3 codes and canonical uint8 UE8M0 bytes
    ``[M, groups, K / 32]`` that ``quantize_fp8`` (group 32, UE8M0) writes for
    a seeded standard-normal BF16 ``[M, groups * K]``; ``weight[groups, N, K]``
    is that of a seeded BF16 weight cast to E4M3 with 32 x 32 checkpoint
    bytes 118..123 expanded to one a row and 32 K, prepared by
    ``prepare_grouped_fp8_projection`` (the model's load). As in the model, no
    ``out`` is passed. The registrations take uint8 scales (none on gfx950
    on this branch, which does not carry the DEP8 final build's eight-group
    FP8 wo_a); without one the case is not applicable.

    - ``quantize_output``: time ``grouped_fp8_projection_quantize_fp8`` (the
      E4M3 codes and bytes wo_b reads) instead of the BF16 projection.
    - ``quantize_input``: quantize the BF16 rows inside the timed call first,
      as the model's CDNA path does (wo_a's input quantize plus the GEMM).
    - ``decode_config``: force the gfx950 grouped decode-kernel tile (the
      decode kernel's eight ints) of the bucket covering M (at most 1,024
      rows), for sweeps; the served table is restored after each call.
    """

    _reject_unknown_parameters(
        request,
        {
            "groups",
            "M",
            "N",
            "K",
            "quantize_output",
            "quantize_input",
            "decode_config",
        },
    )
    groups = _positive_int(request.parameters.get("groups"), "groups")
    M = _positive_int(request.parameters.get("M"), "M")
    N = _positive_int(request.parameters.get("N"), "N")
    K = _positive_int(request.parameters.get("K"), "K")
    if K % 32:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "gemm.grouped_fp8_projection K must hold whole 32-wide scale groups",
        )
    quantize_output = _bool_parameter(request, "quantize_output")
    quantize_input = _bool_parameter(request, "quantize_input")
    forced = None
    if request.parameters.get("decode_config") is not None:
        forced = _parse_int_list(
            request.parameters["decode_config"], "decode_config", 8
        )
        if M > 1024:
            raise BenchmarkCaseError(
                BenchmarkStatus.INVALID_CASE,
                "decode_config covers at most 1,024 rows",
            )
    shape = {"groups": groups, "M": M, "N": N, "K": K}
    from tokenspeed_kernel.ops import gemm as gemm_ops
    from tokenspeed_kernel.ops import quantization as quantization_ops

    def quantize(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        codes, scales = quantization_ops.quantize_fp8(
            rows,
            granularity="token_group",
            group_size=32,
            scale_encoding="ue8m0",
            enable_pdl=False,
            override=None,
            solution=None,
        )
        return codes.view(M, groups, K), scales.view(M, groups, K // 32)

    rows, weight_values = _random_tensors(
        request.seed, torch.bfloat16, (M, groups * K), (groups * N, K)
    )
    x, x_scales = quantize(rows)
    weight = weight_values.to(_MXFP8_DTYPE)
    generator = torch.Generator(device=weight.device).manual_seed(request.seed)
    blocks = torch.randint(
        118,
        124,
        ((groups * N + 31) // 32, K // 32),
        generator=generator,
        dtype=torch.uint8,
        device=weight.device,
    )
    weight_scales = blocks.repeat_interleave(32, dim=0)[: groups * N].contiguous()
    signature = format_signature(
        x=dense_tensor_format(_MXFP8_DTYPE),
        weight=dense_tensor_format(_MXFP8_DTYPE),
    )
    # Mirror the operation's selection traits (_fp8_projection_kernel).
    traits = {
        "aligned": N % 64 == 0 and K % 128 == 0,
        "is_cuda": x.is_cuda,
        "is_npu": False,
        "scale_dtype": torch.uint8,
    }
    mode = "grouped_fp8_projection_fp8" if quantize_output else request.mode
    load_builtin_kernels()
    spec, _ = _select_registration(
        dataclasses.replace(request, mode=mode), platform, signature, traits, shape
    )
    prepared = gemm_ops.prepare_grouped_fp8_projection(weight, weight_scales, groups)
    if prepared is None:
        raise BenchmarkCaseError(
            BenchmarkStatus.NOT_APPLICABLE,
            "no registered grouped FP8 projection prepares these weights",
        )
    # The model's load (TOKENSPEED_DSV41_MXFP8_PRESHUFFLE: the FP8 wo_a is
    # preshuffled unless it is 0; off gfx950 the weight stays row-major).
    preshuffled = _dsv41_preshuffle_mode(gemm_ops) != "none" and (
        gemm_ops.preshuffle_grouped_fp8_projection_weight_(weight, prepared)
    )
    grouped_weight = weight.view(groups, N, K)

    def project() -> object:
        a, a_scales = quantize(rows) if quantize_input else (x, x_scales)
        if quantize_output:
            return gemm_ops.grouped_fp8_projection_quantize_fp8(
                a, a_scales, grouped_weight, prepared
            )
        return gemm_ops.grouped_fp8_projection(
            a, a_scales, grouped_weight, prepared, None
        )

    def invoke() -> object:
        # The launch reads its tile when called (eagerly and at capture).
        with _grouped_mxfp8_config_alias(groups, N, K, M, forced):
            return project()

    return _prepared_timing(
        spec,
        invoke,
        {
            **shape,
            "dtype": "float8_e4m3fn",
            "x_layout": "MGK",
            "weight_layout": "GNK",
            "out_layout": "MGN",
            "scale_dtype": "uint8",
            "quantize_output": quantize_output,
            "quantize_input": quantize_input,
            **({"decode_config": list(forced)} if forced is not None else {}),
            **({"b_preshuffled": True} if preshuffled else {}),
        },
    )


def _grouped_mxfp8_validation_config(value: object) -> dict[str, float | int] | None:
    """``gemm.grouped_mxfp8_projection_fp8``'s ``validation``: ``runs``
    (default 1), ``atol`` and ``rtol`` of the dequantized output against the
    FP32 projection (defaults 2**-12 and 2**-3, the kernel test's bounds:
    one E4M3 rounding of the BF16-rounded result, a group scale of at most
    2**-4 at these inputs) and ``scale_atol`` of the UE8M0 exponents against
    those of the reference quantized as the epilogue quantizes (default 1:
    FP32 accumulation order may move a group's amax across a power of two)."""
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) - {
        "runs",
        "atol",
        "rtol",
        "scale_atol",
    }:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "gemm.grouped_mxfp8_projection_fp8 validation takes runs, atol, rtol "
            "and scale_atol",
        )
    runs = value.get("runs", 1)
    if not isinstance(runs, int) or isinstance(runs, bool) or runs < 1:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "gemm.grouped_mxfp8_projection_fp8 validation runs must be positive",
        )
    return {
        "runs": runs,
        "atol": float(value.get("atol", 2.0**-12)),
        "rtol": float(value.get("rtol", 2.0**-3)),
        "scale_atol": float(value.get("scale_atol", 1.0)),
    }


def _grouped_weight(values, seed):
    rows, K = values.shape
    generator = torch.Generator(device=values.device).manual_seed(seed)
    blocks = torch.randint(
        -9,
        -3,
        ((rows + 31) // 32, K // 32),
        generator=generator,
        device=values.device,
    )
    return values.to(_MXFP8_DTYPE), (blocks + 127).to(torch.uint8)


def _expand_weight(raw, compact):
    from tokenspeed_kernel.numerics.torch.quantization import dequantize_fp8_blocks

    return dequantize_fp8_blocks(raw, compact.view(torch.uint8), 32, 32).bfloat16()


def prepare_grouped_mxfp8_projection_fp8(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare main's grouped MXFP8 wo_a, ``grouped_mxfp8_projection_fp8``.

    The CDNA4 decode call of ``_project_output_mxfp8``: the attention's
    group-32 E4M3 codes ``x[M, groups, K]`` with uint8 UE8M0 scales
    ``[M, groups * K / 32]`` (those ``quantize_fp8`` writes for a seeded
    standard-normal BF16 ``[M, groups * K]``, as the attention's epilogue
    rounds its BF16 output), through ``grouped_mxfp8_projection_quantize_fp8``
    on the weight ``prepare_grouped_mxfp8_projection`` makes from the BF16 wo_a
    (a seeded weight cast to E4M3 with 32 x 32 power-of-two blocks 2**-9 ..
    2**-4: exact in BF16, so the preparation keeps it); the output is wo_b's
    group-32 E4M3 codes and UE8M0 scales. The gfx950 registration takes
    TP4's two groups and attention TP 1's eight (DeepSeek V4.1's wo_a at
    DEP8, which the model runs inside WO_A_MXFP8_REGIONS); elsewhere no
    kernel takes the case, which is then not applicable.

    ``decode_config``: force the gfx950 grouped quantizing decode tile (the
    decode kernel's eight ints, decode._GROUPED_QUANT_DECODE_CONFIGS) of the
    bucket covering M (at most 1,024 rows) while the case runs, for sweeps;
    the served table is restored after each call.

    ``validation`` (``_grouped_mxfp8_validation_config``) checks the
    dequantized codes against the FP32 projection of the dequantized
    operands and the scales against that projection's own group-32 UE8M0
    quantization (test_gluon_mxfp8_decode_gfx950.py's grouped reference).

    The same generator times the MXFP8 wo_a at prompt rows
    (WO_A_MXFP8_PROMPT_REGIONS) by the request's mode:
    ``grouped_mxfp8_prompt_projection_fp8`` calls
    ``grouped_mxfp8_prompt_projection_quantize_fp8`` (the quantizing decode
    kernel at any row count; ``decode_config`` then forces the prompt tile,
    ``decode._GROUPED_QUANT_PROMPT_CONFIGS``, above 1,024 rows), and
    ``grouped_mxfp8_projection_bf16`` calls the large tile on the canonical
    weight (``prepare_grouped_mxfp8_projection(..., preshuffle=False)``) and
    then wo_b's group-32 quantize of its BF16 output, as the model runs it
    (the timed call returns the same codes and scales).
    """

    _reject_unknown_parameters(
        request, {"groups", "M", "N", "K", "validation", "decode_config"}
    )
    path = {
        "grouped_mxfp8_projection_fp8": "decode",
        "grouped_mxfp8_prompt_projection_fp8": "prompt",
        "grouped_mxfp8_projection_bf16": "large_tile",
    }.get(request.mode, "decode")
    groups = _positive_int(request.parameters.get("groups"), "groups")
    M = _positive_int(request.parameters.get("M"), "M")
    N = _positive_int(request.parameters.get("N"), "N")
    K = _positive_int(request.parameters.get("K"), "K")
    if K % 32 or N % 32:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "gemm.grouped_mxfp8_projection_fp8 N and K must hold whole 32-wide "
            "scale groups",
        )
    forced = None
    if request.parameters.get("decode_config") is not None:
        forced = _parse_int_list(
            request.parameters["decode_config"], "decode_config", 8
        )
        if path == "large_tile":
            raise BenchmarkCaseError(
                BenchmarkStatus.INVALID_CASE,
                "decode_config does not apply to the large tile",
            )
        if M > 1024 and path != "prompt":
            raise BenchmarkCaseError(
                BenchmarkStatus.INVALID_CASE,
                "decode_config covers at most 1,024 rows",
            )
    validation_config = _grouped_mxfp8_validation_config(
        request.parameters.get("validation")
    )
    shape = {"groups": groups, "M": M, "N": N, "K": K}
    signature = format_signature(
        x=dense_tensor_format(_MXFP8_DTYPE),
        weight=dense_tensor_format(_MXFP8_DTYPE),
    )
    # Mirror the operation's selection traits (_grouped_mxfp8_projection_kernel).
    traits = {"m": M, "batch": groups, "n": N, "k": K}
    load_builtin_kernels()
    spec, _ = _select_registration(request, platform, signature, traits, shape)
    from tokenspeed_kernel.ops import gemm as gemm_ops
    from tokenspeed_kernel.ops import quantization as quantization_ops

    def quantize(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        codes, scales = quantization_ops.quantize_fp8(
            rows,
            granularity="token_group",
            group_size=32,
            scale_encoding="ue8m0",
            enable_pdl=False,
            override=None,
            solution=None,
        )
        return codes, scales.view(torch.uint8)

    def operands(seed: int):
        rows, values = _random_tensors(
            seed, torch.bfloat16, (M, groups * K), (groups * N, K)
        )
        codes, scales = quantize(rows)
        raw, compact = _grouped_weight(values, seed)
        weight = _expand_weight(raw, compact)
        prepared = gemm_ops.prepare_grouped_mxfp8_projection(
            weight.view(groups, N, K), preshuffle=path != "large_tile"
        )
        if prepared is None:
            raise BenchmarkCaseError(
                BenchmarkStatus.NOT_APPLICABLE,
                "no registered grouped MXFP8 projection prepares these weights",
            )
        return codes.view(M, groups, K), scales, weight, prepared

    x, x_scales, _, (weight, weight_scales) = operands(request.seed)

    def project(x, x_scales, weight, weight_scales):
        if path == "large_tile":
            # The large tile's BF16 output, then wo_b's group-32 input.
            return quantize(
                gemm_ops.grouped_mxfp8_projection_bf16(
                    x, x_scales, weight, weight_scales
                )
            )
        if path == "prompt":
            return gemm_ops.grouped_mxfp8_prompt_projection_quantize_fp8(
                x, x_scales, weight, weight_scales
            )
        return gemm_ops.grouped_mxfp8_projection_quantize_fp8(
            x, x_scales, weight, weight_scales
        )

    def invoke() -> object:
        # The launch reads its tile when called (eagerly and at capture).
        with _grouped_quant_config_alias(groups, N, K, M, forced):
            return project(x, x_scales, weight, weight_scales)

    validation = None
    if validation_config is not None:

        def prepare_validation_run(run_index: int) -> ValidationInvocation:
            run_x, run_scales, run_weight, prepared = operands(
                request.seed + run_index + 1
            )

            def candidate() -> tuple[torch.Tensor, torch.Tensor]:
                with _grouped_quant_config_alias(groups, N, K, M, forced):
                    codes, scales = project(run_x, run_scales, *prepared)
                group = torch.exp2(scales.float() - 127).repeat_interleave(32, 1)
                return codes.float() * group, scales.float()

            def reference() -> tuple[torch.Tensor, torch.Tensor]:
                activation = run_x.float() * torch.exp2(
                    run_scales.float() - 127
                ).repeat_interleave(32, 1).view(M, groups, K)
                projected = torch.einsum(
                    "mgk,gnk->mgn", activation, run_weight.float().view(groups, N, K)
                ).reshape(M, groups * N)
                _, scales = quantize(projected.bfloat16())
                return projected, scales.float()

            return ValidationInvocation(candidate=candidate, reference=reference)

        validation = PreparedValidation(
            output_specs=(
                OutputValidationSpec(
                    "close",
                    {
                        "atol": validation_config["atol"],
                        "rtol": validation_config["rtol"],
                    },
                ),
                OutputValidationSpec(
                    "close", {"atol": validation_config["scale_atol"], "rtol": 0.0}
                ),
            ),
            runs=validation_config["runs"],
            prepare_run=prepare_validation_run,
        )
    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(invoke=invoke),
        parameters={
            **shape,
            "dtype": "float8_e4m3fn",
            "x_layout": "MGK",
            "weight_layout": (
                "GNK (canonical)" if path == "large_tile" else "GNK (preshuffled)"
            ),
            **({"path": path} if path != "decode" else {}),
            "out": "E4M3 [M, groups * N] + UE8M0 [M, groups * N / 32]",
            **({"decode_config": list(forced)} if forced is not None else {}),
            **(
                {"validation": validation_config}
                if validation_config is not None
                else {}
            ),
        },
        validation=validation,
    )


@contextlib.contextmanager
def _grouped_quant_config_alias(
    groups: int, N: int, K: int, M: int, forced: tuple[int, ...] | None
) -> Iterator[None]:
    """Install a forced gfx950 grouped quantizing decode tile
    (``decode._GROUPED_QUANT_DECODE_CONFIGS``) for ``(groups, N, K)`` at the
    bucket covering ``M`` while the block runs, then restore the table.
    Benchmark only."""
    if forced is None:
        yield
        return
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import decode

    key = (groups, N, K)
    if M > decode.MAX_M:
        # Prompt rows: the one prompt tile of the shape.
        with _table_entries([(decode._GROUPED_QUANT_PROMPT_CONFIGS, key, forced)]):
            yield
        return
    table = decode._GROUPED_QUANT_DECODE_CONFIGS
    bucket = next(bound for bound in decode.DECODE_M_BUCKETS if M <= bound)
    with _table_entries([(table, key, {**table.get(key, {}), bucket: forced})]):
        yield


@contextlib.contextmanager
def _grouped_mxfp8_config_alias(
    groups: int, N: int, K: int, M: int, forced: tuple[int, ...] | None
) -> Iterator[None]:
    """Install a forced gfx950 grouped decode tile for ``(groups, N, K)`` at
    the bucket covering ``M`` while the block runs, then restore the table.
    Benchmark only."""
    if forced is None:
        yield
        return
    try:
        from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import grouped
    except ImportError as error:
        raise _final_build_only(
            "decode_config", "the gfx950 grouped MXFP8 kernel (mxfp8.grouped)"
        ) from error

    # Both tables: a preshuffled weight's own entries come first.
    tables = [grouped._GROUPED_DECODE_CONFIGS]
    tables += [getattr(grouped, "_GROUPED_PRESHUFFLED_DECODE_CONFIGS", {})]
    key = (groups, N, K)
    bucket = grouped._bucket(M)
    with _table_entries(
        [(table, key, {**table.get(key, {}), bucket: forced}) for table in tables]
    ):
        yield


_GROUPED_PROJECTION_FORMS = ("registered", "copy", "direct")


def _grouped_projection_form(
    form: str, selected: Callable[..., torch.Tensor]
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """The projection call of one ``form`` (see ``prepare_grouped_bf16_projection``)."""
    if form == "registered":
        return lambda x, weight: selected(x, weight, None)
    try:
        from tokenspeed_kernel.numerics.torch.gemm import (
            grouped_bf16_bmm_copy,
            grouped_bf16_bmm_direct,
        )
    except ImportError as error:
        raise _final_build_only(
            f"form {form!r}", "grouped_bf16_bmm_copy and grouped_bf16_bmm_direct"
        ) from error

    body = grouped_bf16_bmm_copy if form == "copy" else grouped_bf16_bmm_direct

    def project(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        out = x.new_empty((x.shape[0], weight.shape[0], weight.shape[1]))
        return body(x, weight, out)

    return project


def prepare_linear_attnres_partials(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare a projection fused with two AttnRes block partials.

    The case projects ``hidden_states[tokens, input_size]`` through
    ``weight[output_size, input_size]`` and reduces ``num_blocks`` residual
    blocks into two FP32 ``(max, sum, accumulator)`` scratch tuples.
    """

    _reject_unknown_parameters(
        request,
        {"tokens", "input_size", "output_size", "num_blocks", "dtype", "eps"},
    )
    tokens = _positive_int(request.parameters.get("tokens"), "tokens")
    input_size = _positive_int(request.parameters.get("input_size"), "input_size")
    output_size = _positive_int(request.parameters.get("output_size"), "output_size")
    num_blocks = _positive_int(request.parameters.get("num_blocks"), "num_blocks")
    dtype = _parse_dtype(request.parameters.get("dtype"))
    eps = request.parameters.get("eps")
    if not isinstance(eps, float) or not math.isfinite(eps) or eps <= 0.0:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "gemm.linear_attnres_partials parameter 'eps' must be a positive float",
        )

    shape = {
        "tokens": tokens,
        "input_size": input_size,
        "output_size": output_size,
        "num_blocks": num_blocks,
    }
    signature = format_signature(
        hidden_states=dense_tensor_format(dtype),
        weight=dense_tensor_format(dtype),
        blocks=dense_tensor_format(dtype),
        score_weight_a=dense_tensor_format(dtype),
        score_weight_b=dense_tensor_format(dtype),
        out=dense_tensor_format(dtype),
    )
    traits: dict[str, object] = {**shape, "inputs_contiguous": True}
    if platform.is_cdna5:
        # Mirror the operation's dispatch, which opts CDNA5 into its kernel.
        traits["gfx1250_linear_attnres_enabled"] = True

    load_builtin_kernels()
    spec, selected = _select_registration(request, platform, signature, traits, shape)

    hidden_states, weight, blocks, score_weight_a, score_weight_b = _random_tensors(
        request.seed,
        dtype,
        (tokens, input_size),
        (output_size, input_size),
        (num_blocks, tokens, input_size),
        (input_size,),
        (input_size,),
    )

    def scratch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.empty(tokens, dtype=torch.float32, device=blocks.device),
            torch.empty(tokens, dtype=torch.float32, device=blocks.device),
            torch.empty(
                (tokens, input_size), dtype=torch.float32, device=blocks.device
            ),
        )

    scratch_a = scratch()
    scratch_b = scratch()
    out = torch.empty((tokens, output_size), dtype=dtype, device=blocks.device)

    def invoke() -> torch.Tensor:
        return selected(
            hidden_states=hidden_states,
            weight=weight,
            blocks=blocks,
            score_weight_a=score_weight_a,
            score_weight_b=score_weight_b,
            scratch_a=scratch_a,
            scratch_b=scratch_b,
            eps=eps,
            out=out,
        )

    return _prepared_timing(
        spec,
        invoke,
        {
            **shape,
            "dtype": "bfloat16",
            "eps": eps,
            "scratch_dtype": "float32",
        },
    )


def prepare_dsv41_decode_chain(
    request: BenchmarkRequest, platform: PlatformInfo
) -> PreparedBenchmark:
    """Prepare a paired gfx950 decode graph from selected attention to FFN mHC.

    Requires the runtime and TOKENSPEED_DSV41_CHECKPOINT. The served cases
    maker supplies the layer, generated or checkpoint weights and attention
    parameters. Both captures are validated before timing the selected side.
    """
    from tokenspeed_kernel.benchmark.generators._gluon_dsv41_chain import prepare

    return prepare(request, platform)


def prepare_dsv41_prompt_chain(
    request: BenchmarkRequest, platform: PlatformInfo
) -> PreparedBenchmark:
    """EXPERIMENT: pair final stores through the next prompt consumer."""
    from tokenspeed_kernel.benchmark.generators._gluon_dsv41_prompt import prepare

    return prepare(request, platform)
