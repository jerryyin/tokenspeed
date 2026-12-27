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

from dataclasses import replace

import pytest
import tokenspeed_kernel.benchmark.generators.gemm as gemm_generator
import torch
from final_build_kernels import requires
from tokenspeed_kernel.benchmark.graph import GraphBenchmarkConfig, GraphTimer
from tokenspeed_kernel.benchmark.harness import (
    BenchmarkCaseError,
    BenchmarkRequest,
    BenchmarkStatus,
    KernelBenchmarkHarness,
)
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.registry import KernelRegistry, KernelSpec
from tokenspeed_kernel.signature import (
    ScaleFormat,
    dense_tensor_format,
    format_signature,
    tensor_format,
)
from utils import FakeTimer


def _mxfp8_parameters(**updates):
    parameters = {
        "M": 256,
        "N": 256,
        "K": 512,
        "quant": "mxfp8",
        "block_size": [1, 32],
        "out_dtype": "bfloat16",
    }
    parameters.update(updates)
    return parameters


@pytest.mark.parametrize(
    ("parameters", "match"),
    [
        (_mxfp8_parameters(extra=1), "Unknown"),
        (_mxfp8_parameters(quant="fp8"), "quant"),
        (_mxfp8_parameters(block_size=[64, 128]), "block_size"),
        (_mxfp8_parameters(out_dtype="float16"), "dtype"),
    ],
)
def test_mxfp8_mm_rejects_invalid_generator_parameters(
    mi350_platform, parameters, match
):
    request = BenchmarkRequest(
        family="gemm",
        mode="mm",
        parameters=parameters,
        solution=None,
        registration=None,
        cold_cache=True,
        seed=42,
    )

    with pytest.raises(BenchmarkCaseError, match=match) as raised:
        gemm_generator.prepare_mxfp8_mm(request, mi350_platform)

    assert raised.value.status is BenchmarkStatus.INVALID_CASE


def _fp8_parameters(**updates):
    # Muse Spark's TP4 QKV projection, run in FP8 at 33-128 decode rows.
    parameters = {
        "M": 64,
        "N": 4608,
        "K": 8192,
        "quant": "fp8",
        "out_dtype": "bfloat16",
    }
    parameters.update(updates)
    return parameters


@pytest.mark.parametrize(
    ("parameters", "match"),
    [
        (_fp8_parameters(extra=1), "Unknown"),
        (_fp8_parameters(quant="mxfp8"), "quant"),
        (_fp8_parameters(out_dtype="float16"), "dtype"),
        (_fp8_parameters(M=0), "M"),
    ],
)
def test_fp8_mm_rejects_invalid_generator_parameters(mi350_platform, parameters, match):
    request = BenchmarkRequest(
        family="gemm",
        mode="mm",
        parameters=parameters,
        solution=None,
        registration=None,
        cold_cache=True,
        seed=42,
    )

    with pytest.raises(BenchmarkCaseError, match=match) as raised:
        gemm_generator.prepare_fp8_mm(request, mi350_platform)

    assert raised.value.status is BenchmarkStatus.INVALID_CASE


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU is required")
def test_fp8_mm_times_the_registration_mm_dispatches():
    from tokenspeed_kernel.ops.gemm import mm
    from tokenspeed_kernel.profiling import ShapeCapture

    request = _gemm_mm_request(_fp8_parameters())
    try:
        prepared = gemm_generator.prepare_mm(request, current_platform())
    except BenchmarkCaseError as error:
        if error.status is not BenchmarkStatus.NOT_APPLICABLE:
            raise
        pytest.skip(f"no FP8 channel-scaled GEMM serves this case here: {error}")

    # The operands a dense FP8 projection hands mm: row-scaled E4M3 rows and
    # the KN view of a channel-scaled E4M3 [N, K] weight.
    rows = torch.randn((64, 8192), device="cuda").to(torch.float8_e4m3fn)
    weight = torch.randn((4608, 8192), device="cuda").to(torch.float8_e4m3fn)
    capture = ShapeCapture.get()
    capture.clear()
    capture.enabled = True
    try:
        mm(
            rows,
            weight.t(),
            A_scales=torch.ones((64, 1), device="cuda"),
            B_scales=torch.ones(4608, device="cuda"),
            out_dtype=torch.bfloat16,
            quant="fp8",
        )
        torch.cuda.synchronize()
        dispatched = [record.kernel_name for record in capture._records]
    finally:
        capture.enabled = False
        capture.clear()
    assert dispatched == [prepared.registration.name]

    result = KernelBenchmarkHarness(
        GraphTimer(
            GraphBenchmarkConfig(eager_warmup_iterations=1, replay_warmup_iterations=1)
        ),
        platform_provider=current_platform,
    ).run(request, measurement_blocks=3)
    assert result.status is BenchmarkStatus.SUCCESS, result.to_dict()
    assert result.registration_name == prepared.registration.name


def _mxfp4_linear_request(**updates) -> BenchmarkRequest:
    # GLM-5.3's TP4 shared-expert gate/up projection at one verify step.
    parameters = {"M": 4, "N": 1024, "K": 6144}
    parameters.update(updates)
    return BenchmarkRequest(
        family="gemm",
        mode="mxfp4_linear",
        parameters=parameters,
        solution=None,
        registration=None,
        cold_cache=True,
        seed=42,
    )


@pytest.mark.parametrize(
    ("updates", "match"),
    [
        ({"quant": "mxfp4"}, "Unknown"),
        ({"K": 6160}, "multiple of 32"),
        ({"N": 0}, "N"),
    ],
)
def test_mxfp4_linear_rejects_invalid_generator_parameters(
    mi350_platform, updates, match
):
    with pytest.raises(BenchmarkCaseError, match=match) as raised:
        gemm_generator.prepare_mxfp4_linear(
            _mxfp4_linear_request(**updates), mi350_platform
        )

    assert raised.value.status is BenchmarkStatus.INVALID_CASE


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU is required")
def test_mxfp4_linear_times_the_registration_the_operation_dispatches():
    from tokenspeed_kernel.ops.gemm import mxfp4_linear, prepare_mxfp4_linear
    from tokenspeed_kernel.profiling import ShapeCapture

    request = _mxfp4_linear_request()
    try:
        prepared = gemm_generator.prepare_mxfp4_linear(request, current_platform())
    except BenchmarkCaseError as error:
        if error.status is not BenchmarkStatus.NOT_APPLICABLE:
            raise
        pytest.skip(f"no MXFP4 linear serves this case here: {error}")

    # The packed weight and scales an MXFP4 checkpoint's dense projection loads.
    weight = prepare_mxfp4_linear(
        torch.zeros((1024, 3072), dtype=torch.uint8, device="cuda"),
        torch.full((1024, 192), 127, dtype=torch.uint8, device="cuda"),
        swiglu=False,
    )
    capture = ShapeCapture.get()
    capture.clear()
    capture.enabled = True
    try:
        mxfp4_linear(
            torch.randn((4, 6144), dtype=torch.bfloat16, device="cuda"), weight
        )
        torch.cuda.synchronize()
        dispatched = [record.kernel_name for record in capture._records]
    finally:
        capture.enabled = False
        capture.clear()
    assert dispatched == [prepared.registration.name]
    assert prepared.parameters["weight_layout"] == weight.layout

    result = KernelBenchmarkHarness(
        GraphTimer(
            GraphBenchmarkConfig(eager_warmup_iterations=1, replay_warmup_iterations=1)
        ),
        platform_provider=current_platform,
    ).run(request, measurement_blocks=3)
    assert result.status is BenchmarkStatus.SUCCESS, result.to_dict()
    assert result.registration_name == prepared.registration.name


def _gemm_request(mode, parameters, *, registration=None) -> BenchmarkRequest:
    return BenchmarkRequest(
        family="gemm",
        mode=mode,
        parameters=parameters,
        solution=None,
        registration=registration,
        cold_cache=True,
        seed=42,
    )


def _gemm_mm_request(parameters, *, registration=None) -> BenchmarkRequest:
    return _gemm_request("mm", parameters, registration=registration)


@pytest.mark.parametrize(
    "block_size,scale_dtype", [([1, 32], torch.uint8), ([128, 128], torch.float32)]
)
@pytest.mark.parametrize("corrupt", [False, True])
def test_scaled_mm_harness_validates_canonical_scale_formats(
    mi350_platform, fresh_registry, monkeypatch, block_size, scale_dtype, corrupt
):
    from tokenspeed_kernel.numerics.torch.gemm import torch_mm_fp8_blockscale

    scale = ScaleFormat(
        storage_dtype=scale_dtype,
        granularity="block",
        block_shape=tuple(block_size),
    )
    signature = format_signature(
        a=tensor_format("mxfp8", torch.float8_e4m3fn, scale=scale),
        b=tensor_format("mxfp8", torch.float8_e4m3fn, scale=scale),
    )
    candidate_spec = KernelSpec(
        name="unit_scaled_mm",
        family="gemm",
        mode="mm",
        solution="unit",
        format_signatures=frozenset({signature}),
        traits={"out_inner_stride_one": frozenset({True})},
    )
    reference_spec = KernelSpec(
        name="unit_scaled_mm_reference",
        family="gemm",
        mode="mm",
        solution="torch",
        format_signatures=frozenset({signature}),
    )

    def candidate(**inputs):
        assert inputs["A_scales"].dtype == scale_dtype
        assert inputs["B_scales"].dtype == scale_dtype
        assert inputs["A_scales"].shape == (3, 256 // block_size[1])
        assert inputs["B_scales"].shape == (
            (130 + block_size[0] - 1) // block_size[0],
            256 // block_size[1],
        )
        output = torch_mm_fp8_blockscale(**inputs)
        if corrupt:
            output.add_(1)
        return output

    KernelRegistry.get().register(candidate_spec, candidate)
    KernelRegistry.get().register(reference_spec, torch_mm_fp8_blockscale)
    get_generator = gemm_generator.get_input_generator

    def cpu_generator(*args, **kwargs):
        # Only the unavailable GPU allocation boundary is replaced.
        return get_generator(*args, **dict(kwargs, device="cpu"))

    monkeypatch.setattr(gemm_generator, "get_input_generator", cpu_generator)
    monkeypatch.setattr(gemm_generator, "load_builtin_kernels", lambda: None)
    timer = FakeTimer()
    result = KernelBenchmarkHarness(
        timer, platform_provider=lambda: mi350_platform
    ).run(
        _gemm_mm_request(
            _mxfp8_parameters(
                M=3, N=130, K=256, block_size=block_size, validation={"runs": 2}
            ),
            registration=candidate_spec.name,
        ),
        measurement_blocks=3,
    )
    assert result.correctness is not None, result.to_dict()
    assert result.correctness["passed"] is not corrupt
    assert result.status is (
        BenchmarkStatus.CORRECTNESS_FAILURE if corrupt else BenchmarkStatus.SUCCESS
    ), result.to_dict()
    assert timer.calls == (0 if corrupt else 1)
    assert result.parameters["scale_dtype"] == (
        "uint8" if scale_dtype == torch.uint8 else "float32"
    )


def _dense_mm_parameters(**updates):
    parameters = {
        "M": 2816,
        "N": 3072,
        "K": 512,
        "quant": "none",
        "dtype": "bfloat16",
    }
    parameters.update(updates)
    return parameters


def test_mm_requires_explicit_quant(mi350_platform):
    parameters = _dense_mm_parameters()
    del parameters["quant"]

    with pytest.raises(BenchmarkCaseError, match="quant") as raised:
        gemm_generator.prepare_mm(_gemm_mm_request(parameters), mi350_platform)

    assert raised.value.status is BenchmarkStatus.INVALID_CASE


def test_dense_mm_runs_through_harness_with_registered_reference(
    mi350_platform,
    fresh_registry,
    monkeypatch,
):
    _ = fresh_registry
    signature = format_signature(
        a=dense_tensor_format(torch.bfloat16),
        b=dense_tensor_format(torch.bfloat16),
    )
    candidate_spec = KernelSpec(
        name="unit_candidate_mm",
        family="gemm",
        mode="mm",
        solution="unit",
        format_signatures=frozenset({signature}),
        traits={
            "mnk_problem_filter": frozenset({lambda m, n, k: m % 4 == 0}),
            "a_inner_stride_one": frozenset({True}),
            "b_inner_stride_one": frozenset({True}),
            "out_dtype": frozenset({torch.bfloat16}),
        },
    )
    reference_spec = KernelSpec(
        name="unit_reference_mm",
        family="gemm",
        mode="mm",
        solution="torch",
        format_signatures=frozenset({signature}),
    )
    out_shapes: list[tuple[int, ...]] = []

    def kernel(**kwargs):
        out_shapes.append(tuple(kwargs["out"].shape))
        kwargs["out"].copy_(kwargs["A"] @ kwargs["B"].T)
        return kwargs["out"]

    KernelRegistry.get().register(candidate_spec, kernel)
    KernelRegistry.get().register(reference_spec, kernel)

    class InputGenerator:
        def generate(self, *, M, N, K):
            return {
                "A": torch.ones((M, K), dtype=torch.bfloat16),
                "B": torch.ones((N, K), dtype=torch.bfloat16),
                "A_scales": None,
                "B_scales": None,
                "out_dtype": torch.bfloat16,
                "alpha": None,
                "block_size": None,
            }

    monkeypatch.setattr(
        gemm_generator,
        "get_input_generator",
        lambda *_args, **_kwargs: InputGenerator(),
    )
    monkeypatch.setattr(gemm_generator, "load_builtin_kernels", lambda: None)
    # The harness routes quant="none" through prepare_mm to the dense generator,
    # whose traits must satisfy the candidate's problem filter.
    result = KernelBenchmarkHarness(
        FakeTimer(), platform_provider=lambda: mi350_platform
    ).run(
        _gemm_mm_request(
            _dense_mm_parameters(
                M=4,
                N=3,
                K=8,
                validation={"runs": 1, "atol": 0.0, "rtol": 0.0},
            ),
            registration="unit_candidate_mm",
        ),
        measurement_blocks=3,
    )

    assert result.status is BenchmarkStatus.SUCCESS, result.to_dict()
    assert result.registration_name == "unit_candidate_mm"
    assert result.correctness is not None
    assert result.correctness["passed"] is True
    assert set(out_shapes) == {(4, 3)}


@pytest.mark.parametrize(
    "updates",
    [{"out_dtype": "bfloat16"}, {"out_dtype": "float16"}],
)
def test_dense_mm_rejects_unsupported_output_dtype(mi350_platform, updates):
    with pytest.raises(BenchmarkCaseError, match="out_dtype") as raised:
        gemm_generator.prepare_mm(
            _gemm_mm_request(_dense_mm_parameters(**updates)), mi350_platform
        )
    assert raised.value.status is BenchmarkStatus.INVALID_CASE


def test_dense_mm_times_fp32_output_of_bf16_inputs(
    mi350_platform,
    fresh_registry,
    monkeypatch,
):
    _ = fresh_registry
    signature = format_signature(
        a=dense_tensor_format(torch.bfloat16),
        b=dense_tensor_format(torch.bfloat16),
    )
    spec = KernelSpec(
        name="unit_fp32_out_mm",
        family="gemm",
        mode="mm",
        solution="torch",
        format_signatures=frozenset({signature}),
        traits={"out_dtype": frozenset({torch.float32})},
    )
    calls: list[tuple[torch.dtype, torch.dtype]] = []

    def kernel(**kwargs):
        calls.append((kwargs["out_dtype"], kwargs["out"].dtype))
        kwargs["out"].copy_(kwargs["A"].float() @ kwargs["B"].float().T)
        return kwargs["out"]

    KernelRegistry.get().register(spec, kernel)
    input_traits = []

    class InputGenerator:
        def generate(self, *, M, N, K):
            return {
                "A": torch.ones((M, K), dtype=torch.bfloat16),
                "B": torch.ones((N, K), dtype=torch.bfloat16),
                "A_scales": None,
                "B_scales": None,
                "out_dtype": next(iter(input_traits[-1]["out_dtype"])),
                "alpha": None,
                "block_size": None,
            }

    def get_input_generator(*_args, traits, **_kwargs):
        input_traits.append(traits)
        return InputGenerator()

    monkeypatch.setattr(gemm_generator, "get_input_generator", get_input_generator)
    monkeypatch.setattr(gemm_generator, "load_builtin_kernels", lambda: None)
    result = KernelBenchmarkHarness(
        FakeTimer(), platform_provider=lambda: mi350_platform
    ).run(
        _gemm_mm_request(
            _dense_mm_parameters(M=4, N=3, K=8, out_dtype="float32"),
            registration="unit_fp32_out_mm",
        ),
        measurement_blocks=3,
    )

    assert result.status is BenchmarkStatus.SUCCESS, result.to_dict()
    assert result.parameters["out_dtype"] == "float32"
    assert input_traits[-1]["out_dtype"] == frozenset({torch.float32})
    assert set(calls) == {(torch.float32, torch.float32)}


@pytest.mark.parametrize(
    "parameters, match",
    [
        (
            {"batch": 12, "M": 1, "N": 512, "K": 128, "extra": 1},
            "Unknown",
        ),
        ({"batch": 0, "M": 1, "N": 512, "K": 128}, "batch"),
        (
            {"batch": 12, "M": 1, "N": 512, "K": 128, "dtype": "float16"},
            "dtype",
        ),
    ],
)
def test_dense_bmm_rejects_invalid_generator_parameters(
    mi350_platform, parameters, match
):
    request = BenchmarkRequest(
        family="gemm",
        mode="bmm",
        parameters=parameters,
        solution=None,
        registration=None,
        cold_cache=True,
        seed=42,
    )

    with pytest.raises(BenchmarkCaseError, match=match) as raised:
        gemm_generator.prepare_dense_bmm(request, mi350_platform)

    assert raised.value.status is BenchmarkStatus.INVALID_CASE


def test_dense_bmm_validation_configuration_is_opt_in() -> None:
    assert gemm_generator._parse_validation(None, dtype=torch.bfloat16, K=128) is None
    assert gemm_generator._parse_validation({}, dtype=torch.bfloat16, K=128) == {
        "runs": 5,
        "atol": 0.015,
        "rtol": 0.015,
    }
    assert gemm_generator._parse_validation(
        {"runs": 3, "atol": 0.02, "rtol": 0.01},
        dtype=torch.bfloat16,
        K=128,
    ) == {"runs": 3, "atol": 0.02, "rtol": 0.01}


@pytest.mark.parametrize(
    ("validation", "match"),
    [
        ({"runs": 0}, "positive integer"),
        ({"rtol": float("inf")}, "finite and nonnegative"),
        ({"atol": -1.0}, "finite and nonnegative"),
        ({"unexpected": 1}, "Unknown"),
    ],
)
def test_dense_bmm_rejects_invalid_validation_configuration(validation, match):
    with pytest.raises(BenchmarkCaseError, match=match) as raised:
        gemm_generator._parse_validation(
            validation,
            dtype=torch.bfloat16,
            K=128,
        )

    assert raised.value.status is BenchmarkStatus.INVALID_CASE


@pytest.mark.parametrize("corrupt", [False, True])
def test_dense_bmm_uses_registered_reference_for_local_correctness(
    mi350_platform,
    fresh_registry,
    monkeypatch,
    corrupt,
):
    _ = fresh_registry
    signature = format_signature(
        a=dense_tensor_format(torch.bfloat16),
        b=dense_tensor_format(torch.bfloat16),
    )
    candidate_spec = KernelSpec(
        name="unit_candidate_bmm",
        family="gemm",
        mode="bmm",
        solution="unit",
        format_signatures=frozenset({signature}),
    )
    reference_spec = KernelSpec(
        name="unit_reference_bmm",
        family="gemm",
        mode="bmm",
        solution="torch",
        format_signatures=frozenset({signature}),
    )
    calls = {"candidate": 0, "reference": 0}
    candidate_inputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    reference_inputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    seeds: list[int] = []

    def product(kwargs):
        return torch.bmm(
            kwargs["A"].float(),
            kwargs["B"].float().transpose(1, 2),
        ).to(torch.bfloat16)

    def candidate(**kwargs):
        calls["candidate"] += 1
        candidate_inputs.append((kwargs["A"], kwargs["B"], kwargs["out"]))
        output = product(kwargs)
        if corrupt:
            output.add_(1)
        kwargs["out"].copy_(output)
        return kwargs["out"]

    def reference(**kwargs):
        calls["reference"] += 1
        reference_inputs.append((kwargs["A"], kwargs["B"], kwargs["out"]))
        kwargs["out"].copy_(product(kwargs))
        return kwargs["out"]

    KernelRegistry.get().register(candidate_spec, candidate)
    KernelRegistry.get().register(reference_spec, reference)

    class InputGenerator:
        def __init__(self, seed):
            self.seed = seed

        def generate(self, *, batch, M, N, K):
            value = float(self.seed + 1)
            A = torch.full((batch, M, K), value, dtype=torch.bfloat16)
            B = torch.ones((batch, K, N), dtype=torch.bfloat16)
            return {"A": A, "B": B.transpose(1, 2), "out_dtype": torch.bfloat16}

    def get_generator(*_args, seed, **_kwargs):
        seeds.append(seed)
        return InputGenerator(seed)

    monkeypatch.setattr(gemm_generator, "get_input_generator", get_generator)
    monkeypatch.setattr(gemm_generator, "load_builtin_kernels", lambda: None)
    timer = FakeTimer()
    result = KernelBenchmarkHarness(
        timer, platform_provider=lambda: mi350_platform
    ).run(
        BenchmarkRequest(
            family="gemm",
            mode="bmm",
            parameters={
                "batch": 2,
                "M": 1,
                "N": 4,
                "K": 8,
                "dtype": "bfloat16",
                "validation": {"runs": 2, "atol": 0.0, "rtol": 0.0},
            },
            solution=None,
            registration=candidate_spec.name,
            cold_cache=True,
            seed=7,
        ),
        measurement_blocks=3,
    )

    assert seeds == [7, 8, 9]
    assert calls["reference"] == 2
    for candidate_args, reference_args in zip(
        candidate_inputs[:2], reference_inputs, strict=True
    ):
        assert candidate_args[0] is reference_args[0]
        assert candidate_args[1] is reference_args[1]
        assert candidate_args[2] is not reference_args[2]
    assert result.correctness is not None
    assert result.correctness["outputs"][0]["validator"] == "close"
    if corrupt:
        assert result.status is BenchmarkStatus.CORRECTNESS_FAILURE
        assert result.correctness["passed"] is False
        assert calls["candidate"] == 2
        assert timer.calls == 0
    else:
        assert result.status is BenchmarkStatus.SUCCESS
        assert result.correctness["passed"] is True
        assert calls["candidate"] == 3
        assert timer.calls == 1


@pytest.mark.parametrize("register_incompatible_reference", [False, True])
def test_dense_bmm_validation_requires_a_compatible_registered_reference(
    mi350_platform,
    fresh_registry,
    monkeypatch,
    register_incompatible_reference,
):
    _ = fresh_registry
    signature = format_signature(
        a=dense_tensor_format(torch.bfloat16),
        b=dense_tensor_format(torch.bfloat16),
    )
    candidate_spec = KernelSpec(
        name="unit_candidate_without_reference",
        family="gemm",
        mode="bmm",
        solution="unit",
        format_signatures=frozenset({signature}),
    )
    KernelRegistry.get().register(
        candidate_spec,
        lambda **kwargs: kwargs["out"],
    )
    if register_incompatible_reference:
        reference_spec = KernelSpec(
            name="unit_incompatible_reference",
            family="gemm",
            mode="bmm",
            solution="torch",
            format_signatures=frozenset({signature}),
            traits={"m": frozenset({99})},
        )
        KernelRegistry.get().register(
            reference_spec,
            lambda **kwargs: kwargs["out"],
        )

    class InputGenerator:
        def generate(self, *, batch, M, N, K):
            A = torch.ones((batch, M, K), dtype=torch.bfloat16)
            B = torch.ones((batch, K, N), dtype=torch.bfloat16).transpose(1, 2)
            return {"A": A, "B": B, "out_dtype": torch.bfloat16}

    monkeypatch.setattr(
        gemm_generator,
        "get_input_generator",
        lambda *_args, **_kwargs: InputGenerator(),
    )
    monkeypatch.setattr(gemm_generator, "load_builtin_kernels", lambda: None)
    timer = FakeTimer()

    result = KernelBenchmarkHarness(
        timer, platform_provider=lambda: mi350_platform
    ).run(
        BenchmarkRequest(
            family="gemm",
            mode="bmm",
            parameters={
                "batch": 2,
                "M": 1,
                "N": 4,
                "K": 8,
                "dtype": "bfloat16",
                "validation": {"runs": 1},
            },
            solution=None,
            registration=candidate_spec.name,
            cold_cache=True,
            seed=42,
        ),
        measurement_blocks=3,
    )

    assert result.status is BenchmarkStatus.REGISTRATION_MISSING
    assert result.error_phase == "preparation"
    assert "No compatible registered reference" in (result.error_message or "")
    assert timer.calls == 0


def test_exact_dense_bmm_rejects_incompatible_shape(
    mi350_platform,
    fresh_registry,
    monkeypatch,
):
    _ = fresh_registry
    signature = format_signature(
        a=dense_tensor_format(torch.bfloat16),
        b=dense_tensor_format(torch.bfloat16),
    )
    spec = KernelSpec(
        name="unit_exact_bmm",
        family="gemm",
        mode="bmm",
        solution="unit",
        format_signatures=frozenset({signature}),
        traits={
            "batch": frozenset({12}),
            "m": frozenset({1}),
            "n": frozenset({512}),
            "k": frozenset({128}),
        },
    )
    KernelRegistry.get().register(spec, lambda **_kwargs: None)
    monkeypatch.setattr(gemm_generator, "load_builtin_kernels", lambda: None)

    result = KernelBenchmarkHarness(
        FakeTimer(), platform_provider=lambda: mi350_platform
    ).run(
        BenchmarkRequest(
            family="gemm",
            mode="bmm",
            parameters={"batch": 12, "M": 2, "N": 512, "K": 128},
            solution=None,
            registration="unit_exact_bmm",
            cold_cache=True,
            seed=42,
        ),
        measurement_blocks=3,
    )

    assert result.status is BenchmarkStatus.INVALID_CASE
    assert result.registration_name is None
    assert "does not support parameters" in (result.error_message or "")


@pytest.mark.parametrize("solution", ["unit", "missing"])
def test_dense_bmm_selection_miss_is_not_applicable(
    mi350_platform,
    fresh_registry,
    monkeypatch,
    solution,
):
    _ = fresh_registry
    signature = format_signature(
        a=dense_tensor_format(torch.bfloat16),
        b=dense_tensor_format(torch.bfloat16),
    )
    spec = KernelSpec(
        name="unit_solution_bmm",
        family="gemm",
        mode="bmm",
        solution="unit",
        format_signatures=frozenset({signature}),
        traits={"m": frozenset({1})},
    )
    KernelRegistry.get().register(spec, lambda **_kwargs: None)
    monkeypatch.setattr(gemm_generator, "load_builtin_kernels", lambda: None)

    result = KernelBenchmarkHarness(
        FakeTimer(), platform_provider=lambda: mi350_platform
    ).run(
        BenchmarkRequest(
            family="gemm",
            mode="bmm",
            parameters={"batch": 12, "M": 2, "N": 512, "K": 128},
            solution=solution,
            registration=None,
            cold_cache=True,
            seed=42,
        ),
        measurement_blocks=3,
    )

    assert result.status is BenchmarkStatus.NOT_APPLICABLE
    assert "No kernel found" in (result.error_message or "")


@pytest.mark.parametrize(
    ("selection", "selection_mode"),
    [
        ({"solution": None, "registration": None}, "normal"),
        ({"solution": "gluon", "registration": None}, "solution"),
        (
            {"solution": None, "registration": "gluon_bmm_a16w16_gfx950"},
            "registration",
        ),
    ],
)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU is required")
def test_dense_bmm_gluon_registration_graph_replay(selection, selection_mode):
    platform = current_platform()
    if not platform.is_cdna4:
        pytest.skip("Gluon dense BMM benchmark requires an AMD CDNA4 GPU")

    harness = KernelBenchmarkHarness(
        GraphTimer(
            GraphBenchmarkConfig(
                eager_warmup_iterations=2,
                replay_warmup_iterations=1,
            )
        ),
        platform_provider=current_platform,
    )
    result = harness.run(
        BenchmarkRequest(
            family="gemm",
            mode="bmm",
            parameters={
                "batch": 12,
                "M": 1,
                "N": 512,
                "K": 128,
                "dtype": "bfloat16",
                "validation": {"runs": 3},
            },
            cold_cache=True,
            seed=42,
            **selection,
        ),
        measurement_blocks=7,
    )

    assert result.status is BenchmarkStatus.SUCCESS, result.to_dict()
    assert result.registration_name == "gluon_bmm_a16w16_gfx950"
    assert result.solution == "gluon"
    assert result.selection_mode == selection_mode
    assert result.measurement_blocks == 7
    assert result.median_us is not None and result.median_us > 0.0
    assert all(sample > 0.0 for sample in result.samples_us)
    assert result.correctness is not None
    assert result.correctness["passed"] is True
    assert result.correctness["runs"] == 3


def _grouped_projection_request(**updates) -> BenchmarkRequest:
    parameters = {
        "groups": 2,
        "M": 3,
        "N": 8,
        "K": 16,
        "x_token_stride": 64,
        "dtype": "bfloat16",
    }
    parameters.update(updates)
    return BenchmarkRequest(
        family="gemm",
        mode="grouped_bf16_projection",
        parameters=parameters,
        solution=None,
        registration=None,
        cold_cache=True,
        seed=42,
    )


def _cpu_random_tensors(_seed, dtype, *shapes):
    return [torch.zeros(shape, dtype=dtype) for shape in shapes]


@pytest.mark.parametrize(
    ("updates", "match"),
    [
        ({"extra": 1}, "Unknown"),
        ({"groups": 0}, "groups"),
        ({"x_token_stride": 31}, "x_token_stride"),
        ({"dtype": "float16"}, "dtype"),
    ],
)
def test_grouped_bf16_projection_rejects_invalid_parameters(updates, match):
    with pytest.raises(BenchmarkCaseError, match=match):
        gemm_generator.prepare_grouped_bf16_projection(
            _grouped_projection_request(**updates), None
        )


@pytest.mark.parametrize("x_token_stride", [32, 128])
def test_grouped_bf16_projection_selection_matches_operation_api(
    monkeypatch, x_token_stride
):
    from tokenspeed_kernel.ops import gemm as gemm_ops

    captured = {}

    def capture_operation(_family, _mode, signature, *, traits, **_kwargs):
        captured["operation"] = (signature, traits)
        raise RuntimeError("selection captured")

    def capture_generator(_request, _platform, signature, traits, _shape):
        captured["generator"] = (signature, traits)
        raise RuntimeError("selection captured")

    monkeypatch.setattr(gemm_ops, "select_kernel", capture_operation)
    monkeypatch.setattr(gemm_generator, "_random_tensors", _cpu_random_tensors)
    monkeypatch.setattr(gemm_generator, "load_builtin_kernels", lambda: None)
    monkeypatch.setattr(gemm_generator, "_select_registration", capture_generator)

    rows = torch.zeros((3, x_token_stride), dtype=torch.bfloat16)
    x = rows[:, :32].unflatten(1, (2, 16))
    weight = torch.zeros((2, 8, 16), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="selection captured"):
        gemm_ops.grouped_bf16_projection(x, weight, None, None)
    with pytest.raises(RuntimeError, match="selection captured"):
        gemm_generator.prepare_grouped_bf16_projection(
            _grouped_projection_request(x_token_stride=x_token_stride), None
        )

    assert captured["generator"] == captured["operation"]


def test_grouped_bf16_projection_times_strided_view_without_out(
    mi350_platform, monkeypatch
):
    spec = KernelSpec(
        name="unit_grouped_projection",
        family="gemm",
        mode="grouped_bf16_projection",
        solution="unit",
        format_signatures=frozenset(),
        traits={},
    )
    calls = []
    monkeypatch.setattr(gemm_generator, "_random_tensors", _cpu_random_tensors)
    monkeypatch.setattr(gemm_generator, "load_builtin_kernels", lambda: None)
    monkeypatch.setattr(
        gemm_generator,
        "_select_registration",
        lambda *_args: (spec, lambda *args: calls.append(args)),
    )

    prepared = gemm_generator.prepare_grouped_bf16_projection(
        _grouped_projection_request(), mi350_platform
    )
    prepared.invocation.invoke()

    ((x, weight, out),) = calls
    assert x.shape == (3, 2, 16)
    assert x.stride() == (64, 16, 1)
    assert weight.shape == (2, 8, 16)
    assert weight.is_contiguous()
    assert out is None
    assert prepared.parameters["x_token_stride"] == 64


@pytest.mark.parametrize(
    ("updates", "match"),
    [
        ({"form": "fused"}, "form"),
        ({"quantize_output": 1}, "quantize_output"),
    ],
)
def test_grouped_bf16_projection_rejects_invalid_forms(updates, match):
    with pytest.raises(BenchmarkCaseError, match=match):
        gemm_generator.prepare_grouped_bf16_projection(
            _grouped_projection_request(**updates), None
        )


def _seeded_cpu_tensors(seed, dtype, *shapes):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randn(shape, generator=generator).to(dtype) for shape in shapes]


def _grouped_projection_spec():
    return KernelSpec(
        name="unit_grouped_projection",
        family="gemm",
        mode="grouped_bf16_projection",
        solution="unit",
        format_signatures=frozenset(),
        traits={},
    )


@requires("tokenspeed_kernel.numerics.torch.gemm", "grouped_bf16_bmm_copy")
@pytest.mark.parametrize("form", ["copy", "direct"])
def test_grouped_bf16_projection_forms_time_the_torch_bodies(
    mi350_platform, monkeypatch, form
):
    monkeypatch.setattr(gemm_generator, "_random_tensors", _seeded_cpu_tensors)
    monkeypatch.setattr(gemm_generator, "load_builtin_kernels", lambda: None)
    monkeypatch.setattr(
        gemm_generator,
        "_select_registration",
        lambda *_args: (
            _grouped_projection_spec(),
            lambda x, weight, out: torch.einsum("tgd,grd->tgr", x, weight),
        ),
    )

    prepared = gemm_generator.prepare_grouped_bf16_projection(
        _grouped_projection_request(form=form), mi350_platform
    )
    result = prepared.invocation.invoke()
    registered = gemm_generator.prepare_grouped_bf16_projection(
        _grouped_projection_request(), mi350_platform
    ).invocation.invoke()

    assert result.shape == (3, 2, 8)
    assert result.is_contiguous()
    torch.testing.assert_close(result, registered)
    assert prepared.parameters["form"] == form
    assert prepared.parameters["quantize_output"] is False


@pytest.mark.parametrize(
    "form",
    [
        "registered",
        pytest.param(
            "copy",
            marks=requires(
                "tokenspeed_kernel.numerics.torch.gemm", "grouped_bf16_bmm_copy"
            ),
        ),
        pytest.param(
            "direct",
            marks=requires(
                "tokenspeed_kernel.numerics.torch.gemm", "grouped_bf16_bmm_direct"
            ),
        ),
    ],
)
def test_grouped_bf16_projection_quantizes_output_as_wo_b_input(
    mi350_platform, monkeypatch, form
):
    from tokenspeed_kernel.ops import gemm as gemm_ops
    from tokenspeed_kernel.ops import quantization as quantization_ops

    calls = []
    monkeypatch.setattr(gemm_generator, "_random_tensors", _seeded_cpu_tensors)
    monkeypatch.setattr(gemm_generator, "load_builtin_kernels", lambda: None)
    monkeypatch.setattr(
        gemm_generator,
        "_select_registration",
        lambda *_args: (
            _grouped_projection_spec(),
            lambda x, weight, out: calls.append(("registered", x.shape)),
        ),
    )
    monkeypatch.setattr(
        gemm_ops,
        "grouped_bf16_projection_quantize_fp8",
        lambda x, weight: calls.append(("operation", x.shape, weight.shape)),
    )
    monkeypatch.setattr(
        quantization_ops,
        "quantize_fp8",
        lambda projected, **kwargs: calls.append(("quantize", projected.shape, kwargs)),
    )

    prepared = gemm_generator.prepare_grouped_bf16_projection(
        _grouped_projection_request(form=form, quantize_output=True), mi350_platform
    )
    prepared.invocation.invoke()

    if form == "registered":
        assert calls == [("operation", (3, 2, 16), (2, 8, 16))]
    else:
        ((kind, shape, kwargs),) = calls
        assert (kind, shape) == ("quantize", (3, 16))
        assert kwargs == {
            "granularity": "token_group",
            "group_size": 32,
            "scale_encoding": "ue8m0",
            "enable_pdl": False,
            "override": None,
            "solution": None,
        }
    assert prepared.parameters["quantize_output"] is True


def _grouped_fp8_request(**updates) -> BenchmarkRequest:
    parameters = {"groups": 2, "M": 3, "N": 64, "K": 128}
    parameters.update(updates)
    return _gemm_request("grouped_fp8_projection", parameters)


@pytest.mark.parametrize(
    ("updates", "match"),
    [
        ({"extra": 1}, "Unknown"),
        ({"groups": 0}, "groups"),
        ({"K": 100}, "K must hold"),
        ({"quantize_output": 1}, "quantize_output"),
        ({"quantize_input": "yes"}, "quantize_input"),
        ({"decode_config": [1, 2, 3]}, "decode_config"),
        ({"M": 1025, "decode_config": [128] * 3 + [1, 4, 4, 1, 8]}, "1,024"),
    ],
)
def test_grouped_fp8_projection_rejects_invalid_parameters(updates, match):
    with pytest.raises(BenchmarkCaseError, match=match):
        gemm_generator.prepare_grouped_fp8_projection(
            _grouped_fp8_request(**updates), None
        )


def _grouped_fp8_stubs(monkeypatch):
    """CPU stand-ins: seeded tensors, the quantizer, the selection, the
    weight preparation and both projection operations, all recorded."""
    from tokenspeed_kernel.ops import gemm as gemm_ops
    from tokenspeed_kernel.ops import quantization as quantization_ops

    calls = []
    monkeypatch.setattr(gemm_generator, "_random_tensors", _seeded_cpu_tensors)
    monkeypatch.setattr(gemm_generator, "load_builtin_kernels", lambda: None)

    def select(request, _platform, signature, traits, shape):
        calls.append(("select", request.mode, traits["scale_dtype"], shape))
        return _grouped_projection_spec(), None

    def quantize(rows, **kwargs):
        calls.append(("quantize", rows.shape, kwargs["group_size"]))
        return (
            rows.to(torch.float8_e4m3fn),
            torch.full((rows.shape[0], rows.shape[1] // 32), 127, dtype=torch.uint8),
        )

    monkeypatch.setattr(gemm_generator, "_select_registration", select)
    monkeypatch.setattr(quantization_ops, "quantize_fp8", quantize)
    monkeypatch.setattr(
        gemm_ops,
        "prepare_grouped_fp8_projection",
        lambda weight, scales, groups: calls.append(
            ("prepare", weight.dtype, scales.shape, groups)
        )
        or scales.clone(),
    )
    monkeypatch.setattr(
        gemm_ops,
        "grouped_fp8_projection",
        lambda x, xs, w, ws, out: calls.append(("bf16", x.shape, xs.shape, w.shape)),
    )
    monkeypatch.setattr(
        gemm_ops,
        "grouped_fp8_projection_quantize_fp8",
        lambda x, xs, w, ws: calls.append(("fp8", x.shape, xs.shape, w.shape)),
    )
    return calls


@pytest.mark.parametrize("quantize_output", [False, True])
@pytest.mark.parametrize("quantize_input", [False, True])
def test_grouped_fp8_projection_times_the_operation_the_model_calls(
    mi350_platform, monkeypatch, quantize_output, quantize_input
):
    calls = _grouped_fp8_stubs(monkeypatch)
    prepared = gemm_generator.prepare_grouped_fp8_projection(
        _grouped_fp8_request(
            quantize_output=quantize_output, quantize_input=quantize_input
        ),
        mi350_platform,
    )
    shape = {"groups": 2, "M": 3, "N": 64, "K": 128}
    mode = "grouped_fp8_projection_fp8" if quantize_output else "grouped_fp8_projection"
    assert calls[:3] == [
        ("quantize", (3, 256), 32),
        ("select", mode, torch.uint8, shape),
        ("prepare", torch.float8_e4m3fn, (128, 4), 2),
    ]
    del calls[:]
    prepared.invocation.invoke()
    projection = (
        "fp8" if quantize_output else "bf16",
        (3, 2, 128),
        (3, 2, 4),
        (2, 64, 128),
    )
    expected = [("quantize", (3, 256), 32)] if quantize_input else []
    assert calls == expected + [projection]
    assert prepared.parameters["quantize_output"] is quantize_output
    assert prepared.parameters["quantize_input"] is quantize_input
    assert prepared.parameters["scale_dtype"] == "uint8"


@requires("tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8", "grouped")
def test_grouped_fp8_projection_forces_a_decode_tile_per_call(
    mi350_platform, monkeypatch
):
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import grouped

    calls = _grouped_fp8_stubs(monkeypatch)
    from tokenspeed_kernel.ops import gemm as gemm_ops

    seen = []
    monkeypatch.setattr(
        gemm_ops,
        "grouped_fp8_projection_quantize_fp8",
        lambda *args: seen.append(grouped.grouped_decode_config(450, 8, 1024, 4096)),
    )
    tile = [64, 128, 256, 1, 4, 3, 1, 8]
    served = grouped.grouped_decode_config(450, 8, 1024, 4096)
    prepared = gemm_generator.prepare_grouped_fp8_projection(
        _grouped_fp8_request(
            groups=8, M=450, N=1024, K=4096, quantize_output=True, decode_config=tile
        ),
        mi350_platform,
    )
    assert grouped.grouped_decode_config(450, 8, 1024, 4096) == served
    prepared.invocation.invoke()
    assert seen == [tuple(tile)]
    assert grouped.grouped_decode_config(450, 8, 1024, 4096) == served
    assert prepared.parameters["decode_config"] == tile
    assert calls


def _router_request(**updates) -> BenchmarkRequest:
    return BenchmarkRequest(
        family="gemm",
        mode="prepared_fp32_router_gemv",
        parameters={
            "M": 4,
            "N": 256,
            "K": 1024,
            "multiplier": 2.0,
            "dtype": "float32",
            **updates,
        },
        solution=None,
        registration=None,
        cold_cache=True,
        seed=42,
    )


@pytest.mark.parametrize(
    ("updates", "match"),
    [
        ({"dtype": "bfloat16"}, "float32"),
        ({"multiplier": 2}, "multiplier"),
        ({"extra": 1}, "Unknown"),
    ],
)
def test_prepared_router_gemv_rejects_invalid_parameters(updates, match):
    with pytest.raises(BenchmarkCaseError, match=match):
        gemm_generator.prepare_prepared_fp32_router_gemv(
            _router_request(**updates), None
        )


def test_prepared_router_gemv_refuses_exact_registration():
    request = BenchmarkRequest(
        family="gemm",
        mode="prepared_fp32_router_gemv",
        parameters=_router_request().parameters,
        solution=None,
        registration="triton_prepared_fp32_router_gemv",
        cold_cache=True,
        seed=42,
    )
    with pytest.raises(BenchmarkCaseError, match="solution instead"):
        gemm_generator.prepare_prepared_fp32_router_gemv(request, None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU is required")
def test_prepared_router_gemv_runs_through_harness():
    result = KernelBenchmarkHarness(
        GraphTimer(
            GraphBenchmarkConfig(eager_warmup_iterations=1, replay_warmup_iterations=1)
        ),
        platform_provider=current_platform,
    ).run(_router_request(), measurement_blocks=3)

    assert result.status is BenchmarkStatus.SUCCESS, result.to_dict()
    spec = KernelRegistry.get().get_by_name(result.registration_name)
    assert (spec.family, spec.mode) == ("gemm", "prepared_fp32_router_gemv")


@pytest.mark.parametrize(
    ("value", "match"),
    [
        ([8192], "two positive integers"),
        ([8192, 0], "two positive integers"),
        ("8192,1280", "two positive integers"),
        ([256, 512], "another weight shape"),
    ],
)
def test_mxfp8_mm_rejects_invalid_decode_configs_from(mi350_platform, value, match):
    request = _gemm_mm_request(_mxfp8_parameters(decode_configs_from=value))
    with pytest.raises(BenchmarkCaseError, match=match):
        gemm_generator.prepare_mxfp8_mm(request, mi350_platform)


@pytest.mark.parametrize(
    ("updates", "match"),
    [
        ({"decode_config": [128, 64, 128, 2, 1, 3, 1]}, "8 positive integers"),
        ({"decode_config": [128, 64, 128, 2, 1, 3, 1, True]}, "8 positive"),
        ({"M": 1025, "decode_config": [128, 64, 128, 2, 1, 3, 1, 8]}, "1,024"),
        ({"M": 600, "large_tile_config": [128, 256]}, "3 positive integers"),
        ({"M": 600, "large_tile_config": [64, 256, 1]}, "128 or 256"),
        ({"M": 600, "large_tile_config": [256, 64, 1]}, "64 and 128"),
        ({"M": 600, "large_tile_config": [32, 128, 1]}, "128 or 256"),
        ({"M": 256, "large_tile_config": [128, 256, 1]}, "above 256"),
        (
            {
                "M": 600,
                "large_tile_config": [128, 256, 1],
                "decode_config": [128, 64, 128, 2, 1, 3, 1, 8],
            },
            "mutually exclusive",
        ),
        (
            {"M": 600, "large_tile_config": [128, 256, 1], "block_size": [128, 128]},
            "block_size",
        ),
    ],
)
def test_mxfp8_mm_rejects_invalid_forced_configs(mi350_platform, updates, match):
    request = _gemm_mm_request(_mxfp8_parameters(**updates))
    with pytest.raises(BenchmarkCaseError, match=match):
        gemm_generator.prepare_mxfp8_mm(request, mi350_platform)


@requires("tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm", "_NATIVE_TUNED_CONFIGS")
def test_mxfp8_forced_configs_install_and_restore_the_served_tables(mi350_platform):
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import decode
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import mm as mxfp8_mm

    shape = (1792, 5120)
    served_decode = dict(decode._DECODE_CONFIGS[shape])
    served_native = mxfp8_mm._NATIVE_TUNED_CONFIGS.get(shape)
    config = (128, 64, 128, 2, 1, 3, 1, 8)
    with gemm_generator._mxfp8_config_alias(*shape, 600, ("decode_config", config)):
        assert decode._DECODE_CONFIGS[shape][768] == config
        assert decode._DECODE_CONFIGS[shape][512] == served_decode[512]
        assert decode.supports_gluon_mm_mxfp8_decode_gfx950(600, *shape)
        assert decode._choose_config(600, *shape, False) == config
    assert decode._DECODE_CONFIGS[shape] == served_decode
    with gemm_generator._mxfp8_config_alias(
        *shape, 384, ("large_tile_config", (128, 256, 2))
    ):
        assert not decode.supports_gluon_mm_mxfp8_decode_gfx950(384, *shape)
        assert decode.supports_gluon_mm_mxfp8_decode_gfx950(256, *shape)
        assert mxfp8_mm._native_launch_config(384, *shape) == (128, 256, 2)
        assert mxfp8_mm._native_launch_config(385, *shape).block_m == 256
    assert decode._DECODE_CONFIGS[shape] == served_decode
    assert mxfp8_mm._NATIVE_TUNED_CONFIGS.get(shape) == served_native


@requires(
    "tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.dep8_regions",
    "DEP8_PRESHUFFLED_DECODE_CONFIGS",
)
def test_mxfp8_forced_configs_take_the_dep8_decode_ext_entries(
    mi350_platform, monkeypatch
):
    """D2x (r3-gemm): with TOKENSPEED_DSV41_MXFP8_DECODE_EXT forced, a forced
    decode config replaces the extension's entries of its bucket too (so at
    513-768 rows it runs on the preshuffled weight); a forced large tile
    removes them, so the large tile takes the rows; both restore the served
    tables."""
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import decode, dep8_regions
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import mm as mxfp8_mm

    monkeypatch.setattr(dep8_regions, "DECODE_EXT_FORCED", True)
    shape = (4096, 1280)
    served = {
        name: dict(getattr(dep8_regions, name)[shape])
        for name in (
            "DEP8_PRESHUFFLED_DECODE_CONFIGS",
            "DEP8_EXT_DECODE_CONFIGS",
        )
    }
    assert decode._choose_preshuffled_config(600, *shape) == (
        served["DEP8_PRESHUFFLED_DECODE_CONFIGS"][768]
    )
    config = (128, 128, 256, 1, 8, 2, 1, 8)
    with gemm_generator._mxfp8_config_alias(*shape, 600, ("decode_config", config)):
        assert decode._choose_preshuffled_config(600, *shape) == config
        assert decode._choose_config(600, *shape, False) == config
        assert decode.supports_gluon_mm_mxfp8_decode_gfx950(600, *shape)
    with gemm_generator._mxfp8_config_alias(
        *shape, 600, ("large_tile_config", (128, 128, 1))
    ):
        assert decode._choose_preshuffled_config(600, *shape) is None
        assert not decode.supports_gluon_mm_mxfp8_decode_gfx950(600, *shape)
        assert tuple(mxfp8_mm._native_launch_config(600, *shape)) == (128, 128, 1)
    for name, table in served.items():
        assert getattr(dep8_regions, name)[shape] == table
    # wo_b's row-major 512 bucket (no preshuffled entry).
    shape = (5120, 8192)
    served_ext = dict(dep8_regions.DEP8_EXT_DECODE_CONFIGS[shape])
    assert decode._choose_config(426, *shape, False) == served_ext[512]
    config = (128, 128, 128, 2, 4, 4, 2, 8)
    with gemm_generator._mxfp8_config_alias(*shape, 426, ("decode_config", config)):
        assert decode._choose_config(426, *shape, False) == config
    with gemm_generator._mxfp8_config_alias(
        *shape, 426, ("large_tile_config", (128, 256, 3))
    ):
        assert not decode.supports_gluon_mm_mxfp8_decode_gfx950(426, *shape)
        assert tuple(mxfp8_mm._native_launch_config(426, *shape)) == (128, 256, 3)
    assert dep8_regions.DEP8_EXT_DECODE_CONFIGS[shape] == served_ext


@requires("tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm", "supports_native_tile")
@pytest.mark.parametrize(
    "tile", [[128, 128, 1], [256, 128, 2], [128, 64, 1], [64, 64, 1], [64, 128, 1]]
)
def test_mxfp8_large_tile_config_takes_the_smaller_ue8m0_tiles(mi350_platform, tile):
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import mm as mxfp8_mm

    forced = gemm_generator._parse_mxfp8_forced_config(
        {"large_tile_config": tile}, 600, [1, 32]
    )
    assert forced == ("large_tile_config", tuple(tile))
    assert mxfp8_mm.supports_native_tile(*tile[:2])
    shape = (5120, 8192)
    with gemm_generator._mxfp8_config_alias(*shape, 600, forced):
        assert tuple(mxfp8_mm._native_launch_config(600, *shape)) == tuple(tile)


@requires("tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm", "_NATIVE_TUNED_CONFIGS")
def test_mxfp8_forced_config_does_not_reuse_or_leave_a_cached_selection(
    mi350_platform, monkeypatch
):
    from tokenspeed_kernel.registry import KernelRegistry

    registry = KernelRegistry.get()
    cleared = []
    monkeypatch.setattr(registry, "clear_cache", lambda: cleared.append(True))

    def fake_select(request, platform, signature, traits, shape):
        assert len(cleared) == 1  # cleared before the forced selection
        raise BenchmarkCaseError(BenchmarkStatus.INVALID_CASE, "stop here")

    monkeypatch.setattr(gemm_generator, "_select_registration", fake_select)
    request = _gemm_mm_request(
        _mxfp8_parameters(M=600, N=5120, K=8192, large_tile_config=[128, 256, 1])
    )
    with pytest.raises(BenchmarkCaseError, match="stop here"):
        gemm_generator.prepare_mxfp8_mm(request, mi350_platform)
    assert len(cleared) == 2  # and again when the forced tables are removed


def _dsv4_linear_fp32_request(registration=None, **updates):
    parameters = {"M": 450, "N": 384, "K": 5120, "dtype": "bfloat16"}
    parameters.update(updates)
    return _gemm_request("dsv4_linear_fp32", parameters, registration=registration)


@pytest.mark.parametrize(
    ("request_args", "match"),
    [
        ({"registration": "gluon_dsv4_linear_fp32_gfx950"}, "solution instead"),
        ({"extra": 1}, "Unknown"),
        ({"dtype": "float32"}, "dtype"),
        ({"gluon_config": "largest"}, "gluon_config must be one of"),
        ({"M": 0}, "positive integer"),
    ],
)
def test_dsv4_linear_fp32_rejects_invalid_parameters(request_args, match):
    with pytest.raises(BenchmarkCaseError, match=match):
        gemm_generator.prepare_dsv4_linear_fp32(
            _dsv4_linear_fp32_request(**request_args), None
        )


def test_dep8_dense_suite_times_the_dsv41_dep8_projections():
    """The DEP8 dense suite's MXFP8 cases are DeepSeek V4.1's per-GPU dense
    projections (whole weights: DEP8 replicates them; Engram's wkv on its two
    layers), each tuned-config
    alias names that projection's TP4 sibling, and its router cases are the
    384 x 5120 gate (cold caches, and a warm-cache series as the gate's
    activation arrives from the kernel before it)."""
    from pathlib import Path

    from tokenspeed_kernel.benchmark.ci import load_suite

    root = Path(__file__).resolve().parents[2] / "benchmarks/amd"
    suite = load_suite(root / "gfx950-dsv41-dep8-dense.json")
    shapes = {
        "wq_a_wkv": (1792, 5120),
        "wq_b": (32768, 1280),
        "wo_b": (5120, 8192),
        "idx_wq_b": (4096, 1280),
        "shared_gate_up": (4608, 5120),
        "shared_down": (5120, 2304),
        "dspark_main_proj": (5120, 15360),
        "dspark_context_wkv": (1536, 5120),
        "engram_wkv": (25600, 6144),
    }
    tp4 = {
        "wq_b": [8192, 1280],
        "wo_b": [5120, 2048],
        "shared_gate_up": [1152, 5120],
        "shared_down": [5120, 576],
    }
    modes = set()
    for case in suite.cases:
        parameters = case.request.parameters
        name = case.id.split("/", 1)[1].split("-m", 1)[0]
        modes.add(case.request.mode)
        if case.request.mode == "dsv4_linear_fp32":
            assert name == "router"
            # the served gate with warm caches (-warm) is the only cold_cache=False case
            assert case.request.cold_cache == (not case.id.endswith("-warm"))
            assert (parameters["N"], parameters["K"]) == (384, 5120)
            assert parameters.get("gluon_config", "served") == "served" or (
                parameters["M"] <= 512
            )
            continue
        assert (parameters["N"], parameters["K"]) == shapes[name]
        assert case.id.endswith(
            f"-m{parameters['M']}-n{parameters['N']}-k{parameters['K']}-mxfp8"
            + (
                "-decode-cfg-n{}-k{}".format(*parameters["decode_configs_from"])
                if "decode_configs_from" in parameters
                else ""
            )
        )
        if "decode_configs_from" in parameters:
            assert parameters["decode_configs_from"] == tp4[name]
            assert parameters["M"] <= 512
        assert case.request.registration is None
    assert modes == {"mm", "dsv4_linear_fp32"}


@pytest.mark.parametrize(
    "kernel_name,keyword",
    [
        ("gluon_mm_mxfp8_gfx950", "shuffled_B_scales"),
        ("gluon_mm_mxfp8_decode_gfx950", "B_preshuffled"),
        ("unit_other_mm", None),
    ],
)
def test_mxfp8_mm_served_weight_preparation_passes_the_served_operands(
    mi350_platform, fresh_registry, monkeypatch, kernel_name, keyword
):
    """weight_preparation "served" hands the selected kernel the operand a
    served MXFP8 linear prepares for it at load (mm's shuffled_B_scales for the
    large tile, decode_B as B_preshuffled for the decode kernel), and nothing
    to another kernel; the reference reads the canonical weight."""
    from tokenspeed_kernel.numerics.torch.gemm import torch_mm_fp8_blockscale
    from tokenspeed_kernel.ops import gemm as gemm_ops

    scale = ScaleFormat(
        storage_dtype=torch.uint8, granularity="block", block_shape=(1, 32)
    )
    signature = format_signature(
        a=tensor_format("mxfp8", torch.float8_e4m3fn, scale=scale),
        b=tensor_format("mxfp8", torch.float8_e4m3fn, scale=scale),
    )
    candidate_spec = KernelSpec(
        name=kernel_name,
        family="gemm",
        mode="mm",
        solution="unit",
        format_signatures=frozenset({signature}),
        traits={"out_inner_stride_one": frozenset({True})},
    )
    reference_spec = KernelSpec(
        name="unit_scaled_mm_reference",
        family="gemm",
        mode="mm",
        solution="torch",
        format_signatures=frozenset({signature}),
    )
    prepared: dict[str, list] = {"scales": [], "weight": []}

    def shuffled(weight, scales):
        prepared["scales"].append(weight.shape)
        return scales + 1

    def decode_weight(weight, scales):
        prepared["weight"].append(weight.shape)
        return weight.clone()

    monkeypatch.setattr(gemm_ops, "prepare_shuffled_mxfp8_weight_scales", shuffled)
    monkeypatch.setattr(gemm_ops, "prepare_mxfp8_decode_weight", decode_weight)
    seen: list[set[str]] = []

    def candidate(**inputs):
        seen.append(set(inputs))
        extra = {k: inputs.pop(k, None) for k in ("shuffled_B_scales", "B_preshuffled")}
        extra = {k: v for k, v in extra.items() if v is not None}
        if "shuffled_B_scales" in extra:
            assert torch.equal(extra["shuffled_B_scales"], inputs["B_scales"] + 1)
        if "B_preshuffled" in extra:
            assert torch.equal(
                extra["B_preshuffled"].view(torch.uint8), inputs["B"].view(torch.uint8)
            )
        return torch_mm_fp8_blockscale(**inputs)

    KernelRegistry.get().register(candidate_spec, candidate)
    KernelRegistry.get().register(reference_spec, torch_mm_fp8_blockscale)
    get_generator = gemm_generator.get_input_generator
    monkeypatch.setattr(
        gemm_generator,
        "get_input_generator",
        lambda *a, **kw: get_generator(*a, **dict(kw, device="cpu")),
    )
    monkeypatch.setattr(gemm_generator, "load_builtin_kernels", lambda: None)
    result = KernelBenchmarkHarness(
        FakeTimer(), platform_provider=lambda: mi350_platform
    ).run(
        _gemm_mm_request(
            _mxfp8_parameters(
                M=3,
                N=128,
                K=256,
                block_size=[1, 32],
                validation={"runs": 1},
                weight_preparation="served",
            ),
            registration=kernel_name,
        ),
        measurement_blocks=3,
    )
    assert result.status is BenchmarkStatus.SUCCESS, result.to_dict()
    assert result.parameters["weight_preparation"] == "served"
    assert seen and all(
        (
            (keyword in names)
            if keyword
            else not (names & {"shuffled_B_scales", "B_preshuffled"})
        )
        for names in seen
    )
    if keyword == "shuffled_B_scales":
        assert prepared["scales"] and not prepared["weight"]
    elif keyword == "B_preshuffled":
        assert prepared["weight"] and not prepared["scales"]
    else:
        assert not prepared["weight"] and not prepared["scales"]


def test_mxfp8_mm_rejects_an_unknown_weight_preparation(mi350_platform):
    request = _gemm_mm_request(
        _mxfp8_parameters(M=3, N=128, K=256, weight_preparation="preshuffled")
    )
    with pytest.raises(BenchmarkCaseError, match="weight_preparation"):
        gemm_generator.prepare_mxfp8_mm(request, mi350_platform)


@pytest.mark.parametrize("wrong", [False, True])
def test_grouped_bf16_projection_validates_against_the_einsum(
    mi350_platform, monkeypatch, wrong
):
    """validation compares the projection with test_grouped_bf16_projection.py's
    einsum on fresh inputs (default tolerance 0)."""
    spec = KernelSpec(
        name="unit_grouped_projection",
        family="gemm",
        mode="grouped_bf16_projection",
        solution="unit",
        format_signatures=frozenset(),
        traits={},
    )

    def random_tensors(seed, dtype, *shapes):
        generator = torch.Generator().manual_seed(seed)
        return [torch.randn(shape, generator=generator).to(dtype) for shape in shapes]

    def project(x, weight, out):
        result = torch.einsum("tgd,grd->tgr", x, weight)
        return result + 1 if wrong else result

    monkeypatch.setattr(gemm_generator, "_random_tensors", random_tensors)
    monkeypatch.setattr(gemm_generator, "load_builtin_kernels", lambda: None)
    monkeypatch.setattr(
        gemm_generator, "_select_registration", lambda *_args: (spec, project)
    )
    result = KernelBenchmarkHarness(
        FakeTimer(), platform_provider=lambda: mi350_platform
    ).run(_grouped_projection_request(validation={"runs": 2}), measurement_blocks=3)
    assert result.correctness is not None and result.correctness["runs"] == 2
    assert result.correctness["passed"] is not wrong
    with pytest.raises(BenchmarkCaseError, match="BF16 projection only"):
        gemm_generator.prepare_grouped_bf16_projection(
            _grouped_projection_request(validation={"runs": 1}, quantize_output=True),
            mi350_platform,
        )


def _grouped_mxfp8_request(**updates) -> BenchmarkRequest:
    parameters = {"groups": 8, "M": 426, "N": 1024, "K": 4096}
    parameters.update(updates)
    return BenchmarkRequest(
        family="gemm",
        mode="grouped_mxfp8_projection_fp8",
        parameters=parameters,
        solution=None,
        registration=None,
        cold_cache=True,
        seed=42,
    )


@pytest.mark.parametrize(
    ("updates", "match"),
    [
        ({"extra": 1}, "Unknown"),
        ({"groups": 0}, "groups"),
        ({"K": 4100}, "whole 32-wide"),
        ({"validation": {"runs": 0}}, "runs must be positive"),
        ({"validation": {"exact": True}}, "validation takes"),
        ({"decode_config": [64, 128, 256]}, "list of 8 positive integers"),
        ({"M": 1100, "decode_config": [64, 128, 256, 1, 4, 3, 1, 8]}, "1,024 rows"),
    ],
)
def test_grouped_mxfp8_projection_rejects_invalid_parameters(updates, match):
    with pytest.raises(BenchmarkCaseError, match=match):
        gemm_generator.prepare_grouped_mxfp8_projection_fp8(
            _grouped_mxfp8_request(**updates), None
        )


def test_grouped_mxfp8_projection_validation_defaults() -> None:
    config = gemm_generator._grouped_mxfp8_validation_config({"runs": 2})
    assert config == {"runs": 2, "atol": 2.0**-12, "rtol": 2.0**-3, "scale_atol": 1.0}
    assert gemm_generator._grouped_mxfp8_validation_config(None) is None


def test_grouped_mxfp8_projection_selection_matches_operation_api(monkeypatch):
    """The generator selects with the traits main's operation selects with."""
    from tokenspeed_kernel.ops import gemm as gemm_ops

    captured = {}

    def capture_operation(_family, mode, signature, *, traits, **_kwargs):
        captured["operation"] = (mode, signature, traits)
        raise RuntimeError("selection captured")

    def capture_generator(request, _platform, signature, traits, _shape):
        captured["generator"] = (request.mode, signature, traits)
        raise RuntimeError("selection captured")

    monkeypatch.setattr(gemm_ops, "select_kernel", capture_operation)
    monkeypatch.setattr(gemm_generator, "load_builtin_kernels", lambda: None)
    monkeypatch.setattr(gemm_generator, "_select_registration", capture_generator)
    with pytest.raises(RuntimeError, match="selection captured"):
        gemm_ops.has_grouped_mxfp8_projection(426, 8, 1024, 4096)
    with pytest.raises(RuntimeError, match="selection captured"):
        gemm_generator.prepare_grouped_mxfp8_projection_fp8(
            _grouped_mxfp8_request(), None
        )
    assert captured["operation"] == captured["generator"]


@pytest.mark.parametrize(
    ("mode", "updates", "match"),
    [
        (
            "grouped_mxfp8_projection_bf16",
            {"M": 32768, "decode_config": [128, 256, 128, 1, 4, 3, 1, 8]},
            "large tile",
        ),
        ("grouped_mxfp8_prompt_projection_fp8", {"extra": 1}, "Unknown"),
        ("grouped_mxfp8_projection_bf16", {"K": 4100}, "whole 32-wide"),
    ],
)
def test_grouped_mxfp8_prompt_modes_reject_invalid_parameters(mode, updates, match):
    request = replace(_grouped_mxfp8_request(**updates), mode=mode)
    with pytest.raises(BenchmarkCaseError, match=match):
        gemm_generator.prepare_grouped_mxfp8_projection_fp8(request, None)


@pytest.mark.parametrize(
    ("mode", "rows", "api"),
    [
        (
            "grouped_mxfp8_prompt_projection_fp8",
            32768,
            "has_grouped_mxfp8_prompt_projection",
        ),
        ("grouped_mxfp8_projection_bf16", 32768, "has_grouped_mxfp8_projection_bf16"),
    ],
)
def test_grouped_mxfp8_prompt_modes_select_as_their_operations(
    monkeypatch, mode, rows, api
):
    """The MXFP8 wo_a at prompt rows: each mode selects with its operation's
    mode and traits (a forced prompt tile is admitted above 1,024 rows)."""
    from tokenspeed_kernel.ops import gemm as gemm_ops

    captured = {}

    def capture_operation(_family, mode, signature, *, traits, **_kwargs):
        captured["operation"] = (mode, signature, traits)
        raise RuntimeError("selection captured")

    def capture_generator(request, _platform, signature, traits, _shape):
        captured["generator"] = (request.mode, signature, traits)
        raise RuntimeError("selection captured")

    monkeypatch.setattr(gemm_ops, "select_kernel", capture_operation)
    monkeypatch.setattr(gemm_generator, "load_builtin_kernels", lambda: None)
    monkeypatch.setattr(gemm_generator, "_select_registration", capture_generator)
    with pytest.raises(RuntimeError, match="selection captured"):
        getattr(gemm_ops, api)(rows, 8, 1024, 4096)
    forced = (
        {"decode_config": [128, 256, 128, 1, 4, 3, 1, 8]} if "prompt" in mode else {}
    )
    request = replace(_grouped_mxfp8_request(M=rows, **forced), mode=mode)
    with pytest.raises(RuntimeError, match="selection captured"):
        gemm_generator.prepare_grouped_mxfp8_projection_fp8(request, None)
    assert captured["operation"] == captured["generator"]
    assert captured["generator"][0] == mode


def test_grouped_quant_config_alias_forces_the_prompt_tile_and_restores() -> None:
    """decode_config above 1,024 rows replaces the shape's one prompt tile
    (decode._GROUPED_QUANT_PROMPT_CONFIGS) while the block runs; the decode
    buckets are untouched and the served tile comes back after it."""
    pytest.importorskip("tokenspeed_kernel_amd")
    if not current_platform().is_cdna4:
        pytest.skip("the gfx950 grouped MXFP8 decode table")
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import decode

    prompt = dict(decode._GROUPED_QUANT_PROMPT_CONFIGS)
    buckets = {k: dict(v) for k, v in decode._GROUPED_QUANT_DECODE_CONFIGS.items()}
    forced = (128, 128, 128, 1, 4, 4, 1, 8)
    with gemm_generator._grouped_quant_config_alias(8, 1024, 4096, 32768, forced):
        assert decode._choose_grouped_quant_prompt_config(32768, 8, 1024, 4096) == (
            forced
        )
        assert decode._GROUPED_QUANT_DECODE_CONFIGS == buckets
    assert decode._GROUPED_QUANT_PROMPT_CONFIGS == prompt


def test_grouped_quant_config_alias_forces_one_bucket_and_restores() -> None:
    """decode_config: the forced tile replaces the eight-group wo_a's entry of
    the bucket covering M (558 rows: the 768 bucket) while the block runs;
    the served table comes back after it (no entry added for a new key)."""
    pytest.importorskip("tokenspeed_kernel_amd")
    if not current_platform().is_cdna4:
        pytest.skip("the gfx950 grouped MXFP8 decode table")
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import decode

    table = decode._GROUPED_QUANT_DECODE_CONFIGS
    served = {key: dict(value) for key, value in table.items()}
    forced = (128, 128, 128, 1, 4, 4, 1, 8)
    with gemm_generator._grouped_quant_config_alias(8, 1024, 4096, 558, forced):
        assert decode._choose_grouped_quant_config(558, 8, 1024, 4096) == forced
        assert (
            decode._choose_grouped_quant_config(510, 8, 1024, 4096)
            == served[(8, 1024, 4096)][512]
        )
    assert table == served
    with gemm_generator._grouped_quant_config_alias(3, 1024, 4096, 100, forced):
        assert decode._choose_grouped_quant_config(100, 3, 1024, 4096) == forced
    assert table == served
    with gemm_generator._grouped_quant_config_alias(8, 1024, 4096, 558, None):
        assert table == served
