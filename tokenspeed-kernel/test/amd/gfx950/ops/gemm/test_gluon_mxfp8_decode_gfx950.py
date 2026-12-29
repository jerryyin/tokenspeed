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

import os
from datetime import timedelta

import pytest
import torch
from tokenspeed_kernel.numerics.torch.gemm import torch_mm_fp8_blockscale
from utils import assert_no_triton_compile, assert_warmup_covers, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 is required for the gfx950 MXFP8 decode GEMM tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.gemm import (  # noqa: E402
    grouped_mxfp8_projection_quantize_fp8,
    mm_mxfp8_swiglu_quantize_fp8,
    prepare_grouped_mxfp8_projection,
    warmup_grouped_mxfp8_projection,
)
from tokenspeed_kernel.ops.quantization import (  # noqa: E402
    quantize_fp8,
    silu_and_mul_quantize_fp8_group32,
)
from tokenspeed_kernel.workspace import capture_session, zeroed_state  # noqa: E402
from tokenspeed_kernel_amd._triton import triton  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import (  # noqa: E402
    decode,
    dep8_regions,
    mm,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (  # noqa: E402
    gluon_grouped_mm_mxfp8_decode_quant_num_counters_gfx950,
    gluon_mm_mxfp8_decode_gfx950,
    gluon_mm_mxfp8_decode_num_counters_gfx950,
    gluon_mm_mxfp8_decode_swiglu_num_counters_gfx950,
    launch_gluon_grouped_mm_mxfp8_decode_quant_gfx950,
    launch_gluon_mm_mxfp8_decode_gfx950,
    launch_gluon_mm_mxfp8_decode_swiglu_gfx950,
    preshuffle_mxfp8_decode_weight,
)

# Inputs dequantize exactly and both sides accumulate in FP32 before one BF16
# rounding, so outputs differ by at most one BF16 ULP (2**-8 relative) plus
# FP32 accumulation-order noise on near-zero outputs.
_ATOL = 1e-3
_RTOL = 2**-8


def _operands(m: int, n: int, k: int):
    a = (torch.randn((m, k), device="cuda") * 0.5).to(torch.float8_e4m3fn)
    b = (torch.randn((n, k), device="cuda") * 0.5).to(torch.float8_e4m3fn)
    a_scales = torch.randint(120, 130, (m, k // 32), device="cuda", dtype=torch.uint8)
    b_scales = torch.randint(118, 128, (n, k // 32), device="cuda", dtype=torch.uint8)
    return a, b, a_scales, b_scales


def _reference(a, b, a_scales, b_scales) -> torch.Tensor:
    return torch_mm_fp8_blockscale(
        a, b, a_scales, b_scales, torch.float32, block_size=[1, 32]
    )


def _run(a, b, a_scales, b_scales, out=None, b_preshuffled=None) -> torch.Tensor:
    counters = zeroed_state(
        gluon_mm_mxfp8_decode_num_counters_gfx950(
            a.shape[0],
            b.shape[0],
            a.shape[1],
            fp32_scales=False,
            preshuffled=b_preshuffled is not None,
        ),
        dtype=torch.int32,
        device=a.device,
    )
    return launch_gluon_mm_mxfp8_decode_gfx950(
        a,
        b,
        a_scales,
        b_scales,
        torch.bfloat16,
        alpha=None,
        block_size=[1, 32],
        counters=counters,
        out=out,
        B_preshuffled=b_preshuffled,
    )


@pytest.mark.parametrize(
    "m,n,k",
    [
        # DeepSeek V4.1 TP4 decode projections across the M buckets.
        (1, 8192, 1280),
        (6, 5120, 2048),
        (24, 1152, 5120),
        (48, 1792, 5120),
        (96, 5120, 576),
        (192, 8192, 1280),
        (256, 1536, 5120),
        # The 512-row bucket, inside and at its top.
        (384, 1152, 5120),
        (512, 4096, 1280),
        # Ragged N and a K that is not a multiple of the K tile.
        (37, 1000, 800),
    ],
)
def test_matches_dequantized_reference(m: int, n: int, k: int) -> None:
    torch.manual_seed(0)
    a, b, a_scales, b_scales = _operands(m, n, k)
    actual = _run(a, b, a_scales, b_scales)
    torch.testing.assert_close(
        actual.float(), _reference(a, b, a_scales, b_scales), atol=_ATOL, rtol=_RTOL
    )


@pytest.mark.parametrize("m", [144, 288])
def test_preshuffled_matches_dequantized_reference(m: int) -> None:
    torch.manual_seed(0)
    a, b, a_scales, b_scales = _operands(m, 8192, 1280)
    actual = _run(
        a, b, a_scales, b_scales, b_preshuffled=preshuffle_mxfp8_decode_weight(b)
    )
    torch.testing.assert_close(
        actual.float(), _reference(a, b, a_scales, b_scales), atol=_ATOL, rtol=_RTOL
    )


def test_rows_past_256_need_their_bucket() -> None:
    assert decode.supports_gluon_mm_mxfp8_decode_gfx950(384, 1152, 5120)
    assert decode.supports_gluon_mm_mxfp8_decode_gfx950(512, 4096, 1280)
    assert not decode.supports_gluon_mm_mxfp8_decode_gfx950(513, 1152, 5120)
    # The DEP8 indexer wq_b stops at the 512 bucket (the large-tile kernel's
    # 128x64 tile serves 513-1,024 rows).
    assert not decode.supports_gluon_mm_mxfp8_decode_gfx950(513, 4096, 1280)
    assert not decode.supports_gluon_mm_mxfp8_decode_gfx950(1025, 4096, 1280)
    # (1000, 800) has no tuned configs, so no 512 bucket.
    assert decode.supports_gluon_mm_mxfp8_decode_gfx950(256, 1000, 800)
    assert not decode.supports_gluon_mm_mxfp8_decode_gfx950(257, 1000, 800)
    # FP32 block scales keep the decode kernel at 256 rows or fewer.
    assert mm.is_fp32_blockscale_decode_problem(256, 4096, 1280)
    assert not mm.is_fp32_blockscale_decode_problem(257, 4096, 1280)


def test_k_tail_ignores_scale_bytes_past_k() -> None:
    # K = 800 ends inside a 128-value K tile. The scale rows are views into
    # rows padded with NaN codes (0xFF); the padded groups must not read them.
    torch.manual_seed(0)
    m, n, k = 37, 1000, 800
    a, b, a_scales, b_scales = _operands(m, n, k)
    padded = []
    for scales in (a_scales, b_scales):
        backing = torch.full(
            (scales.shape[0], scales.shape[1] + 7),
            0xFF,
            dtype=torch.uint8,
            device="cuda",
        )
        backing[:, : scales.shape[1]] = scales
        padded.append(backing[:, : scales.shape[1]])
    actual = _run(a, b, padded[0], padded[1])
    torch.testing.assert_close(
        actual.float(), _reference(a, b, a_scales, b_scales), atol=_ATOL, rtol=_RTOL
    )


def test_writes_strided_out_deterministically() -> None:
    torch.manual_seed(0)
    m, n, k = 6, 1152, 5120  # split-K route
    a, b, a_scales, b_scales = _operands(m, n, k)
    backing = torch.empty((m, n + 24), device="cuda", dtype=torch.bfloat16)
    out = backing[:, :n]
    actual = _run(a, b, a_scales, b_scales, out=out)
    assert actual is out
    torch.testing.assert_close(
        out.float(), _reference(a, b, a_scales, b_scales), atol=_ATOL, rtol=_RTOL
    )
    # The split-K reduction sums partials in split order.
    for _ in range(3):
        assert torch.equal(_run(a, b, a_scales, b_scales), actual)


def test_row_count_does_not_recompile() -> None:
    torch.manual_seed(0)
    n, k = 1792, 5120
    a, b, a_scales, b_scales = _operands(256, n, k)
    expected = _reference(a, b, a_scales, b_scales)

    def run(rows: int) -> torch.Tensor:
        return _run(a[:rows], b, a_scales[:rows], b_scales)

    # One row count per M bucket compiles each tile configuration.
    for rows in (1, 32, 33, 128, 129):
        run(rows)
    with assert_no_triton_compile(gluon_mm_mxfp8_decode_gfx950):
        for rows in (2, 5, 6, 10, 12, 20, 24, 40, 48, 80, 96, 120, 144, 186, 192):
            # Rows are independent: a shorter batch is a prefix.
            torch.testing.assert_close(
                run(rows).float(), expected[:rows], atol=_ATOL, rtol=_RTOL
            )


def test_hip_graph_replay_keeps_counters_zeroed() -> None:
    # A captured split-K launch gets counters zeroed outside the graph; every
    # replay leaves them zeroed for the next.
    torch.manual_seed(0)
    m, n, k = 12, 1152, 5120  # split-K route
    a, b, a_scales, b_scales = _operands(m, n, k)
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        _run(a, b, a_scales, b_scales, out=out)
        with capture_session(graph), torch.cuda.graph(graph, stream=stream):
            _run(a, b, a_scales, b_scales, out=out)
    stream.synchronize()

    for _ in range(3):
        new_a, _, new_scales, _ = _operands(m, n, k)
        a.copy_(new_a)
        a_scales.copy_(new_scales)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            out.float(),
            _reference(a, b, a_scales, b_scales),
            atol=_ATOL,
            rtol=_RTOL,
        )


def _run_swiglu(a, b, a_scales, b_scales, limit, b_preshuffled=None):
    counters = zeroed_state(
        max(
            1,
            gluon_mm_mxfp8_decode_swiglu_num_counters_gfx950(
                a.shape[0], b.shape[0], a.shape[1]
            ),
        ),
        dtype=torch.int32,
        device=a.device,
    )
    return launch_gluon_mm_mxfp8_decode_swiglu_gfx950(
        a, b, a_scales, b_scales, limit, counters, b_preshuffled
    )


@pytest.mark.parametrize("limit", [None, 10.0])
@pytest.mark.parametrize("m", [1, 12, 24, 48, 96, 192, 384, 512])
def test_swiglu_epilogue_is_the_tile_gemm_then_silu_and_mul_quantize(
    m: int, limit: float | None
) -> None:
    # The V4.1 shared expert gate/up at TP4, in every M bucket.
    torch.manual_seed(m)
    n, k = 1152, 5120
    a, b, a_scales, b_scales = _operands(m, n, k)

    codes, scales = _run_swiglu(a, b, a_scales, b_scales, limit)

    # The same tile's BF16 GEMM in weight row order: each output sums its K
    # products in the same order.
    config = decode._choose_swiglu_config(m, n, k)
    counters = zeroed_state(
        max(1, decode.gluon_mm_mxfp8_decode_swiglu_num_counters_gfx950(m, n, k)),
        dtype=torch.int32,
        device=a.device,
    )
    gate_up = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    decode._launch(a, b, a_scales, b_scales, gate_up, config, counters, None, None)
    want_codes, want_scales = silu_and_mul_quantize_fp8_group32(gate_up, limit)
    assert torch.equal(codes.view(torch.uint8), want_codes.view(torch.uint8))
    assert torch.equal(scales, want_scales)


def test_swiglu_row_count_does_not_recompile() -> None:
    torch.manual_seed(0)
    n, k = 1152, 5120
    a, b, a_scales, b_scales = _operands(512, n, k)

    def run(rows: int) -> None:
        _run_swiglu(a[:rows], b, a_scales[:rows], b_scales, 10.0)

    # One row count per M bucket compiles each tile configuration.
    for rows in (1, 17, 33, 65, 129, 257):
        run(rows)
    with assert_no_triton_compile(gluon_mm_mxfp8_decode_gfx950):
        for rows in (2, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 500):
            run(rows)


def test_swiglu_op_runs_only_where_a_tile_is_tuned() -> None:
    torch.manual_seed(0)
    a, b, a_scales, b_scales = _operands(12, 1152, 5120)
    codes, scales = mm_mxfp8_swiglu_quantize_fp8(a, a_scales, b, b_scales, 10.0)
    want_codes, want_scales = _run_swiglu(a, b, a_scales, b_scales, 10.0)
    assert torch.equal(codes.view(torch.uint8), want_codes.view(torch.uint8))
    assert torch.equal(scales, want_scales)
    # Past the largest M bucket, and a shape without tuned tiles.
    a, b, a_scales, b_scales = _operands(513, 1152, 5120)
    assert mm_mxfp8_swiglu_quantize_fp8(a, a_scales, b, b_scales, 10.0) is None
    a, b, a_scales, b_scales = _operands(12, 2048, 5120)
    assert mm_mxfp8_swiglu_quantize_fp8(a, a_scales, b, b_scales, 10.0) is None


@pytest.mark.parametrize("limit", [None, 10.0])
@pytest.mark.parametrize("m", [12, 54, 96, 144, 192, 288, 384])
def test_preshuffled_swiglu_matches_the_canonical_launch(
    m: int, limit: float | None
) -> None:
    torch.manual_seed(m)
    a, b, a_scales, b_scales = _operands(m, 1152, 5120)
    codes, scales = _run_swiglu(
        a, b, a_scales, b_scales, limit, preshuffle_mxfp8_decode_weight(b)
    )
    want_codes, want_scales = _run_swiglu(a, b, a_scales, b_scales, limit)
    canonical = decode._choose_swiglu_config(m, 1152, 5120)
    preshuffled = decode._choose_preshuffled_swiglu_config(m, 1152, 5120)
    if preshuffled is None or preshuffled[6] == canonical[6]:
        # The same K split sums every output in the same order.
        assert torch.equal(codes.view(torch.uint8), want_codes.view(torch.uint8))
        assert torch.equal(scales, want_scales)
        return
    # Another K split only reorders FP32 sums: each output lands at most one
    # E4M3 step (or a group amax one power of two) from the canonical one.
    assert (scales.int() - want_scales.int()).abs().max() <= 1
    got_scale = torch.exp2(scales.float() - 127).repeat_interleave(32, dim=1)
    want_scale = torch.exp2(want_scales.float() - 127).repeat_interleave(32, dim=1)
    step = torch.maximum(got_scale, want_scale)
    error = (codes.float() * got_scale - want_codes.float() * want_scale).abs()
    bound = (want_codes.float() * want_scale).abs() * 2**-3 + step * 2**-8
    assert bool((error <= bound).all())


def _grouped_operands(m: int, groups: int = 2):
    # DeepSeek V4.1 wo_a at TP4: two 1024 x 4096 groups (eight at attention
    # TP 1, DEP8).
    n, k = 1024, 4096
    a = (torch.randn((m, groups, k), device="cuda") * 0.5).to(torch.float8_e4m3fn)
    b = (torch.randn((groups * n, k), device="cuda") * 0.5).to(torch.float8_e4m3fn)
    a_scales = torch.randint(
        120, 130, (m, groups * k // 32), device="cuda", dtype=torch.uint8
    )
    b_scales = torch.randint(
        118, 128, (groups * n, k // 32), device="cuda", dtype=torch.uint8
    )
    return a, b, a_scales, b_scales


def _run_grouped(a, b_preshuffled, a_scales, b_scales):
    m, groups, k = a.shape
    n = b_preshuffled.shape[0] // groups
    counters = zeroed_state(
        max(
            1, gluon_grouped_mm_mxfp8_decode_quant_num_counters_gfx950(m, groups, n, k)
        ),
        dtype=torch.int32,
        device=a.device,
    )
    return launch_gluon_grouped_mm_mxfp8_decode_quant_gfx950(
        a, a_scales, b_preshuffled, b_scales, counters
    )


@pytest.mark.parametrize(
    "m,groups",
    [(m, 2) for m in (1, 12, 16, 32, 54, 96, 192, 384, 512)]
    # DEP8's eight groups at H1's (r1-ts-matched-H) launched decode rows and
    # every bucket edge of the (8, 1024, 4096) table.
    + [
        (m, 8)
        for m in (1, 16, 120, 128, 129, 150, 240, 256, 288, 426, 510, 512)
        + (522, 558, 594, 636, 768, 769, 1024)
    ],
)
def test_grouped_quant_matches_dequantized_reference(m: int, groups: int) -> None:
    torch.manual_seed(m)
    a, b, a_scales, b_scales = _grouped_operands(m, groups)
    groups, n, k = a.shape[1], b.shape[0] // a.shape[1], a.shape[2]
    codes, scales = _run_grouped(
        a, preshuffle_mxfp8_decode_weight(b), a_scales, b_scales
    )

    reference = torch.cat(
        [
            _reference(
                a[:, g].contiguous(),
                b[g * n : (g + 1) * n],
                a_scales[:, g * k // 32 : (g + 1) * k // 32],
                b_scales[g * n : (g + 1) * n],
            )
            for g in range(groups)
        ],
        dim=1,
    )
    _, want_scales = quantize_fp8(
        reference.bfloat16(),
        granularity="token_group",
        group_size=32,
        scale_encoding="ue8m0",
    )
    # FP32 accumulation order may move a BF16 output across an E4M3 rounding
    # boundary or a group amax across a power of two.
    assert (scales.int() - want_scales.view(torch.uint8).int()).abs().max() <= 1
    group_scale = torch.exp2(scales.float() - 127).repeat_interleave(32, dim=1)
    got = codes.float() * group_scale
    torch.testing.assert_close(
        got, reference, atol=float(group_scale.max()) * 2**-8, rtol=2**-3
    )


def test_eight_group_graph_replay_matches_eager() -> None:
    """DEP8's eight groups at the served 558-row graph: a captured launch
    replayed on new codes and scales equals the eager launch bit for bit
    (one K split: no counters to leave zeroed)."""
    torch.manual_seed(7)
    a, b, a_scales, b_scales = _grouped_operands(558, 8)
    b_preshuffled = preshuffle_mxfp8_decode_weight(b)
    _run_grouped(a, b_preshuffled, a_scales, b_scales)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        codes, scales = _run_grouped(a, b_preshuffled, a_scales, b_scales)
    for seed in (11, 13):
        torch.manual_seed(seed)
        fresh, _, fresh_scales, _ = _grouped_operands(558, 8)
        a.copy_(fresh)
        a_scales.copy_(fresh_scales)
        graph.replay()
        want_codes, want_scales = _run_grouped(a, b_preshuffled, a_scales, b_scales)
        torch.cuda.synchronize()
        assert torch.equal(codes.view(torch.uint8), want_codes.view(torch.uint8))
        assert torch.equal(scales, want_scales)


@pytest.mark.parametrize("max_tokens", [96, 512])
def test_grouped_quant_warmup_covers_every_row_count(max_tokens: int) -> None:
    torch.manual_seed(0)
    a, b, a_scales, b_scales = _grouped_operands(512)
    b_preshuffled = preshuffle_mxfp8_decode_weight(b)
    rows = (1, 2, 12, 17, 33, 54, 65, 96, 130, 288, 500, 512)
    assert_warmup_covers(
        (gluon_mm_mxfp8_decode_gfx950,),
        lambda: warmup_grouped_mxfp8_projection(b_preshuffled, b_scales, 2, max_tokens),
        lambda m: _run_grouped(a[:m], b_preshuffled, a_scales[:m], b_scales),
        [m for m in rows if m <= max_tokens],
    )


def test_grouped_weight_prepare_keeps_only_exact_fp8_weights() -> None:
    torch.manual_seed(0)
    codes = (torch.randn((2, 1024, 4096), device="cuda") * 64).to(torch.float8_e4m3fn)
    # Power-of-two 128 x 128 block scales, including ones below any
    # activation quantizer's amax floor.
    block_exponents = torch.randint(-40, 4, (2, 8, 32), device="cuda").float()
    block_scales = torch.exp2(block_exponents).repeat_interleave(128, 1)
    weight = (codes.float() * block_scales.repeat_interleave(128, 2)).bfloat16()
    prepared = prepare_grouped_mxfp8_projection(weight)
    assert prepared is not None
    b_preshuffled, b_scales = prepared

    # The prepared weight computes the BF16 weight's projection.
    a, _, a_scales, _ = _grouped_operands(12)
    got_codes, got_scales = _run_grouped(a, b_preshuffled, a_scales, b_scales)
    x = a.float() * torch.exp2(a_scales.float() - 127).repeat_interleave(32, 1).view(
        12, 2, 4096
    )
    reference = torch.einsum("mgk,gnk->mgn", x, weight.float()).reshape(12, 2048)
    group_scale = torch.exp2(got_scales.float() - 127).repeat_interleave(32, dim=1)
    torch.testing.assert_close(
        got_codes.float() * group_scale,
        reference,
        atol=float(group_scale.max()) * 2**-8,
        rtol=2**-3,
    )

    perturbed = weight.clone()
    perturbed[1, 7, 11] = 0.3
    assert prepare_grouped_mxfp8_projection(perturbed) is None


# Every tuned UE8M0 config at a row count inside its bucket (the bucket's
# three quarters, which leaves a ragged last M tile in most).
def _inside(bucket: int) -> int:
    """Three quarters of a bucket, or the row after the bucket below it when
    three quarters falls there (1,024: 768 is the 768 bucket's)."""
    below = max((b for b in decode.DECODE_M_BUCKETS if b < bucket), default=0)
    return max(bucket * 3 // 4, below + 1)


# The DEP8 tables (TOKENSPEED_DSV41_MXFP8_DEP8=1) hold every tuned config of
# main's table and the DEP8 buckets over it.
_DEP8_DECODE_CONFIGS = {
    shape: {
        **decode._DECODE_CONFIGS.get(shape, {}),
        **dep8_regions.DEP8_DECODE_CONFIGS.get(shape, {}),
    }
    for shape in {**decode._DECODE_CONFIGS, **dep8_regions.DEP8_DECODE_CONFIGS}
}
_TUNED_CASES = [
    (_inside(bucket), n, k)
    for (n, k), buckets in _DEP8_DECODE_CONFIGS.items()
    for bucket in buckets
]


@pytest.fixture
def ported_switches_on(monkeypatch):
    """The ported decode changes in force at every row, as the final build
    served them (its tables, LDS-staged scales, chunks up to 8 K tiles):
    TOKENSPEED_DSV41_MXFP8_DEP8=1."""
    monkeypatch.setattr(dep8_regions, "FORCED", True)


@pytest.mark.parametrize("m,n,k", _TUNED_CASES)
def test_lds_scales_match_register_scales(
    m: int, n: int, k: int, monkeypatch, ported_switches_on
) -> None:
    # Staging the UE8M0 scales through LDS changes where the scale bytes come
    # from, not the MFMA sequence: the output is bitwise the register path's
    # (itself checked against the reference above; long split-K walks such as
    # 384 x 1536 x 5120 differ from it by FP32 order beyond _ATOL).
    torch.manual_seed(0)
    a, b, a_scales, b_scales = _operands(m, n, k)
    config = decode._choose_config(m, n, k, False)
    assert decode._lds_scales(config, k, a_scales, b_scales, 0) == (k % config[2] == 0)
    staged = _run(a, b, a_scales, b_scales)
    monkeypatch.setattr(decode, "_lds_scales", lambda *args: False)
    direct = _run(a, b, a_scales, b_scales)
    assert torch.equal(staged.view(torch.int16), direct.view(torch.int16))


def test_unaligned_scale_rows_keep_register_scales(ported_switches_on) -> None:
    # A scale row stride that is not a whole number of dwords cannot take the
    # dword direct-to-LDS copy; the launch keeps the register loads.
    torch.manual_seed(0)
    m, n, k = 96, 8192, 1280
    a, b, a_scales, b_scales = _operands(m, n, k)
    config = decode._choose_config(m, n, k, False)
    backing = torch.full((m, k // 32 + 1), 127, dtype=torch.uint8, device="cuda")
    backing[:, : k // 32] = a_scales
    odd = backing[:, : k // 32]
    assert decode._lds_scales(config, k, a_scales, b_scales, 0)
    assert not decode._lds_scales(config, k, odd, b_scales, 0)
    torch.testing.assert_close(
        _run(a, b, odd, b_scales).float(),
        _reference(a, b, a_scales, b_scales),
        atol=_ATOL,
        rtol=_RTOL,
    )


def _run_config(a, b, a_scales, b_scales, config):
    m, n = a.shape[0], b.shape[0]
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    counters = zeroed_state(
        triton.cdiv(m, config[0]) * triton.cdiv(n, config[1]),
        dtype=torch.int32,
        device=a.device,
    )
    return decode._launch(a, b, a_scales, b_scales, out, config, counters, None, None)


# Tiles whose scales stage through LDS beside B, on K walks that take 8-, 4-
# and 2-tile scale chunks (split K, ragged rows and columns, five buffers,
# eight waves, 128x64x256 and 128x256 tiles whose LDS leaves room for 2-tile
# chunks only), then every tuned config at three quarters of its bucket that
# takes chunks.
_CHUNK_CASES = [
    (592, 5120, 8192, (128, 128, 128, 1, 4, 4, 1, 8), 8),
    (592, 4608, 5120, (128, 128, 128, 2, 2, 4, 1, 8), 8),
    (300, 2048, 2560, (128, 128, 128, 1, 4, 4, 1, 8), 4),
    (450, 1792, 5120, (128, 64, 256, 2, 1, 3, 1, 8), 2),
    (384, 1536, 5120, (128, 64, 256, 2, 1, 3, 2, 8), 2),
    (600, 5120, 2304, (128, 128, 128, 1, 4, 3, 1, 8), 2),
    (77, 1008, 4096, (64, 128, 128, 1, 4, 5, 1, 8), 8),
    (700, 1792, 5120, (128, 256, 128, 1, 4, 3, 1, 8), 2),
    (513, 5120, 8192, (128, 128, 128, 2, 4, 4, 1, 8), 8),
] + [
    # chunk None: the rule decides (a tuned config the rule gives no chunk
    # skips).
    (m, n, k, _DEP8_DECODE_CONFIGS[(n, k)][bucket], None)
    for (n, k), buckets in _DEP8_DECODE_CONFIGS.items()
    for bucket in buckets
    for m in (_inside(bucket),)
]


@pytest.mark.parametrize("m,n,k,config,chunk", _CHUNK_CASES)
def test_scale_chunks_are_bitwise_the_per_stage_scales(
    m: int, n: int, k: int, config, chunk, monkeypatch, ported_switches_on
) -> None:
    # Copying several K tiles of scales at once moves the same bytes into
    # LDS and reads the same ones back for each MFMA: bitwise the per-stage
    # copies' output (itself bitwise the register path's, above).
    if chunk is None:
        chunk = decode._scale_chunk(config, k, True)
        if chunk == 1:
            pytest.skip("the chunk rule gives this tuned config no chunk")
    assert decode._scale_chunk(config, k, True) == chunk
    torch.manual_seed(0)
    a, b, a_scales, b_scales = _operands(m, n, k)
    chunked = _run_config(a, b, a_scales, b_scales, config)
    monkeypatch.setattr(decode, "_scale_chunk", lambda *args: 1)
    per_stage = _run_config(a, b, a_scales, b_scales, config)
    assert torch.equal(chunked.view(torch.int16), per_stage.view(torch.int16))


# D2x (dsv41-mi355-dep8-catch-up-vllm r3-gemm): with
# TOKENSPEED_DSV41_MXFP8_DECODE_EXT forced, wq_a_wkv and the indexer's wq_b at
# DEP8 C=1,024's decode rows above 512 (6 x the busiest rank's requests:
# r2-kwin's 522, 558, 594 and 636, and the bucket's edges 513 and 768) run the
# decode kernel on main's preshuffled copy with the extension's 768 entries;
# they match the dequantized reference and are bitwise the row-major launch of
# the same config (the same MFMAs on the same operands in the same order).
@pytest.mark.parametrize("m", [513, 522, 558, 594, 636, 768])
@pytest.mark.parametrize("n,k", [(1792, 5120), (4096, 1280)])
def test_dep8_decode_ext_preshuffled_768_matches_reference(monkeypatch, m, n, k):
    monkeypatch.setattr(dep8_regions, "DECODE_EXT_FORCED", True)
    config = dep8_regions.DEP8_PRESHUFFLED_DECODE_CONFIGS[(n, k)][768]
    assert decode._choose_preshuffled_config(m, n, k) == config
    assert decode.supports_gluon_mm_mxfp8_decode_gfx950(m, n, k)
    torch.manual_seed(0)
    a, b, a_scales, b_scales = _operands(m, n, k)
    launched = []
    launch = decode._launch

    def spy(*args, **kwargs):
        launched.append((args[5], args[8] is not None))
        return launch(*args, **kwargs)

    monkeypatch.setattr(decode, "_launch", spy)
    actual = _run(
        a, b, a_scales, b_scales, b_preshuffled=preshuffle_mxfp8_decode_weight(b)
    )
    assert launched[-1] == (config, True)
    torch.testing.assert_close(
        actual.float(), _reference(a, b, a_scales, b_scales), atol=_ATOL, rtol=_RTOL
    )
    # The same config on the row-major weight (B through LDS).
    row_major = torch.empty_like(actual)
    monkeypatch.setattr(decode, "_choose_config", lambda *args: config)
    _run(a, b, a_scales, b_scales, out=row_major)
    assert launched[-1] == (config, False)
    assert torch.equal(actual.view(torch.int16), row_major.view(torch.int16))


# wo_b at 257-512 rows on the decode kernel with the extension's 512 bucket
# (the DEP8 768 bucket's tile, LDS-staged scales in chunks where the DEP8
# launch options run): the dequantized reference at r2-kwin's 426-510 rows and
# the bucket's edges.
@pytest.mark.parametrize("m", [257, 426, 468, 486, 510, 512])
@pytest.mark.parametrize("dep8", [None, False])
def test_dep8_decode_ext_wo_b_512_matches_reference(monkeypatch, m, dep8):
    monkeypatch.setattr(dep8_regions, "FORCED", dep8)
    monkeypatch.setattr(dep8_regions, "DECODE_EXT_FORCED", True)
    n, k = 5120, 8192
    config = dep8_regions.DEP8_EXT_DECODE_CONFIGS[(n, k)][512]
    assert decode.supports_gluon_mm_mxfp8_decode_gfx950(m, n, k)
    assert decode._choose_config(m, n, k, False) == config
    torch.manual_seed(0)
    a, b, a_scales, b_scales = _operands(m, n, k)
    actual = _run(a, b, a_scales, b_scales)
    torch.testing.assert_close(
        actual.float(), _reference(a, b, a_scales, b_scales), atol=_ATOL, rtol=_RTOL
    )


@pytest.mark.parametrize("m", [522, 636])
def test_dep8_decode_ext_rows_through_mm_take_the_decode_kernel(monkeypatch, m):
    """Through the served selection (mm with the prepared weight, as a dense
    layer calls it), idx_wq_b's 513-768 rows go to the decode kernel on the
    preshuffled copy only with TOKENSPEED_DSV41_MXFP8_DECODE_EXT forced; unset
    they keep the 128x64 large tile."""
    from tokenspeed_kernel.ops.gemm import mm as kernel_mm
    from tokenspeed_kernel.ops.gemm import prepare_mxfp8_decode_weight
    from tokenspeed_kernel.registry import KernelRegistry

    n, k = 4096, 1280
    torch.manual_seed(0)
    a, b, a_scales, b_scales = _operands(m, n, k)
    decode_b = prepare_mxfp8_decode_weight(b, b_scales)
    assert decode_b is not None
    names = []
    launched = []
    launch = decode._launch

    def spy(*args, **kwargs):
        launched.append(args[8] is not None)
        return launch(*args, **kwargs)

    monkeypatch.setattr(decode, "_launch", spy)
    for forced in (None, True):
        monkeypatch.setattr(dep8_regions, "DECODE_EXT_FORCED", forced)
        KernelRegistry.get().clear_cache()
        launched.clear()
        out = kernel_mm(
            a,
            b,
            A_scales=a_scales,
            B_scales=b_scales,
            out_dtype=torch.bfloat16,
            block_size=[1, 32],
            decode_B=decode_b,
        )
        torch.testing.assert_close(
            out.float(), _reference(a, b, a_scales, b_scales), atol=_ATOL, rtol=_RTOL
        )
        names.append(("decode", launched[0]) if launched else ("large", None))
    KernelRegistry.get().clear_cache()
    assert names == [("large", None), ("decode", True)]


@pytest.mark.parametrize("forced", [None, False, True])
@pytest.mark.parametrize("graph", [False, True])
def test_grouped_scale_launch_contract(monkeypatch, forced, graph):
    """Exercise the real launchers, stopping at the JIT boundary on CPU."""
    table = dep8_regions.GROUPED_SCALE_REGIONS
    env = {} if forced is None else {table.switch: str(int(forced))}
    monkeypatch.setattr(dep8_regions, "GROUPED_SCALE_FORCED", table.forced(env))
    launches = []

    class Device:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: launches.append(kwargs)

    monkeypatch.setattr(decode, "gluon_mm_mxfp8_decode_gfx950", Device())
    a = torch.empty((1024, 8, 4096), dtype=torch.float8_e4m3fn)
    sa = torch.empty((1024, 1024), dtype=torch.uint8)
    b = torch.empty((8192, 4096), dtype=a.dtype)
    sb = torch.empty((8192, 128), dtype=torch.uint8)
    counters = torch.zeros(1, dtype=torch.int32)
    for m in (144, 149, 150, 420, 425, *range(426, 512), 516, 594, 636, 637, 642):
        args = a[:m], sa[:m], b, sb, counters
        launch_gluon_grouped_mm_mxfp8_decode_quant_gfx950(
            *args, global_decode_graph_rows=m if graph else None
        )
        launch = launches.pop()
        enabled = (
            graph and m == 468 if forced is None else forced and m in range(426, 511, 6)
        )
        assert launch["LDS_SCALES"] is enabled
        assert launch["SCALE_CHUNK"] == (4 if enabled else 1)
        assert launch["B_PRESHUFFLED"] and launch["QUANT"]
        # Mixed and prompt calls can have the very same physical shape.
        decode.launch_gluon_grouped_mm_mxfp8_prompt_quant_gfx950(*args)
        assert launches.pop()["SCALE_CHUNK"] == 1

    from tokenspeed_kernel.ops.gemm import gluon

    monkeypatch.setattr(gluon, "zeroed_state", torch.zeros)
    warmup_grouped_mxfp8_projection(b, sb, 8, 512)
    assert [kw["SCALE_CHUNK"] for kw in launches] == [1] * 9 + (
        [4] if forced else []
    ) + [1]
    launches.clear()
    for shape in ((2, 1024, 4096), (8, 512, 4096), (8, 1024, 2048)):
        assert not dep8_regions.uses_grouped_scales(
            468, *shape, global_decode_graph_rows=468
        )
    args = a[:468], sa[:468], b, sb, counters
    launch_gluon_grouped_mm_mxfp8_decode_quant_gfx950(
        *args, config=(128, 128, 128, 2, 4, 3, 1, 8), global_decode_graph_rows=468
    )
    assert launches.pop()["SCALE_CHUNK"] == 1
    if forced is None:
        launch_gluon_grouped_mm_mxfp8_decode_quant_gfx950(
            *args, global_decode_graph_rows=426
        )
        assert launches.pop()["SCALE_CHUNK"] == 1
    monkeypatch.setattr(dep8_regions, "PLATFORM", "gfx1250")
    assert not dep8_regions.uses_grouped_scales(
        468, 8, 1024, 4096, global_decode_graph_rows=468
    )
    misaligned = torch.empty((469, 1024), dtype=torch.uint8).flatten()[
        1 : 468 * 1024 + 1
    ]
    with pytest.raises(ValueError, match="tile-aligned"):
        launch_gluon_grouped_mm_mxfp8_decode_quant_gfx950(
            a[:468], misaligned.view(468, 1024), b, sb, counters
        )
    assert not launches


@pytest.mark.skipif(
    os.environ.get("WORLD_SIZE") != "8",
    reason="requires torchrun with eight gfx950 GPUs",
)
def test_distributed_grouped_scale_graph(monkeypatch):
    """Replay one projection per rank with changing live rows and compare all bytes."""
    import torch.distributed as dist

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    own_group = not dist.is_initialized()
    if own_group:
        dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    try:
        rank = dist.get_rank()
        torch.manual_seed(468 + rank)
        a, b, sa, sb = _grouped_operands(468, 8)
        weight = preshuffle_mxfp8_decode_weight(b)
        x = a.clone()
        monkeypatch.setattr(dep8_regions, "GROUPED_SCALE_FORCED", None)
        chunks = []
        launch = decode._launch

        def record(*args, **kwargs):
            chunks.append(kwargs["grouped_chunk"])
            return launch(*args, **kwargs)

        monkeypatch.setattr(decode, "_launch", record)

        def project(graph_rows):
            return grouped_mxfp8_projection_quantize_fp8(
                x, sa, weight, sb, global_decode_graph_rows=graph_rows
            )

        project(None)
        project(468)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with assert_no_triton_compile(gluon_mm_mxfp8_decode_gfx950):
            with capture_session(graph), torch.cuda.graph(graph):
                actual = project(468)
            assert chunks == [None, 4, 4]
            counts = [78, 25, 77, 0, 26, 53, 78, 71]
            for step in range(len(counts)):
                live = counts[(rank + step) % len(counts)] * 6
                x[:live].copy_(a[:live])
                x[live:].zero_()
                graph.replay()
                expected = project(None)
                assert chunks.pop() is None
                matches = torch.stack(
                    [
                        torch.all(got.view(torch.uint8) == want.view(torch.uint8))
                        for got, want in zip(actual, expected, strict=True)
                    ]
                ).int()
                dist.all_reduce(matches, op=dist.ReduceOp.MIN)
                assert matches.tolist() == [1, 1]
    finally:
        if own_group:
            dist.destroy_process_group()


def test_grouped_scale_replay_and_tails(monkeypatch):
    torch.manual_seed(468)
    a, b, sa, sb = _grouped_operands(512, 8)
    # Guard rows, zero blocks, E4M3 subnormals, cancellation across a chunk
    # boundary, and the two ends of every projection group.
    a, b = a.float(), b.float()
    a[1:5].zero_()
    a[2, :, 0] = 2**-9
    a[3, :, 1023:1025] = 1
    b[:, 1023:1025] = torch.tensor([1.0, -1.0], device=a.device).to(a.dtype)
    sb[:, 31:33] = 127
    sa[3].fill_(127)
    a[4, :, -1] = 448
    sa[4].fill_(127)
    b[1023::1024, -1] = 1
    sb[1023::1024, -1] = 127
    a, b = a.to(torch.float8_e4m3fn), b.to(torch.float8_e4m3fn)
    weight = preshuffle_mxfp8_decode_weight(b)
    guard = a.view(torch.uint8).clone(), sa.clone()

    def run(m):
        return _run_grouped(a[1 : m + 1], weight, sa[1 : m + 1], sb)

    monkeypatch.setattr(dep8_regions, "GROUPED_SCALE_FORCED", True)
    warmup_grouped_mxfp8_projection(weight, sb, 8, 512)
    with assert_no_triton_compile(gluon_mm_mxfp8_decode_gfx950):
        for m in range(426, 511, 6):
            monkeypatch.setattr(dep8_regions, "GROUPED_SCALE_FORCED", False)
            control = run(m)
            monkeypatch.setattr(dep8_regions, "GROUPED_SCALE_FORCED", True)
            graph = torch.cuda.CUDAGraph()
            with capture_session(graph), torch.cuda.graph(graph):
                actual = run(m)
            for _ in range(2):
                graph.replay()
                for got, want in zip(actual, control, strict=True):
                    assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))
    assert torch.equal(a.view(torch.uint8), guard[0])
    assert torch.equal(sa, guard[1])


def test_grouped_chain_exactness_includes_padding():
    from tokenspeed_kernel.benchmark.generators._gluon_dsv41_chain import _check_bytes

    expected = [torch.zeros((3, 32), dtype=torch.bfloat16) for _ in range(10)]
    for index in range(len(expected)):
        actual = [v.clone() for v in expected]
        _check_bytes(actual, expected)
        actual[index][-1, -1] = -0.0
        with pytest.raises(AssertionError, match="differs"):
            _check_bytes(actual, expected)


def test_grouped_chain_weight_layout():
    from tokenspeed_kernel.benchmark.generators.gemm import (
        _expand_weight,
        _grouped_weight,
    )

    values = torch.arange(64).repeat(64, 1).bfloat16()
    raw, compact = _grouped_weight(values, 468)
    assert compact.shape == (2, 2)
    expanded = _expand_weight(raw, compact)
    for i in range(2):
        for j in range(2):
            block = slice(32 * i, 32 * i + 32), slice(32 * j, 32 * j + 32)
            scale = 2.0 ** (int(compact[i, j]) - 127)
            assert torch.equal(expanded[block].float(), raw[block].float() * scale)


def test_grouped_chain_checkpoint_inputs():
    import json
    import os
    from pathlib import Path

    from tokenspeed_kernel.benchmark.generators._gluon_dsv41_chain import (
        _attention_layer,
        _layer_weights,
    )

    if "TOKENSPEED_DSV41_CHECKPOINT" not in os.environ:
        pytest.skip("needs the local DSV4.1 Flash checkpoint")
    root = Path(os.environ["TOKENSPEED_DSV41_CHECKPOINT"])
    raw = json.loads((root / "config.json").read_text())
    for layer in range(40):
        weights = _layer_weights(root, layer)
        for name, shape in (("attn.wo_a", (8192, 4096)), ("attn.wo_b", (5120, 8192))):
            assert weights[name + ".weight"].shape == shape
            assert weights[name + ".weight"].dtype == torch.float8_e4m3fn
            assert weights[name + ".scale"].shape == tuple(d // 32 for d in shape)
            assert weights[name + ".scale"].dtype == torch.float8_e8m0fnu
        assert weights["hc_ffn_fn"].shape == (24, 20480)
        assert weights["hc_ffn_scale"].shape == (3,)
        assert weights["hc_ffn_base"].shape == (24,)
        assert weights["ffn_norm.weight"].shape == (5120,)
        assert weights["attn.attn_sink"].shape == (64,)
    for layer in (0, 2, 20):
        _, attn = _attention_layer(raw, layer, "cpu")
        assert attn.wo_b.weight_scale_inv.shape == (5120, 256)
        assert all(
            attn._wo_a_mxfp8_rows(m)
            for m in (150, 420, *range(426, 511, 6), 516, 594, 636)
        )
        scale = attn.wo_b.weight_scale_inv
        compact = _layer_weights(root, layer)["attn.wo_b.scale"]
        with torch.no_grad():
            scale.weight_loader(scale, compact)
            attn.wo_b.quant_method.process_weights_after_loading(attn.wo_b)
        assert torch.equal(scale, compact.view(torch.uint8).repeat_interleave(32, 0))
        assert attn.wo_b.quant_method.prepared_weight_scales is None


def test_grouped_scale_quantization_boundaries(monkeypatch):
    """Exact sparse dot products, including cancellation between scale slots."""
    from tokenspeed_kernel.numerics.torch.quantization import quantize_fp8_ue8m0_groups

    rows = 426
    # Every column reads both ends of K and the boundary between chunks.
    # In units of 2^-14, 1.625 + {1,2}/128 straddles the 1e-4 amax floor.
    terms = torch.tensor(
        [
            [0, 0, 0, 0],
            [2**-9, 0, 0, 0],
            [1.625, 1 / 128, 0, 0],
            [1.625, 2 / 128, 0, 0],
            [0, 448, -448, 0],
            [0, 448, -448, 2**-9],
            [448, 0, 0, -2],
            [448, 0, 0, 0],
            [448, 0, 0, 2],
            [-448, 0, 0, 0],
        ],
        device="cuda",
    )
    factors = torch.arange(rows, device="cuda") % len(terms)
    values = terms[factors]
    a = torch.zeros((rows, 8, 4096), device="cuda")
    a[:, :, [0, 1023, 1024, 4095]] = values[:, None, :]
    a = a.to(torch.float8_e4m3fn)
    b = torch.ones((8192, 4096), device="cuda").to(a.dtype)
    weight = preshuffle_mxfp8_decode_weight(b)
    sb = torch.full((8192, 128), 127, device="cuda", dtype=torch.uint8)
    exponent = torch.where((factors == 2) | (factors == 3), -14, 0)
    sa = (127 + exponent[:, None]).expand(rows, 1024).to(torch.uint8).contiguous()
    product = (values.sum(1) * torch.exp2(exponent.float()))[:, None].expand(rows, 8192)
    want, scales = quantize_fp8_ue8m0_groups(product.bfloat16(), 32, min_amax=1e-4)
    for forced in (False, True):
        monkeypatch.setattr(dep8_regions, "GROUPED_SCALE_FORCED", forced)
        actual = _run_grouped(a, weight, sa, sb)
        assert torch.equal(actual[0].view(torch.uint8), want.view(torch.uint8))
        assert torch.equal(actual[1], scales.to(torch.uint8))

    # The public call owns its output. Supply guarded views to the same
    # kernel to catch writes past the final partial tile.
    codes_buf, scale_buf = (
        torch.full((rows + 2, width), 0xA5, device="cuda", dtype=torch.uint8)
        for width in (8192, 256)
    )
    codes = codes_buf[1:-1].view(a.dtype)
    bytes_out = scale_buf[1:-1]
    decode._launch(
        a,
        weight,
        sa,
        sb,
        codes,
        decode._choose_grouped_quant_config(rows, 8, 1024, 4096),
        None,
        None,
        weight,
        group_n=1024,
        quant=(codes, bytes_out),
        grouped_chunk=4,
    )
    for storage in (codes_buf, scale_buf):
        assert (storage[[0, -1]] == 0xA5).all()
    assert torch.equal(codes_buf[1:-1], want.view(torch.uint8))
    assert torch.equal(bytes_out, scales.to(torch.uint8))


@pytest.mark.parametrize("rows,batch", [(468, 53), (426, 71)])
def test_grouped_chain_graph(rows, batch):
    """Run paired captures and every independent reference without timing."""
    import os
    from pathlib import Path

    from tokenspeed_kernel.benchmark.ci import load_suite
    from tokenspeed_kernel.benchmark.generators.gemm import prepare_dsv41_decode_chain
    from tokenspeed_kernel.benchmark.harness import KernelBenchmarkHarness
    from tokenspeed_kernel.platform import current_platform

    if "TOKENSPEED_DSV41_CHAIN_SUITE" not in os.environ:
        pytest.skip("needs the suite from dep8_served_cases.py --decode-chain")
    suite = load_suite(Path(os.environ["TOKENSPEED_DSV41_CHAIN_SUITE"]))
    seen = set()
    for case in suite.cases:
        request = case.request
        params = request.parameters
        if request.cold_cache or (6 * params["graph_batch"], params["batch"]) != (
            rows,
            batch,
        ):
            continue
        key = params["compress_ratio"], params["weights"]
        if key in seen:
            continue
        prepared = prepare_dsv41_decode_chain(request, current_platform())
        result = KernelBenchmarkHarness._run_validation(prepared.validation)
        assert result["passed"], (case.id, result)
        seen.add(key)
        del prepared
    assert seen == {
        (r, source) for r in (0, 1, 2) for source in ("generated", "checkpoint")
    }


def _prefix_mask(att):
    fields = {"rope_positions": 0, "swa_slots": -1, "swa_lens": 0}
    if att["HAS_GLOBAL"]:
        fields.update(global_slots=-1, global_lens=0)
    original = {name: att[name].clone() for name in fields}

    def refresh(live):
        # Leave the queries nonzero even behind the mask. Only the selection
        # metadata should determine which rows have keys.
        for name, fill in fields.items():
            att[name][:live].copy_(original[name][:live])
            att[name][live:].fill_(fill)

    return refresh


@pytest.mark.parametrize("global_keys", [True, False])
def test_grouped_chain_prefix_mask(global_keys):
    fields = dict(rope_positions=1, swa_slots=2, swa_lens=3)
    if global_keys:
        fields.update(global_slots=4, global_lens=5)
    att = {name: torch.arange(18).view(6, 3) + n for name, n in fields.items()}
    addresses = {name: tensor.data_ptr() for name, tensor in att.items()}
    refresh = _prefix_mask(dict(att, HAS_GLOBAL=global_keys))
    for live in (0, 6, 2, 5, 1, 6):
        refresh(live)
        for name, n in fields.items():
            expected = torch.arange(18).view(6, 3) + n
            expected[live:] = -1 if name.endswith("slots") else 0
            assert att[name].data_ptr() == addresses[name]
            assert torch.equal(att[name], expected)


def _check_prefix(actual, full, idle, live):
    from tokenspeed_kernel.benchmark.generators._gluon_dsv41_chain import _check_bytes

    for part, expected in ((slice(live), full), (slice(live, None), idle)):
        _check_bytes((x[part] for x in actual), (y[part] for y in expected))


def test_grouped_chain_rejects_stale_prefix():
    full = [torch.arange(6).view(3, 2) + i for i in range(10)]
    idle = [x + 100 for x in full]
    mixed = [torch.cat((x[:1], y[1:])) for x, y in zip(full, idle, strict=True)]
    _check_prefix(mixed, full, idle, 1)
    for stale in (0, 2):
        with pytest.raises(AssertionError, match="differs"):
            _check_prefix(mixed, full, idle, stale)


@torch.no_grad()
def _check_grouped_masks(prepared, graph):
    from tokenspeed_kernel.benchmark.generators._gluon_dsv41_chain import (
        _capture,
        _check_bytes,
        _eager,
    )
    from tokenspeed_kernel.benchmark.harness import KernelBenchmarkHarness

    invoke = prepared.invocation.invoke
    rows = graph * 6
    with _capture(invoke, rows, False) as (control, att), _capture(
        invoke, rows, True
    ) as (trial, other):
        for key in (
            "q",
            "swa_slots",
            "swa_lens",
            "global_slots",
            "global_lens",
            "rope_positions",
        ):
            assert att[key].data_ptr() == other[key].data_ptr()
        refresh = _prefix_mask(att)

        def endpoint(live):
            refresh(live)
            result = KernelBenchmarkHarness._run_validation(prepared.validation)
            assert result["passed"], (live, result)
            expected = _eager(invoke, rows, False)
            _check_bytes(control(), expected)
            _check_bytes(trial(), expected)
            return expected

        full = endpoint(rows)
        idle = endpoint(0)
        assert torch.all(full[0].float().flatten(1).ne(0).any(dim=1))
        assert not torch.count_nonzero(idle[0].float())
        # Each output row depends only on its own attention and carried
        # state. Splice independently checked endpoints, never two replays
        # that might both have ignored the refreshed mask.
        for batch in (*range(1, graph + 1), *range(graph - 1, -1, -1)):
            live = batch * 6
            refresh(live)
            for replay in ((control, trial) if batch % 2 else (trial, control)):
                _check_prefix(replay(), full, idle, live)


@pytest.mark.parametrize("graph", [71, 78])
def test_grouped_decode_changing_masks(graph):
    """EXPERIMENT: two fixed graphs, all live prefixes and eager endpoints."""
    import os
    from pathlib import Path

    from tokenspeed_kernel.benchmark.ci import load_suite
    from tokenspeed_kernel.benchmark.generators.gemm import prepare_dsv41_decode_chain
    from tokenspeed_kernel.platform import current_platform

    if "TOKENSPEED_DSV41_CHAIN_SUITE" not in os.environ:
        pytest.skip("needs the --decode-coverage suite")
    suite = load_suite(Path(os.environ["TOKENSPEED_DSV41_CHAIN_SUITE"]))
    seen = set()
    for case in suite.cases:
        req = case.request
        p = req.parameters
        if req.timing_mode != "eager" or req.cold_cache or p["graph_batch"] != graph:
            continue
        assert p["batch"] == graph and p["weights"] == "checkpoint"
        assert p["layer"] not in seen
        prepared = prepare_dsv41_decode_chain(req, current_platform())
        _check_grouped_masks(prepared, graph)
        print(
            f"EXPERIMENT {case.id} layer={p['layer']} masks=0..{graph} passed",
            flush=True,
        )
        seen.add(p["layer"])
        del prepared
    assert seen == set(range(40))


@pytest.mark.parametrize("forced", [None, False, True])
def test_wo_b96_selection(monkeypatch, forced):
    table = dep8_regions.WO_B96_REGIONS
    env = {} if forced is None else {table.switch: str(int(forced))}
    monkeypatch.setattr(dep8_regions, "WO_B96_FORCED", table.forced(env))
    n, k = 5120, 8192
    assert decode.supports_preshuffled_mxfp8_decode_gfx950(n, k) is bool(forced)
    a = torch.empty((516, k), dtype=torch.float8_e4m3fn)
    b = torch.empty((n, k), dtype=a.dtype)
    sa = torch.empty((516, k // 32), dtype=torch.uint8)
    sb = torch.empty((n, k // 32), dtype=torch.uint8)
    copy = torch.empty_like(b)
    for m in range(420, 517):
        on = bool(forced) and m in range(426, 511, 6)
        args = a[:m], b, sa[:m], sb, torch.bfloat16, [1, 32], None
        assert decode.can_launch_wo_b96(*args, copy) is on
        assert not decode.can_launch_wo_b96(*args, None)
        assert not dep8_regions.uses_wo_b96(m, n, k // 2)
        assert not dep8_regions.uses_wo_b96(m, n // 2, k)
        tile = decode._choose_preshuffled_config(m, n, k)
        assert tile == ((96, 128, 128, 1, 4, 8, 1, 8) if on else None)
    args = a[:468], b, sa[:468], sb
    for dtype, block, out, weight in (
        (torch.float16, [1, 32], None, copy),
        (torch.bfloat16, [128, 128], None, copy),
        (torch.bfloat16, [1, 32], None, copy.t()),
        (torch.bfloat16, [1, 32], torch.empty(n, 468).t(), copy),
    ):
        assert not decode.can_launch_wo_b96(*args, dtype, block, out, weight)


def test_wo_b96_counters(monkeypatch):
    count = gluon_mm_mxfp8_decode_num_counters_gfx950
    monkeypatch.setattr(dep8_regions, "WO_B96_FORCED", True)
    for rows in range(426, 511, 6):
        assert count(rows, 5120, 8192, fp32_scales=False, preshuffled=True) == 0
    for fp32, copy in ((False, False), (True, True)):
        with pytest.raises(ValueError, match="does not cover"):
            count(468, 5120, 8192, fp32_scales=fp32, preshuffled=copy)
    # An unaligned scale can still select the ordinary split-K tile when
    # both routes exist. The preshuffled 256-row tile alone would need zero.
    for copy in (False, True):
        assert count(256, 1792, 5120, fp32_scales=False, preshuffled=copy) == 112
    assert count(256, 1792, 5120, fp32_scales=True, preshuffled=True) == 112


@pytest.mark.parametrize("m", range(426, 511, 6))
def test_wo_b96_tail(monkeypatch, m):
    """EXPERIMENT: check the split result, FP32 and both output edges."""
    from tokenspeed_kernel.benchmark.generators._gluon_dsv41_chain import _compare_bytes

    monkeypatch.setattr(dep8_regions, "WO_B96_FORCED", True)
    torch.manual_seed(15000 + m)
    a, b, sa, sb = _operands(m, 5120, 8192)
    storage = torch.full((m + 97, 5120), -37.0, device=a.device, dtype=torch.bfloat16)
    out = storage[1 : m + 1]
    result = _run(
        a, b, sa, sb, out=out, b_preshuffled=preshuffle_mxfp8_decode_weight(b)
    )
    assert result.data_ptr() == out.data_ptr()
    torch.testing.assert_close(
        result.float(), _reference(a, b, sa, sb), atol=_ATOL, rtol=_RTOL
    )
    assert (storage[0] == -37).all() and (storage[m + 1 :] == -37).all()

    control = mm.launch_gluon_mm_mxfp8_gfx950(
        a,
        b,
        sa,
        sb,
        torch.bfloat16,
        alpha=None,
        block_size=[1, 32],
        out=None,
        shuffled_B_scales=mm.shuffle_mxfp8_weight_scales(sb),
    )
    _compare_bytes((result,), (control,), ("B",))


@pytest.mark.parametrize("graph", [71, 78, 81, 85])
def test_wo_b96_changing_masks(monkeypatch, graph):
    """EXPERIMENT: keep the upstream graph policy fixed as live rows change."""
    from pathlib import Path

    from tokenspeed_kernel.benchmark.ci import load_suite
    from tokenspeed_kernel.benchmark.generators.gemm import prepare_dsv41_decode_chain
    from tokenspeed_kernel.platform import current_platform

    if "TOKENSPEED_DSV41_WO_B_SUITE" not in os.environ:
        pytest.skip("needs the --wo-b suite")
    monkeypatch.setattr(dep8_regions, "WO_B96_FORCED", False)
    suite = load_suite(Path(os.environ["TOKENSPEED_DSV41_WO_B_SUITE"]))
    seen = set()
    for case in suite.cases:
        req = case.request
        p = req.parameters
        if (
            req.timing_mode != "graph_replay"
            or req.cold_cache
            or not p["batch"] == p["graph_batch"] == graph
        ):
            continue
        assert p["layer"] not in seen
        prepared = prepare_dsv41_decode_chain(req, current_platform())
        _check_grouped_masks(prepared, graph)
        print(
            f"EXPERIMENT {case.id} layer={p['layer']} masks=0..{graph} passed",
            flush=True,
        )
        seen.add(p["layer"])
        del prepared
    assert seen == set(range(40))


def test_wo_b96_dispatch(monkeypatch):
    """Exercise registry and copy forwarding with the device launches replaced."""
    from tokenspeed_kernel.ops.gemm import gluon
    from tokenspeed_kernel.ops.gemm import mm as kernel_mm

    a = torch.empty((510, 8192), dtype=torch.float8_e4m3fn)
    b = torch.empty((5120, 8192), dtype=a.dtype)
    sa = torch.empty((510, 256), dtype=torch.uint8)
    sb = torch.empty((5120, 256), dtype=torch.uint8)
    copy = torch.empty_like(b)
    calls = []

    def large(*args, **kwargs):
        calls.append("large")
        return args[0]

    def unsplit(*args, **kwargs):
        assert kwargs["B_preshuffled"] is copy and kwargs["counters"] is None
        calls.append("unsplit")
        return args[0]

    monkeypatch.setattr(gluon, "_mm_mxfp8_impl", large)
    monkeypatch.setattr(gluon, "_mm_mxfp8_decode_impl", unsplit)
    for forced in (None, False, True, False):
        monkeypatch.setattr(dep8_regions, "WO_B96_FORCED", forced)
        for rows, weight in (
            (420, copy),
            (468, None),
            (468, copy),
            (469, copy),
            (510, copy),
        ):
            kernel_mm(
                a[:rows],
                b,
                A_scales=sa[:rows],
                B_scales=sb,
                quant="mxfp8",
                out_dtype=torch.bfloat16,
                block_size=[1, 32],
                decode_B=weight,
            )
        selected = "unsplit" if forced else "large"
        assert calls == ["large", "large", selected, "large", selected]
        calls.clear()
