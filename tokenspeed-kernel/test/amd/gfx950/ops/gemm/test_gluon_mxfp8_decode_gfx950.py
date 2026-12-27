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
