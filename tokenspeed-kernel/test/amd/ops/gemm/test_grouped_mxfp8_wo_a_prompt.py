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

"""DeepSeek V4.1's eight-group wo_a at prompt rows (WO_A_MXFP8_PROMPT_REGIONS)
on gfx950: the grouped MXFP8 decode kernel's quantizing launch at any row
count (``grouped_mxfp8_prompt_projection_fp8``: the decode table to 1,024
rows, the prompt tile above, on the preshuffled E4M3 copy) and the large-tile
grouped GEMM on a canonical copy (``grouped_mxfp8_projection_bf16``).

CPU: selection (the decode registration keeps its 1-1,024 rows, so its
warmup is unchanged) and the kernels compiled for gfx950 without a device.
GPU: each GEMM against the per-group dequantized FP32 reference at prompt
rows, and the two against each other.
"""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.gemm import (
    has_grouped_mxfp8_projection,
    has_grouped_mxfp8_projection_bf16,
    has_grouped_mxfp8_prompt_projection,
)
from tokenspeed_kernel.registry import KernelRegistry
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("the gfx950 grouped MXFP8 registrations", allow_module_level=True)

from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import decode, mm  # noqa: E402

WO_A = (1024, 4096)
# Prompt rows: the decode bucket edge, a P3 chunk (8,192), H1's prompt rounds'
# busiest rank (28,094-32,400 rows) and the 32,768-token chunk's cap.
PROMPT_ROWS = (1025, 2048, 8192, 22408, 28094, 31083, 32400, 32768)
PROMPT_TILE = (128, 256, 256, 1, 4, 2, 1, 8)


@pytest.fixture(autouse=True)
def _fresh_selection():
    # Selections are cached per call geometry.
    KernelRegistry.get().clear_cache()
    yield
    KernelRegistry.get().clear_cache()


@pytest.mark.parametrize("rows", (1, 129, 558, 1024) + PROMPT_ROWS + (65535,))
def test_prompt_projection_serves_every_row_count(rows) -> None:
    assert has_grouped_mxfp8_prompt_projection(rows, 8, *WO_A)
    assert has_grouped_mxfp8_projection_bf16(rows, 8, *WO_A)


def test_prompt_rows_stop_at_the_32_bit_offsets_and_eight_groups() -> None:
    # The quantizing launch: (M - 1) x 8 x 4,096 + 4,096 activation bytes stay
    # below 2 ** 31 to 65,536 rows; the large tile's M x 8 x 4,096 to 65,535.
    assert has_grouped_mxfp8_prompt_projection(65536, 8, *WO_A)
    assert not has_grouped_mxfp8_prompt_projection(65537, 8, *WO_A)
    assert not has_grouped_mxfp8_projection_bf16(65536, 8, *WO_A)
    for groups in (2, 4):
        assert not has_grouped_mxfp8_prompt_projection(4096, groups, *WO_A)
        assert not has_grouped_mxfp8_projection_bf16(4096, groups, *WO_A)
    assert not has_grouped_mxfp8_prompt_projection(4096, 8, 1024, 2048)


def test_the_decode_registration_keeps_its_rows() -> None:
    """The decode rows' op (and so its startup warmup, which walks buckets
    while it serves) still stops at 1,024 rows."""
    assert has_grouped_mxfp8_projection(1024, 8, *WO_A)
    for rows in PROMPT_ROWS:
        assert not has_grouped_mxfp8_projection(rows, 8, *WO_A)
    for m in range(1, 1100):
        assert (decode._choose_grouped_quant_config(m, 8, *WO_A) is not None) == (
            m <= 1024
        )


@pytest.mark.parametrize("rows", range(1, 1025, 7))
def test_prompt_choice_is_the_decode_table_to_1024_rows(rows) -> None:
    assert decode._choose_grouped_quant_prompt_config(
        rows, 8, *WO_A
    ) == decode._choose_grouped_quant_config(rows, 8, *WO_A)


@pytest.mark.parametrize("rows", PROMPT_ROWS)
def test_prompt_tile_above_1024_rows(rows) -> None:
    assert decode._choose_grouped_quant_prompt_config(rows, 8, *WO_A) == PROMPT_TILE
    # No tile for shapes without one (the two TP4 groups stop at 512 rows).
    assert decode._choose_grouped_quant_prompt_config(rows, 2, *WO_A) is None


class _Warmup:
    """kernel[grid](...) compiles the launch with ``warmup`` (no device: the
    platform stand-in's Triton driver) and records it."""

    def __init__(self, kernel, launches):
        self.kernel, self.launches = kernel, launches

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            compiled = self.kernel.warmup(*args, grid=grid, **kwargs)
            self.launches.append((grid, kwargs, compiled))

        return launch


def _amdhsa(asm: str, field: str) -> int:
    import re

    match = re.search(rf"^\s*{re.escape(field)}\s+(\d+)", asm, re.MULTILINE)
    assert match, field
    return int(match.group(1))


@pytest.mark.parametrize("rows", (1025, 32768))
def test_prompt_tile_compiles(monkeypatch, rows) -> None:
    """CPU (gfx950 stand-in): the quantizing grouped launch at prompt rows,
    the prompt tile over the preshuffled weight, compiles without spills or
    scratch, its codes and bytes leaving by buffer stores; one launch covers
    every group (grid = M tiles x 32 N tiles of 256)."""
    launches = []
    monkeypatch.setattr(
        decode,
        "gluon_mm_mxfp8_decode_gfx950",
        _Warmup(decode.gluon_mm_mxfp8_decode_gfx950, launches),
    )
    a = torch.zeros((rows, 8, 4096), dtype=torch.float8_e4m3fn)
    a_scales = torch.zeros((rows, 8 * 128), dtype=torch.uint8)
    b = torch.zeros((8 * 1024, 4096), dtype=torch.float8_e4m3fn)
    b_scales = torch.zeros((8 * 1024, 128), dtype=torch.uint8)
    decode.launch_gluon_grouped_mm_mxfp8_prompt_quant_gfx950(
        a, a_scales, b, b_scales, torch.zeros(1, dtype=torch.int32)
    )
    ((grid, kwargs, compiled),) = launches
    assert grid == (-(-rows // 128) * 32,)
    assert kwargs["QUANT"] is True and kwargs["B_PRESHUFFLED"] is True
    assert kwargs["GROUP_N"] == 1024 and kwargs["BLOCK_M"] == 128
    asm = compiled.asm["amdgcn"]
    assert _amdhsa(asm, ".amdhsa_private_segment_fixed_size") == 0
    assert "scratch_" not in asm
    assert compiled.metadata.shared <= 160 * 1024
    assert "v_mfma_scale_f32_16x16x128_f8f6f4" in asm


@pytest.mark.parametrize("rows", (1025, 32768))
def test_large_tile_grouped_gemm_compiles(monkeypatch, rows) -> None:
    """CPU (gfx950 stand-in): the 256 x 256 large tile with the group offset
    (GROUP_N 1,024) compiles at prompt rows over a canonical weight; the
    plain GEMM's launch passes none of the group arguments."""
    launches = []
    monkeypatch.setattr(
        mm,
        "gluon_mm_mxfp8_gfx950",
        _Warmup(mm.gluon_mm_mxfp8_gfx950, launches),
    )
    x = torch.zeros((rows, 8, 4096), dtype=torch.float8_e4m3fn)
    x_scales = torch.zeros((rows, 8 * 128), dtype=torch.uint8)
    b = torch.zeros((8 * 1024, 4096), dtype=torch.float8_e4m3fn)
    b_scales = torch.zeros((8 * 1024, 128), dtype=torch.uint8)
    out = mm.launch_gluon_grouped_mm_mxfp8_large_gfx950(x, x_scales, b, b_scales)
    assert out.shape == (rows, 8192) and out.dtype == torch.bfloat16
    ((grid, kwargs, compiled),) = launches
    assert grid == (-(-rows // 256) * 32,)
    assert kwargs["GROUP_N"] == 1024
    assert kwargs["stride_ag"] == 4096 and kwargs["stride_asg"] == 128
    asm = compiled.asm["amdgcn"]
    assert compiled.metadata.shared <= 160 * 1024
    assert "v_mfma_scale_f32_" in asm


def test_large_tile_refuses_what_it_does_not_cover() -> None:
    x = torch.zeros((64, 8, 4096), dtype=torch.float8_e4m3fn)
    x_scales = torch.zeros((64, 8 * 128), dtype=torch.uint8)
    b = torch.zeros((8 * 1024, 4096), dtype=torch.float8_e4m3fn)
    b_scales = torch.zeros((8 * 1024, 128), dtype=torch.uint8)
    launch = mm.launch_gluon_grouped_mm_mxfp8_large_gfx950
    with pytest.raises(ValueError, match="E4M3 x"):
        launch(x.view(torch.uint8), x_scales, b, b_scales)
    with pytest.raises(ValueError, match="does not cover"):
        launch(
            torch.zeros((64, 8, 4096 + 128), dtype=torch.float8_e4m3fn),
            torch.zeros((64, 8 * 132), dtype=torch.uint8),
            torch.zeros((8 * 1024, 4096 + 128), dtype=torch.float8_e4m3fn),
            torch.zeros((8 * 1024, 132), dtype=torch.uint8),
        )
    with pytest.raises(ValueError, match="x_scales"):
        launch(x, x_scales[:, :512], b, b_scales)
    with pytest.raises(ValueError, match="weight_scales"):
        launch(x, x_scales, b, b_scales.t())
    with pytest.raises(ValueError, match="out"):
        launch(x, x_scales, b, b_scales, torch.empty((64, 8192), dtype=torch.float32))


# GPU: against the per-group dequantized FP32 reference.

needs_device = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="gfx950 grouped MXFP8 GEMMs on the device"
)


def _operands(m: int):
    n, k = WO_A
    a = (torch.randn((m, 8, k), device="cuda") * 0.5).to(torch.float8_e4m3fn)
    b = (torch.randn((8 * n, k), device="cuda") * 0.5).to(torch.float8_e4m3fn)
    a_scales = torch.randint(
        120, 130, (m, 8 * k // 32), device="cuda", dtype=torch.uint8
    )
    b_scales = torch.randint(
        118, 128, (8 * n, k // 32), device="cuda", dtype=torch.uint8
    )
    return a, b, a_scales, b_scales


def _dequantized(a, b, a_scales, b_scales, dtype=torch.float32):
    """The codes times their E8M0 scales: [M, groups, K] and [groups * N, K].
    Every value is exact in FP32 and BF16 (4 significant bits, exponents in
    range), and every product of two in FP32 (8 significant bits)."""
    m, groups, k = a.shape
    a_deq = a.to(dtype) * torch.exp2(a_scales.to(dtype) - 127).view(
        m, groups, k // 32
    ).repeat_interleave(32, dim=2)
    b_deq = b.to(dtype) * torch.exp2(b_scales.to(dtype) - 127).repeat_interleave(
        32, dim=1
    )
    return a_deq, b_deq


def _grouped(a_deq, b_deq) -> torch.Tensor:
    """x @ W^T per group, [M, groups * N], in the operands' dtype."""
    groups = a_deq.shape[1]
    n = b_deq.shape[0] // groups
    return torch.cat(
        [a_deq[:, g] @ b_deq[g * n : (g + 1) * n].t() for g in range(groups)], dim=1
    )


def _reference(a, b, a_scales, b_scales) -> torch.Tensor:
    """FP32 x @ W^T per group from the dequantized codes, [M, 8 * N]."""
    return _grouped(*_dequantized(a, b, a_scales, b_scales))


# The error a correct BF16-output grouped GEMM shows against a reference sum
# of the same exact FP32 products s = sum_k p_k (K = 4,096 a group):
# - any order of the K - 1 FP32 additions (round to nearest, u = 2**-24; an
#   MFMA's wider internal sums only lower it) gives |sum_hat - s| <=
#   gamma * sum_k |p_k|, gamma = (K - 1) u / (1 - (K - 1) u) = 2.4414e-4
#   (Higham, Accuracy and Stability, eq. 4.4), for the kernel's order and
#   for the reference's alike;
# - the kernel rounds its FP32 sum k to BF16 once: |bf16(k) - k| <= 2**-8 |k|
#   (8 significant bits; the half-ulp just above a power of two).
# Against an FP32 reference r (two orders): |bf16(k) - r| <= 2**-8 |k| +
# 2 gamma S <= 2**-8 |r| + (1 + 2**-8) 2 gamma S, S = sum_k |p_k|. Against
# an FP64 one, gamma + gamma_64 in place of 2 gamma. The old atol 1e-3 left
# room for the accumulation term only where 2 gamma S < 1e-3, S < 2.05.
_K = WO_A[1]
_GAMMA = (_K - 1) * 2.0**-24 / (1 - (_K - 1) * 2.0**-24)
_GAMMA64 = (_K - 1) * 2.0**-53 / (1 - (_K - 1) * 2.0**-53)
_BF16_U = 2.0**-8


def _abs_sums(a, b, a_scales, b_scales, dtype=torch.float32) -> torch.Tensor:
    """S = sum_k |p_k| per output, rounded up past its own summation error
    (all terms positive: at most gamma of it in FP32)."""
    a_deq, b_deq = _dequantized(a, b, a_scales, b_scales, dtype)
    sums = _grouped(a_deq.abs(), b_deq.abs())
    gamma = _GAMMA if dtype == torch.float32 else _GAMMA64
    return sums / (1 - gamma)


def _bf16_bound(reference, abs_sums, accumulation) -> torch.Tensor:
    """|bf16 output - reference| a correct kernel can show (above)."""
    return _BF16_U * reference.abs() + (1 + _BF16_U) * accumulation * abs_sums


def _check_bf16(out, a, b, a_scales, b_scales, reference) -> None:
    """The large tile's BF16 output against the FP32 reference, each element
    within _bf16_bound for two FP32 orders."""
    bound = _bf16_bound(reference, _abs_sums(a, b, a_scales, b_scales), 2 * _GAMMA)
    error = (out.float() - reference).abs()
    over = error > bound
    assert not over.any(), (
        f"{int(over.sum())} of {error.numel()} elements over the bound; "
        f"worst error / bound {float((error / bound).max()):.4f}"
    )


def _check_codes(codes, scales, reference) -> None:
    from tokenspeed_kernel.ops.quantization import quantize_fp8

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
    torch.testing.assert_close(
        codes.float() * group_scale,
        reference,
        atol=float(group_scale.max()) * 2**-8,
        rtol=2**-3,
    )


@needs_device
@pytest.mark.parametrize("m", (1025, 2048, 8192, 22408, 32768))
def test_prompt_projection_matches_dequantized_reference(m: int) -> None:
    from tokenspeed_kernel.ops.gemm import grouped_mxfp8_prompt_projection_quantize_fp8

    torch.manual_seed(m)
    a, b, a_scales, b_scales = _operands(m)
    codes, scales = grouped_mxfp8_prompt_projection_quantize_fp8(
        a, a_scales, decode.preshuffle_mxfp8_decode_weight(b), b_scales
    )
    _check_codes(codes, scales, _reference(a, b, a_scales, b_scales))


@needs_device
@pytest.mark.parametrize("m", (1025, 8192, 32768))
def test_large_tile_matches_dequantized_reference(m: int) -> None:
    from tokenspeed_kernel.ops.gemm import grouped_mxfp8_projection_bf16

    torch.manual_seed(m + 1)
    a, b, a_scales, b_scales = _operands(m)
    out = grouped_mxfp8_projection_bf16(a, a_scales, b, b_scales)
    _check_bf16(out, a, b, a_scales, b_scales, _reference(a, b, a_scales, b_scales))


@needs_device
def test_attention_codes_view_feeds_both_gemms() -> None:
    """The model hands the attention's codes [T, 64, 512] viewed as [T, 8,
    4096] and its bytes [T, 1024]: both GEMMs read those views directly."""
    from tokenspeed_kernel.ops.gemm import (
        grouped_mxfp8_projection_bf16,
        grouped_mxfp8_prompt_projection_quantize_fp8,
    )

    torch.manual_seed(5)
    m = 4100
    a, b, a_scales, b_scales = _operands(m)
    heads = a.view(m, 64, 512)
    x = heads[:, :64].reshape(m, 8, -1)
    codes, scales = grouped_mxfp8_prompt_projection_quantize_fp8(
        x, a_scales[:, :1024], decode.preshuffle_mxfp8_decode_weight(b), b_scales
    )
    reference = _reference(a, b, a_scales, b_scales)
    _check_codes(codes, scales, reference)
    out = grouped_mxfp8_projection_bf16(x, a_scales[:, :1024], b, b_scales)
    _check_bf16(out, a, b, a_scales, b_scales, reference)


# r3-d1r's four red cases (seed, rows, the codes view): the large tile's
# operands exactly as the two tests above draw them.
_D1R_RED_CASES = ((1026, 1025, False), (8193, 8192, False), (32769, 32768, False))
_D1R_RED_CASES += ((5, 4100, True),)


@needs_device
@pytest.mark.parametrize("seed,m,view", _D1R_RED_CASES)
def test_large_tile_error_against_fp64_beside_the_bf16_path(seed, m, view) -> None:
    """The large tile and the served BF16 path (grouped_bf16_projection of the
    dequantized BF16 rows and weight, as main serves wo_a at prompt rows)
    against an FP64 reference: every element of the large tile within the
    bound for one FP32 order (_bf16_bound), and above the BF16 path's error
    by no more than that bound. The elements outside the old atol 1e-3 /
    rtol 2**-8 against the FP32 reference are printed, one ``D1R-FP64`` JSON
    line each, with both errors and the bound."""
    import json

    from tokenspeed_kernel.ops.gemm import (
        grouped_bf16_projection,
        grouped_mxfp8_projection_bf16,
    )

    torch.manual_seed(seed)
    a, b, a_scales, b_scales = _operands(m)
    x = a.view(m, 64, 512)[:, :64].reshape(m, 8, -1) if view else a
    large = grouped_mxfp8_projection_bf16(x, a_scales[:, :1024], b, b_scales).float()
    a_deq, b_deq = _dequantized(a, b, a_scales, b_scales)
    served = grouped_bf16_projection(
        a_deq.bfloat16(), b_deq.bfloat16().view(8, WO_A[0], WO_A[1]), None, None
    )
    served = served.flatten(1).float()
    reference32 = _grouped(a_deq, b_deq)
    del a_deq, b_deq
    reference64 = _grouped(*_dequantized(a, b, a_scales, b_scales, torch.float64))
    abs_sums = _abs_sums(a, b, a_scales, b_scales, torch.float64)
    bound = _bf16_bound(reference64, abs_sums, _GAMMA + _GAMMA64)
    error_large = (large.double() - reference64).abs()
    error_served = (served.double() - reference64).abs()
    red = (large - reference32).abs() > 1e-3 + 2**-8 * reference32.abs()
    for row, col in red.nonzero().tolist():
        print(
            "D1R-FP64 "
            + json.dumps(
                {
                    "seed": seed,
                    "m": m,
                    "view": view,
                    "index": [row, col],
                    "reference64": float(reference64[row, col]),
                    "reference32": float(reference32[row, col]),
                    "large": float(large[row, col]),
                    "served": float(served[row, col]),
                    "error_large": float(error_large[row, col]),
                    "error_served": float(error_served[row, col]),
                    "abs_sum": float(abs_sums[row, col]),
                    "bound": float(bound[row, col]),
                }
            )
        )
    summary = {
        "seed": seed,
        "m": m,
        "view": view,
        "red_elements": int(red.sum()),
        "max_error_large": float(error_large.max()),
        "max_error_served": float(error_served.max()),
        "max_large_over_bound": float((error_large / bound).max()),
        "max_served_over_bound": float((error_served / bound).max()),
        "max_large_minus_served_over_bound": float(
            ((error_large - error_served) / bound).max()
        ),
        "mean_error_large": float(error_large.mean()),
        "mean_error_served": float(error_served.mean()),
    }
    print("D1R-FP64-SUMMARY " + json.dumps(summary))
    assert not (error_large > bound).any(), summary
    assert not (error_large - error_served > bound).any(), summary
