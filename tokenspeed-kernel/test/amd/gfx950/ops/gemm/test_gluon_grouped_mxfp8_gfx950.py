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

"""The gfx950 grouped MXFP8 GEMM: DeepSeek V4.1's wo_a under
``TOKENSPEED_DSV41_WO_A_FP8`` (on by default, ``=0`` off;
``gemm/mxfp8/grouped.py``).

Without a device (a gfx950 platform stand-in): the tile table at every
served row, the scale preparation, the operand checks, the registry's
selection with and without the switch, the torch reference the device tests
compare against, and that every served launch compiles for gfx950 without
spills. With a gfx950 GPU: the output against that reference at the served
rows (decode 1-128, 384, 450, 504, 600 and 1,024; Mix 22,408 and 31,083),
BF16 and quantized, and in graph replay.
"""

from __future__ import annotations

import importlib
import math
import re

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.numerics.torch.gemm import (  # noqa: E402
    torch_mm_fp8_blockscale,
)
from tokenspeed_kernel.numerics.torch.quantization import (  # noqa: E402
    dequantize_fp8_groups,
    quantize_fp8_ue8m0_groups,
)
from tokenspeed_kernel.ops.gemm import (  # noqa: E402
    grouped_fp8_projection,
    grouped_fp8_projection_quantize_fp8,
    has_grouped_fp8_projection,
    plan_fp8_projection,
)
from tokenspeed_kernel.ops.gemm.gluon import dsv41_wo_a_fp8_enabled  # noqa: E402
from tokenspeed_kernel.registry import KernelRegistry  # noqa: E402
from tokenspeed_kernel.selection import NoKernelFoundError  # noqa: E402

grouped = importlib.import_module("tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.grouped")
decode = importlib.import_module("tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode")
mm = importlib.import_module("tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm")
preshuffle_mxfp8_weight_gfx950 = importlib.import_module(
    "tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.preshuffle"
).preshuffle_mxfp8_weight_gfx950

GROUPS, N, K = 8, 1024, 4096
SWITCH = "TOKENSPEED_DSV41_WO_A_FP8"
# DEP8's decode rows (6 a request at 64-100 requests) and Mix rows (the mean
# and the largest rank of a prompt pass), and every row up to 128.
DECODE_ROWS = [*range(1, 129), 384, 450, 504, 600, 1024]
MIX_ROWS = [22408, 31083]
LDS_BYTES = 160 * 1024
# amd_kernels' contract for the same GEMM (its reference.py): against the
# exactly dequantized FP32 product rounded once to BF16, cos >= 0.99999 and
# rel L2 <= 1e-3; the quantized output, dequantized, rel L2 <= 5e-3 against
# the reference's quantization. vLLM's kernel measured 2.2e-4 and 0.0266
# against the BF16-input reference.
REL_L2_MAX = 1e-3
COS_MIN = 0.99999
QUANT_REL_L2_MAX = 5e-3

requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a gfx950 GPU"
)


def _clear_selection():
    KernelRegistry.get().clear_cache()


@pytest.fixture
def switch(monkeypatch):
    """Set or clear TOKENSPEED_DSV41_WO_A_FP8 (None: unset, the default) with
    fresh registry selections."""

    def set_switch(value: str | None):
        if value is None:
            monkeypatch.delenv(SWITCH, raising=False)
        else:
            monkeypatch.setenv(SWITCH, value)
        _clear_selection()

    yield set_switch
    _clear_selection()


# -- reference --------------------------------------------------------------


def reference_grouped(x, x_scales, weight, weight_scales) -> torch.Tensor:
    """BF16 ``[M, groups * N]``: each group's exactly dequantized operands
    multiplied in FP32 and rounded once (TokenSpeed's MXFP8 reference)."""
    m, groups, k = x.shape
    n = weight.numel() // (groups * k)
    w = weight.view(groups, n, k)
    ws = weight_scales.view(groups, n, k // 32)
    return torch.cat(
        [
            torch_mm_fp8_blockscale(
                x[:, g],
                w[g],
                x_scales[:, g],
                ws[g],
                torch.bfloat16,
                block_size=[1, 32],
            )
            for g in range(groups)
        ],
        dim=1,
    )


def quantize_reference(values: torch.Tensor):
    """Group-32 E4M3 codes and UE8M0 bytes of BF16 ``values`` by the group
    quantizers' rule (``quantize_fp8_ue8m0_groups``, amax floored at 1e-4)."""
    codes, exponents = quantize_fp8_ue8m0_groups(values, 32, min_amax=1e-4)
    return codes, exponents.to(torch.uint8)


def errors(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float, float]:
    """(relative L2, cosine, max abs) of ``actual`` against ``expected``."""
    a, e = actual.double().flatten(), expected.double().flatten()
    rel = ((a - e).norm() / e.norm().clamp_min(1e-30)).item()
    cos = (a @ e / (a.norm() * e.norm()).clamp_min(1e-30)).item()
    return rel, cos, (a - e).abs().max().item()


def checkpoint_operands(m: int, device, *, seed: int = 7401):
    """Codes ~ N(0, 0.25) in E4M3, activation bytes 120..127 per 32 K and the
    checkpoint's 32 x 32 weight bytes (118..123) expanded to one per row and
    32 K, as the model's loader stores ``wo_a_scale_inv``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn((m, GROUPS, K), generator=gen) * 0.5).to(torch.float8_e4m3fn)
    xs = torch.randint(120, 128, (m, GROUPS, K // 32), generator=gen, dtype=torch.uint8)
    w = (torch.randn((GROUPS * N, K), generator=gen) * 0.5).to(torch.float8_e4m3fn)
    blocks = torch.randint(
        118, 124, (GROUPS * N // 32, K // 32), generator=gen, dtype=torch.uint8
    )
    ws = blocks.repeat_interleave(32, dim=0)
    return tuple(t.to(device) for t in (x, xs, w, ws))


def test_reference_is_the_dequantized_grouped_einsum():
    m, groups, n, k = 5, 3, 64, 256
    gen = torch.Generator().manual_seed(3)
    x = (torch.randn((m, groups, k), generator=gen)).to(torch.float8_e4m3fn)
    xs = torch.randint(118, 130, (m, groups, k // 32), generator=gen, dtype=torch.uint8)
    w = (torch.randn((groups * n, k), generator=gen)).to(torch.float8_e4m3fn)
    ws = torch.randint(
        118, 130, (groups * n, k // 32), generator=gen, dtype=torch.uint8
    )
    expected = torch.einsum(
        "mgk,gnk->mgn",
        dequantize_fp8_groups(x, xs, 32).double(),
        dequantize_fp8_groups(w, ws, 32).view(groups, n, k).double(),
    ).reshape(m, groups * n)
    actual = reference_grouped(x, xs, w, ws)
    # One BF16 rounding of an FP32 sum: within a BF16 ulp.
    torch.testing.assert_close(actual.double(), expected, rtol=2**-8, atol=1e-6)


def test_quantize_reference_rounds_scales_up_to_powers_of_two():
    values = torch.tensor([[448.0] * 32 + [450.0] + [0.0] * 31], dtype=torch.bfloat16)
    codes, scales = quantize_reference(values)
    # 448 / 448 = 1 exactly: byte 127; 450 / 448 rounds up to 2: byte 128,
    # and 450 / 2 = 225 rounds to the E4M3 code 224.
    assert scales.tolist() == [[127, 128]]
    assert codes.float()[0, 0].item() == 448.0
    assert codes.float()[0, 32].item() == 224.0


# -- tile table, scales, checks, selection (no device) -----------------------


def _lds_bytes(config) -> int:
    block_m, block_n, block_k, *_, buffers, _, _ = config
    # Operand tiles of every buffer, padded 16 bytes a KiB.
    return buffers * (block_m * block_k + block_k * block_n) * (1024 + 16) // 1024


@pytest.mark.parametrize("m", range(1, 1025))
def test_tile_table_serves_every_decode_row(m):
    config = grouped.grouped_decode_config(m, GROUPS, N, K)
    block_m, block_n, block_k, warps_m, warps_n, buffers, split_k, xcds = config
    assert N % block_n == 0 and block_n % 32 == 0
    assert block_m >= 16 and block_m & (block_m - 1) == 0
    assert K % block_k == 0 and K // block_k >= buffers - 1
    assert block_m % (16 * warps_m) == 0 and block_n % (16 * warps_n) == 0
    assert split_k == 1 and xcds == 8
    assert _lds_bytes(config) <= LDS_BYTES
    assert config == grouped._GROUPED_DECODE_CONFIGS[(GROUPS, N, K)][grouped._bucket(m)]


def _warmup_counts(max_tokens: int) -> list[int]:
    """The row counts warmup_fp8_projections launches the gfx950 grouped
    projection at: each of the grouped kernel's M buckets (clipped to
    max_tokens), largest first, and max_tokens itself above the last."""
    counts = sorted({min(b, max_tokens) for b in grouped.GROUPED_M_BUCKETS})[::-1]
    return ([max_tokens] if max_tokens > grouped.GROUPED_M_BUCKETS[-1] else []) + counts


@pytest.mark.parametrize("max_tokens", [6, 600, 1024, 8192])
def test_warmup_launches_each_grouped_bucket(monkeypatch, max_tokens):
    """warmup_fp8_projections warms the grouped projection, BF16 and
    quantized, at one row count per bucket of the grouped kernel's table
    (grouped.GROUPED_M_BUCKETS, the decode kernel's buckets) and at
    max_tokens above them (the large-tile kernel), largest first. The
    launches are recorded, not run."""
    ops_gemm = importlib.import_module("tokenspeed_kernel.ops.gemm")
    launched = []

    def record(form):
        def launch(x, *args, **kwargs):
            launched.append((form, x.shape[0]))
            return x

        return launch

    monkeypatch.setattr(ops_gemm, "grouped_fp8_projection", record("bf16"))
    monkeypatch.setattr(ops_gemm, "grouped_fp8_projection_quantize_fp8", record("fp8"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
    weight = torch.empty((2, 32, 64), dtype=torch.float8_e4m3fn)
    scales = torch.empty((2, 32, 2), dtype=torch.uint8)
    ops_gemm.warmup_fp8_projections(weight, scales, None, None, max_tokens)
    counts = _warmup_counts(max_tokens)
    assert launched == [(form, m) for m in counts for form in ("bf16", "fp8")]
    assert grouped.GROUPED_M_BUCKETS == decode.DECODE_M_BUCKETS


@requires_gpu
@torch.inference_mode()
def test_warmup_runs_each_grouped_bucket_on_the_device(monkeypatch, switch):
    """warmup_fp8_projections on DeepSeek V4.1's wo_a (8 x 1024 x 4096 with
    its prepared scales, the switch at its default) launches the gfx950
    grouped kernels, BF16 and quantized, at each bucket's row count and at
    max_tokens, and they run."""
    ops_gemm = importlib.import_module("tokenspeed_kernel.ops.gemm")
    from tokenspeed_kernel.ops.gemm import prepare_grouped_fp8_projection

    switch(None)
    launched = []
    for name in ("grouped_fp8_projection", "grouped_fp8_projection_quantize_fp8"):
        real = getattr(ops_gemm, name)

        def launch(x, *args, _real=real, _name=name, **kwargs):
            launched.append((_name, x.shape[0]))
            return _real(x, *args, **kwargs)

        monkeypatch.setattr(ops_gemm, name, launch)
    _, _, w, ws = checkpoint_operands(1, "cuda")
    prepared = prepare_grouped_fp8_projection(w, ws, GROUPS)
    assert prepared is not None
    ops_gemm.warmup_fp8_projections(w.view(GROUPS, N, K), prepared, None, None, 2048)
    torch.cuda.synchronize()
    names = ("grouped_fp8_projection", "grouped_fp8_projection_quantize_fp8")
    assert launched == [(name, m) for m in _warmup_counts(2048) for name in names]


@pytest.mark.parametrize("m", [1025, 22408, 31083, 32768])
def test_rows_past_1024_take_the_large_tile_kernel(m):
    assert grouped.grouped_decode_config(m, GROUPS, N, K) is None
    assert N % mm.MXFP8_BLOCK_N == 0


@pytest.mark.parametrize("m", [1, 3, 300, 5000])
def test_shapes_without_a_table_take_a_heuristic_tile_without_split_k(m):
    # A group of 64 columns (not a large-tile multiple) stays on the decode
    # kernel at every row count.
    config = grouped.grouped_decode_config(m, 2, 64, 512)
    assert config is not None and config[6] == 1 and 64 % config[1] == 0


def test_supported_shapes():
    assert grouped.supports_gluon_grouped_mm_mxfp8_gfx950(GROUPS, N, K)
    assert grouped.supports_gluon_grouped_mm_mxfp8_gfx950(2, 128, 512)
    assert not grouped.supports_gluon_grouped_mm_mxfp8_gfx950(8, 96, 4096)
    assert not grouped.supports_gluon_grouped_mm_mxfp8_gfx950(8, 1024, 4000)
    assert not grouped.supports_gluon_grouped_mm_mxfp8_gfx950(8, 1024, 128)


def test_prepared_scales_are_a_copy_of_the_canonical_bytes():
    canonical = torch.randint(110, 130, (GROUPS * N, K // 32), dtype=torch.uint8)
    prepared = grouped.prepare_gluon_grouped_mm_mxfp8_scales(canonical, GROUPS)
    assert prepared.dtype == torch.uint8 and prepared.is_contiguous()
    assert torch.equal(prepared, canonical)
    assert prepared.data_ptr() != canonical.data_ptr()
    with pytest.raises(ValueError, match="uint8"):
        grouped.prepare_gluon_grouped_mm_mxfp8_scales(canonical.float(), GROUPS)
    with pytest.raises(ValueError, match="uint8"):
        grouped.prepare_gluon_grouped_mm_mxfp8_scales(canonical[:-1], GROUPS)


def test_operand_checks_name_the_contract():
    x, xs, w, ws = checkpoint_operands(4, "cpu")
    with pytest.raises(ValueError, match="share one GPU"):
        grouped.launch_gluon_grouped_mm_mxfp8_gfx950(x, xs, w, ws)
    with pytest.raises(ValueError, match="x_scales"):
        grouped.launch_gluon_grouped_mm_mxfp8_gfx950(x, xs[:, :, :-1], w, ws)
    with pytest.raises(ValueError, match="weight_scales"):
        grouped.launch_gluon_grouped_mm_mxfp8_gfx950(x, xs, w, ws.t())
    with pytest.raises(ValueError, match="E4M3 x"):
        grouped.launch_gluon_grouped_mm_mxfp8_gfx950(x.float(), xs, w, ws)


def test_switch_0_offers_no_grouped_fp8_kernel(switch):
    switch("0")
    assert not dsv41_wo_a_fp8_enabled()
    assert not has_grouped_fp8_projection(torch.device("cuda"), N, K)


@pytest.mark.parametrize("value", [None, "1"])
def test_switch_on_selects_the_gfx950_kernels(switch, value):
    # Unset is on: the FP8 wo_a is the default.
    switch(value)
    assert dsv41_wo_a_fp8_enabled()
    device = torch.device("cuda")
    assert has_grouped_fp8_projection(device, N, K)
    for mode, name in (
        ("grouped_fp8_projection", "gluon_grouped_fp8_projection_gfx950"),
        ("grouped_fp8_projection_fp8", "gluon_grouped_fp8_projection_fp8_gfx950"),
    ):
        plan = plan_fp8_projection(
            mode=mode,
            output_dim=N,
            input_dim=K,
            device=device,
            scale_dtype=torch.uint8,
        )
        assert plan.kernel.name == name
    # wo_b reads the canonical bytes through its own MXFP8 linear: no
    # fp8_projection kernel takes them on gfx950.
    with pytest.raises(NoKernelFoundError):
        plan_fp8_projection(
            mode="fp8_projection",
            output_dim=5120,
            input_dim=GROUPS * 1024,
            device=device,
            scale_dtype=torch.uint8,
        )
    # Unaligned or host-resident weights keep their dequantized path.
    assert not has_grouped_fp8_projection(device, 96, K)
    assert not has_grouped_fp8_projection(torch.device("cpu"), N, K)


# -- compile for gfx950 (no device) -------------------------------------------


class _Compile:
    """``kernel[grid](...)`` -> ``kernel.warmup(..., grid=grid)``."""

    def __init__(self, kernel):
        self.kernel = kernel
        self.compiled = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.compiled.append(self.kernel.warmup(*args, grid=grid, **kwargs))

        return launch


def _field(asm: str, key: str) -> int:
    return int(re.search(rf"{re.escape(key)}\s*(\d+)", asm).group(1))


@pytest.mark.parametrize("quantize", [False, True])
@pytest.mark.parametrize("m", [6, 64, 128, 384, 450, 600, 1024, 22408])
def test_served_launches_compile_for_gfx950_without_spills(monkeypatch, m, quantize):
    if m > grouped.MAX_M and quantize:
        pytest.skip("above 1,024 rows the quantize is its own existing kernel")
    decode_kernel = _Compile(decode.gluon_mm_mxfp8_decode_gfx950)
    large_kernel = _Compile(mm.gluon_mm_mxfp8_gfx950)
    monkeypatch.setattr(decode, "gluon_mm_mxfp8_decode_gfx950", decode_kernel)
    monkeypatch.setattr(mm, "gluon_mm_mxfp8_gfx950", large_kernel)
    x = torch.empty((m, GROUPS, K), dtype=torch.float8_e4m3fn)
    xs = torch.empty((m, GROUPS, K // 32), dtype=torch.uint8)
    w = torch.empty((GROUPS * N, K), dtype=torch.float8_e4m3fn)
    ws = torch.empty((GROUPS * N, K // 32), dtype=torch.uint8)
    out = torch.empty(
        (m, GROUPS * N), dtype=torch.float8_e4m3fn if quantize else torch.bfloat16
    )
    out_scales = (
        torch.empty((m, GROUPS * N // 32), dtype=torch.uint8) if quantize else None
    )
    grouped._launch_grouped(x, xs, w, ws, out, out_scales)
    (compiled,) = decode_kernel.compiled + large_kernel.compiled
    assert bool(large_kernel.compiled) == (m > grouped.MAX_M)
    asm = compiled.asm["amdgcn"]
    assert _field(asm, ".vgpr_spill_count:") == 0
    assert _field(asm, ".sgpr_spill_count:") == 0
    assert compiled.metadata.shared <= LDS_BYTES
    if quantize:
        assert "v_cvt_scalef32_pk_fp8_f32" in asm


# -- device -------------------------------------------------------------------


def _run(x, xs, w, ws, quantize, *, b_preshuffled=False):
    prepared = grouped.prepare_gluon_grouped_mm_mxfp8_scales(ws, GROUPS)
    pre = {"b_preshuffled": True} if b_preshuffled else {}
    if not quantize:
        return grouped.launch_gluon_grouped_mm_mxfp8_gfx950(x, xs, w, prepared, **pre)
    m = x.shape[0]
    out = torch.empty((m, GROUPS * N), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty((m, GROUPS * N // 32), dtype=torch.uint8, device=x.device)
    grouped.launch_gluon_grouped_mm_mxfp8_gfx950(
        x, xs, w, prepared, out, out_scales=scales, **pre
    )
    return out, scales


@requires_gpu
@pytest.mark.parametrize("m", DECODE_ROWS + MIX_ROWS)
def test_bf16_output_matches_the_dequantized_reference(m):
    torch.backends.cuda.matmul.allow_tf32 = False
    x, xs, w, ws = checkpoint_operands(m, "cuda")
    actual = _run(x, xs, w, ws, quantize=False)
    expected = reference_grouped(x, xs, w, ws)
    rel, cos, max_abs = errors(actual, expected)
    assert torch.isfinite(actual).all()
    assert rel <= REL_L2_MAX and cos >= COS_MIN, (m, rel, cos, max_abs)
    # Bitwise repeatable: no atomics into the output, one K split.
    assert torch.equal(_run(x, xs, w, ws, quantize=False), actual)


@requires_gpu
@pytest.mark.parametrize("m", DECODE_ROWS + MIX_ROWS)
def test_quantized_output_is_the_group32_quantize_of_the_bf16_output(m):
    from tokenspeed_kernel.ops.quantization import quantize_fp8

    x, xs, w, ws = checkpoint_operands(m, "cuda")
    codes, scales = _run(x, xs, w, ws, quantize=True)
    bf16 = _run(x, xs, w, ws, quantize=False)
    # The epilogue quantizes the same accumulators the BF16 store rounds, by
    # the separate quantizer's rule: equal bytes.
    q_codes, q_scales = quantize_fp8(
        bf16,
        granularity="token_group",
        group_size=32,
        scale_encoding="ue8m0",
        enable_pdl=False,
        override=None,
        solution=None,
    )
    assert torch.equal(codes.view(torch.uint8), q_codes.view(torch.uint8)), m
    assert torch.equal(scales, q_scales), m
    ref_codes, ref_scales = quantize_reference(reference_grouped(x, xs, w, ws))
    rel, cos, max_abs = errors(
        dequantize_fp8_groups(codes, scales, 32),
        dequantize_fp8_groups(ref_codes, ref_scales, 32),
    )
    assert rel <= QUANT_REL_L2_MAX, (m, rel, cos, max_abs)


@requires_gpu
@pytest.mark.parametrize("quantize", [False, True])
@pytest.mark.parametrize("m", [6, 24, 48, 96, 192, 384, 450, 504, 600, 1024])
def test_lds_scales_are_bitwise_the_register_scales(monkeypatch, m, quantize):
    # Each decode bucket's tile: the decode kernel's scales staged through
    # LDS give the register path's bytes (same MFMAs, same scale bytes).
    x, xs, w, ws = checkpoint_operands(m, "cuda")
    staged = _run(x, xs, w, ws, quantize)
    monkeypatch.setattr(decode, "_lds_scales", lambda *args: False)
    direct = _run(x, xs, w, ws, quantize)
    if quantize:
        assert torch.equal(staged[0].view(torch.uint8), direct[0].view(torch.uint8))
        assert torch.equal(staged[1], direct[1])
    else:
        assert torch.equal(staged.view(torch.int16), direct.view(torch.int16))


@requires_gpu
@pytest.mark.parametrize("direct_b", [True, False])
@pytest.mark.parametrize("quantize", [False, True])
@pytest.mark.parametrize(
    "m", [1, 6, 24, 48, 96, 192, 384, 450, 504, 600, 1024, 1100, 2048]
)
def test_preshuffled_weight_is_bitwise_the_row_major_weight(
    monkeypatch, m, quantize, direct_b
):
    # Every decode bucket's tile (B straight to registers on the one-wave-row
    # tiles, or through LDS in the preshuffled order) and the large-tile
    # kernel past 1,024 rows read the preshuffled stacked weight into the
    # same MFMA operands: bitwise the row-major weight's codes and bytes.
    monkeypatch.setattr(decode, "_PRESHUFFLED_DIRECT_B", direct_b)
    # The row-major table's tile for both (the preshuffled table's own tiles:
    # test_preshuffled_table_tiles_are_bitwise_the_row_major_weight).
    monkeypatch.setattr(grouped, "_GROUPED_PRESHUFFLED_DECODE_CONFIGS", {})
    x, xs, w, ws = checkpoint_operands(m, "cuda")
    expected = _run(x, xs, w, ws, quantize)
    pre = preshuffle_mxfp8_weight_gfx950(w)
    actual = _run(x, xs, pre, ws, quantize, b_preshuffled=True)
    if quantize:
        assert torch.equal(actual[0].view(torch.uint8), expected[0].view(torch.uint8))
        assert torch.equal(actual[1], expected[1])
    else:
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize(
    "value,mode", [(None, "wo_a"), ("", "wo_a"), ("1", "all"), ("0", "none")]
)
def test_preshuffle_mode_defaults_to_the_fp8_wo_a(monkeypatch, value, mode):
    # TOKENSPEED_DSV41_MXFP8_PRESHUFFLE: unset, the FP8 wo_a loads preshuffled
    # (no worse at any decode row measured); 1 every projection; 0 none.
    from tokenspeed_kernel.ops.gemm import dsv41_mxfp8_preshuffle_mode

    if value is None:
        monkeypatch.delenv("TOKENSPEED_DSV41_MXFP8_PRESHUFFLE", raising=False)
    else:
        monkeypatch.setenv("TOKENSPEED_DSV41_MXFP8_PRESHUFFLE", value)
    assert dsv41_mxfp8_preshuffle_mode() == mode


def test_preshuffled_weight_takes_its_own_tiles_where_it_has_them():
    pre = grouped._GROUPED_PRESHUFFLED_DECODE_CONFIGS[(GROUPS, N, K)]
    for m in range(1, 1025):
        bucket = grouped._bucket(m)
        config = grouped.grouped_decode_config(m, GROUPS, N, K, True)
        assert config == pre.get(bucket, grouped.grouped_decode_config(m, GROUPS, N, K))
        assert N % config[1] == 0 and _lds_bytes(config) <= LDS_BYTES
    assert grouped.grouped_decode_config(1025, GROUPS, N, K, True) is None


@requires_gpu
@pytest.mark.parametrize("quantize", [False, True])
@pytest.mark.parametrize("m", [384, 450, 504, 600, 768])
def test_preshuffled_table_tiles_are_bitwise_the_row_major_weight(
    monkeypatch, m, quantize
):
    # The preshuffled table's tile (B straight to registers) against the
    # row-major weight at the same tile, and the reference.
    x, xs, w, ws = checkpoint_operands(m, "cuda")
    tile = grouped.grouped_decode_config(m, GROUPS, N, K, True)
    actual = _run(
        x, xs, preshuffle_mxfp8_weight_gfx950(w), ws, quantize, b_preshuffled=True
    )
    table = {
        **grouped._GROUPED_DECODE_CONFIGS[(GROUPS, N, K)],
        grouped._bucket(m): tile,
    }
    monkeypatch.setitem(grouped._GROUPED_DECODE_CONFIGS, (GROUPS, N, K), table)
    expected = _run(x, xs, w, ws, quantize)
    if quantize:
        assert torch.equal(actual[0].view(torch.uint8), expected[0].view(torch.uint8))
        assert torch.equal(actual[1], expected[1])
    else:
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        rel, cos, max_abs = errors(actual, reference_grouped(x, xs, w, ws))
        assert rel <= REL_L2_MAX and cos >= COS_MIN, (m, rel, cos, max_abs)


@requires_gpu
@pytest.mark.parametrize("m", [6, 450, 600, 2048])
def test_registered_projections_read_a_preshuffled_weight(switch, m):
    # preshuffle_grouped_fp8_projection_weight_ rewrites the stacked weight in
    # place and marks the prepared scales; the registered projections read
    # it preshuffled: bitwise the row-major weight's outputs.
    from tokenspeed_kernel.ops.gemm import (
        is_mxfp8_preshuffled,
        preshuffle_grouped_fp8_projection_weight_,
    )

    switch("1")
    x, xs, w, ws = checkpoint_operands(m, "cuda")
    prepared = grouped.prepare_gluon_grouped_mm_mxfp8_scales(ws, GROUPS)
    expected = grouped_fp8_projection(x, xs, w.view(GROUPS, N, K), prepared, None)
    expected_codes, expected_scales = grouped_fp8_projection_quantize_fp8(
        x, xs, w.view(GROUPS, N, K), prepared
    )
    weight = w.clone()
    marked = grouped.prepare_gluon_grouped_mm_mxfp8_scales(ws, GROUPS)
    assert preshuffle_grouped_fp8_projection_weight_(weight, marked)
    assert is_mxfp8_preshuffled(marked) and not is_mxfp8_preshuffled(prepared)
    view = weight.view(GROUPS, N, K)
    assert torch.equal(grouped_fp8_projection(x, xs, view, marked, None), expected)
    codes, scales = grouped_fp8_projection_quantize_fp8(x, xs, view, marked)
    assert torch.equal(codes.view(torch.uint8), expected_codes.view(torch.uint8))
    assert torch.equal(scales, expected_scales)


@requires_gpu
@pytest.mark.parametrize("m", [6, 384, 450, 600])
def test_registered_projections_replay_in_a_graph(switch, m):
    switch("1")
    x, xs, w, ws = checkpoint_operands(m, "cuda")
    prepared = grouped.prepare_gluon_grouped_mm_mxfp8_scales(ws, GROUPS)
    weight = w.view(GROUPS, N, K)
    eager = grouped_fp8_projection(x, xs, weight, prepared, None)
    eager_codes, eager_scales = grouped_fp8_projection_quantize_fp8(
        x, xs, weight, prepared
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = grouped_fp8_projection(x, xs, weight, prepared, None)
        codes, scales = grouped_fp8_projection_quantize_fp8(x, xs, weight, prepared)
    for _ in range(2):
        graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)
    assert torch.equal(codes.view(torch.uint8), eager_codes.view(torch.uint8))
    assert torch.equal(scales, eager_scales)
    assert out.shape == (m, GROUPS, N) and codes.shape == (m, GROUPS * N)
    assert scales.shape == (m, GROUPS * N // 32) and scales.dtype == torch.uint8


@requires_gpu
def test_fp8_input_error_against_the_bf16_input_reference_is_vllms():
    """The FP8 path's error against BF16 wo_a on the same weight comes from
    rounding wo_a's input (rel L2 0.0268 at BF16 output for vLLM's kernel);
    reported, bounded loosely."""
    from tokenspeed_kernel.ops.quantization import quantize_fp8

    m = 450
    gen = torch.Generator(device="cpu").manual_seed(7401)
    x = torch.randn((m, GROUPS * K), generator=gen).bfloat16().cuda()
    _, _, w, ws = checkpoint_operands(1, "cuda")
    codes, scales = quantize_fp8(
        x,
        granularity="token_group",
        group_size=32,
        scale_encoding="ue8m0",
        enable_pdl=False,
        override=None,
        solution=None,
    )
    actual = _run(
        codes.view(m, GROUPS, K), scales.view(m, GROUPS, K // 32), w, ws, False
    )
    weight = dequantize_fp8_groups(w, ws, 32).view(GROUPS, N, K)
    expected = torch.einsum(
        "mgk,gnk->mgn", x.view(m, GROUPS, K).double(), weight.double()
    ).reshape(m, GROUPS * N)
    rel, cos, _ = errors(actual, expected)
    assert rel < 0.05 and cos > 0.998, (rel, cos)
    assert math.isfinite(rel)
