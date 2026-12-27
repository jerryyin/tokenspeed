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
from tokenspeed_kernel.numerics.torch.gemm import torch_mm_fp8_blockscale
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 is required for MXFP8 Gluon GEMM tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.gemm import mm as kernel_mm
from tokenspeed_kernel.ops.gemm import (  # noqa: E402
    prepare_shuffled_mxfp8_weight_scales,
)
from tokenspeed_kernel.profiling import ShapeCapture  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import dep8_regions  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import mm as mxfp8_mm  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm import (  # noqa: E402
    _mxfp8_launch_metadata,
    _mxfp8_num_splits,
    gluon_mm_mxfp8_gfx950,
    gluon_mm_mxfp8_reduce_gfx950,
    launch_gluon_mm_mxfp8_gfx950,
    supports_mxfp8_gemm_shape,
)

# noqa: E402


def _inputs(
    m: int, n: int, k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(7)
    a = (torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.05).to(
        torch.float8_e4m3fn
    )
    b = (torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.05).to(
        torch.float8_e4m3fn
    )
    a_scales = torch.randint(124, 129, (m, k // 32), device="cuda", dtype=torch.uint8)
    b_scales = torch.randint(124, 129, (n, k // 32), device="cuda", dtype=torch.uint8)
    return a, b, a_scales, b_scales


@pytest.mark.parametrize("k", [512, 1280])
def test_mxfp8_gemm_matches_dequantized_reference(k: int) -> None:
    m, n = 256, 256
    a, b, a_scales, b_scales = _inputs(m, n, k)
    backing = torch.empty((m, n + 17), device="cuda", dtype=torch.bfloat16)
    out = backing[:, :n]

    actual = launch_gluon_mm_mxfp8_gfx950(
        a,
        b,
        a_scales,
        b_scales,
        torch.bfloat16,
        alpha=None,
        block_size=[1, 32],
        out=out,
    )
    expected = torch_mm_fp8_blockscale(
        a, b, a_scales, b_scales, actual.dtype, block_size=[1, 32]
    )

    assert actual is out
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "m,n,k",
    [
        # Ragged M tile, N not a multiple of 256, split-K partials.
        (641, 1152, 5120),
        # Ragged M and N tiles, unsplit.
        (1531, 1296, 1280),
        # K tail (18 scale groups): shifted K walk, preloaded scale rows.
        (8175, 5120, 576),
        # Fewer rows and columns than one tile, K tail of 800.
        (37, 208, 800),
    ],
)
def test_mxfp8_gemm_ragged_shapes_match_dequantized_reference(
    m: int, n: int, k: int
) -> None:
    a, b, a_scales, b_scales = _inputs(m, n, k)

    actual = launch_gluon_mm_mxfp8_gfx950(
        a,
        b,
        a_scales,
        b_scales,
        torch.bfloat16,
        alpha=None,
        block_size=[1, 32],
        out=None,
    )
    expected = torch_mm_fp8_blockscale(
        a, b, a_scales, b_scales, actual.dtype, block_size=[1, 32]
    )

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "m,n,k",
    [
        (256, 256, 1280),
        # Ragged M tile, split-K partials.
        (641, 1152, 5120),
        # Ragged M and N tiles, unsplit.
        (1531, 1296, 1280),
        # Fewer rows and columns than one tile.
        (37, 208, 768),
    ],
)
def test_mxfp8_gemm_shuffled_weight_scales_match_dequantized_reference(
    m: int, n: int, k: int
) -> None:
    a, b, a_scales, b_scales = _inputs(m, n, k)
    # Scales that differ from B_scales show the kernel reads the shuffled copy.
    changed = b_scales + 1
    shuffled = prepare_shuffled_mxfp8_weight_scales(b, changed)

    actual = kernel_mm(
        a,
        b,
        A_scales=a_scales,
        B_scales=b_scales,
        out_dtype=torch.bfloat16,
        quant="mxfp8",
        block_size=[1, 32],
        override="gluon_mm_mxfp8_gfx950",
        shuffled_B_scales=shuffled,
    )
    expected = torch_mm_fp8_blockscale(
        a, b, a_scales, changed, actual.dtype, block_size=[1, 32]
    )

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


# The UE8M0 tiles below 256x256 / 128x256 (mm.supports_native_tile), each
# installed for one row count as a _NATIVE_TUNED_CONFIGS entry would.
SMALLER_TILES = [(128, 128), (256, 128), (128, 64), (64, 64), (64, 128)]
SMALLER_TILE_SHAPES = [
    # DeepSeek V4.1 DEP8 decode rows on a ragged N, unsplit and split-K.
    (600, 1152, 5120, 1),
    (641, 1296, 5120, 2),
    # Ragged M and N tiles, short K.
    (1531, 1296, 1280, 1),
    # Fewer rows than one tile, K tail of 800: shifted K walk, preloaded scales.
    (37, 208, 800, 1),
]


@pytest.mark.parametrize("block_m,block_n", SMALLER_TILES)
@pytest.mark.parametrize("m,n,k,splits", SMALLER_TILE_SHAPES)
def test_mxfp8_gemm_smaller_tiles_match_dequantized_reference(
    monkeypatch, block_m: int, block_n: int, m: int, n: int, k: int, splits: int
) -> None:
    monkeypatch.setitem(
        mxfp8_mm._NATIVE_TUNED_CONFIGS,
        (n, k),
        ((m, m, mxfp8_mm._NativeLaunchConfig(block_m, block_n, splits)),),
    )
    a, b, a_scales, b_scales = _inputs(m, n, k)

    actual = launch_gluon_mm_mxfp8_gfx950(
        a,
        b,
        a_scales,
        b_scales,
        torch.bfloat16,
        alpha=None,
        block_size=[1, 32],
        out=None,
    )
    expected = torch_mm_fp8_blockscale(
        a, b, a_scales, b_scales, actual.dtype, block_size=[1, 32]
    )

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("block_m,block_n", [(128, 256), (128, 128), (128, 64)])
@pytest.mark.parametrize("m,n,k,splits", [(600, 1152, 5120, 1), (641, 1296, 5120, 2)])
def test_mxfp8_gemm_tuned_tiles_take_served_shuffled_scales(
    monkeypatch, block_m: int, block_n: int, m: int, n: int, k: int, splits: int
) -> None:
    # The served call passes #4563's shuffled weight scales: a 256-column tile
    # reads them, a narrower _NATIVE_TUNED_CONFIGS tile the row-major ones.
    monkeypatch.setitem(
        mxfp8_mm._NATIVE_TUNED_CONFIGS,
        (n, k),
        ((m, m, mxfp8_mm._NativeLaunchConfig(block_m, block_n, splits)),),
    )
    a, b, a_scales, b_scales = _inputs(m, n, k)
    shuffled = prepare_shuffled_mxfp8_weight_scales(b, b_scales)
    assert shuffled is not None

    actual = kernel_mm(
        a,
        b,
        A_scales=a_scales,
        B_scales=b_scales,
        out_dtype=torch.bfloat16,
        quant="mxfp8",
        block_size=[1, 32],
        override="gluon_mm_mxfp8_gfx950",
        shuffled_B_scales=shuffled,
    )
    expected = torch_mm_fp8_blockscale(
        a, b, a_scales, b_scales, actual.dtype, block_size=[1, 32]
    )

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


# DeepSeek V4.1 DEP8 projections (N, K) at Mix-pass rows, where the served
# tile is 256x256 unsplit: wq_a_wkv, wq_b, wo_b, the indexer's wq_b, Engram
# wkv, the shared expert's gate_up and down, DSpark's context_wkv and
# main_proj.
DESC_WALK_SHAPES = [
    (1792, 5120),
    (32768, 1280),
    (5120, 8192),
    (4096, 1280),
    (25600, 6144),
    (4608, 5120),
    (5120, 2304),
    (1536, 5120),
    (5120, 15360),
]


# The 256x256 tile's launch options (mm._large_tile_launch_options): the
# descriptor walk and quadrant stores (the DEP8 launch options), and each with
# the other part main's.
def _BOTH_ON(m, n, k):
    return {}


def _POINTER_WALK(m, n, k):
    return {"DESC_WALK_ALLOWED": False}


def _WARP_GRID_STORE(m, n, k):
    return {"QUADRANT_STORE_ALLOWED": False}


@pytest.mark.parametrize("shuffled", [False, True])
@pytest.mark.parametrize("m", [8192, 16384, 22408, 32768])
@pytest.mark.parametrize("n,k", DESC_WALK_SHAPES)
def test_mxfp8_gemm_descriptor_walk_is_bitwise_the_pointer_walk(
    monkeypatch, m: int, n: int, k: int, shuffled: bool
) -> None:
    # The 256x256 tile copies its K tiles through buffer descriptors with
    # the K position in the scalar offset: the same bytes reach the same LDS
    # tiles, so the output is bitwise the base-pointer walk's, with the
    # row-major weight scales and with #4563's shuffled ones (main's served
    # call).
    assert mxfp8_mm._native_launch_config(m, n, k) == (256, 256, 1)
    # The descriptor walk and quadrant stores, as the final build served them
    # (the DEP8 launch options; TOKENSPEED_DSV41_MXFP8_DEP8=1 everywhere).
    monkeypatch.setattr(mxfp8_mm, "_large_tile_launch_options", _BOTH_ON)
    a, b, a_scales, b_scales = _inputs(m, n, k)
    kwargs = dict(alpha=None, block_size=[1, 32], out=None)
    if shuffled:
        kwargs["shuffled_B_scales"] = prepare_shuffled_mxfp8_weight_scales(b, b_scales)
        assert kwargs["shuffled_B_scales"] is not None
    actual = launch_gluon_mm_mxfp8_gfx950(
        a, b, a_scales, b_scales, torch.bfloat16, **kwargs
    )
    monkeypatch.setattr(mxfp8_mm, "_large_tile_launch_options", _POINTER_WALK)
    expected = launch_gluon_mm_mxfp8_gfx950(
        a, b, a_scales, b_scales, torch.bfloat16, **kwargs
    )
    assert torch.isfinite(expected).all() and expected.abs().max() > 0
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize(
    "m,n,k,splits",
    [
        # Split K (each split's walk starts past K 0), a ragged last row and
        # column tile, and fewer rows and columns than the tile.
        (2048, 5120, 8192, 2),
        (1531, 1296, 2304, 1),
        (37, 208, 1280, 1),
    ],
)
def test_mxfp8_gemm_descriptor_walk_edges_are_bitwise_the_pointer_walk(
    monkeypatch, m: int, n: int, k: int, splits: int
) -> None:
    # The entry applies where the DEP8 tables run: everywhere under "1".
    monkeypatch.setattr(dep8_regions, "FORCED", True)
    monkeypatch.setitem(
        mxfp8_mm._NATIVE_TUNED_CONFIGS,
        (n, k),
        ((m, m, mxfp8_mm._NativeLaunchConfig(256, 256, splits)),),
    )
    monkeypatch.setattr(mxfp8_mm, "_large_tile_launch_options", _BOTH_ON)
    a, b, a_scales, b_scales = _inputs(m, n, k)
    kwargs = dict(alpha=None, block_size=[1, 32], out=None)
    actual = launch_gluon_mm_mxfp8_gfx950(
        a, b, a_scales, b_scales, torch.bfloat16, **kwargs
    )
    monkeypatch.setattr(mxfp8_mm, "_large_tile_launch_options", _POINTER_WALK)
    expected = launch_gluon_mm_mxfp8_gfx950(
        a, b, a_scales, b_scales, torch.bfloat16, **kwargs
    )
    assert torch.isfinite(expected).all() and expected.abs().max() > 0
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("shuffled", [False, True])
@pytest.mark.parametrize("m", [8192, 16384, 22408, 32768])
@pytest.mark.parametrize("n,k", DESC_WALK_SHAPES)
def test_mxfp8_gemm_quadrant_store_is_bitwise_the_warp_grid_store(
    monkeypatch, m: int, n: int, k: int, shuffled: bool
) -> None:
    # The 256x256 tile stores each quadrant from all eight waves: the same
    # BF16 values reach the same addresses as through the [WARPS_M, WARPS_N]
    # store layout (also with #4563's shuffled weight scales, main's served
    # call). Both switches on, as the final build served them.
    monkeypatch.setattr(mxfp8_mm, "_large_tile_launch_options", _BOTH_ON)
    a, b, a_scales, b_scales = _inputs(m, n, k)
    kwargs = dict(alpha=None, block_size=[1, 32], out=None)
    if shuffled:
        kwargs["shuffled_B_scales"] = prepare_shuffled_mxfp8_weight_scales(b, b_scales)
        assert kwargs["shuffled_B_scales"] is not None
    actual = launch_gluon_mm_mxfp8_gfx950(
        a, b, a_scales, b_scales, torch.bfloat16, **kwargs
    )
    monkeypatch.setattr(mxfp8_mm, "_large_tile_launch_options", _WARP_GRID_STORE)
    expected = launch_gluon_mm_mxfp8_gfx950(
        a, b, a_scales, b_scales, torch.bfloat16, **kwargs
    )
    assert torch.isfinite(expected).all() and expected.abs().max() > 0
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize(
    "m,n,k,splits",
    [
        # FP32 split-K partials, a ragged last row and column tile, fewer rows
        # and columns than the tile (masked stores) and a K tail.
        (2048, 5120, 8192, 2),
        (1531, 1296, 2304, 1),
        (37, 208, 1280, 1),
        (8175, 5120, 576, 1),
    ],
)
def test_mxfp8_gemm_quadrant_store_edges_are_bitwise_the_warp_grid_store(
    monkeypatch, m: int, n: int, k: int, splits: int
) -> None:
    # The entry applies where the DEP8 tables run: everywhere under "1".
    monkeypatch.setattr(dep8_regions, "FORCED", True)
    monkeypatch.setitem(
        mxfp8_mm._NATIVE_TUNED_CONFIGS,
        (n, k),
        ((m, m, mxfp8_mm._NativeLaunchConfig(256, 256, splits)),),
    )
    monkeypatch.setattr(mxfp8_mm, "_large_tile_launch_options", _BOTH_ON)
    a, b, a_scales, b_scales = _inputs(m, n, k)
    kwargs = dict(alpha=None, block_size=[1, 32], out=None)
    actual = launch_gluon_mm_mxfp8_gfx950(
        a, b, a_scales, b_scales, torch.bfloat16, **kwargs
    )
    monkeypatch.setattr(mxfp8_mm, "_large_tile_launch_options", _WARP_GRID_STORE)
    expected = launch_gluon_mm_mxfp8_gfx950(
        a, b, a_scales, b_scales, torch.bfloat16, **kwargs
    )
    assert torch.isfinite(expected).all() and expected.abs().max() > 0
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_shuffled_weight_scales_skip_unshuffleable_k() -> None:
    weight = torch.zeros((64, 576), device="cuda", dtype=torch.float8_e4m3fn)
    scales = torch.zeros((64, 18), device="cuda", dtype=torch.uint8)
    assert prepare_shuffled_mxfp8_weight_scales(weight, scales) is None


def test_shuffled_weight_scales_reject_partial_scale_groups() -> None:
    weight = torch.zeros((64, 257), device="cuda", dtype=torch.float8_e4m3fn)
    scales = torch.zeros((64, 8), device="cuda", dtype=torch.uint8)
    with pytest.raises(ValueError):
        prepare_shuffled_mxfp8_weight_scales(weight, scales)


@pytest.mark.parametrize("k", [5120, 576])
def test_mxfp8_gemm_row_counts_reuse_compiled_kernels(k: int) -> None:
    n = 1152
    a, b, a_scales, b_scales = _inputs(8192, n, k)

    def run(rows: int) -> None:
        launch_gluon_mm_mxfp8_gfx950(
            a[:rows],
            b,
            a_scales[:rows],
            b_scales,
            torch.bfloat16,
            alpha=None,
            block_size=[1, 32],
            out=None,
        )

    # Warm the split-K and the direct-output launches.
    run(641)
    run(8192)
    with assert_no_triton_compile(gluon_mm_mxfp8_gfx950, gluon_mm_mxfp8_reduce_gfx950):
        for rows in (300, 1531, 2049, 6622, 8175):
            run(rows)


@pytest.mark.parametrize("k", [512, 1056])
def test_mxfp8_gemm_accepts_row_padded_operands_and_strided_scales(k: int) -> None:
    # K=1056 also takes the K-tail path with direct scale loads.
    m, n = 300, 256
    a_backing = (
        torch.randn((m, k + 16), device="cuda", dtype=torch.bfloat16) * 0.05
    ).to(torch.float8_e4m3fn)
    b_backing = (
        torch.randn((n, k + 16), device="cuda", dtype=torch.bfloat16) * 0.05
    ).to(torch.float8_e4m3fn)
    a = a_backing[:, :k]
    b = b_backing[:, :k]

    groups = k // 32
    a_scale_backing = torch.randint(
        124, 129, (m, groups * 2), device="cuda", dtype=torch.uint8
    )
    b_scale_backing = torch.randint(
        124, 129, (n, groups * 2), device="cuda", dtype=torch.uint8
    )
    a_scales = a_scale_backing[:, ::2]
    b_scales = b_scale_backing[:, ::2]

    actual = launch_gluon_mm_mxfp8_gfx950(
        a,
        b,
        a_scales,
        b_scales,
        torch.bfloat16,
        alpha=None,
        block_size=[1, 32],
        out=None,
    )
    expected = torch_mm_fp8_blockscale(
        a, b, a_scales, b_scales, actual.dtype, block_size=[1, 32]
    )

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_mxfp8_gemm_async_scales_accept_row_padding() -> None:
    m, n, k = 256, 256, 512
    a, b, _, _ = _inputs(m, n, k)
    groups = k // 32
    a_scale_backing = torch.randint(
        124, 129, (m, groups + 4), device="cuda", dtype=torch.uint8
    )
    b_scale_backing = torch.randint(
        124, 129, (n, groups + 4), device="cuda", dtype=torch.uint8
    )
    a_scales = a_scale_backing[:, :groups]
    b_scales = b_scale_backing[:, :groups]

    actual = launch_gluon_mm_mxfp8_gfx950(
        a,
        b,
        a_scales,
        b_scales,
        torch.bfloat16,
        alpha=None,
        block_size=[1, 32],
        out=None,
    )
    expected = torch_mm_fp8_blockscale(
        a, b, a_scales, b_scales, actual.dtype, block_size=[1, 32]
    )

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "m,n,k,selected",
    [
        # wq_a_wkv: the decode kernel serves up to 1,024 rows with the DEP8
        # tables forced (TOKENSPEED_DSV41_MXFP8_DEP8=1) and by default (the
        # region's 768 and 1,024 buckets), to 512 with "0" (main's), the large
        # tile above.
        (1024, 1792, 5120, dep8_regions.FORCED is False),
        (1025, 1792, 5120, True),
        (8175, 1152, 5120, True),
        (641, 5120, 576, True),
        (257, 256, 512, True),
        (256, 4096, 1280, False),
    ],
)
def test_mxfp8_gemm_public_api_selects_prefill_rows(
    m: int, n: int, k: int, selected: bool
) -> None:
    a, b, a_scales, b_scales = _inputs(m, n, k)
    ShapeCapture.reset()
    capture = ShapeCapture.get()
    capture.enabled = True
    try:
        kernel_mm(
            a,
            b,
            A_scales=a_scales,
            B_scales=b_scales,
            out_dtype=torch.bfloat16,
            block_size=[1, 32],
            quant="mxfp8",
        )
    finally:
        capture.enabled = False

    kernel_name = capture._records[-1].kernel_name
    assert (kernel_name == "gluon_mm_mxfp8_gfx950") == selected


def test_mxfp8_gemm_rejects_non_mxfp8_scale_contract() -> None:
    a, b, a_scales, b_scales = _inputs(256, 256, 512)

    with pytest.raises(ValueError, match="must be FP32"):
        launch_gluon_mm_mxfp8_gfx950(
            a,
            b,
            a_scales,
            b_scales,
            torch.bfloat16,
            alpha=None,
            block_size=[128, 128],
            out=None,
        )


def test_mxfp8_shape_contract() -> None:
    assert supports_mxfp8_gemm_shape(8175, 1152, 5120)
    assert supports_mxfp8_gemm_shape(641, 5120, 576)
    assert supports_mxfp8_gemm_shape(1, 16, 288)
    assert not supports_mxfp8_gemm_shape(256, 4100, 1280)
    assert not supports_mxfp8_gemm_shape(256, 4096, 256)
    assert not supports_mxfp8_gemm_shape(256, 4096, 400)


def test_mxfp8_split_k_only_for_underfilled_long_k_launches() -> None:
    assert _mxfp8_num_splits(641, 1152, 5120) > 1
    assert _mxfp8_num_splits(8192, 1152, 5120) == 1
    assert _mxfp8_num_splits(641, 8192, 1280) == 1


@pytest.mark.parametrize(
    ("splits", "out_dtype"), [(1, torch.bfloat16), (4, torch.float32)]
)
def test_mxfp8_launch_metadata_reports_flops_and_tensor_bytes(
    splits: int, out_dtype: torch.dtype
) -> None:
    m, n, k = 1024, 4096, 1280
    # Split-K writes into an FP32 [splits, M, N] partial buffer.
    output = torch.empty((splits, m, n), device="cuda", dtype=out_dtype)

    metadata = _mxfp8_launch_metadata(
        None,
        SimpleNamespace(name="mxfp8"),
        {
            "M": m,
            "N": n,
            "K": k,
            "SPLITS": splits,
            "c_ptr": output,
            "FP32_SCALES": False,
            "CHANNEL_SCALES": False,
        },
    )

    expected_bytes = (
        m * k + n * k + (m + n) * (k // 32) + m * n * splits * output.element_size()
    )
    assert metadata == {
        "name": "mxfp8",
        "flops8": 2 * m * n * k,
        "bytes": expected_bytes,
    }


# P2n (dsv41-mi355-dep8-catch-up-vllm r3-gemm): the non-temporal output
# stores (TOKENSPEED_DSV41_MXFP8_NT_STORE) write the same BF16 values to the
# same addresses: bitwise the cached stores, on the 256x256 tile with and
# without the DEP8 launch options and on the smaller tiles, masked edges
# included; split-K launches keep the cached store (no NT_STORE_ALLOWED).
@pytest.mark.parametrize(
    "m,n,k,block_m,block_n,splits",
    [
        # DeepSeek V4.1 DEP8 prompt rows: wo_b, wq_b, shared gate_up, wq_a_wkv.
        (32768, 5120, 8192, 256, 256, 1),
        (32768, 32768, 1280, 256, 256, 1),
        (22408, 4608, 5120, 256, 256, 1),
        (8192, 1792, 5120, 256, 256, 1),
        # The 128x256 and 128x128 tiles a prompt-row table entry could name.
        (8192, 5120, 8192, 128, 256, 1),
        (8192, 32768, 1280, 128, 128, 1),
        # Ragged and masked edges, and a split-K launch (cached partials).
        (1531, 1296, 2304, 256, 256, 1),
        (37, 208, 1280, 256, 256, 1),
        (2048, 5120, 8192, 256, 256, 2),
    ],
)
@pytest.mark.parametrize("launch_options", [True, False])
def test_mxfp8_gemm_nt_store_is_bitwise_the_cached_store(
    monkeypatch, m, n, k, block_m, block_n, splits, launch_options
) -> None:
    monkeypatch.setattr(dep8_regions, "FORCED", True)
    monkeypatch.setitem(
        mxfp8_mm._NATIVE_TUNED_CONFIGS,
        (n, k),
        ((m, m, mxfp8_mm._NativeLaunchConfig(block_m, block_n, splits)),),
    )
    if not launch_options:
        monkeypatch.setattr(
            mxfp8_mm, "_large_tile_launch_options", _WARP_GRID_STORE_AND_POINTER_WALK
        )
    seen = []
    launch = mxfp8_mm._launch_pipeline_fp32_or_native

    def spy(*args, **kwargs):
        seen.append(dict(kwargs.get("launch_options", {})))
        return launch(*args, **kwargs)

    monkeypatch.setattr(mxfp8_mm, "_launch_pipeline_fp32_or_native", spy)
    a, b, a_scales, b_scales = _inputs(m, n, k)
    kwargs = dict(alpha=None, block_size=[1, 32], out=None)
    kwargs["shuffled_B_scales"] = prepare_shuffled_mxfp8_weight_scales(b, b_scales)
    monkeypatch.setattr(dep8_regions, "NT_STORE_FORCED", True)
    actual = launch_gluon_mm_mxfp8_gfx950(
        a, b, a_scales, b_scales, torch.bfloat16, **kwargs
    )
    monkeypatch.setattr(dep8_regions, "NT_STORE_FORCED", False)
    expected = launch_gluon_mm_mxfp8_gfx950(
        a, b, a_scales, b_scales, torch.bfloat16, **kwargs
    )
    assert seen[0].get("NT_STORE_ALLOWED", False) is (splits == 1)
    assert "NT_STORE_ALLOWED" not in seen[1]
    assert torch.isfinite(expected).all() and expected.abs().max() > 0
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def _WARP_GRID_STORE_AND_POINTER_WALK(m, n, k):
    return dict(mxfp8_mm._MAIN_LARGE_TILE_OPTIONS)
