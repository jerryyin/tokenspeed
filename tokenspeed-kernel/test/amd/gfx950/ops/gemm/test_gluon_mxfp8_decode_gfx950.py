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
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 is required for the gfx950 MXFP8 decode GEMM tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.workspace import capture_session, zeroed_state  # noqa: E402
from tokenspeed_kernel_amd._triton import triton  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import decode, mm  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (  # noqa: E402
    gluon_mm_mxfp8_decode_gfx950,
    gluon_mm_mxfp8_decode_num_counters_gfx950,
    launch_gluon_mm_mxfp8_decode_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.preshuffle import (  # noqa: E402
    preshuffle_mxfp8_weight_gfx950,
    unshuffle_mxfp8_weight_gfx950,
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


def _run(a, b, a_scales, b_scales, out=None) -> torch.Tensor:
    counters = zeroed_state(
        gluon_mm_mxfp8_decode_num_counters_gfx950(
            a.shape[0], b.shape[0], a.shape[1], fp32_scales=False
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


# Every tuned UE8M0 config at a row count inside its bucket (the bucket's
# three quarters, which leaves a ragged last M tile in most).
def _inside(bucket: int) -> int:
    """Three quarters of a bucket, or the row after the bucket below it when
    three quarters falls there (1,024: 768 is the 768 bucket's)."""
    below = max((b for b in decode.DECODE_M_BUCKETS if b < bucket), default=0)
    return max(bucket * 3 // 4, below + 1)


_TUNED_CASES = [
    (_inside(bucket), n, k)
    for (n, k), buckets in decode._DECODE_CONFIGS.items()
    for bucket in buckets
]


@pytest.mark.parametrize("m,n,k", _TUNED_CASES)
def test_lds_scales_match_register_scales(m: int, n: int, k: int, monkeypatch) -> None:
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


def test_unaligned_scale_rows_keep_register_scales() -> None:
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


def test_preshuffle_is_aiters_16x16_layout() -> None:
    # aiter's shuffle_weight(w, (16, 16)) for E4M3: [N/16, 16, K/32, 2, 16]
    # permuted to [N/16, K/32, 2, 16, 16]; the byte of (n, k) at
    # preshuffled_offsets' address; unshuffle inverts it.
    n, k = 48, 160
    w = torch.arange(n * k, dtype=torch.int32).remainder(251).to(torch.uint8)
    w = w.view(n, k).view(torch.float8_e4m3fn)
    pre = preshuffle_mxfp8_weight_gfx950(w)
    aiter = w.view(-1, n // 16, 16, k // 32, 2, 16).permute(0, 1, 3, 4, 2, 5)
    assert torch.equal(
        pre.view(torch.uint8).flatten(), aiter.reshape(-1).view(torch.uint8)
    )
    rows = torch.arange(n)[:, None]
    cols = torch.arange(k)[None, :]
    address = (
        (rows // 16) * 16 * k
        + (cols // 32) * 512
        + (cols % 32 // 16) * 256
        + (rows % 16) * 16
        + cols % 16
    )
    flat = pre.view(torch.uint8).flatten()
    assert torch.equal(flat[address], w.view(torch.uint8))
    assert torch.equal(
        unshuffle_mxfp8_weight_gfx950(pre).view(torch.uint8), w.view(torch.uint8)
    )
    with pytest.raises(ValueError):
        preshuffle_mxfp8_weight_gfx950(w[:40])


def _run_config(a, b, a_scales, b_scales, config, *, b_preshuffled=False):
    m, n = a.shape[0], b.shape[0]
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    counters = zeroed_state(
        triton.cdiv(m, config[0]) * triton.cdiv(n, config[1]),
        dtype=torch.int32,
        device=a.device,
    )
    return decode._launch(
        a, b, a_scales, b_scales, out, config, counters, b_preshuffled=b_preshuffled
    )


# Every tuned tile at three quarters of its bucket, the grouped wo_a tiles on
# a dense shape (one wave row: B straight to registers), the 128x256 tile,
# split K, ragged rows, a K tail (unstaged scales, B through LDS) and
# heuristic tiles.
_PRESHUFFLE_CASES = [
    (m, n, k, decode._choose_config(m, n, k, False)) for m, n, k in _TUNED_CASES
] + [
    (450, 5120, 8192, (128, 128, 128, 1, 4, 4, 1, 8)),
    (600, 5120, 2304, (128, 128, 128, 1, 4, 3, 1, 8)),
    (592, 1792, 5120, (128, 256, 128, 1, 4, 3, 1, 8)),
    (384, 1536, 5120, (128, 128, 128, 1, 4, 4, 2, 8)),
    (200, 4096, 1280, (64, 128, 256, 1, 4, 3, 1, 8)),
    (77, 1008, 4096, (64, 128, 128, 1, 4, 5, 1, 8)),
    (450, 5120, 8192, (128, 128, 128, 2, 2, 4, 1, 8)),
    (96, 1024, 1312, decode._choose_config(96, 1024, 1312, False)),
    (6, 4096, 1280, decode._choose_config(6, 4096, 1280, False)),
    (40, 2048, 7168, decode._choose_config(40, 2048, 7168, False)),
]


@pytest.mark.parametrize("direct_b", [True, False])
@pytest.mark.parametrize("m,n,k,config", _PRESHUFFLE_CASES)
def test_preshuffled_b_is_bitwise_the_row_major_weight(
    m: int, n: int, k: int, config, direct_b: bool, monkeypatch
) -> None:
    # The preshuffled weight feeds the same bytes to the same MFMA operands in
    # the same order, B straight to registers (one wave row, staged scales)
    # or through LDS in the preshuffled order: bitwise the row-major result.
    monkeypatch.setattr(decode, "_PRESHUFFLED_DIRECT_B", direct_b)
    torch.manual_seed(0)
    a, b, a_scales, b_scales = _operands(m, n, k)
    expected = _run_config(a, b, a_scales, b_scales, config)
    pre = preshuffle_mxfp8_weight_gfx950(b)
    actual = _run_config(a, pre, a_scales, b_scales, config, b_preshuffled=True)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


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
    (m, n, k, config, decode._scale_chunk(config, k, True))
    for m, n, k, config in _PRESHUFFLE_CASES[: len(_TUNED_CASES)]
    if decode._scale_chunk(config, k, True) > 1
]


@pytest.mark.parametrize("m,n,k,config,chunk", _CHUNK_CASES)
def test_scale_chunks_are_bitwise_the_per_stage_scales(
    m: int, n: int, k: int, config, chunk: int, monkeypatch
) -> None:
    # Copying several K tiles of scales at once moves the same bytes into
    # LDS and reads the same ones back for each MFMA: bitwise the per-stage
    # copies' output (itself bitwise the register path's, above).
    assert decode._scale_chunk(config, k, True) == chunk
    torch.manual_seed(0)
    a, b, a_scales, b_scales = _operands(m, n, k)
    chunked = _run_config(a, b, a_scales, b_scales, config)
    monkeypatch.setattr(decode, "_scale_chunk", lambda *args: 1)
    per_stage = _run_config(a, b, a_scales, b_scales, config)
    assert torch.equal(chunked.view(torch.int16), per_stage.view(torch.int16))


# A preshuffled B straight to registers (one wave row) with scale chunks: the
# steady loop unrolls by lcm(register ring, chunk) (3 x 8, 2 x 8, 2 x 4, 3 x 2,
# 4 x 8), plus a 2x2 tile whose preshuffled B goes through LDS.
_DIRECT_CHUNK_CASES = [
    (592, 5120, 8192, (128, 128, 128, 1, 4, 4, 1, 8), 8),
    (450, 5120, 4096, (64, 128, 256, 1, 4, 3, 1, 8), 8),
    (600, 1792, 5120, (64, 128, 256, 1, 4, 3, 1, 8), 4),
    (384, 5120, 2304, (128, 128, 128, 1, 4, 3, 1, 8), 2),
    (77, 1008, 4096, (64, 128, 128, 1, 4, 5, 1, 8), 8),
    (592, 5120, 8192, (128, 128, 128, 2, 2, 4, 1, 8), 8),
]


@pytest.mark.parametrize("m,n,k,config,chunk", _DIRECT_CHUNK_CASES)
def test_scale_chunks_with_preshuffled_b(
    m: int, n: int, k: int, config, chunk: int, monkeypatch
) -> None:
    # With a preshuffled B (straight to registers where one wave row reads
    # it, else through LDS) the chunked output is bitwise the per-stage
    # copies' and the row-major weight's.
    b_in_lds = config[3] != 1
    assert decode._scale_chunk(config, k, True, b_in_lds) == chunk
    torch.manual_seed(0)
    a, b, a_scales, b_scales = _operands(m, n, k)
    pre = preshuffle_mxfp8_weight_gfx950(b)
    expected = _run_config(a, b, a_scales, b_scales, config)
    chunked = _run_config(a, pre, a_scales, b_scales, config, b_preshuffled=True)
    assert torch.equal(chunked.view(torch.int16), expected.view(torch.int16))
    monkeypatch.setattr(decode, "_scale_chunk", lambda *args: 1)
    per_stage = _run_config(a, pre, a_scales, b_scales, config, b_preshuffled=True)
    assert torch.equal(chunked.view(torch.int16), per_stage.view(torch.int16))


# B straight to registers in aiter's step order (``_direct_b_step``: the
# tile's LDS reads, then the copies, then the MFMAs) on the one-wave-row
# tiles of the DEP8 decode sweep at served rows of each dense shape: 8-, 4-
# and 2-tile scale chunks and per-stage scales, 3- and 4-slot register rings,
# split K and ragged rows.
_DIRECT_B_SERVED_CASES = [
    (592, 5120, 8192, (128, 128, 128, 1, 4, 4, 1, 8)),
    (768, 5120, 8192, (128, 128, 128, 1, 4, 3, 1, 8)),
    (513, 5120, 8192, (128, 256, 128, 1, 4, 3, 1, 8)),
    (640, 5120, 8192, (128, 128, 128, 1, 4, 4, 2, 8)),
    (592, 1792, 5120, (128, 64, 128, 1, 4, 4, 1, 8)),
    (451, 1792, 5120, (64, 128, 128, 1, 4, 4, 1, 8)),
    (704, 4608, 5120, (128, 128, 128, 1, 4, 4, 1, 8)),
    (592, 5120, 2304, (128, 128, 128, 1, 4, 3, 1, 8)),
    (600, 32768, 1280, (128, 128, 128, 1, 4, 3, 1, 8)),
    (385, 4096, 1280, (128, 64, 128, 1, 4, 4, 1, 8)),
    (700, 1536, 5120, (64, 128, 128, 1, 4, 4, 1, 8)),
]


@pytest.mark.parametrize("fence", [False, True])
@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("per_stage", [False, True])
@pytest.mark.parametrize("m,n,k,config", _DIRECT_B_SERVED_CASES)
def test_direct_b_steps_are_bitwise_the_row_major_weight(
    m: int,
    n: int,
    k: int,
    config,
    per_stage: bool,
    early: bool,
    fence: bool,
    monkeypatch,
) -> None:
    # The reads-first step feeds the same bytes and scales to the same MFMAs
    # in the same order as B through LDS from the row-major weight, with B
    # loaded after the MFMAs into its own ring slot or (early, a ring one
    # slot deeper; chunked scales only) before the reads, with or without a
    # scheduling barrier at each step's end (fence).
    assert decode._PRESHUFFLED_DIRECT_B
    monkeypatch.setattr(decode, "_DIRECT_B_EARLY", early)
    monkeypatch.setattr(decode, "_DIRECT_B_STEP_FENCE", fence)
    torch.manual_seed(0)
    a, b, a_scales, b_scales = _operands(m, n, k)
    expected = _run_config(a, b, a_scales, b_scales, config)
    if per_stage:
        monkeypatch.setattr(decode, "_scale_chunk", lambda *args: 1)
    pre = preshuffle_mxfp8_weight_gfx950(b)
    actual = _run_config(a, pre, a_scales, b_scales, config, b_preshuffled=True)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize(
    "m,n,k",
    [
        (n_k_bucket[2] * 3 // 4 + 1, *n_k_bucket[:2])
        for n_k_bucket in sorted(
            (n, k, bucket)
            for (n, k), buckets in decode._PRESHUFFLED_DECODE_CONFIGS.items()
            for bucket in buckets
        )
    ],
)
def test_preshuffled_entries_public_launch_is_bitwise_the_row_major_weight(
    m: int, n: int, k: int
) -> None:
    # The preshuffled weight's own bucket (B straight to registers, no split
    # counters) through the public launcher, bitwise the row-major weight's
    # output from its own selection (the large-tile kernel's rows aside, the
    # row-major reference runs the same tile through decode._launch).
    torch.manual_seed(0)
    a, b, a_scales, b_scales = _operands(m, n, k)
    config = decode._choose_config(m, n, k, False, True)
    assert config in decode._PRESHUFFLED_DECODE_CONFIGS[(n, k)].values()
    counters = zeroed_state(
        max(
            gluon_mm_mxfp8_decode_num_counters_gfx950(
                m, n, k, fp32_scales=False, b_preshuffled=True
            ),
            1,
        ),
        dtype=torch.int32,
        device=a.device,
    )
    pre = preshuffle_mxfp8_weight_gfx950(b)
    actual = launch_gluon_mm_mxfp8_decode_gfx950(
        a,
        pre,
        a_scales,
        b_scales,
        torch.bfloat16,
        alpha=None,
        block_size=[1, 32],
        counters=counters,
        out=None,
        b_preshuffled=True,
    )
    expected = _run_config(a, b, a_scales, b_scales, config)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    torch.testing.assert_close(
        actual.float(), _reference(a, b, a_scales, b_scales), atol=_ATOL, rtol=_RTOL
    )


def test_preshuffled_public_launch_and_contract() -> None:
    torch.manual_seed(0)
    m, n, k = 384, 1792, 5120
    a, b, a_scales, b_scales = _operands(m, n, k)
    counters = zeroed_state(
        gluon_mm_mxfp8_decode_num_counters_gfx950(m, n, k, fp32_scales=False),
        dtype=torch.int32,
        device=a.device,
    )
    pre = preshuffle_mxfp8_weight_gfx950(b)
    kwargs = dict(alpha=None, block_size=[1, 32], counters=counters, out=None)
    actual = launch_gluon_mm_mxfp8_decode_gfx950(
        a, pre, a_scales, b_scales, torch.bfloat16, b_preshuffled=True, **kwargs
    )
    assert torch.equal(actual, _run(a, b, a_scales, b_scales))
    # A row-strided view is not a preshuffled weight.
    strided = torch.cat([pre, pre[:, :32]], dim=1)[:, :k]
    with pytest.raises(ValueError, match="preshuffled"):
        launch_gluon_mm_mxfp8_decode_gfx950(
            a, strided, a_scales, b_scales, torch.bfloat16, b_preshuffled=True, **kwargs
        )
