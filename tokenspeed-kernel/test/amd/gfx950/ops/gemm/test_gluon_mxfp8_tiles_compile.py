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

"""Compile the gfx950 UE8M0 MXFP8 large-tile GEMM's tiles without a GPU.

Each tile is installed for one row count as a _NATIVE_TUNED_CONFIGS entry and
the launcher runs with its kernel launch replaced by ``warmup`` (compile only)
on CPU tensors the device check sees as device tensors. The smaller tiles are
the GPU test's (test_gluon_mxfp8_gfx950.py), at its shapes.
"""

from __future__ import annotations

import importlib
import os
import re

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

mm = importlib.import_module("tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm")


class _DeviceTensor(torch.Tensor):
    """A CPU tensor the launcher's device check accepts (nothing is launched)."""

    @property
    def is_cuda(self):
        return True


def _value(constant):
    return getattr(constant, "value", constant)


def _tensor(shape, dtype):
    return torch.empty(shape, dtype=dtype).as_subclass(_DeviceTensor)


class _Warmup:
    """``kernel[grid](...)`` -> ``kernel.warmup(..., grid=grid)``, keeping the
    compiled kernel and the launch's keyword arguments."""

    def __init__(self, kernel):
        self.kernel = kernel
        self.compiled = {}

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.compiled["kernel"] = self.kernel.warmup(*args, grid=grid, **kwargs)
            self.compiled["kwargs"] = kwargs

        return launch

    def result(self):
        return self.compiled["kernel"], self.compiled["kwargs"]


def _compile(monkeypatch, m, n, k, block_m, block_n, splits):
    warmup = _Warmup(mm.gluon_mm_mxfp8_gfx950)

    class _NoReduce:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: None

    monkeypatch.setattr(mm, "gluon_mm_mxfp8_gfx950", warmup)
    monkeypatch.setattr(mm, "gluon_mm_mxfp8_reduce_gfx950", _NoReduce())
    monkeypatch.setattr(
        mm,
        "growing_stream_scratch",
        lambda key, numel, dtype, device: torch.empty((numel,), dtype=dtype),
    )
    monkeypatch.setitem(
        mm._NATIVE_TUNED_CONFIGS,
        (n, k),
        ((m, m, mm._NativeLaunchConfig(block_m, block_n, splits)),),
    )
    mm.launch_gluon_mm_mxfp8_gfx950(
        _tensor((m, k), torch.float8_e4m3fn),
        _tensor((n, k), torch.float8_e4m3fn),
        _tensor((m, k // 32), torch.uint8),
        _tensor((n, k // 32), torch.uint8),
        torch.bfloat16,
        alpha=None,
        block_size=[1, 32],
        out=None,
    )
    return warmup.result()


SMALLER_TILES = [(128, 128), (256, 128), (128, 64), (64, 64), (64, 128)]
SMALLER_TILE_SHAPES = [
    (600, 1152, 5120, 1),
    (641, 1296, 5120, 2),
    (1531, 1296, 1280, 1),
    (37, 208, 800, 1),
]


@pytest.mark.parametrize("block_m,block_n", SMALLER_TILES)
@pytest.mark.parametrize("m,n,k,splits", SMALLER_TILE_SHAPES)
def test_smaller_ue8m0_tiles_compile(monkeypatch, block_m, block_n, m, n, k, splits):
    compiled, kwargs = _compile(monkeypatch, m, n, k, block_m, block_n, splits)
    amdgcn = compiled.asm["amdgcn"]
    assert "v_mfma_scale_f32_16x16x128_f8f6f4" in amdgcn
    assert "v_mfma_scale_f32_32x32x64_f8f6f4" not in amdgcn
    waves = 4 if min(block_m, block_n) == 64 else 8
    assert kwargs["num_warps"] == waves
    assert (kwargs["WARPS_M"], kwargs["WARPS_N"]) == ((2, 2) if waves == 4 else (2, 4))
    # 64-row tiles never stage scales with async copies.
    if block_m == 64:
        assert _value(kwargs["SCALE_MODE"]) != _value(mm.MXFP8_SCALES_ASYNC)


@pytest.mark.parametrize("block_m", [256, 128])
def test_256_column_tiles_keep_the_32x32_mfma(monkeypatch, block_m):
    compiled, kwargs = _compile(monkeypatch, 600, 5120, 8192, block_m, 256, 2)
    amdgcn = compiled.asm["amdgcn"]
    assert "v_mfma_scale_f32_32x32x64_f8f6f4" in amdgcn
    assert "v_mfma_scale_f32_16x16x128_f8f6f4" not in amdgcn
    assert kwargs["num_warps"] == 8
    assert _value(kwargs["SCALE_MODE"]) == _value(mm.MXFP8_SCALES_ASYNC)


def _instructions(amdgcn):
    """The instruction lines of a listing (no directives, labels or comments)."""
    return [
        line.split(";")[0].strip()
        for line in amdgcn.splitlines()
        if line.startswith("\t") and line.strip()[:1].isalpha()
    ]


def _lds_copy_soffsets(amdgcn):
    """The scalar offset operand of every direct-to-LDS buffer load."""
    return [
        line.split()[-3]
        for line in amdgcn.splitlines()
        if line.strip().startswith("buffer_load_dword")
        and line.rstrip().endswith(" lds")
    ]


@pytest.mark.parametrize(
    "m,n,k,splits",
    [
        # DeepSeek V4.1 DEP8 Mix rows: wo_b, wq_b (short K) and Engram wkv, and
        # a split-K launch of the same tile at decode rows.
        (22408, 5120, 8192, 1),
        (22408, 32768, 1280, 1),
        (32768, 25600, 6144, 1),
        (600, 5120, 8192, 4),
    ],
)
def test_256x256_tile_walks_k_through_buffer_descriptors(monkeypatch, m, n, k, splits):
    # The descriptor walk puts each copy's K position in the scalar offset;
    # the base-pointer walk (MXFP8_DESC_WALK=False) builds a resource per copy
    # and leaves the scalar offset 0.
    compiled, kwargs = _compile(monkeypatch, m, n, k, 256, 256, splits)
    walk = _lds_copy_soffsets(compiled.asm["amdgcn"])
    assert "DESC_WALK_ALLOWED" not in kwargs
    monkeypatch.undo()
    monkeypatch.setattr(mm, "MXFP8_DESC_WALK", False)
    compiled, kwargs = _compile(monkeypatch, m, n, k, 256, 256, splits)
    pointer = _lds_copy_soffsets(compiled.asm["amdgcn"])
    assert _value(kwargs["DESC_WALK_ALLOWED"]) is False
    assert len(walk) == len(pointer) > 0
    assert all(s.startswith("s") for s in walk)
    assert set(pointer) == {"0"}


@pytest.mark.parametrize("block_m,block_n", [(128, 256), (128, 128), (128, 64)])
def test_other_tiles_keep_the_pointer_walk(monkeypatch, block_m, block_n):
    # The descriptor walk acts on the 256x256 tile only: the decode-row tiles
    # compile the same instructions whichever MXFP8_DESC_WALK says.
    compiled, _ = _compile(monkeypatch, 600, 5120, 8192, block_m, block_n, 2)
    walk = compiled.asm["amdgcn"]
    monkeypatch.undo()
    monkeypatch.setattr(mm, "MXFP8_DESC_WALK", False)
    compiled, _ = _compile(monkeypatch, 600, 5120, 8192, block_m, block_n, 2)
    assert set(_lds_copy_soffsets(walk)) == {"0"}
    assert _instructions(walk) == _instructions(compiled.asm["amdgcn"])


def _stores(amdgcn):
    return sum(
        line.strip().startswith("buffer_store_dwordx4") for line in amdgcn.splitlines()
    )


@pytest.mark.parametrize(
    "m,n,k,splits",
    [(22408, 5120, 8192, 1), (22408, 32768, 1280, 1), (8175, 5120, 576, 1)],
)
def test_256x256_tile_stores_quadrants_from_every_wave(monkeypatch, m, n, k, splits):
    # Each wave stores 16 rows of each 128x128 BF16 quadrant: 4 x 16-byte
    # stores a quadrant. The [WARPS_M, WARPS_N] layout holds each quadrant
    # four times over its N warps: 16 stores a quadrant, three in four out
    # of bounds.
    compiled, kwargs = _compile(monkeypatch, m, n, k, 256, 256, splits)
    quadrant = compiled.asm["amdgcn"]
    assert "QUADRANT_STORE_ALLOWED" not in kwargs
    monkeypatch.undo()
    monkeypatch.setattr(mm, "MXFP8_QUADRANT_STORE", False)
    compiled, kwargs = _compile(monkeypatch, m, n, k, 256, 256, splits)
    assert _value(kwargs["QUADRANT_STORE_ALLOWED"]) is False
    assert _stores(quadrant) == 16
    assert _stores(compiled.asm["amdgcn"]) == 64


@pytest.mark.parametrize("block_m,block_n", [(128, 256), (128, 128), (128, 64)])
def test_other_tiles_keep_their_store_layout(monkeypatch, block_m, block_n):
    compiled, _ = _compile(monkeypatch, 600, 5120, 8192, block_m, block_n, 2)
    quadrant = compiled.asm["amdgcn"]
    monkeypatch.undo()
    monkeypatch.setattr(mm, "MXFP8_QUADRANT_STORE", False)
    compiled, _ = _compile(monkeypatch, 600, 5120, 8192, block_m, block_n, 2)
    assert _instructions(quadrant) == _instructions(compiled.asm["amdgcn"])


decode = importlib.import_module("tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode")


@pytest.mark.parametrize(
    "config,k,chunk",
    [
        # wo_b, gate_up / wq_a_wkv: 64 and 40 K tiles take 8-tile chunks.
        ((128, 128, 128, 1, 4, 4, 1, 8), 8192, 8),
        ((128, 128, 128, 2, 2, 4, 1, 8), 5120, 8),
        # 20 tiles: 4; 18 and 10 tiles (shared down, wq_b): 2 with three
        # buffers, none with four (a chunk covers the stages in flight).
        ((128, 128, 128, 1, 4, 4, 1, 8), 2560, 4),
        ((128, 128, 128, 1, 4, 3, 1, 8), 2304, 2),
        ((128, 128, 128, 1, 4, 4, 1, 8), 2304, 1),
        ((128, 128, 128, 1, 4, 3, 1, 8), 1280, 2),
        ((128, 128, 128, 1, 4, 4, 1, 8), 1280, 1),
        # Split K counts a split's tiles.
        ((128, 64, 256, 2, 1, 3, 2, 8), 5120, 2),
        # Two slots of 8- or 4-tile chunks do not fit beside these rings.
        ((128, 64, 256, 2, 1, 3, 1, 8), 5120, 2),
        ((128, 256, 128, 1, 4, 3, 1, 8), 5120, 2),
    ],
)
def test_decode_scale_chunk_rules(config, k, chunk):
    assert decode._scale_chunk(config, k, True) == chunk
    # Register-path scales (FP32 scales, a K tail, unaligned rows) never chunk.
    assert decode._scale_chunk(config, k, False) == 1


def test_decode_scale_chunks_beside_b_in_registers():
    # B straight to registers leaves its stages out of LDS: larger chunks fit.
    config = (64, 128, 256, 1, 4, 3, 1, 8)
    assert decode._scale_chunk(config, 4096, True) == 2
    assert decode._scale_chunk(config, 4096, True, b_in_lds=False) == 8
    config = (128, 256, 128, 1, 4, 3, 1, 8)
    assert decode._scale_chunk(config, 5120, True) == 2
    assert decode._scale_chunk(config, 5120, True, b_in_lds=False) == 8


def _compile_decode(monkeypatch, m, n, k, config, b_preshuffled=False):
    warmup = _Warmup(decode.gluon_mm_mxfp8_decode_gfx950)
    monkeypatch.setattr(decode, "gluon_mm_mxfp8_decode_gfx950", warmup)
    monkeypatch.setattr(
        decode,
        "_get_partial_scratch",
        lambda device, numel: torch.empty((numel,), dtype=torch.float32),
    )
    decode._launch(
        _tensor((m, k), torch.float8_e4m3fn),
        _tensor((n, k), torch.float8_e4m3fn),
        _tensor((m, k // 32), torch.uint8),
        _tensor((n, k // 32), torch.uint8),
        _tensor((m, n), torch.bfloat16),
        config,
        _tensor((4096,), torch.int32),  # split-K arrival counters
        b_preshuffled=b_preshuffled,
    )
    return warmup.result()


@pytest.mark.parametrize(
    "m,n,k,config",
    [
        (592, 5120, 8192, (128, 128, 128, 1, 4, 4, 1, 8)),
        (592, 4608, 5120, (128, 128, 128, 2, 4, 3, 1, 8)),
        (450, 1792, 5120, (128, 64, 256, 2, 1, 3, 1, 8)),
        (600, 5120, 2304, (128, 256, 128, 1, 4, 3, 1, 8)),
    ],
)
def test_decode_scale_chunks_compile(monkeypatch, m, n, k, config):
    # The chunked pipeline compiles within the LDS the launcher allows for it,
    # and its K loop copies a chunk's scales once every SCALE_CHUNK tiles.
    compiled, kwargs = _compile_decode(monkeypatch, m, n, k, config)
    chunk = _value(kwargs["SCALE_CHUNK"])
    assert chunk == decode._scale_chunk(config, k, True) > 1
    assert compiled.metadata.shared <= decode._LDS_BYTES
    amdgcn = compiled.asm["amdgcn"]
    assert "v_mfma_scale_f32_16x16x128_f8f6f4" in amdgcn


@pytest.mark.parametrize(
    "m,n,k,config,chunk",
    [
        # wo_b's 1x4 tile: a 3-slot register ring and 8-tile chunks (24 steps).
        (592, 5120, 8192, (128, 128, 128, 1, 4, 4, 1, 8), 8),
        # The preshuffled FP8 wo_a's 512 / 768 tile on a dense shape.
        (600, 5120, 4096, (64, 128, 256, 1, 4, 3, 1, 8), 8),
    ],
)
def test_decode_scale_chunks_compile_beside_direct_b(
    monkeypatch, m, n, k, config, chunk
):
    if not decode._PRESHUFFLED_DIRECT_B:
        pytest.skip("TOKENSPEED_MXFP8_PRESHUFFLE_DIRECT_B=0 keeps B in LDS")
    compiled, kwargs = _compile_decode(monkeypatch, m, n, k, config, b_preshuffled=True)
    assert _value(kwargs["DIRECT_B"]) and _value(kwargs["SCALE_CHUNK"]) == chunk
    assert compiled.metadata.shared <= decode._LDS_BYTES
    amdgcn = compiled.asm["amdgcn"]
    assert "v_mfma_scale_f32_16x16x128_f8f6f4" in amdgcn


def _inner_loops(amdgcn):
    """Each innermost loop's instruction lines (``_instructions``): from its
    header label to the branch back to it."""
    loops = []
    for label in re.findall(
        r"^(\.LBB\d+_\d+):\s*; =>This Inner Loop Header", amdgcn, flags=re.M
    ):
        body = amdgcn.split(f"\n{label}:", 1)[1]
        loops.append(_instructions(body.split(f"s_cbranch_scc1 {label}\n", 1)[0]))
    return loops


@pytest.mark.parametrize(
    "m,n,k,config,early,tiles",
    [
        # wo_b's 1x4 tile: a 3-slot ring and 8-tile chunks unroll by 24; with
        # B loaded early, a 4-slot ring by 8.
        (592, 5120, 8192, (128, 128, 128, 1, 4, 4, 1, 8), False, 24),
        (592, 5120, 8192, (128, 128, 128, 1, 4, 4, 1, 8), True, 8),
        # A 3-buffer tile (2-slot ring) with 8-tile chunks unrolls by 8; early,
        # a 3-slot ring by 24.
        (592, 5120, 8192, (128, 128, 128, 1, 4, 3, 1, 8), False, 8),
        (592, 5120, 8192, (128, 128, 128, 1, 4, 3, 1, 8), True, 24),
    ],
)
def test_direct_b_reads_a_tile_before_its_copies(
    monkeypatch, m, n, k, config, early, tiles
):
    # B straight to registers runs aiter's step order: all of a tile's A and
    # scale reads issue before the stage's copies, so the K loop waits on LDS
    # reads about twice a tile (the copies-first order read two A fragments
    # at a time ahead of their MFMAs: about ten waits a tile), and keeps one
    # workgroup barrier a tile plus one a scale chunk.
    if not decode._PRESHUFFLED_DIRECT_B:
        pytest.skip("TOKENSPEED_MXFP8_PRESHUFFLE_DIRECT_B=0 keeps B in LDS")
    monkeypatch.setattr(decode, "_DIRECT_B_EARLY", early)
    compiled, kwargs = _compile_decode(monkeypatch, m, n, k, config, b_preshuffled=True)
    assert _value(kwargs["DIRECT_B"]) and _value(kwargs["SCALE_CHUNK"]) == 8
    assert _value(kwargs.get("B_EARLY", False)) == early
    (loop,) = [
        lines
        for lines in _inner_loops(compiled.asm["amdgcn"])
        if any(line.startswith("v_mfma_scale") for line in lines)
    ]
    assert sum(line.startswith("v_mfma_scale") for line in loop) == tiles * 16
    lgkm_waits = sum(
        line.startswith("s_waitcnt") and "lgkmcnt" in line for line in loop
    )
    assert lgkm_waits <= 3 * tiles
    assert sum(line == "s_barrier" for line in loop) == tiles + tiles // 8


def _mfma_loop(amdgcn):
    """The K loop holding the MFMAs (``_inner_loops``)."""
    (loop,) = [
        lines
        for lines in _inner_loops(amdgcn)
        if any(line.startswith("v_mfma_scale") for line in lines)
    ]
    return loop


def _lgkm_waits(lines):
    return sum(line.startswith("s_waitcnt") and "lgkmcnt" in line for line in lines)


def test_direct_b_reads_first_switch_keeps_copies_first_when_off(monkeypatch):
    # TOKENSPEED_MXFP8_DIRECT_B_READS_FIRST (read once at import, on unless
    # "0"): on, the launcher passes no READS_FIRST and the direct-B step reads
    # first; off, it passes READS_FIRST False and the K loop runs the
    # copies-first step: the same MFMAs, more LDS waits a tile.
    if not decode._PRESHUFFLED_DIRECT_B:
        pytest.skip("TOKENSPEED_MXFP8_PRESHUFFLE_DIRECT_B=0 keeps B in LDS")
    assert decode._DIRECT_B_READS_FIRST == (
        os.environ.get("TOKENSPEED_MXFP8_DIRECT_B_READS_FIRST", "1") != "0"
    )
    m, n, k, config, tiles = 592, 5120, 8192, (128, 128, 128, 1, 4, 4, 1, 8), 24
    loops = {}
    for reads_first in (True, False):
        monkeypatch.setattr(decode, "_DIRECT_B_EARLY", False)
        monkeypatch.setattr(decode, "_DIRECT_B_READS_FIRST", reads_first)
        compiled, kwargs = _compile_decode(
            monkeypatch, m, n, k, config, b_preshuffled=True
        )
        assert _value(kwargs["DIRECT_B"]) and _value(kwargs["SCALE_CHUNK"]) == 8
        if reads_first:
            assert "READS_FIRST" not in kwargs
        else:
            assert _value(kwargs["READS_FIRST"]) is False
        loops[reads_first] = _mfma_loop(compiled.asm["amdgcn"])
        monkeypatch.undo()
    for loop in loops.values():
        assert sum(line.startswith("v_mfma_scale") for line in loop) == tiles * 16
    assert _lgkm_waits(loops[True]) <= 3 * tiles < _lgkm_waits(loops[False])


@pytest.mark.parametrize("n,k,config", sorted(decode._PER_STAGE_SCALE_CONFIGS))
def test_decode_per_stage_scales_where_chunks_were_slower(monkeypatch, n, k, config):
    # These served launches keep one K tile's scales a stage (their measured
    # rows were slower with chunks); the rule still allows a chunk there.
    assert decode._scale_chunk(config, k, True) > 1
    m = config[0] * 3
    _, kwargs = _compile_decode(monkeypatch, m, n, k, config)
    assert _value(kwargs["SCALE_CHUNK"]) == 1
