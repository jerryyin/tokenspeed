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

Each tile is installed for one row count as a _NATIVE_TUNED_CONFIGS entry (with
the DEP8 tables forced, TOKENSPEED_DSV41_MXFP8_DEP8=1) and the launcher runs with its kernel launch replaced by ``warmup`` (compile only)
on CPU tensors the device check sees as device tensors. The smaller tiles are
the GPU test's (test_gluon_mxfp8_gfx950.py), at its shapes.
"""

from __future__ import annotations

import importlib
import re

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

mm = importlib.import_module("tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm")
dep8_regions = importlib.import_module(
    "tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.dep8_regions"
)


class _DeviceTensor(torch.Tensor):
    """A CPU tensor the launcher's device check accepts (nothing is launched)."""

    @property
    def is_cuda(self):
        return True


def _value(constant):
    return getattr(constant, "value", constant)


def _compile(
    monkeypatch,
    m,
    n,
    k,
    block_m,
    block_n,
    splits,
    launch_options=True,
    packed_only=False,
):
    """Compile the launch of one tile; ``launch_options`` False launches it
    with main's K walk and store (outside the DEP8 launch options' rows)."""
    kernel = mm.gluon_mm_mxfp8_gfx950
    compiled = {}

    class _Warmup:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                compiled["kernel"] = kernel.warmup(*args, grid=grid, **kwargs)
                compiled["kwargs"] = kwargs

            return launch

    class _NoReduce:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: None

    monkeypatch.setattr(mm, "gluon_mm_mxfp8_gfx950", _Warmup())
    monkeypatch.setattr(mm, "gluon_mm_mxfp8_reduce_gfx950", _NoReduce())
    monkeypatch.setattr(
        mm,
        "growing_stream_scratch",
        lambda key, numel, dtype, device: torch.empty((numel,), dtype=dtype),
    )
    # The entry applies where the DEP8 tables run: everywhere under "1".
    monkeypatch.setattr(dep8_regions, "FORCED", True)
    if not launch_options:
        monkeypatch.setattr(
            mm,
            "_large_tile_launch_options",
            lambda m, n, k: mm._MAIN_LARGE_TILE_OPTIONS,
        )
    monkeypatch.setitem(
        mm._NATIVE_TUNED_CONFIGS,
        (n, k),
        ((m, m, mm._NativeLaunchConfig(block_m, block_n, splits)),),
    )

    def tensor(shape, dtype):
        return torch.empty(shape, dtype=dtype).as_subclass(_DeviceTensor)

    mm.launch_gluon_mm_mxfp8_gfx950(
        tensor((m, k), torch.float8_e4m3fn),
        tensor((n, k), torch.float8_e4m3fn),
        tensor((m, k // 32), torch.uint8),
        tensor((n, k // 32), torch.uint8),
        torch.bfloat16,
        alpha=None,
        block_size=[1, 32],
        out=None,
        packed_only=packed_only,
    )
    return compiled["kernel"], compiled["kwargs"]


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
    # the base-pointer walk (DESC_WALK_ALLOWED=False: main's walk, outside the
    # DEP8 launch options' rows) builds a resource per copy and leaves the
    # scalar offset 0.
    compiled, kwargs = _compile(monkeypatch, m, n, k, 256, 256, splits)
    walk = _lds_copy_soffsets(compiled.asm["amdgcn"])
    assert "DESC_WALK_ALLOWED" not in kwargs
    monkeypatch.undo()
    compiled, kwargs = _compile(monkeypatch, m, n, k, 256, 256, splits, False)
    pointer = _lds_copy_soffsets(compiled.asm["amdgcn"])
    assert _value(kwargs["DESC_WALK_ALLOWED"]) is False
    assert len(walk) == len(pointer) > 0
    assert all(s.startswith("s") for s in walk)
    assert set(pointer) == {"0"}


@pytest.mark.parametrize("block_m,block_n", [(128, 256), (128, 128), (128, 64)])
def test_other_tiles_keep_the_pointer_walk(monkeypatch, block_m, block_n):
    # The descriptor walk acts on the 256x256 tile only: the decode-row tiles
    # compile the same instructions with and without the launch options.
    compiled, _ = _compile(monkeypatch, 600, 5120, 8192, block_m, block_n, 2)
    walk = compiled.asm["amdgcn"]
    monkeypatch.undo()
    compiled, _ = _compile(monkeypatch, 600, 5120, 8192, block_m, block_n, 2, False)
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
    # of bounds (main's store, outside the DEP8 launch options' rows).
    compiled, kwargs = _compile(monkeypatch, m, n, k, 256, 256, splits)
    quadrant = compiled.asm["amdgcn"]
    assert "QUADRANT_STORE_ALLOWED" not in kwargs
    monkeypatch.undo()
    compiled, kwargs = _compile(monkeypatch, m, n, k, 256, 256, splits, False)
    assert _value(kwargs["QUADRANT_STORE_ALLOWED"]) is False
    assert _stores(quadrant) == 16
    assert _stores(compiled.asm["amdgcn"]) == 64


@pytest.mark.parametrize("block_m,block_n", [(128, 256), (128, 128), (128, 64)])
def test_other_tiles_keep_their_store_layout(monkeypatch, block_m, block_n):
    compiled, _ = _compile(monkeypatch, 600, 5120, 8192, block_m, block_n, 2)
    quadrant = compiled.asm["amdgcn"]
    monkeypatch.undo()
    compiled, _ = _compile(monkeypatch, 600, 5120, 8192, block_m, block_n, 2, False)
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
    # Chunks of up to 8 K tiles (the final build's), where the scales stage.
    assert decode._scale_chunk(config, k, True) == chunk
    # Register-path scales (FP32 scales, a K tail, unaligned rows) never chunk.
    assert decode._scale_chunk(config, k, False) == 1


def _record_decode_compile(monkeypatch):
    kernel = decode.gluon_mm_mxfp8_decode_gfx950
    compiled = {}

    class _Warmup:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                compiled["kernel"] = kernel.warmup(*args, grid=grid, **kwargs)
                compiled["kwargs"] = kwargs

            return launch

    monkeypatch.setattr(decode, "gluon_mm_mxfp8_decode_gfx950", _Warmup())
    return compiled


@pytest.mark.parametrize(
    "rows,graph_rows,prompt,forced,chunk",
    [
        pytest.param(468, 468, False, None, 4, id="graph"),
        pytest.param(468, 468, False, False, 1, id="disabled"),
        pytest.param(426, 426, False, None, 1, id="smaller"),
        pytest.param(468, None, False, None, 1, id="eager"),
        pytest.param(468, None, True, None, 1, id="prompt"),
    ],
)
def test_grouped_scale_compile(monkeypatch, rows, graph_rows, prompt, forced, chunk):
    monkeypatch.setattr(dep8_regions, "GROUPED_SCALE_FORCED", forced)
    compiled = _record_decode_compile(monkeypatch)
    args = (
        torch.empty((rows, 8, 4096), dtype=torch.float8_e4m3fn),
        torch.empty((rows, 1024), dtype=torch.uint8),
        torch.empty((8192, 4096), dtype=torch.float8_e4m3fn),
        torch.empty((8192, 128), dtype=torch.uint8),
        torch.zeros(1, dtype=torch.int32),
    )
    if prompt:
        decode.launch_gluon_grouped_mm_mxfp8_prompt_quant_gfx950(*args)
    else:
        decode.launch_gluon_grouped_mm_mxfp8_decode_quant_gfx950(
            *args, global_decode_graph_rows=graph_rows
        )
    assert compiled["kwargs"]["SCALE_CHUNK"] == chunk
    assert compiled["kernel"].metadata.shared <= decode._LDS_BYTES
    assert _facts(compiled["kernel"].asm["amdgcn"])["spills"] == 0


def _compile_decode(monkeypatch, m, n, k, config, preshuffled=False, packed_only=False):
    """Compile one decode launch; ``preshuffled`` passes B as the preshuffled
    weight (B_PRESHUFFLED: B straight to registers)."""
    compiled = _record_decode_compile(monkeypatch)
    monkeypatch.setattr(
        decode,
        "_get_partial_scratch",
        lambda device, numel: torch.empty((numel,), dtype=torch.float32),
    )

    def tensor(shape, dtype):
        return torch.empty(shape, dtype=dtype).as_subclass(_DeviceTensor)

    decode._launch(
        tensor((m, k), torch.float8_e4m3fn),
        tensor((n, k), torch.float8_e4m3fn),
        tensor((m, k // 32), torch.uint8),
        tensor((n, k // 32), torch.uint8),
        tensor((m, n), torch.bfloat16),
        config,
        tensor((4096,), torch.int32),  # split-K arrival counters
        None,
        tensor((n, k), torch.float8_e4m3fn) if preshuffled else None,
        packed_only=packed_only,
    )
    return compiled["kernel"], compiled["kwargs"]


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
    # and its K loop copies a chunk's scales once every SCALE_CHUNK tiles
    # (the DEP8 launch options at every row: TOKENSPEED_DSV41_MXFP8_DEP8=1).
    monkeypatch.setattr(dep8_regions, "FORCED", True)
    compiled, kwargs = _compile_decode(monkeypatch, m, n, k, config)
    chunk = _value(kwargs["SCALE_CHUNK"])
    assert chunk == decode._scale_chunk(config, k, True) > 1
    assert compiled.metadata.shared <= decode._LDS_BYTES
    amdgcn = compiled.asm["amdgcn"]
    assert "v_mfma_scale_f32_16x16x128_f8f6f4" in amdgcn


@pytest.mark.parametrize("n,k,config", sorted(decode._PER_STAGE_SCALE_CONFIGS))
def test_decode_per_stage_scales_where_chunks_were_slower(monkeypatch, n, k, config):
    # These served launches keep one K tile's scales a stage (their measured
    # rows were slower with chunks); the rule still allows a chunk there.
    monkeypatch.setattr(dep8_regions, "FORCED", True)
    assert decode._scale_chunk(config, k, True) > 1
    m = config[0] * 3
    _, kwargs = _compile_decode(monkeypatch, m, n, k, config)
    assert _value(kwargs["SCALE_CHUNK"]) == 1


def _facts(amdgcn):
    def fact(pattern):
        return int(re.search(pattern, amdgcn).group(1))

    return {
        "vgprs": fact(r"; NumVgprs: (\d+)"),
        "scratch": fact(r"; ScratchSize: (\d+)"),
        "spills": fact(r"\.vgpr_spill_count:\s+(\d+)"),
    }


# D2x (dsv41-mi355-dep8-catch-up-vllm r3-gemm): the DEP8 decode-kernel
# extension's entries compile, on the preshuffled weight (B straight to
# registers, the split's scales preloaded into LDS) and on the row-major one
# (with the DEP8 launch options: LDS-staged scales in chunks), inside the LDS
# the kernel may use and without spills, at DEP8 C=1,024's decode rows.
_EXT_CASES = [
    (m, n, k, preshuffled, bucket)
    for (n, k), buckets in sorted(dep8_regions.DEP8_EXT_DECODE_CONFIGS.items())
    for bucket in buckets
    for m in ((426, 468, 486, 510) if bucket == 512 else (522, 558, 594, 636, 768))
    for preshuffled in (
        (True, False)
        if (n, k) in dep8_regions.DEP8_PRESHUFFLED_DECODE_CONFIGS
        else (False,)
    )
]


@pytest.mark.parametrize("m,n,k,preshuffled,bucket", _EXT_CASES)
def test_dep8_decode_ext_entries_compile_without_spills(
    monkeypatch, m, n, k, preshuffled, bucket
):
    monkeypatch.setattr(dep8_regions, "FORCED", True)
    monkeypatch.setattr(dep8_regions, "DECODE_EXT_FORCED", True)
    table = (
        dep8_regions.DEP8_PRESHUFFLED_DECODE_CONFIGS
        if preshuffled
        else dep8_regions.DEP8_EXT_DECODE_CONFIGS
    )
    config = table[(n, k)][bucket]
    compiled, kwargs = _compile_decode(monkeypatch, m, n, k, config, preshuffled)
    assert _value(kwargs["B_PRESHUFFLED"]) is preshuffled
    assert _value(kwargs["LDS_SCALES"]) is not preshuffled
    amdgcn = compiled.asm["amdgcn"]
    facts = _facts(amdgcn)
    print(f"m={m} n={n} k={k} config={config} {facts} lds={compiled.metadata.shared}")
    assert compiled.metadata.shared <= decode._LDS_BYTES
    assert "v_mfma_scale_f32_16x16x128_f8f6f4" in amdgcn
    assert facts["spills"] == 0 and facts["scratch"] == 0, facts


def _decode_ext_sweep():
    """(m, n, k, config, preshuffled) of every forced decode config in r3-gemm's
    screen sweep (benchmarks/amd/gfx950-dsv41-dep8-decode-ext-tiles.json's case
    file), at its rows; preshuffled where the served preparation keeps
    a preshuffled copy of the shape (main's preshuffled table)."""
    import json
    from pathlib import Path

    path = (
        Path(__file__).resolve().parents[5]
        / "benchmarks/amd/gfx950/dsv41_flash/dep8_decode_ext_tiles.json"
    )
    out = []
    for case in json.loads(path.read_text())["cases"]:
        p = case["definition"]["parameters"]
        if "decode_config" in p:
            pre = (p["N"], p["K"]) in decode._PRESHUFFLED_DECODE_CONFIGS
            out.append((p["M"], p["N"], p["K"], tuple(p["decode_config"][0]), pre))
        elif "large_tile_config" in p:
            out.append((p["M"], p["N"], p["K"], tuple(p["large_tile_config"][0]), None))
    return out


@pytest.mark.parametrize(
    "m,n,k,config,preshuffled", [c for c in _decode_ext_sweep() if c[4] is not None]
)
def test_decode_ext_sweep_configs_compile_without_spills(
    monkeypatch, m, n, k, config, preshuffled
):
    """Every candidate the screen times compiles inside the kernel's LDS and
    without spills, as the served launch would run it (the DEP8 launch
    options on)."""
    monkeypatch.setattr(dep8_regions, "FORCED", True)
    compiled, kwargs = _compile_decode(monkeypatch, m, n, k, config, preshuffled)
    facts = _facts(compiled.asm["amdgcn"])
    print(f"m={m} n={n} k={k} config={config} pre={preshuffled} {facts}")
    assert compiled.metadata.shared <= decode._LDS_BYTES
    assert facts["spills"] == 0 and facts["scratch"] == 0, facts


@pytest.mark.parametrize(
    "m,n,k,config", [c[:4] for c in _decode_ext_sweep() if c[4] is None]
)
def test_decode_ext_sweep_prompt_tiles_compile_without_spills(
    monkeypatch, m, n, k, config
):
    """The sweep's forced large tiles at 32,768 rows compile without spills."""
    compiled, kwargs = _compile(monkeypatch, m, n, k, *config)
    facts = _facts(compiled.asm["amdgcn"])
    print(f"m={m} n={n} k={k} tile={config} {facts}")
    assert facts["spills"] == 0 and facts["scratch"] == 0, facts


def _store_lines(amdgcn):
    return [
        line.split(";")[0].strip()
        for line in amdgcn.splitlines()
        if line.strip().startswith("buffer_store_")
    ]


# P2n (r3-gemm): with TOKENSPEED_DSV41_MXFP8_NT_STORE forced, a one-split
# UE8M0 launch's output stores carry the nt bit and nothing else changes; a
# split-K launch (FP32 partials the reduce reads back) keeps cached stores.
@pytest.mark.parametrize(
    "m,n,k,block_m,block_n",
    [
        (32768, 5120, 8192, 256, 256),
        (32768, 32768, 1280, 256, 256),
        (32768, 4608, 5120, 256, 256),
        (200, 5120, 8192, 256, 256),
        (8192, 5120, 8192, 128, 256),
        (8192, 32768, 1280, 128, 128),
    ],
)
@pytest.mark.parametrize("launch_options", [True, False])
def test_nt_store_marks_only_the_output_stores(
    monkeypatch, m, n, k, block_m, block_n, launch_options
):
    monkeypatch.setattr(dep8_regions, "NT_STORE_FORCED", False)
    compiled, kwargs = _compile(
        monkeypatch, m, n, k, block_m, block_n, 1, launch_options
    )
    cached = compiled.asm["amdgcn"]
    assert "NT_STORE_ALLOWED" not in kwargs
    monkeypatch.undo()
    monkeypatch.setattr(dep8_regions, "NT_STORE_FORCED", True)
    compiled, kwargs = _compile(
        monkeypatch, m, n, k, block_m, block_n, 1, launch_options
    )
    nt = compiled.asm["amdgcn"]
    assert _value(kwargs["NT_STORE_ALLOWED"]) is True
    cached_stores, nt_stores = _store_lines(cached), _store_lines(nt)
    facts = (_facts(nt), _facts(cached))
    print(f"{m}x{n}x{k} {block_m}x{block_n} options={launch_options}: {facts}")
    assert len(nt_stores) == len(cached_stores) > 0
    assert all(line.split()[-1] == "nt" for line in nt_stores)
    assert not any(line.split()[-1] == "nt" for line in cached_stores)
    # No more spills or registers than the cached stores, the same MFMAs.
    assert facts[0]["spills"] <= facts[1]["spills"]
    assert facts[0]["scratch"] <= facts[1]["scratch"]
    assert facts[0]["vgprs"] <= facts[1]["vgprs"]

    def mfma(listing):
        return [i.split()[0] for i in _instructions(listing) if i.startswith("v_mfma")]

    assert mfma(nt) == mfma(cached)


def test_nt_store_leaves_split_k_launches_cached(monkeypatch):
    monkeypatch.setattr(dep8_regions, "NT_STORE_FORCED", True)
    _, kwargs = _compile(monkeypatch, 2048, 5120, 8192, 256, 256, 2)
    assert "NT_STORE_ALLOWED" not in kwargs


@pytest.mark.parametrize("n,k", [(4608, 5120), (5120, 2304)])
@pytest.mark.parametrize("rows", [16, 160, 640, 2048])
def test_shared_packed_compile(monkeypatch, rows, n, k):
    if rows < 512:
        config = decode._choose_config(rows, n, k, False)
        compiled, _ = _compile_decode(monkeypatch, rows, n, k, config, packed_only=True)
    else:
        compiled, _ = _compile(
            monkeypatch,
            rows,
            n,
            k,
            128 if rows == 640 else 256,
            256,
            1,
            packed_only=True,
        )
    tile = "16x16x128" if rows < 512 else "32x32x64"
    assert f"v_mfma_scale_f32_{tile}_f8f6f4" in compiled.asm["amdgcn"]
