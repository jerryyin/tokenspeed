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

"""CPU checks of the gfx950 UE8M0 MXFP8 config selection (pure functions)."""

from __future__ import annotations

import importlib

import pytest
import torch
from tokenspeed_kernel.regions import MAIN
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

decode = importlib.import_module("tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode")
mm = importlib.import_module("tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm")
dep8_regions = importlib.import_module(
    "tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.dep8_regions"
)


@pytest.fixture(autouse=True)
def decode_ext_unset(monkeypatch):
    """The selections pinned here are the served ones: the DEP8 decode-kernel
    extension's switch (TOKENSPEED_DSV41_MXFP8_DECODE_EXT) as unset, whatever
    this process's environment holds; its own tests set it."""
    monkeypatch.setattr(dep8_regions, "DECODE_EXT_FORCED", None)


@pytest.fixture
def forced(monkeypatch):
    """Set the DEP8 tables' forcing switch as TOKENSPEED_DSV41_MXFP8_DEP8 does
    at import: None (unset, the regions), True ("1") or False ("0")."""

    def force(value):
        monkeypatch.setattr(dep8_regions, "FORCED", value)

    return force


@pytest.fixture
def dep8_tables(forced):
    """The DeepSeek V4.1 DEP8 tables at every row, as
    TOKENSPEED_DSV41_MXFP8_DEP8=1 forces them."""
    forced(True)


def test_decode_rows_above_256_need_their_bucket(monkeypatch, forced):
    forced(False)
    shape = (1792, 5120)
    configs = dict(decode._DECODE_CONFIGS[shape])
    monkeypatch.setitem(decode._DECODE_CONFIGS, shape, configs)
    assert decode.supports_gluon_mm_mxfp8_decode_gfx950(512, *shape)
    assert not decode.supports_gluon_mm_mxfp8_decode_gfx950(513, *shape)
    configs[768] = configs[512]
    assert decode.supports_gluon_mm_mxfp8_decode_gfx950(513, *shape)
    assert decode.supports_gluon_mm_mxfp8_decode_gfx950(768, *shape)
    assert not decode.supports_gluon_mm_mxfp8_decode_gfx950(769, *shape)
    assert decode._choose_config(600, *shape, False) == configs[512]
    assert not decode.supports_gluon_mm_mxfp8_decode_gfx950(1025, *shape)


def test_native_large_tile_defaults_to_256_tiles_and_the_cost_model(monkeypatch):
    monkeypatch.setattr(mm, "_NATIVE_TUNED_CONFIGS", {})
    for m, n, k in ((600, 5120, 8192), (641, 1152, 5120), (8192, 1152, 5120)):
        assert mm._native_launch_config(m, n, k) == (
            256,
            256,
            mm._mxfp8_num_splits(m, n, k),
        )


def test_native_override_applies_inside_its_rows_only(monkeypatch, dep8_tables):
    override = mm._NativeLaunchConfig(128, 256, 2)
    monkeypatch.setattr(
        mm, "_NATIVE_TUNED_CONFIGS", {(5120, 8192): ((513, 768, override),)}
    )
    assert mm._native_launch_config(600, 5120, 8192) == override
    assert mm._native_launch_config(512, 5120, 8192).block_m == 256
    assert mm._native_launch_config(769, 5120, 8192).block_m == 256
    assert mm._native_launch_config(600, 5120, 2304).block_m == 256


def test_native_tiles_below_256_columns_and_their_waves(monkeypatch, dep8_tables):
    sides = (32, 64, 128, 256)
    supported = {
        (bm, bn) for bm in sides for bn in sides if mm.supports_native_tile(bm, bn)
    }
    assert supported == {
        (256, 256),
        (256, 128),
        (128, 256),
        (128, 128),
        (128, 64),
        (64, 128),
        (64, 64),
    }
    assert mm._native_waves(256, 256) == mm._native_waves(128, 128) == 8
    assert mm._native_waves(128, 64) == mm._native_waves(64, 64) == 4
    monkeypatch.setattr(
        mm,
        "_NATIVE_TUNED_CONFIGS",
        {(5120, 8192): ((600, 600, mm._NativeLaunchConfig(64, 256, 1)),)},
    )
    with pytest.raises(ValueError, match="64x256"):
        mm._native_launch_config(600, 5120, 8192)


# DeepSeek V4.1 Flash DEP8 projections (N, K): the kernel and config the
# selection gives at the served decode rows. "decode" is the decode kernel's
# config tuple; a large-tile entry is (block_m, block_n, splits).
_DSV41_DEP8 = {
    "wq_a_wkv": (1792, 5120),
    "wq_b": (32768, 1280),
    "wo_b": (5120, 8192),
    "idx_wq_b": (4096, 1280),
    "shared_gate_up": (4608, 5120),
    "shared_down": (5120, 2304),
    "dspark_context_wkv": (1536, 5120),
    "engram_wkv": (25600, 6144),
    "dspark_main_proj": (5120, 15360),
}
_DOWN_DECODE_512 = (128, 64, 128, 2, 1, 3, 1, 8)
_CONTEXT_DECODE_512 = (128, 64, 256, 2, 1, 3, 2, 8)
# The decode kernel's buckets the scale-chunk sweep picked (r3-mxfp8): wq_a_wkv
# 513-1,024 and context_wkv 769-1,024 on 128x64x128 2x2, wo_b 513-768 on
# 128x128x128 2x4.
_DECODE_2X2_128X64 = (128, 64, 128, 2, 2, 4, 1, 8)
_WO_B_DECODE_768 = (128, 128, 128, 2, 4, 4, 1, 8)


def _expected(name: str, m: int):
    """The pinned selection: ("decode", config), ("large", tile and splits),
    or None for the policy before the DEP8 configs (unchanged rows)."""
    if m <= 256 or m > 1024:
        return None
    small = (128, 256)
    table = {
        "wq_b": [(513, 768, small + (1,))],
        "wo_b": [
            (257, 384, small + (4,)),
            (385, 512, small + (3,)),
            (769, 1024, small + (1,)),
        ],
        "idx_wq_b": [(513, 1024, (128, 64, 1))],
        "shared_gate_up": [
            (257, 384, small + (4,)),
            (385, 512, small + (3,)),
            (513, 768, small + (2,)),
            (769, 896, (128, 128, 1)),
            (897, 1024, small + (1,)),
        ],
        "shared_down": [(513, 1024, small + (1,))],
        "dspark_context_wkv": [(513, 640, (128, 64, 2)), (641, 768, small + (5,))],
        "engram_wkv": [(513, 640, small + (1,))],
        "dspark_main_proj": [(257, 384, small + (4,)), (385, 512, small + (3,))],
    }.get(name, [])
    if name == "shared_down" and m <= 512:
        return "decode", _DOWN_DECODE_512
    if name == "dspark_context_wkv" and m <= 512:
        return "decode", _CONTEXT_DECODE_512
    if (name == "wq_a_wkv" and m > 512) or (name == "dspark_context_wkv" and m > 768):
        return "decode", _DECODE_2X2_128X64
    if name == "wo_b" and 513 <= m <= 768:
        return "decode", _WO_B_DECODE_768
    for first, last, config in table:
        if first <= m <= last:
            return "large", config
    return None


def _selection(m: int, n: int, k: int):
    # The registry's rule (ops/gemm/gluon.py _is_mxfp8_decode_problem): the
    # decode kernel where it covers the problem, except 2**26-element weights
    # from 64 rows.
    if decode.supports_gluon_mm_mxfp8_decode_gfx950(m, n, k) and not (
        m >= 64 and n * k >= 1 << 26
    ):
        return "decode", decode._choose_config(m, n, k, False)
    return "large", tuple(mm._native_launch_config(m, n, k))


def test_dsv41_dep8_selection_is_pinned_at_the_served_rows(dep8_tables):
    for name, (n, k) in _DSV41_DEP8.items():
        for m in range(1, 1100):
            expected = _expected(name, m)
            actual = _selection(m, n, k)
            if expected is not None:
                assert actual == expected, (name, m)
                continue
            # Unchanged rows: 256x256 tiles with the cost model's splits, or
            # the decode kernel's configs that existed before (TP4 sweeps and
            # the 512 buckets of wq_a_wkv, idx_wq_b and context_wkv).
            if actual[0] == "large":
                assert actual[1] == (256, 256, mm._mxfp8_num_splits(m, n, k))
            else:
                assert m <= 256 or (n, k) in (
                    (1792, 5120),
                    (4096, 1280),
                    (1536, 5120),
                )
                assert m <= 512 or (n, k) in ((1792, 5120), (1536, 5120))


def test_every_native_tuned_row_is_one_mm_serves_with_the_large_tile(dep8_tables):
    """No _NATIVE_TUNED_CONFIGS row is shadowed: at every row of every range
    the selection (row-major weight) takes the large-tile kernel, so the entry
    is the launch mm makes there. The decode kernel's buckets win by registry
    priority where they cover a shape (wq_a_wkv at 1-1,024 rows, wo_b at
    513-768, DSpark context_wkv at 769-1,024), and the table lists none of
    those rows. A preshuffled weight's own decode buckets
    (TOKENSPEED_DSV41_MXFP8_PRESHUFFLE) cover more rows of some ranges; the
    entries serve its row-major weight there."""
    for (n, k), ranges in mm._NATIVE_TUNED_CONFIGS.items():
        for first, last, config in ranges:
            for m in range(first, last + 1):
                assert _selection(m, n, k) == ("large", tuple(config)), (n, k, m)
    assert (1792, 5120) not in mm._NATIVE_TUNED_CONFIGS
    for m in (513, 768, 769, 1024):
        assert _selection(m, 1792, 5120)[0] == "decode"
    for m in (513, 600, 768):
        assert _selection(m, 5120, 8192)[0] == "decode"
    for m in (769, 1024):
        assert _selection(m, 1536, 5120)[0] == "decode"


def test_dsv41_dep8_rows_outside_257_to_1024_keep_the_old_configs(dep8_tables):
    for (n, k), ranges in mm._NATIVE_TUNED_CONFIGS.items():
        for first, last, config in ranges:
            assert 257 <= first <= last <= 1024
            assert mm.supports_native_tile(config.block_m, config.block_n)
    assert set(decode._tuned_decode_configs(512, 5120, 2304)) == {512}
    assert max(decode._tuned_decode_configs(512, 4096, 1280)) == 512
    assert decode._choose_config(200, 5120, 2304, False) == decode._heuristic_config(
        200, 5120, 2304, 256
    )
    assert decode._DECODE_CONFIGS[(4096, 1280)][512] == (128, 64, 256, 4, 1, 3, 1, 8)


def test_dsv41_dep8_shared_down_keeps_few_workgroups_beside_petit(dep8_tables):
    """SHARED_DOWN_BESIDE_PETIT_RULE: the shared expert's down projection, which
    runs beside Gluon Petit's combine, keeps 128x256 tiles above 512 rows, a
    grid of at most half the CUs at the served rows (513-768)."""
    n, k = mm.SHARED_DOWN_SHAPE
    assert (n, k) == _DSV41_DEP8["shared_down"]
    for m in range(513, 1025):
        config = mm._native_launch_config(m, n, k)
        assert config == (128, 256, 1), m
        workgroups = -(-m // config.block_m) * -(-n // config.block_n) * config.splits
        if m <= 768:
            assert workgroups <= mm.SHARED_DOWN_MAX_WORKGROUPS, (m, workgroups)


# The decode table of TokenSpeed b6949c1e (before the DEP8 tables) at the DEP8
# shapes it lists; wq_b, wo_b and the shared expert's gate_up and down had no
# entry. main (2e9b2d76) holds the same entries at these shapes, and so does
# decode._DECODE_CONFIGS (TOKENSPEED_DSV41_MXFP8_DEP8=0 selects from it alone).
_B6949C1E_DECODE_CONFIGS = {
    (1792, 5120): {
        16: (16, 16, 256, 1, 1, 4, 4, 8),
        32: (32, 16, 256, 1, 1, 4, 4, 8),
        64: (32, 32, 256, 2, 1, 4, 2, 8),
        128: (64, 32, 256, 2, 1, 6, 2, 8),
        256: (128, 32, 128, 2, 1, 4, 2, 8),
        512: (128, 64, 256, 2, 1, 2, 2, 8),
    },
    (4096, 1280): {
        16: (16, 16, 256, 1, 1, 6, 1, 8),
        32: (16, 32, 256, 1, 2, 4, 1, 8),
        64: (32, 32, 256, 2, 1, 4, 1, 8),
        128: (64, 32, 256, 2, 1, 4, 1, 8),
        256: (64, 64, 256, 2, 2, 4, 1, 8),
        512: (128, 64, 256, 4, 1, 3, 1, 8),
    },
    (1536, 5120): {
        16: (16, 32, 256, 1, 1, 6, 4, 8),
        32: (32, 32, 256, 1, 1, 4, 5, 8),
        64: (32, 32, 256, 1, 2, 3, 5, 8),
        128: (64, 32, 256, 2, 1, 3, 5, 8),
        256: (32, 64, 128, 1, 1, 4, 2, 8),
        512: (32, 64, 128, 1, 1, 3, 2, 8),
    },
    (25600, 6144): {
        16: (16, 64, 256, 1, 2, 2, 1, 8),
        32: (32, 128, 256, 1, 1, 3, 1, 8),
        64: (64, 128, 256, 1, 2, 3, 1, 8),
    },
    (5120, 15360): {
        16: (16, 32, 256, 1, 2, 2, 4, 8),
        32: (32, 32, 256, 1, 1, 3, 4, 8),
        64: (64, 128, 256, 1, 2, 3, 5, 8),
    },
}


def _b6949c1e_selection(m: int, n: int, k: int):
    """The selection before the DEP8 tables: the decode kernel up to 256 rows
    (its table's bucket, else the heuristic tile) and at 257-512 rows where
    the table has a 512 bucket, else the 256x256 large tile with the cost
    model's splits; the registry's 2**26-element rule as _selection's (main's:
    the large tile from 64 rows)."""
    table = _B6949C1E_DECODE_CONFIGS.get((n, k), {})
    bucket = next((b for b in (16, 32, 64, 128, 256, 512) if m <= b), None)
    if (
        bucket is not None
        and (m <= 256 or bucket in table)
        and not (m >= 64 and n * k >= 1 << 26)
    ):
        return "decode", table.get(bucket) or decode._heuristic_config(m, n, k, bucket)
    return "large", (256, 256, mm._mxfp8_num_splits(m, n, k))


# main's (2e9b2d76) decode-table shapes: the table with the DEP8 tables off.
_MAIN_DECODE_SHAPES = {
    (8192, 1280),
    (5120, 2048),
    (1152, 5120),
    (5120, 576),
    (1792, 5120),
    (4096, 1280),
    (1536, 5120),
    (25600, 6144),
    (5120, 15360),
}


def test_decode_table_is_mains_and_the_dep8_entries_are_the_regions():
    """decode._DECODE_CONFIGS is main's table; the DEP8 buckets and large-tile
    ranges live in dep8_regions (the entries the tests above pin), read
    through its table (TOKENSPEED_DSV41_MXFP8_DEP8, read once at import)."""
    assert set(decode._DECODE_CONFIGS) == _MAIN_DECODE_SHAPES
    for shape, buckets in _B6949C1E_DECODE_CONFIGS.items():
        assert decode._DECODE_CONFIGS[shape] == buckets
    dep8 = dep8_regions.DEP8_DECODE_CONFIGS
    assert dep8[(1792, 5120)][768] == _DECODE_2X2_128X64
    assert dep8[(1536, 5120)][512] == _CONTEXT_DECODE_512
    assert dep8[(5120, 2304)] == {512: _DOWN_DECODE_512}
    assert dep8[(5120, 8192)] == {768: _WO_B_DECODE_768}
    assert len(dep8_regions.DEP8_NATIVE_CONFIGS) == 8
    assert mm._NATIVE_TUNED_CONFIGS.keys() == dep8_regions.DEP8_NATIVE_CONFIGS.keys()
    assert dep8_regions.FORCED == dep8_regions.DEP8_MXFP8_REGIONS.forced()


def test_dsv41_dep8_tables_off_keep_mains_other_decode_selections(forced):
    """With the tables forced off the 768 and 1,024 buckets serve nothing:
    above 512 rows main's preshuffled (#4688), SwiGLU (#4578) and grouped
    (#4815) selections find no config, as main's (whose buckets stop at 512)
    did."""
    forced(False)
    for m in range(513, 1100):
        for n, k in decode._PRESHUFFLED_DECODE_CONFIGS:
            assert decode._choose_preshuffled_config(m, n, k) is None
            assert not decode.supports_gluon_mm_mxfp8_decode_gfx950(m, n, k)
        assert not decode.supports_gluon_mm_mxfp8_decode_swiglu_gfx950(m, 1152, 5120)
        assert not decode.supports_gluon_grouped_mm_mxfp8_decode_quant_gfx950(
            m, 2, 1024, 4096
        )


def test_dsv41_dep8_tables_off_select_as_before_them(forced):
    """TOKENSPEED_DSV41_MXFP8_DEP8=0: the kernel, decode config and large tile
    at 1-1,099 rows of each DEP8 shape are b6949c1e's (main's)."""
    forced(False)
    for name, (n, k) in _DSV41_DEP8.items():
        for m in range(1, 1100):
            assert _selection(m, n, k) == _b6949c1e_selection(m, n, k), (name, m)


def test_dsv41_dep8_regions_select_the_tables_inside_and_main_outside(forced):
    """Unset: at every row of 1-1,099 of each DEP8 shape the selection is the
    forced tables' where dep8_regions runs them (TABLES) and main's
    (b6949c1e's) elsewhere, the LAUNCH rows (main's tile with the launch
    options) and the rows no region covers."""
    selections = {}
    for value in (None, True):
        forced(value)
        selections[value] = {
            (n, k, m): _selection(m, n, k)
            for n, k in _DSV41_DEP8.values()
            for m in range(1, 1100)
        }
    forced(None)
    for (n, k, m), actual in selections[None].items():
        if dep8_regions.resolve(n, k, m) == dep8_regions.TABLES:
            assert actual == selections[True][(n, k, m)], (n, k, m)
        else:
            assert actual == _b6949c1e_selection(m, n, k), (n, k, m)


def test_decode_lds_scales_need_native_aligned_scales():
    """A UE8M0 launch with no K tail and dword-aligned scales can stage them
    through LDS; the launch stages them where the DEP8 launch options run
    (below). Without staged scales no chunk."""
    n, k = 1792, 5120
    config = decode._DECODE_CONFIGS[(n, k)][512]
    a_scales = torch.zeros((600, k // 32), dtype=torch.uint8)
    b_scales = torch.zeros((n, k // 32), dtype=torch.uint8)
    assert decode._lds_scales(config, k, a_scales, b_scales, 0)
    odd = torch.zeros((600, k // 32 + 1), dtype=torch.uint8)[:, : k // 32]
    assert not decode._lds_scales(config, k, odd, b_scales, 0)
    assert not decode._lds_scales(config, k, a_scales.float(), b_scales, 0)
    assert decode._scale_chunk(config, k, False) == 1


class _DeviceTensor(torch.Tensor):
    """A CPU tensor the launchers' device checks accept (nothing launches)."""

    @property
    def is_cuda(self):
        return True


def _tensor(shape, dtype):
    return torch.empty(shape, dtype=dtype).as_subclass(_DeviceTensor)


class _Recorder:
    """A kernel stand-in recording each launch's keyword arguments."""

    def __init__(self):
        self.kwargs = None

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.kwargs = kwargs

        return launch


def _value(constant):
    return getattr(constant, "value", constant)


def _launch_options(monkeypatch, m, n, k):
    """What the served selection launches for an ``[m, k] x [n, k]`` UE8M0
    call: ("decode", config, LDS_SCALES, SCALE_CHUNK) or ("large", tile and
    splits, DESC_WALK_ALLOWED, QUADRANT_STORE_ALLOWED); nothing runs."""
    kind, config = _selection(m, n, k)
    recorder = _Recorder()
    a = _tensor((m, k), torch.float8_e4m3fn)
    b = _tensor((n, k), torch.float8_e4m3fn)
    a_s = _tensor((m, k // 32), torch.uint8)
    b_s = _tensor((n, k // 32), torch.uint8)
    if kind == "decode":
        monkeypatch.setattr(decode, "gluon_mm_mxfp8_decode_gfx950", recorder)
        monkeypatch.setattr(
            decode,
            "_get_partial_scratch",
            lambda device, numel: _tensor((1,), torch.float32),
        )
        out = _tensor((m, n), torch.bfloat16)
        counters = _tensor((1 << 16,), torch.int32)
        decode._launch(a, b, a_s, b_s, out, config, counters, None, None)
        options = (
            _value(recorder.kwargs["LDS_SCALES"]),
            _value(recorder.kwargs["SCALE_CHUNK"]),
        )
    else:
        monkeypatch.setattr(mm, "gluon_mm_mxfp8_gfx950", recorder)
        monkeypatch.setattr(mm, "gluon_mm_mxfp8_reduce_gfx950", _Recorder())
        monkeypatch.setattr(
            mm,
            "growing_stream_scratch",
            lambda key, numel, dtype, device: _tensor((numel,), dtype),
        )
        mm.launch_gluon_mm_mxfp8_gfx950(
            a, b, a_s, b_s, torch.bfloat16, alpha=None, block_size=[1, 32], out=None
        )
        options = tuple(
            _value(recorder.kwargs.get(name, True))
            for name in ("DESC_WALK_ALLOWED", "QUADRANT_STORE_ALLOWED")
        )
    return (kind, config) + options


# Rows at and beside every DEP8 region edge below 1,100 and the served rows.
_PROBE_ROWS = sorted(
    {
        m
        for row in dep8_regions.DEP8_MXFP8_REGIONS.rows
        for m in (row.rows.lo - 1, row.rows.lo, row.rows.hi, row.rows.hi + 1)
        if 1 <= m < 1100
    }
    | {1, 64, 200, 426, 492, 570, 22408, 32768}
)


def test_launch_options_run_in_the_region_only(monkeypatch, forced):
    """Unset: the decode kernel stages its scales through LDS (in chunks
    where the chunk rule allows) and the 256x256 tile walks K through
    descriptors and stores quadrants from every wave exactly where the region
    table runs the DEP8 launch options (TABLES or LAUNCH); elsewhere, and
    everywhere under "0", main's launch. Under "1" everywhere a launch can."""
    for value in (None, False, True):
        forced(value)
        for n, k in _DSV41_DEP8.values():
            for m in _PROBE_ROWS:
                kind, config, *options = _launch_options(monkeypatch, m, n, k)
                on = value is True or (
                    value is None and dep8_regions.resolve(n, k, m) != MAIN
                )
                if kind == "decode":
                    lds, chunk = options
                    # Every DEP8 shape's K is a whole number of K tiles and
                    # the stand-in's scales are aligned: the launch stages
                    # them wherever the options run (the kernel then keeps
                    # register loads on one wave or a small tile, LDS_STAGE).
                    assert lds == on, (value, n, k, m, config)
                    assert chunk == (
                        decode._scale_chunk(config, k, True) if lds else 1
                    ) or (
                        (n, k, tuple(config)) in decode._PER_STAGE_SCALE_CONFIGS
                        and chunk == 1
                    ), (
                        value,
                        n,
                        k,
                        m,
                        config,
                    )
                elif config[:2] == (256, 256):
                    assert options == [on, on], (value, n, k, m)


# r2-kwin's region rows by projection: the ramp rows (6 x the busiest rank's
# decode requests) where the forced tables were timed faster than main's path.
_KWIN_REGIONS = {
    "wq_b": (120, 240),
    "wo_b": (120, 240),
    "shared_gate_up": (120, 240),
    "shared_down": (120, 240),
    "dspark_main_proj": (120, 240),
    "engram_wkv": (120, 180),
    "dspark_context_wkv": (120, 120),
}


def test_ramp_rows_launch_the_forced_tables_in_kwin_regions_and_main_outside(
    monkeypatch, forced
):
    """Unset, at the decode ramp's launched rows (multiples of 6 to 288, and
    each region edge and its neighbours): inside r2-kwin's regions the
    kernel, config and launch options TOKENSPEED_DSV41_MXFP8_DEP8=1 gives
    (what r2-kwin timed); elsewhere below 288 rows main's ("0")."""
    rows = set(range(96, 289, 6)) | {
        m for lo, hi in _KWIN_REGIONS.values() for m in (lo - 1, lo, hi, hi + 1)
    }
    for name, (n, k) in _DSV41_DEP8.items():
        lo, hi = _KWIN_REGIONS.get(name, (0, -1))
        for m in sorted(rows):
            if m >= 257 and dep8_regions.resolve(n, k, m) != MAIN:
                continue
            forced(lo <= m <= hi)
            expected = _launch_options(monkeypatch, m, n, k)
            forced(None)
            assert _launch_options(monkeypatch, m, n, k) == expected, (name, m)


def test_unset_switch_serves_the_screened_selection_at_the_served_rows(
    monkeypatch, forced
):
    """With nothing set, every DEP8 shape at the served rows (426, 492, 570
    decode rows a rank, 22,408 and 32,768 prompt-carrying rows) launches what
    the screens served with the five switches on: the kernel, tile, splits
    and launch options TOKENSPEED_DSV41_MXFP8_DEP8=1 gives."""
    for n, k in _DSV41_DEP8.values():
        for m in (426, 492, 570, 22408, 32768):
            forced(True)
            served = _launch_options(monkeypatch, m, n, k)
            forced(None)
            assert _launch_options(monkeypatch, m, n, k) == served, (n, k, m)


# D2x (dsv41-mi355-dep8-catch-up-vllm r3-gemm): the DEP8 decode-kernel
# extension (dep8_regions.DEP8_PRESHUFFLED_DECODE_CONFIGS and
# DEP8_EXT_DECODE_CONFIGS) and its switch TOKENSPEED_DSV41_MXFP8_DECODE_EXT.
_EXT_WQ_A = (64, 64, 256, 1, 4, 4, 1, 8)
_EXT_IDX = (64, 128, 256, 1, 4, 3, 1, 8)
_IDX_CANONICAL_768 = (128, 64, 256, 4, 1, 3, 1, 8)
_EXT_ROWS = {
    (1792, 5120): range(513, 769),
    (4096, 1280): range(513, 769),
    (5120, 8192): range(257, 513),
}


def _ext_view(m, n, k):
    supported = decode.supports_gluon_mm_mxfp8_decode_gfx950(m, n, k)
    return (
        _selection(m, n, k),
        decode._choose_preshuffled_config(m, n, k),
        supported,
        (
            decode.gluon_mm_mxfp8_decode_num_counters_gfx950(
                m, n, k, fp32_scales=False, preshuffled=True
            )
            if supported
            else None
        ),
    )


@pytest.mark.parametrize("dep8", [None, True, False])
@pytest.mark.parametrize("ext", [None, False])
def test_dsv41_dep8_decode_ext_off_leaves_every_selection(
    monkeypatch, forced, dep8, ext
):
    """TOKENSPEED_DSV41_MXFP8_DECODE_EXT unset (no region rows) or "0": at
    1-1,099 rows of every DEP8 shape the kernel, the row-major and the
    preshuffled configs and the split-K counters are those of the tree
    without the extension, under each DEP8 switch value."""
    forced(dep8)
    monkeypatch.setattr(dep8_regions, "DECODE_EXT_FORCED", ext)
    rows = range(1, 1100)
    shapes = list(_DSV41_DEP8.values())
    with_entries = {(m, s): _ext_view(m, *s) for s in shapes for m in rows}
    monkeypatch.setattr(dep8_regions, "DEP8_PRESHUFFLED_DECODE_CONFIGS", {})
    monkeypatch.setattr(dep8_regions, "DEP8_EXT_DECODE_CONFIGS", {})
    without = {(m, s): _ext_view(m, *s) for s in shapes for m in rows}
    assert with_entries == without


@pytest.mark.parametrize("dep8", [None, True, False])
def test_dsv41_dep8_decode_ext_forced_runs_at_its_rows(monkeypatch, forced, dep8):
    """ "1": wq_a_wkv and idx_wq_b take the decode kernel at 513-768 rows, on
    the preshuffled weight with the 512 buckets' tiles (no split, so no
    counters) and on the row-major weight with the DEP8 768 bucket or the
    fallback; wo_b takes the decode kernel at 257-512 rows with the DEP8 768
    bucket's tile; every other row and shape selects as with the switch
    unset."""
    forced(dep8)
    monkeypatch.setattr(dep8_regions, "DECODE_EXT_FORCED", None)
    probe = (1, 256, 257, 300, 426, 512, 513, 600, 768, 769, 800, 1024)
    unset = {(m, s): _ext_view(m, *s) for s in _DSV41_DEP8.values() for m in probe}
    monkeypatch.setattr(dep8_regions, "DECODE_EXT_FORCED", True)
    for (m, shape), view in unset.items():
        if m in _EXT_ROWS.get(shape, ()):
            continue
        assert _ext_view(m, *shape) == view, (m, shape)
    for m in range(513, 769):
        assert _selection(m, 1792, 5120) == ("decode", _DECODE_2X2_128X64)
        assert decode._choose_preshuffled_config(m, 1792, 5120) == _EXT_WQ_A
        assert _selection(m, 4096, 1280) == ("decode", _IDX_CANONICAL_768)
        assert decode._choose_preshuffled_config(m, 4096, 1280) == _EXT_IDX
        for shape in ((1792, 5120), (4096, 1280)):
            assert (
                decode.gluon_mm_mxfp8_decode_num_counters_gfx950(
                    m, *shape, fp32_scales=False, preshuffled=True
                )
                == 0
            )
    for m in range(257, 513):
        assert _selection(m, 5120, 8192) == ("decode", _WO_B_DECODE_768)
        assert decode._choose_preshuffled_config(m, 5120, 8192) is None
    # The served preparation already keeps both preshuffled copies (main's
    # #4688 table), and makes none for wo_b.
    for shape in ((1792, 5120), (4096, 1280)):
        assert shape in decode._PRESHUFFLED_DECODE_CONFIGS
        assert decode.supports_preshuffled_mxfp8_decode_gfx950(*shape)
        assert dep8_regions.DEP8_PRESHUFFLED_DECODE_CONFIGS[shape][768] == (
            decode._PRESHUFFLED_DECODE_CONFIGS[shape][512]
        )
    assert not decode.supports_preshuffled_mxfp8_decode_gfx950(5120, 8192)
