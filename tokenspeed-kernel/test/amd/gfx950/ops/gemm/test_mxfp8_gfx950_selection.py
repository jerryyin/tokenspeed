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
import os

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

decode = importlib.import_module("tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode")
mm = importlib.import_module("tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm")


def test_decode_rows_above_256_need_their_bucket(monkeypatch):
    shape = (1792, 5120)
    configs = dict(decode._DECODE_CONFIGS[shape])
    configs.pop(768, None)
    configs.pop(1024, None)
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


def test_native_override_applies_inside_its_rows_only(monkeypatch):
    override = mm._NativeLaunchConfig(128, 256, 2)
    monkeypatch.setattr(
        mm, "_NATIVE_TUNED_CONFIGS", {(5120, 8192): ((513, 768, override),)}
    )
    assert mm._native_launch_config(600, 5120, 8192) == override
    assert mm._native_launch_config(512, 5120, 8192).block_m == 256
    assert mm._native_launch_config(769, 5120, 8192).block_m == 256
    assert mm._native_launch_config(600, 5120, 2304).block_m == 256


def test_native_tiles_below_256_columns_and_their_waves(monkeypatch):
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
# The decode kernel's buckets the scale-chunk sweep picked: wq_a_wkv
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
    # above its 64-row bucket.
    if decode.supports_gluon_mm_mxfp8_decode_gfx950(m, n, k) and not (
        m > 64 and n * k >= 1 << 26
    ):
        return "decode", decode._choose_config(m, n, k, False)
    return "large", tuple(mm._native_launch_config(m, n, k))


def test_dsv41_dep8_selection_is_pinned_at_the_served_rows():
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


def test_every_native_tuned_row_is_one_mm_serves_with_the_large_tile():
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


def test_dsv41_dep8_rows_outside_257_to_1024_keep_the_old_configs():
    for (n, k), ranges in mm._NATIVE_TUNED_CONFIGS.items():
        for first, last, config in ranges:
            assert 257 <= first <= last <= 1024
            assert mm.supports_native_tile(config.block_m, config.block_n)
    assert set(decode._DECODE_CONFIGS[(5120, 2304)]) == {512}
    assert max(decode._DECODE_CONFIGS[(4096, 1280)]) == 512
    assert decode._choose_config(200, 5120, 2304, False) == decode._heuristic_config(
        200, 5120, 2304, 256
    )
    assert decode._DECODE_CONFIGS[(4096, 1280)][512] == (128, 64, 256, 4, 1, 3, 1, 8)


def test_dsv41_dep8_shared_down_keeps_few_workgroups_beside_petit():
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


@pytest.mark.parametrize("name", ["engram_wkv", "dspark_main_proj"])
def test_large_weights_keep_the_decode_kernel_through_its_64_row_bucket(name):
    """The 2**26-element weights run the decode kernel's 64-row bucket at 33-64
    rows and the large-tile kernel from 65: at exactly 64 rows a tie between
    the large-tile filter (from 64) and the skinny kernel's (to 64) ran the
    skinny kernel, 241.5 / 187.6 us against 66.0 / 45.6 at 48 rows
    (r3-mixk-promote)."""
    n, k = _DSV41_DEP8[name]
    assert n * k >= 1 << 26
    for m in (33, 48, 63, 64):
        assert _selection(m, n, k) == ("decode", decode._DECODE_CONFIGS[(n, k)][64])
    for m in (65, 96, 256):
        assert _selection(m, n, k)[0] == "large"


# The decode table of TokenSpeed b6949c1e (before the DEP8 tables) at the DEP8
# shapes it lists; wq_b, wo_b and the shared expert's gate_up and down had no
# entry. TOKENSPEED_DSV41_MXFP8_DEP8_TABLES=0 restores it.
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
    model's splits; the registry's 2**26-element rule as _selection's."""
    table = _B6949C1E_DECODE_CONFIGS.get((n, k), {})
    bucket = next((b for b in (16, 32, 64, 128, 256, 512) if m <= b), None)
    if (
        bucket is not None
        and (m <= 256 or bucket in table)
        and not (m > 64 and n * k >= 1 << 26)
    ):
        return "decode", table.get(bucket) or decode._heuristic_config(m, n, k, bucket)
    return "large", (256, 256, mm._mxfp8_num_splits(m, n, k))


def test_dsv41_dep8_tables_switch_reads_the_environment():
    """TOKENSPEED_DSV41_MXFP8_DEP8_TABLES: on unless "0", read once at import
    by decode.py, whose flag mm.py takes; on (the default), the tables are
    the DEP8 ones the tests above pin."""
    env = decode.DSV41_MXFP8_DEP8_TABLES_ENV
    assert env == "TOKENSPEED_DSV41_MXFP8_DEP8_TABLES"
    assert decode.dsv41_mxfp8_dep8_tables_from_env({})
    assert decode.dsv41_mxfp8_dep8_tables_from_env({env: "1"})
    assert not decode.dsv41_mxfp8_dep8_tables_from_env({env: "0"})
    assert decode.DSV41_MXFP8_DEP8_TABLES == decode.dsv41_mxfp8_dep8_tables_from_env()
    assert mm.DSV41_MXFP8_DEP8_TABLES is decode.DSV41_MXFP8_DEP8_TABLES
    if decode.DSV41_MXFP8_DEP8_TABLES:
        assert decode._DECODE_CONFIGS[(1792, 5120)][768] == _DECODE_2X2_128X64
        assert decode._DECODE_CONFIGS[(1536, 5120)][512] == _CONTEXT_DECODE_512
        assert decode._DECODE_CONFIGS[(5120, 2304)] == {512: _DOWN_DECODE_512}
        assert decode._DECODE_CONFIGS[(5120, 8192)] == {768: _WO_B_DECODE_768}
        assert len(mm._NATIVE_TUNED_CONFIGS) == 8
    else:
        assert mm._NATIVE_TUNED_CONFIGS == {}


def test_dsv41_dep8_tables_off_select_as_before_them(monkeypatch):
    """With the tables off (TOKENSPEED_DSV41_MXFP8_DEP8_TABLES=0's tables) the
    decode table equals b6949c1e's at the DEP8 shapes and is unchanged at
    every other, and the kernel, decode config and large tile at 1-1,099 rows
    of each DEP8 shape are b6949c1e's."""
    default = decode._DECODE_CONFIGS
    monkeypatch.setattr(
        decode,
        "_DECODE_CONFIGS",
        decode._without_dsv41_dep8_decode_buckets(default),
    )
    monkeypatch.setattr(mm, "_NATIVE_TUNED_CONFIGS", {})
    for shape, buckets in default.items():
        if shape not in decode._DSV41_DEP8_DECODE_PRIOR:
            assert decode._DECODE_CONFIGS[shape] == buckets
    for name, (n, k) in _DSV41_DEP8.items():
        assert decode._DECODE_CONFIGS.get((n, k)) == _B6949C1E_DECODE_CONFIGS.get(
            (n, k)
        ), name
        for m in range(1, 1100):
            assert _selection(m, n, k) == _b6949c1e_selection(m, n, k), (name, m)
    assert decode._without_dsv41_dep8_decode_buckets(decode._DECODE_CONFIGS) == (
        decode._DECODE_CONFIGS
    )


def test_decode_lds_scales_switch_keeps_register_scales_when_off(monkeypatch):
    """TOKENSPEED_MXFP8_DECODE_LDS_SCALES (read once at import, on unless
    "0"): on, a UE8M0 launch with no K tail and dword-aligned scales stages
    them through LDS; off, none does (LDS_SCALES False: register scales, so
    one K tile's scales a stage and no B straight to registers)."""
    assert decode._DECODE_LDS_SCALES == (
        os.environ.get("TOKENSPEED_MXFP8_DECODE_LDS_SCALES", "1") != "0"
    )
    n, k = 1792, 5120
    config = decode._DECODE_CONFIGS[(n, k)][512]
    a_scales = torch.zeros((600, k // 32), dtype=torch.uint8)
    b_scales = torch.zeros((n, k // 32), dtype=torch.uint8)
    monkeypatch.setattr(decode, "_DECODE_LDS_SCALES", True)
    assert decode._lds_scales(config, k, a_scales, b_scales, 0)
    monkeypatch.setattr(decode, "_DECODE_LDS_SCALES", False)
    assert not decode._lds_scales(config, k, a_scales, b_scales, 0)
    assert decode._scale_chunk(config, k, False) == 1


@pytest.mark.parametrize(
    "name,flag",
    [
        ("TOKENSPEED_MXFP8_DESC_WALK", "MXFP8_DESC_WALK"),
        ("TOKENSPEED_MXFP8_QUADRANT_STORE", "MXFP8_QUADRANT_STORE"),
    ],
)
def test_large_tile_walk_and_store_switches_read_the_environment(name, flag):
    """The 256x256 tile's descriptor K walk and quadrant stores are on unless
    their switch is "0" (read once at import); off, the launcher passes
    DESC_WALK_ALLOWED / QUADRANT_STORE_ALLOWED False, the base-pointer walk
    and the [WARPS_M, WARPS_N] store layout
    (test_gluon_mxfp8_tiles_compile.py compiles both forms)."""
    assert mm._mxfp8_switch(name, {})
    assert mm._mxfp8_switch(name, {name: "1"})
    assert not mm._mxfp8_switch(name, {name: "0"})
    assert getattr(mm, flag) == (os.environ.get(name, "1") != "0")


# The preshuffled weight's own decode entries (TOKENSPEED_DSV41_MXFP8_PRESHUFFLE):
# the DEP8 decode-tile sweep's picks, B straight to registers.
_PRESHUFFLED_PICKS = {
    "wo_b": {768: (128, 128, 128, 1, 4, 4, 1, 8)},
    "wq_a_wkv": {1024: (64, 128, 128, 1, 4, 4, 1, 8)},
    "shared_gate_up": {
        512: (64, 128, 128, 1, 4, 4, 1, 8),
        768: (128, 128, 128, 1, 4, 4, 1, 8),
    },
    "shared_down": {768: (128, 128, 128, 1, 4, 3, 1, 8)},
    "idx_wq_b": {
        768: (128, 128, 128, 1, 4, 3, 1, 8),
        1024: (128, 128, 128, 1, 4, 3, 1, 8),
    },
    "dspark_context_wkv": {1024: (64, 128, 128, 1, 4, 4, 1, 8)},
}


def test_preshuffled_decode_entries_are_the_picks_and_take_b_in_registers():
    table = decode._PRESHUFFLED_DECODE_CONFIGS
    assert table == {
        _DSV41_DEP8[name]: picks for name, picks in _PRESHUFFLED_PICKS.items()
    }
    for (n, k), buckets in table.items():
        for bucket, config in buckets.items():
            block_m, block_n, block_k, warps_m, warps_n, _, split_k, _ = config
            assert bucket in decode.DECODE_M_BUCKETS and bucket > 256
            # One wave row with both scale tiles staged (whole waves of dwords):
            # the kernel's DIRECT_B conditions on an aligned weight.
            assert warps_m == 1 and warps_m * warps_n >= 2
            assert block_m * (block_k // 32) >= 256 and block_n * (block_k // 32) >= 256
            assert k % block_k == 0 and split_k == 1
            m = bucket * 3 // 4 + 1  # inside the bucket, above the one below
            assert decode.supports_gluon_mm_mxfp8_decode_gfx950(m, n, k, True)
            assert decode._choose_config(m, n, k, False, True) == config
            assert (
                decode.gluon_mm_mxfp8_decode_num_counters_gfx950(
                    m, n, k, fp32_scales=False, b_preshuffled=True
                )
                == 0
            )


def _selection_preshuffled(m: int, n: int, k: int):
    # The registry's rule for a preshuffled weight (ops/gemm/gluon.py
    # _is_mxfp8_decode_problem with b_preshuffled): its own buckets as well.
    if decode.supports_gluon_mm_mxfp8_decode_gfx950(m, n, k, True) and not (
        m > 64 and n * k >= 1 << 26
    ):
        return "decode", decode._choose_config(m, n, k, False, True)
    return "large", tuple(mm._native_launch_config(m, n, k))


def test_dsv41_dep8_preshuffled_selection_differs_only_at_the_picks():
    for name, (n, k) in _DSV41_DEP8.items():
        picks = _PRESHUFFLED_PICKS.get(name, {})
        for m in range(1, 1100):
            bucket = next((b for b in decode.DECODE_M_BUCKETS if m <= b), None)
            if bucket in picks and m > {512: 256, 768: 512, 1024: 768}[bucket]:
                assert _selection_preshuffled(m, n, k) == ("decode", picks[bucket])
            else:
                assert _selection_preshuffled(m, n, k) == _selection(m, n, k), (name, m)
    # The row-major weight's selection does not see them.
    assert not decode.supports_gluon_mm_mxfp8_decode_gfx950(600, 4608, 5120)
    assert _selection(600, 4608, 5120)[0] == "large"
