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
