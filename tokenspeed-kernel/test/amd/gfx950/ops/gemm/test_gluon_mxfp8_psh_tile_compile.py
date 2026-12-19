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


"""Compile the four-wave 128x256 MXFP8 tile on the preshuffled weight
(psh_tile.py) without a GPU, through the large-tile launcher's selection.

The launch is replaced by ``warmup`` (compile only) on CPU tensors the device
check sees as device tensors; the listing shows the tile's resources: the
32x32x64 scaled MFMA of the 256x256 tile, no spills, and the VGPRs and LDS
that let two workgroups share a CU.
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
psh_tile = importlib.import_module(
    "tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.psh_tile"
)

# gfx950: 160 KiB of LDS a CU; 512 VGPRs a SIMD lane.
CU_LDS_BYTES = 160 * 1024


class _DeviceTensor(torch.Tensor):
    """A CPU tensor the launcher's device check accepts (nothing is launched)."""

    @property
    def is_cuda(self):
        return True


def _tensor(shape, dtype):
    return torch.empty(shape, dtype=dtype).as_subclass(_DeviceTensor)


class _Warmup:
    """``kernel[grid](...)`` -> ``kernel.warmup(..., grid=grid)``."""

    def __init__(self, kernel, name, compiled):
        self.kernel = kernel
        self.name = name
        self.compiled = compiled

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.compiled[self.name] = (
                self.kernel.warmup(*args, grid=grid, **kwargs),
                grid,
                kwargs,
            )

        return launch


def _launch(monkeypatch, m, n, k, b_preshuffled=True):
    """Run the large-tile launcher; return {kernel name: (compiled, grid, kwargs)}."""
    compiled = {}
    monkeypatch.setattr(
        mm,
        "gluon_mm_mxfp8_gfx950",
        _Warmup(mm.gluon_mm_mxfp8_gfx950, "large", compiled),
    )
    monkeypatch.setattr(
        psh_tile,
        "gluon_mm_mxfp8_psh_gfx950",
        _Warmup(psh_tile.gluon_mm_mxfp8_psh_gfx950, "psh", compiled),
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
        b_preshuffled=b_preshuffled,
    )
    return compiled


def _field(amdgcn, key):
    return int(re.search(rf"{re.escape(key)}\s*(\d+)", amdgcn).group(1))


# DeepSeek V4.1 DEP8 projections (N, K) at Mix-pass rows.
MIX_SHAPES = [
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


@pytest.mark.parametrize("n,k", MIX_SHAPES)
@pytest.mark.parametrize(
    "config",
    [
        psh_tile.PshTileConfig(),
        psh_tile.PshTileConfig(group_size_m=4, num_buffers=3),
        psh_tile.PshTileConfig(group_size_m=8, num_buffers=2),
    ],
)
def test_psh_tile_fits_two_workgroups_a_cu(monkeypatch, n, k, config):
    # Every DEP8 shape at a Mix row (the selected ones and, installed here,
    # the others) and the selection's launches.
    monkeypatch.setitem(mm._PSH_TILE_ROWS, (n, k), ((22408, 22408, config),))
    compiled = _launch(monkeypatch, 22408, n, k)
    assert set(compiled) == {"psh"}
    kernel, grid, kwargs = compiled["psh"]
    assert grid == ((22408 + 127) // 128 * (n // 256),)
    assert kwargs["num_warps"] == 4 and kwargs["waves_per_eu"] == 2
    assert kwargs["GROUP_SIZE_M"] == config.group_size_m
    assert kwargs["NUM_BUFFERS"] == config.num_buffers
    amdgcn = kernel.asm["amdgcn"]
    assert "v_mfma_scale_f32_32x32x64_f8f6f4" in amdgcn
    assert "v_mfma_scale_f32_16x16x128_f8f6f4" not in amdgcn
    assert _field(amdgcn, ".vgpr_spill_count:") == 0
    assert _field(amdgcn, ".sgpr_spill_count:") == 0
    assert _field(amdgcn, ".private_segment_fixed_size:") == 0
    # Two four-wave workgroups a CU: two waves a SIMD, so at most 256 VGPRs
    # a wave (no AGPRs), and two workgroups' LDS.
    assert _field(amdgcn, ".vgpr_count:") <= 256
    assert 2 * kernel.metadata.shared <= CU_LDS_BYTES
    # B loads straight into registers: no B tile in LDS (A's 16 KiB stages
    # and the scale stages only).
    assert kernel.metadata.shared < config.num_buffers * (16 + 3) * 1024


@pytest.mark.parametrize(
    "m,n,k,preshuffled,expected,config",
    [
        # The row-major weight keeps the 256x256 tile.
        (22408, 32768, 1280, False, "large", None),
        # Below the selected rows, and shapes outside the table (the long-K
        # projections that run alone keep the 256x256 tile).
        (8191, 32768, 1280, True, "large", None),
        (22408, 1152, 5120, True, "large", None),
        (22408, 5120, 8192, True, "large", None),
        (22408, 1792, 5120, True, "large", None),
        (22408, 25600, 6144, True, "large", None),
        (22408, 1536, 5120, True, "large", None),
        (22408, 5120, 15360, True, "large", None),
        # The shared expert's gate_up and down (beside the MoE).
        (8192, 4608, 5120, True, "psh", (8, 3)),
        (32768, 5120, 2304, True, "psh", (8, 3)),
        # wq_b and the indexer's wq_b at Mix rows: their launches.
        (8192, 32768, 1280, True, "psh", (4, 3)),
        (32768, 32768, 1280, True, "psh", (4, 3)),
        (8192, 4096, 1280, True, "psh", (8, 2)),
        (22408, 4096, 1280, True, "psh", (8, 2)),
        (32768, 4096, 1280, True, "psh", (8, 2)),
    ],
)
def test_psh_tile_selection(monkeypatch, m, n, k, preshuffled, expected, config):
    compiled = _launch(monkeypatch, m, n, k, b_preshuffled=preshuffled)
    assert set(compiled) == {expected}
    if config is not None:
        kwargs = compiled["psh"][2]
        assert (kwargs["GROUP_SIZE_M"], kwargs["NUM_BUFFERS"]) == config


def test_psh_tile_switch_off_keeps_the_256x256_tile(monkeypatch):
    monkeypatch.setattr(mm, "MXFP8_PSH_TILE", False)
    compiled = _launch(monkeypatch, 22408, 32768, 1280)
    assert set(compiled) == {"large"}
    assert compiled["large"][2]["BLOCK_M"] == 256


def test_psh_tile_shape_rules():
    assert psh_tile.supports_psh_tile_shape(128, 256, 512)
    assert not psh_tile.supports_psh_tile_shape(127, 256, 512)
    assert not psh_tile.supports_psh_tile_shape(4096, 1296, 1280)
    assert not psh_tile.supports_psh_tile_shape(4096, 1536, 1312)
    assert not psh_tile.supports_psh_tile_shape(4096, 1536, 256)
    assert not psh_tile.supports_psh_tile_shape(65536, 32768, 1280)
    for n, k in MIX_SHAPES:
        assert psh_tile.supports_psh_tile_shape(8192, n, k)
