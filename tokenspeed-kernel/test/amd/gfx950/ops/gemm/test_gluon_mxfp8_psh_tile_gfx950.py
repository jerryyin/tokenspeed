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


"""The four-wave 128x256 MXFP8 tile on the preshuffled weight (psh_tile.py).

Its arithmetic is the 256x256 tile's (32x32x64 scaled MFMAs, K in order), so
its BF16 output is compared bitwise (``torch.equal`` on the int16 bits) with
the served 256x256 tile on the row-major weight, at DeepSeek V4.1 Flash's
DEP8 projections at Mix-pass rows and at the tile's edges.
"""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.numerics.torch.gemm import torch_mm_fp8_blockscale
from utils import is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 is required for MXFP8 Gluon GEMM tests",
        allow_module_level=True,
    )

from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import mm as mxfp8_mm  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import (  # noqa: E402
    psh_tile,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm import (  # noqa: E402
    launch_gluon_mm_mxfp8_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.preshuffle import (  # noqa: E402
    preshuffle_mxfp8_weight_gfx950,
)


def _inputs(
    m: int, n: int, k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # test_gluon_mxfp8_gfx950.py's inputs.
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


def _served_256x256(monkeypatch, a, b, a_scales, b_scales, out=None):
    """The 256x256 tile, unsplit, on the row-major weight."""
    m, n, k = a.shape[0], b.shape[0], a.shape[1]
    monkeypatch.setitem(
        mxfp8_mm._NATIVE_TUNED_CONFIGS,
        (n, k),
        ((m, m, mxfp8_mm._NativeLaunchConfig(256, 256, 1)),),
    )
    return launch_gluon_mm_mxfp8_gfx950(
        a,
        b,
        a_scales,
        b_scales,
        torch.bfloat16,
        alpha=None,
        block_size=[1, 32],
        out=out,
    )


def _bitwise(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert torch.isfinite(expected).all() and expected.abs().max() > 0
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


# DeepSeek V4.1 DEP8 projections (N, K) at Mix-pass rows: wq_a_wkv, wq_b,
# wo_b, the indexer's wq_b, Engram wkv, the shared expert's gate_up and down,
# DSpark's context_wkv and main_proj.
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


# Where mm selects the tile at Mix rows: wq_b, the indexer's wq_b and the
# shared expert's gate_up and down.
SELECTED_SHAPES = {(32768, 1280), (4096, 1280), (4608, 5120), (5120, 2304)}


@pytest.mark.parametrize("m", [8192, 16384, 22408, 32768])
@pytest.mark.parametrize("n,k", MIX_SHAPES)
def test_psh_tile_is_bitwise_the_served_256x256_tile(m: int, n: int, k: int) -> None:
    # The tile's output is bitwise the served 256x256 tile's on the row-major
    # weight at every DEP8 shape and Mix row, with the default launch and
    # with the launch mm selects; where mm selects the tile (wq_b, the
    # indexer's wq_b, the shared expert), through mm too, and the 256x256 tile on the
    # preshuffled weight (MXFP8_PSH_TILE off) as well.
    assert mxfp8_mm._native_launch_config(m, n, k) == (256, 256, 1)
    a, b, a_scales, b_scales = _inputs(m, n, k)
    kwargs = dict(alpha=None, block_size=[1, 32], out=None)
    expected = launch_gluon_mm_mxfp8_gfx950(
        a, b, a_scales, b_scales, torch.bfloat16, **kwargs
    )
    b_psh = preshuffle_mxfp8_weight_gfx950(b)
    del b
    out = torch.empty_like(expected)
    psh_tile.launch_gluon_mm_mxfp8_psh_gfx950(a, b_psh, a_scales, b_scales, out)
    _bitwise(out, expected)
    config = mxfp8_mm.psh_tile_config(m, n, k)
    assert (config is not None) == ((n, k) in SELECTED_SHAPES)
    if config is None:
        return
    out.fill_(0)
    psh_tile.launch_gluon_mm_mxfp8_psh_gfx950(
        a, b_psh, a_scales, b_scales, out, config=config
    )
    _bitwise(out, expected)
    del out
    actual = launch_gluon_mm_mxfp8_gfx950(
        a, b_psh, a_scales, b_scales, torch.bfloat16, b_preshuffled=True, **kwargs
    )
    _bitwise(actual, expected)
    del actual
    mxfp8_mm.MXFP8_PSH_TILE = False
    try:
        old = launch_gluon_mm_mxfp8_gfx950(
            a, b_psh, a_scales, b_scales, torch.bfloat16, b_preshuffled=True, **kwargs
        )
    finally:
        mxfp8_mm.MXFP8_PSH_TILE = True
    _bitwise(old, expected)


@pytest.mark.parametrize(
    "group_size_m,num_buffers", [(1, 2), (4, 2), (4, 3), (8, 2), (16, 3), (8, 4)]
)
def test_psh_tile_launches_are_bitwise_alike(
    monkeypatch, group_size_m: int, num_buffers: int
) -> None:
    # Row grouping and stages move no MFMA: every launch gives the same bits.
    m, n, k = 8200, 4096, 1280
    a, b, a_scales, b_scales = _inputs(m, n, k)
    expected = _served_256x256(monkeypatch, a, b, a_scales, b_scales)
    out = torch.empty_like(expected)
    psh_tile.launch_gluon_mm_mxfp8_psh_gfx950(
        a,
        preshuffle_mxfp8_weight_gfx950(b),
        a_scales,
        b_scales,
        out,
        config=psh_tile.PshTileConfig(group_size_m, num_buffers),
    )
    _bitwise(out, expected)


@pytest.mark.parametrize(
    "m,n,k",
    [
        # One row tile; a ragged last row tile (shifted back to end at M);
        # one column tile; the shortest K the ring takes (four K tiles).
        (128, 256, 512),
        (200, 512, 1280),
        (8200, 1792, 5120),
        (1531, 1536, 2304),
        (4096, 256, 8192),
    ],
)
def test_psh_tile_edges_are_bitwise_the_256x256_tile(
    monkeypatch, m: int, n: int, k: int
) -> None:
    a, b, a_scales, b_scales = _inputs(m, n, k)
    expected = _served_256x256(monkeypatch, a, b, a_scales, b_scales)
    reference = torch_mm_fp8_blockscale(
        a, b, a_scales, b_scales, torch.bfloat16, block_size=[1, 32]
    )
    torch.testing.assert_close(expected, reference, atol=0, rtol=0)
    # A padded output row (stride N + 16) and the tile launched directly.
    backing = torch.full((m, n + 16), 7.0, device="cuda", dtype=torch.bfloat16)
    out = backing[:, :n]
    actual = psh_tile.launch_gluon_mm_mxfp8_psh_gfx950(
        a, preshuffle_mxfp8_weight_gfx950(b), a_scales, b_scales, out
    )
    assert actual is out
    _bitwise(actual, expected)
    assert (backing[:, n:] == 7.0).all()


def test_psh_tile_applies_alpha_after_the_gemm() -> None:
    m, n, k = 8192, 4096, 1280
    a, b, a_scales, b_scales = _inputs(m, n, k)
    alpha = torch.tensor(0.5, device="cuda")
    kwargs = dict(block_size=[1, 32], out=None)
    expected = launch_gluon_mm_mxfp8_gfx950(
        a, b, a_scales, b_scales, torch.bfloat16, alpha=alpha, **kwargs
    )
    actual = launch_gluon_mm_mxfp8_gfx950(
        a,
        preshuffle_mxfp8_weight_gfx950(b),
        a_scales,
        b_scales,
        torch.bfloat16,
        alpha=alpha,
        b_preshuffled=True,
        **kwargs,
    )
    _bitwise(actual, expected)


def test_psh_tile_keeps_256x256_for_unaligned_scales(monkeypatch) -> None:
    # Scale rows that are not dword aligned cannot take the tile's dword
    # copies: the launcher keeps the 256x256 tile (bitwise anyway).
    m, n, k = 8192, 4096, 1280
    a, b, a_scales, b_scales = _inputs(m, n, k)
    padded = torch.empty((m, k // 32 + 1), device="cuda", dtype=torch.uint8)
    padded[:, : k // 32] = a_scales
    strided = padded[:, : k // 32]
    assert not psh_tile.psh_tile_operands_aligned(strided, b_scales)
    called = []
    monkeypatch.setattr(
        mxfp8_mm,
        "launch_gluon_mm_mxfp8_psh_gfx950",
        lambda *args: called.append(args),
    )
    kwargs = dict(alpha=None, block_size=[1, 32], out=None)
    actual = launch_gluon_mm_mxfp8_gfx950(
        a,
        preshuffle_mxfp8_weight_gfx950(b),
        strided,
        b_scales,
        torch.bfloat16,
        b_preshuffled=True,
        **kwargs,
    )
    assert not called
    expected = launch_gluon_mm_mxfp8_gfx950(
        a, b, a_scales, b_scales, torch.bfloat16, **kwargs
    )
    _bitwise(actual, expected)


@pytest.mark.parametrize("m,n,k", [(8192, 32768, 1280), (1531, 1536, 2304)])
def test_psh_tile_row_major_form_is_bitwise_the_256x256_tile(
    monkeypatch, m: int, n: int, k: int
) -> None:
    # The kernel's measurement form: B row-major, the same operands.
    a, b, a_scales, b_scales = _inputs(m, n, k)
    expected = _served_256x256(monkeypatch, a, b, a_scales, b_scales)
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    actual = psh_tile.launch_gluon_mm_mxfp8_psh_gfx950(
        a, b, a_scales, b_scales, out, b_preshuffled=False
    )
    _bitwise(actual, expected)
