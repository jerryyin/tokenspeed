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


"""The (16, 16)-preshuffled E4M3 weight layout of the gfx950 MXFP8 GEMMs.

aiter's ``shuffle_weight(w, layout=(16, 16))`` (and amd_kernels'
``preshuffle_mxfp8_weight``, which calls it) stores an ``[N, K]`` E4M3 weight
as ``[N / 16, K / 32, 2, 16, 16]``: for every 16-row group and 32-wide K
block, the two 16-byte halves of each of the 16 rows, half by half. The byte
of row ``n`` and column ``k`` then sits at

    (n // 16) * 16 * K + (k // 32) * 512 + (k % 32 // 16) * 256
    + (n % 16) * 16 + k % 16

(``preshuffled_offsets``). Sixteen K bytes of one row stay contiguous, so
every kernel that moves B in 16-byte K pieces (all of them) can read it; what
changes is which pieces are adjacent. In the scaled MFMA's operand layout
(16x16x128, ``k_width`` 16) lane ``l`` holds row ``l % 16`` and the K bytes
``16 * (l // 16)`` and ``64 + 16 * (l // 16)`` onward, so the 64 lanes' first
pieces are 1 KiB of consecutive weight bytes and their second pieces the next
1 KiB: one fully coalesced 16-byte load a lane for each, where the row-major
weight spreads a wave's load over 16 rows, half of each 128-byte line.

The scales are not shuffled (the kernels stage them through LDS).
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon

PRESHUFFLE_ROWS = 16
PRESHUFFLE_K = 32


def supports_preshuffled_mxfp8_weight(n: int, k: int) -> bool:
    """Whether an ``[n, k]`` weight has the preshuffled layout's whole tiles."""
    return n > 0 and k > 0 and n % PRESHUFFLE_ROWS == 0 and k % PRESHUFFLE_K == 0


def preshuffle_mxfp8_weight_gfx950(weight: torch.Tensor) -> torch.Tensor:
    """A contiguous ``[N, K]`` E4M3 weight in the (16, 16)-preshuffled layout.

    The bytes of aiter's ``shuffle_weight(weight, layout=(16, 16))``, same
    shape and dtype. One permuted copy (``N * K`` bytes of scratch, freed on
    return); ``preshuffle_mxfp8_weight_gfx950_`` writes it back in place.
    """
    if weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn:
        raise ValueError("the MXFP8 preshuffle takes a 2D E4M3 [N, K] weight")
    n, k = weight.shape
    if not supports_preshuffled_mxfp8_weight(n, k):
        raise ValueError(
            f"the MXFP8 preshuffle needs N % 16 == 0 and K % 32 == 0, got [{n}, {k}]"
        )
    return (
        weight.contiguous()
        .view(n // PRESHUFFLE_ROWS, PRESHUFFLE_ROWS, k // PRESHUFFLE_K, 2, 16)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
        .view(n, k)
    )


@torch.no_grad()
def preshuffle_mxfp8_weight_gfx950_(weight: torch.Tensor) -> torch.Tensor:
    """``preshuffle_mxfp8_weight_gfx950`` into ``weight``'s own storage (which
    must be contiguous), so its address, and any graph that reads it, stay."""
    if not weight.is_contiguous():
        raise ValueError("the in-place MXFP8 preshuffle needs a contiguous weight")
    weight.copy_(preshuffle_mxfp8_weight_gfx950(weight))
    return weight


def unshuffle_mxfp8_weight_gfx950(weight: torch.Tensor) -> torch.Tensor:
    """The row-major ``[N, K]`` weight of a preshuffled one (the inverse)."""
    n, k = weight.shape
    if not supports_preshuffled_mxfp8_weight(n, k):
        raise ValueError(f"not a preshuffled [N, K] weight: [{n}, {k}]")
    return (
        weight.contiguous()
        .view(n // PRESHUFFLE_ROWS, k // PRESHUFFLE_K, 2, PRESHUFFLE_ROWS, 16)
        .permute(0, 3, 1, 2, 4)
        .contiguous()
        .view(n, k)
    )


@gluon.jit
def preshuffled_offsets(rows, cols, stride_n):
    """Byte offsets of weight rows ``rows`` (``[1, BLOCK_N]``) and K columns
    ``cols`` (``[BLOCK_K, 1]``, a multiple of 32 plus the tile's own) in a
    preshuffled ``[N, K]`` weight whose rows are ``stride_n`` (= K) bytes,
    with every 16 K bytes of a row contiguous and 16-aligned."""
    offsets = (
        (rows // 16) * (16 * stride_n)
        + (cols // 32) * 512
        + (cols % 32 // 16) * 256
        + (rows % 16) * 16
        + cols % 16
    )
    return gl.max_contiguous(gl.multiple_of(offsets, [16, 1]), [16, 1])


@gluon.constexpr_function
def _preshuffled_b_bases(block_k, block_n, num_warps):
    """Offset bases of a ``[block_k, block_n]`` B tile in the preshuffled
    order, as (register, lane, warp, more register) groups: 16 K bytes (four
    register bits), the 16 rows of a row group and two 16-byte K halves
    (six lane bits: one wave's 1 KiB of consecutive weight bytes), then the
    tile's other K bits and row groups."""
    if (
        block_k < 64
        or block_n < 16
        or block_k & (block_k - 1)
        or block_n & (block_n - 1)
    ):
        raise ValueError(f"no preshuffled B layout for a {block_k}x{block_n} tile")
    reg = [[1, 0], [2, 0], [4, 0], [8, 0]]
    lane = [[0, 1], [0, 2], [0, 4], [0, 8], [16, 0], [32, 0]]
    outer = [[1 << b, 0] for b in range(6, block_k.bit_length() - 1)]
    outer += [[0, 1 << b] for b in range(4, block_n.bit_length() - 1)]
    warp_bits = num_warps.bit_length() - 1
    warp = outer[:warp_bits]
    while len(warp) < warp_bits:
        # Fewer pieces than waves: the surplus waves are replicated.
        warp.append([0, 0])
    return reg, lane, warp, outer[warp_bits:]


@gluon.constexpr_function
def preshuffled_b_shared_layout(block_k, block_n, num_warps):
    """LDS layout of a ``[block_k, block_n]`` B tile copied from a preshuffled
    weight: each wave's direct-to-LDS copy writes 1 KiB that is also 1 KiB of
    consecutive global bytes, padded 16 bytes every 1 KiB as the kernels'
    other value tiles."""
    reg, lane, warp, more = _preshuffled_b_bases(block_k, block_n, num_warps)
    bases = reg + lane + [b for b in warp if b != [0, 0]] + more
    return gl.PaddedSharedLayout([[1024, 16]], bases, [], [block_k, block_n])


@gluon.constexpr_function
def preshuffled_b_copy_layout(block_k, block_n, num_warps):
    """Global-load layout matching ``preshuffled_b_shared_layout``: a lane's
    16 bytes, the wave's 1 KiB run, the waves' consecutive runs."""
    reg, lane, warp, more = _preshuffled_b_bases(block_k, block_n, num_warps)
    return gl.DistributedLinearLayout(
        reg_bases=reg + more,
        lane_bases=lane,
        warp_bases=warp,
        block_bases=[],
        shape=[block_k, block_n],
    )


__all__ = [
    "PRESHUFFLE_K",
    "PRESHUFFLE_ROWS",
    "preshuffle_mxfp8_weight_gfx950",
    "preshuffle_mxfp8_weight_gfx950_",
    "preshuffled_b_copy_layout",
    "preshuffled_b_shared_layout",
    "preshuffled_offsets",
    "supports_preshuffled_mxfp8_weight",
    "unshuffle_mxfp8_weight_gfx950",
]
