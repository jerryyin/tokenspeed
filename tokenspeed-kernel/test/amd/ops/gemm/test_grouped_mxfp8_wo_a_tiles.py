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

"""DeepSeek V4.1's eight-group wo_a (attention TP 1) on the gfx950 grouped
MXFP8 decode GEMM: the registration serves eight groups at 1-1,024 rows (the
model runs them only inside WO_A_MXFP8_REGIONS), with the T2 tiles; TP4's two
groups keep their rows. Selection only: no device is opened.
"""

from __future__ import annotations

import pytest
from tokenspeed_kernel.ops.gemm import has_grouped_mxfp8_projection
from tokenspeed_kernel.registry import KernelRegistry
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("the gfx950 grouped MXFP8 registration", allow_module_level=True)

from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import decode  # noqa: E402

WO_A = (1024, 4096)
# H1's (r1-ts-matched-H) launched decode rows a rank, and the bucket edges.
SERVED_ROWS = (120, 150, 180, 210, 240, 288, 426, 468, 486, 510, 522, 558, 594, 636)


@pytest.fixture(autouse=True)
def _fresh_selection():
    # Selections are cached per call geometry.
    KernelRegistry.get().clear_cache()
    yield
    KernelRegistry.get().clear_cache()


@pytest.mark.parametrize("rows", (1, 6, 96, 128, 129, 512, 768, 1024) + SERVED_ROWS)
def test_eight_groups_are_served_to_1024_rows(rows) -> None:
    assert has_grouped_mxfp8_projection(rows, 8, *WO_A)


def test_eight_groups_stop_at_1024_rows() -> None:
    assert not has_grouped_mxfp8_projection(1025, 8, *WO_A)
    assert not has_grouped_mxfp8_projection(1024, 8, 1024, 2048)
    assert not has_grouped_mxfp8_projection(512, 4, *WO_A)


def test_two_groups_keep_their_rows() -> None:
    assert all(has_grouped_mxfp8_projection(m, 2, *WO_A) for m in (1, 96, 384, 512))
    assert not has_grouped_mxfp8_projection(513, 2, *WO_A)
    two = decode._GROUPED_QUANT_DECODE_CONFIGS[(2, *WO_A)]
    assert sorted(two) == [16, 32, 64, 128, 256, 512]
    for m in range(1, 1100):
        config = decode._choose_grouped_quant_config(m, 2, *WO_A)
        assert (config is not None) == (m <= 512)


@pytest.mark.parametrize(
    "rows,config",
    [
        # T2's tiles as the DEP8 C=1024 campaign served its preshuffled wo_a
        # (and the rebuild campaign's 6698a3ec ported them).
        (6, (16, 32, 256, 1, 2, 5, 1, 8)),
        (48, (64, 32, 128, 4, 1, 5, 1, 8)),
        (96, (64, 64, 256, 2, 2, 3, 1, 8)),
        (120, (64, 64, 256, 2, 2, 3, 1, 8)),
        (192, (64, 128, 256, 1, 4, 3, 1, 8)),
        (426, (64, 128, 256, 1, 4, 3, 1, 8)),
        (558, (64, 128, 256, 1, 4, 3, 1, 8)),
        (636, (64, 128, 256, 1, 4, 3, 1, 8)),
        (1024, (128, 256, 128, 1, 4, 3, 1, 8)),
    ],
)
def test_eight_group_tiles(rows, config) -> None:
    chosen = decode._choose_grouped_quant_config(rows, 8, *WO_A)
    assert chosen == config
    block_m, block_n, block_k, _, _, _, split_k, _ = chosen
    # The launcher's whole-tile checks and one K split (no counters).
    assert WO_A[0] % block_n == 0 and block_n % 32 == 0 and WO_A[1] % block_k == 0
    assert split_k == 1
    assert (
        decode.gluon_grouped_mm_mxfp8_decode_quant_num_counters_gfx950(rows, 8, *WO_A)
        == 0
    )


def test_every_row_has_an_eight_group_tile() -> None:
    for m in range(1, decode.MAX_M + 1):
        assert decode._choose_grouped_quant_config(m, 8, *WO_A) is not None, m
    assert decode._choose_grouped_quant_config(decode.MAX_M + 1, 8, *WO_A) is None
