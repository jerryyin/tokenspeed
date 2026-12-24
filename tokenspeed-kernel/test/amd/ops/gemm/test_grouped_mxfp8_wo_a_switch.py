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

"""DeepSeek V4.1's eight-group wo_a on the gfx950 grouped MXFP8 decode GEMM.

The registration offers eight groups only under ``TOKENSPEED_DSV41_WO_A_FP8=1``;
its table keys them up to 1,024 rows while TP4's two groups keep ``MAX_M``.
Selection only: no device is opened.
"""

from __future__ import annotations

import pytest
from tokenspeed_kernel.ops.gemm import has_grouped_mxfp8_projection
from tokenspeed_kernel.ops.gemm.gluon import DSV41_WO_A_FP8_ENV, dsv41_wo_a_fp8_enabled
from tokenspeed_kernel.registry import KernelRegistry
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("the gfx950 grouped MXFP8 registration", allow_module_level=True)

from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import decode  # noqa: E402

WO_A = (1024, 4096)


@pytest.fixture
def switch(monkeypatch):
    def set_switch(value: str | None) -> None:
        if value is None:
            monkeypatch.delenv(DSV41_WO_A_FP8_ENV, raising=False)
        else:
            monkeypatch.setenv(DSV41_WO_A_FP8_ENV, value)
        # Selections are cached per call geometry.
        KernelRegistry.get().clear_cache()

    yield set_switch
    KernelRegistry.get().clear_cache()


@pytest.mark.parametrize("value,on", [(None, False), ("0", False), ("1", True)])
def test_switch_is_off_unless_one(switch, value, on) -> None:
    switch(value)
    assert dsv41_wo_a_fp8_enabled() is on


@pytest.mark.parametrize("rows", [1, 6, 96, 426, 492, 512, 570, 768, 1024])
def test_eight_groups_only_under_the_switch(switch, rows) -> None:
    switch(None)
    assert not has_grouped_mxfp8_projection(rows, 8, *WO_A)
    switch("1")
    assert has_grouped_mxfp8_projection(rows, 8, *WO_A)


@pytest.mark.parametrize("value", [None, "1"])
def test_two_groups_keep_their_rows(switch, value) -> None:
    switch(value)
    assert all(has_grouped_mxfp8_projection(m, 2, *WO_A) for m in (1, 96, 384, 512))
    assert not has_grouped_mxfp8_projection(513, 2, *WO_A)


def test_eight_groups_stop_at_1024_rows(switch) -> None:
    switch("1")
    assert not has_grouped_mxfp8_projection(1025, 8, *WO_A)
    assert not has_grouped_mxfp8_projection(1024, 8, 1024, 2048)


def test_table_keeps_two_groups_and_main_buckets() -> None:
    # The grouped chooser keys the 768 and 1,024 buckets, which only the
    # eight-group shape fills; TP4's two groups keep main's buckets to 512
    # rows. (The DEP8 MXFP8 GEMM port extends DECODE_M_BUCKETS and MAX_M to
    # 1,024 for the shapes that list those buckets; with it the grouped
    # buckets repeat 768 and 1,024, which keeps every row's bucket.)
    main_buckets = (16, 32, 64, 128, 256, 512)
    assert decode.DECODE_M_BUCKETS[: len(main_buckets)] == main_buckets
    assert decode.MAX_M == decode.DECODE_M_BUCKETS[-1] in (512, 1024)
    assert decode.GROUPED_QUANT_M_BUCKETS[-2:] == (768, 1024)
    two = decode._GROUPED_QUANT_DECODE_CONFIGS[(2, *WO_A)]
    assert sorted(two) == list(main_buckets)
    for m in range(1, 1100):
        config = decode._choose_grouped_quant_config(m, 2, *WO_A)
        assert (config is not None) == (m <= 512)


@pytest.mark.parametrize(
    "rows,config",
    [
        # T2's tiles as the DEP8 C=1024 campaign served its preshuffled wo_a.
        (6, (16, 32, 256, 1, 2, 5, 1, 8)),
        (48, (64, 32, 128, 4, 1, 5, 1, 8)),
        (96, (64, 64, 256, 2, 2, 3, 1, 8)),
        (192, (64, 128, 256, 1, 4, 3, 1, 8)),
        (426, (64, 128, 256, 1, 4, 3, 1, 8)),
        (570, (64, 128, 256, 1, 4, 3, 1, 8)),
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
