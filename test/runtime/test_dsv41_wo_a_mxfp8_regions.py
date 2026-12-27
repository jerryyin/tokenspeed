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

"""The MXFP8 wo_a's region table (WO_A_MXFP8_REGIONS) and its forcing switch
TOKENSPEED_DSV41_WO_A_MXFP8, as a DeepSeek V4.1 attention layer reads them:
which decode rows take the attention's group-32 MXFP8 epilogue and the
grouped MXFP8 wo_a, and when a layer keeps wo_a's E4M3 copy. CPU only."""

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from tokenspeed_kernel.ops.attention.dsv41 import regions
from tokenspeed_kernel.ops.attention.dsv41.regions import (
    WO_A_MXFP8,
    WO_A_MXFP8_GROUPS,
    WO_A_MXFP8_REGIONS,
    WO_A_MXFP8_SWITCH,
    wo_a_mxfp8_key,
    wo_a_mxfp8_may_run,
)
from tokenspeed_kernel.regions import MAIN, RegionRow, Span

from tokenspeed.runtime.models import deepseek_v41 as model

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")

# H1's (r1-ts-matched-H) launched decode rows a rank and the split edge of
# the eight-wave attention (one split from 129 rows at 64 heads).
SERVED_ROWS = (120, 150, 180, 210, 240, 288, 426, 468, 486, 510, 522, 558, 594, 636)

# A row as a single-GPU window would add it (rows the pair was timed faster).
_ROW = RegionRow(
    WO_A_MXFP8,
    platform="gfx950",
    model="deepseek_v41",
    layout="kvp1",
    heads=Span(64, 64),
    rows=Span(129, 1024),
    evidence="test row",
)


def _with_rows(monkeypatch, *rows):
    table = replace(WO_A_MXFP8_REGIONS, rows=tuple(rows))
    monkeypatch.setattr(regions, "WO_A_MXFP8_REGIONS", table)
    monkeypatch.setattr(model, "WO_A_MXFP8_REGIONS", table)
    return table


# The launched rows r2-scr's window timed the pair faster at (150-636,
# bridged between them); main's below and above.
_TIMED = Span(150, 636)


def _unset(rows: int) -> str:
    return WO_A_MXFP8 if rows in _TIMED else MAIN


def test_the_table_runs_the_pair_only_where_the_window_timed_it_faster():
    """Keep both: the pair runs by default only where it was measured
    faster (r2-scr's window: every timed row of H1's 150-636), main's
    everywhere else; the switch forces it for tests and A/B."""
    assert WO_A_MXFP8_REGIONS.switch == WO_A_MXFP8_SWITCH
    assert WO_A_MXFP8_SWITCH == "TOKENSPEED_DSV41_WO_A_MXFP8"
    assert WO_A_MXFP8_REGIONS.forced_impl == WO_A_MXFP8
    assert [(r.layout, r.heads, r.rows) for r in WO_A_MXFP8_REGIONS.rows] == [
        ("kvp1", Span(64, 64), _TIMED)
    ]
    assert all(r.evidence for r in WO_A_MXFP8_REGIONS.rows)
    assert WO_A_MXFP8_GROUPS == 8
    for rows in SERVED_ROWS + (1, 129, 149, 637, 1024, 32768):
        key = wo_a_mxfp8_key("gfx950", 1, 64, rows)
        assert WO_A_MXFP8_REGIONS.lookup(key) == _unset(rows)
    for key in (
        wo_a_mxfp8_key("gfx950", 1, 16, 558),
        wo_a_mxfp8_key("gfx950", 2, 64, 558),
        wo_a_mxfp8_key("sm90", 1, 64, 558),
    ):
        assert WO_A_MXFP8_REGIONS.lookup(key) == MAIN


@pytest.mark.parametrize(
    "value, expected",
    [(None, _unset), ("", _unset), ("1", WO_A_MXFP8), ("0", MAIN)],
)
def test_forcing_switch_values(value, expected):
    environ = {} if value is None else {WO_A_MXFP8_SWITCH: value}
    for rows in SERVED_ROWS:
        key = wo_a_mxfp8_key("gfx950", 1, 64, rows)
        want = expected(rows) if callable(expected) else expected
        assert WO_A_MXFP8_REGIONS.select(key, environ) == want


@pytest.mark.parametrize("value", ["auto", "2", "on"])
def test_forcing_switch_refuses_other_values(value):
    with pytest.raises(ValueError, match=WO_A_MXFP8_SWITCH):
        WO_A_MXFP8_REGIONS.forced({WO_A_MXFP8_SWITCH: value})


def test_a_row_runs_the_pair_inside_and_main_outside(monkeypatch):
    table = _with_rows(monkeypatch, _ROW)
    for rows, impl in ((128, MAIN), (129, WO_A_MXFP8), (558, WO_A_MXFP8)):
        assert table.lookup(wo_a_mxfp8_key("gfx950", 1, 64, rows)) == impl
    assert table.lookup(wo_a_mxfp8_key("gfx950", 1, 64, 1025)) == MAIN
    assert table.lookup(wo_a_mxfp8_key("gfx950", 1, 16, 558)) == MAIN
    assert table.lookup(wo_a_mxfp8_key("gfx950", 2, 64, 558)) == MAIN
    assert table.lookup(wo_a_mxfp8_key("sm90", 1, 64, 558)) == MAIN
    probes = dict(table.boundary_probes())
    assert probes[wo_a_mxfp8_key("gfx950", 1, 64, 129)] == WO_A_MXFP8
    assert probes[wo_a_mxfp8_key("gfx950", 1, 64, 128)] == MAIN
    assert probes[wo_a_mxfp8_key("gfx950", 1, 64, 1025)] == MAIN


@pytest.mark.parametrize(
    "rows_in_table, platform, kvp_size, heads, forced, expected",
    [
        ((), "gfx950", 1, 64, None, False),
        ((), "gfx950", 1, 64, True, True),
        ((), "gfx950", 1, 64, False, False),
        ((_ROW,), "gfx950", 1, 64, None, True),
        ((_ROW,), "gfx950", 1, 64, False, False),
        ((_ROW,), "gfx950", 1, 16, None, False),
        ((_ROW,), "gfx950", 2, 64, None, False),
        ((_ROW,), "sm90", 1, 64, None, False),
    ],
)
def test_may_run_keeps_the_e4m3_copy_only_where_a_row_can_run(
    monkeypatch, rows_in_table, platform, kvp_size, heads, forced, expected
):
    _with_rows(monkeypatch, *rows_in_table)
    assert regions.wo_a_mxfp8_may_run(platform, kvp_size, heads, forced) is expected


def _layer(groups, heads, forced):
    return SimpleNamespace(
        n_local_groups=groups,
        n_local_heads=heads,
        mapping=SimpleNamespace(attn=SimpleNamespace(kvp_size=1)),
        _wo_a_mxfp8_forced=forced,
        # The prompt rows' table (WO_A_MXFP8_PROMPT_REGIONS) forced off,
        # whatever rows it holds: the decode rows' table alone decides here.
        _wo_a_mxfp8_prompt_forced=False,
    )


GFX950 = SimpleNamespace(
    is_cdna4=True, is_cdna5=False, is_nvidia=False, is_amd=True, vendor="amd"
)


@pytest.mark.parametrize(
    "groups, heads, forced, rows_in_table, expected_may, expected_rows",
    [
        # TP4 (two groups, 16 heads): main's MXFP8 choice, whatever the table.
        (2, 16, None, (), True, {r: True for r in SERVED_ROWS}),
        (2, 16, False, (), True, {r: True for r in SERVED_ROWS}),
        # Attention TP 1 (eight groups, 64 heads): the table.
        (8, 64, None, (), False, {r: False for r in SERVED_ROWS}),
        (8, 64, True, (), True, {r: True for r in SERVED_ROWS}),
        (8, 64, False, (_ROW,), False, {r: False for r in SERVED_ROWS}),
        (8, 64, None, (_ROW,), True, {r: r >= 129 for r in SERVED_ROWS}),
    ],
)
def test_the_layer_reads_the_table_at_eight_groups(
    monkeypatch, groups, heads, forced, rows_in_table, expected_may, expected_rows
):
    _with_rows(monkeypatch, *rows_in_table)
    monkeypatch.setattr(model, "current_platform", lambda: GFX950)
    monkeypatch.setattr(model, "platform_tag", lambda platform: "gfx950")
    layer = _layer(groups, heads, forced)
    attention = model.DeepseekV41Attention
    assert attention._wo_a_mxfp8_may_run(layer) is expected_may
    assert {
        rows: attention._wo_a_mxfp8_rows(layer, rows) for rows in SERVED_ROWS
    } == expected_rows


def test_the_layer_reads_the_switch_once_at_build(monkeypatch):
    """The switch is read where the layer is built (its value in
    ``_wo_a_mxfp8_forced``), so a captured graph and its replays agree."""
    import inspect

    source = inspect.getsource(model.DeepseekV41Attention.__init__)
    assert "self._wo_a_mxfp8_forced = WO_A_MXFP8_REGIONS.forced()" in source
    assert "WO_A_MXFP8_REGIONS.forced()" not in inspect.getsource(
        model.DeepseekV41Attention._wo_a_mxfp8_rows
    )
