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

"""The DeepSeek V4.1 DEP8 MXFP8 GEMM regions (dep8_regions.DEP8_MXFP8_REGIONS):
its rows' edges, the forcing switch, the evidence, and that each region row
names entries the tables hold. Pure Python: no device and no kernel import."""

from __future__ import annotations

import importlib
import json

import pytest
from tokenspeed_kernel.regions import MAIN, Span, _main, read_force_switch

dep8_regions = importlib.import_module(
    "tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.dep8_regions"
)
TABLE = dep8_regions.DEP8_MXFP8_REGIONS
TABLES, LAUNCH = dep8_regions.TABLES, dep8_regions.LAUNCH

# The served decode rows a rank (C=1,024 p10 / p50 / p90) and the largest
# prompt-carrying step (r2-kref's timed rows).
SERVED_ROWS = (426, 492, 570, 32768)
# (N, K) -> the rows (inside 1-32,768) main keeps by default: the spec's
# "rows left to main" below the region (r3-rw-spec PR 5'), moved to the edge
# rows r3-gputests E3 timed faster (288 rows) or not faster (idx_wq_b's
# 288-384), the rows E3 left unresolved inside it (wq_a_wkv's 384, Engram
# wkv's and DSpark main_proj's 1,024), and around the ramp rows r2-kwin timed
# faster (120-240; Engram wkv's 120-180, DSpark context_wkv's 120) the rows
# below 120 and the untimed 241-287 (241-256 below a region at 257).
MAIN_SPANS = {
    (1792, 5120): [Span(1, 256), Span(384, 384)],
    (32768, 1280): [Span(1, 119), Span(241, 287)],
    (5120, 8192): [Span(1, 119), Span(241, 287)],
    (4096, 1280): [Span(1, 425)],
    (4608, 5120): [Span(1, 119), Span(241, 287)],
    (5120, 2304): [Span(1, 119), Span(241, 256)],
    (1536, 5120): [Span(1, 119), Span(121, 256)],
    (25600, 6144): [Span(1, 119), Span(181, 425), Span(1024, 1024)],
    (5120, 15360): [Span(1, 119), Span(241, 287), Span(1024, 1024)],
}
# r3-gputests E3's edge rows by (N, K): the implementation the table runs at
# each with nothing set (main's where the port was unresolved).
E3_EDGES = {
    (1792, 5120): {288: LAUNCH, 336: LAUNCH, 384: MAIN}
    | {800: TABLES, 960: TABLES, 1024: TABLES},
    (32768, 1280): {288: LAUNCH, 336: LAUNCH, 384: LAUNCH}
    | {800: LAUNCH, 960: LAUNCH, 1024: LAUNCH},
    (5120, 8192): dict.fromkeys((288, 336, 384, 800, 960, 1024), TABLES),
    (4096, 1280): {288: MAIN, 336: MAIN, 384: MAIN}
    | {800: TABLES, 960: TABLES, 1024: TABLES},
    (4608, 5120): dict.fromkeys((288, 336, 384, 800, 960, 1024), TABLES),
    (5120, 2304): dict.fromkeys((288, 336, 384, 800, 960, 1024), TABLES),
    (1536, 5120): dict.fromkeys((288, 336, 384, 800, 960, 1024), TABLES),
    (25600, 6144): {288: MAIN, 336: MAIN, 384: MAIN}
    | {800: LAUNCH, 960: LAUNCH, 1024: MAIN},
    (5120, 15360): {288: TABLES, 336: TABLES, 384: TABLES}
    | {800: LAUNCH, 960: LAUNCH, 1024: MAIN},
}

# r2-kwin's ramp rows (6 x the busiest rank's decode requests) by (N, K): the
# forced tables against the served regions, LAUNCH where they were faster
# beyond the repetitions' spread and main's where unresolved (wq_a_wkv and
# idx_wq_b at every ramp row, Engram wkv at 210-240, DSpark context_wkv at
# 150-240); 288 was inside the regions already.
KWIN_RAMP = (120, 150, 180, 210, 240)
KWIN_EDGES = {
    (1792, 5120): dict.fromkeys(KWIN_RAMP, MAIN) | {288: LAUNCH},
    (32768, 1280): dict.fromkeys(KWIN_RAMP, LAUNCH) | {288: LAUNCH},
    (5120, 8192): dict.fromkeys(KWIN_RAMP, LAUNCH) | {288: TABLES},
    (4096, 1280): dict.fromkeys(KWIN_RAMP + (288,), MAIN),
    (4608, 5120): dict.fromkeys(KWIN_RAMP, LAUNCH) | {288: TABLES},
    (5120, 2304): dict.fromkeys(KWIN_RAMP, LAUNCH) | {288: TABLES},
    (1536, 5120): {120: LAUNCH, 150: MAIN, 180: MAIN, 210: MAIN, 240: MAIN}
    | {288: TABLES},
    (25600, 6144): {120: LAUNCH, 150: LAUNCH, 180: LAUNCH, 210: MAIN, 240: MAIN}
    | {288: MAIN},
    (5120, 15360): dict.fromkeys(KWIN_RAMP, LAUNCH) | {288: TABLES},
}


@pytest.fixture(autouse=True)
def unset(monkeypatch):
    """The table as it runs with TOKENSPEED_DSV41_MXFP8_DEP8 unset, whatever
    this process's environment holds (the switch tests set their value)."""
    monkeypatch.setattr(dep8_regions, "FORCED", None)


def test_table_key_and_switch():
    assert TABLE.switch == dep8_regions.SWITCH == "TOKENSPEED_DSV41_MXFP8_DEP8"
    assert TABLE.forced_impl == TABLES
    assert TABLE.implementations == tuple(sorted((LAUNCH, TABLES)))
    assert {row.shape for row in TABLE.rows} == set(MAIN_SPANS)
    for row in TABLE.rows:
        assert row.platform == "gfx950" and row.model == "*" and row.layout == "*"
        assert row.heads == Span() and row.context == Span()


@pytest.mark.parametrize("row", TABLE.rows, ids=lambda r: f"{r.shape}-{r.rows}")
def test_every_row_edge_inside_and_one_past_outside(row):
    n, k = row.shape
    assert row.evidence.strip()
    assert dep8_regions.resolve(n, k, row.rows.lo) == row.impl
    assert dep8_regions.resolve(n, k, row.rows.hi) == row.impl
    assert dep8_regions.resolve(n, k, row.rows.lo - 1) != row.impl
    assert dep8_regions.resolve(n, k, row.rows.hi + 1) != row.impl
    # Another platform, another shape: main's.
    other = dep8_regions.key(n, k, row.rows.lo)
    assert TABLE.lookup(type(other)(**{**other.__dict__, "platform": "gfx942"})) == MAIN
    assert dep8_regions.resolve(n, k + 32, row.rows.lo) == MAIN


def test_boundary_probes_agree_with_lookup_and_leave_every_row():
    probes = list(TABLE.boundary_probes())
    assert len(probes) == len({key for key, _ in probes})
    for key, impl in probes:
        assert TABLE.lookup(key) == impl
    for row in TABLE.rows:
        verdicts = {
            key.rows: impl
            for key, impl in probes
            if key.shape == row.shape and key.platform == "gfx950"
        }
        assert verdicts[row.rows.lo] == verdicts[row.rows.hi] == row.impl
        assert verdicts[row.rows.lo - 1] != row.impl
        assert verdicts[row.rows.hi + 1] != row.impl


@pytest.mark.parametrize("shape", sorted(MAIN_SPANS))
def test_outside_spans_are_the_rows_left_to_main(shape):
    base = dep8_regions.key(*shape, 1)
    assert TABLE.outside_spans(base, "rows", Span(1, 32768)) == MAIN_SPANS[shape]
    # Past the largest prompt-carrying step: main's.
    assert dep8_regions.resolve(*shape, 32769) == MAIN


@pytest.mark.parametrize("shape", sorted(E3_EDGES))
def test_e3_edge_rows_run_what_was_measured_faster(shape):
    """At r3-gputests E3's edge rows the table runs the port where it was
    faster beyond the repetitions' spread and main's where it was not."""
    assert {
        rows: dep8_regions.resolve(*shape, rows) for rows in E3_EDGES[shape]
    } == E3_EDGES[shape]


@pytest.mark.parametrize("shape", sorted(KWIN_EDGES))
def test_kwin_ramp_rows_run_what_was_measured_faster(shape):
    """At r2-kwin's ramp rows the table runs the forced tables' launch where
    they were faster beyond the repetitions' spread and main's where not."""
    assert {
        rows: dep8_regions.resolve(*shape, rows) for rows in KWIN_EDGES[shape]
    } == KWIN_EDGES[shape]


@pytest.mark.parametrize(
    "row",
    [row for row in TABLE.rows if row.rows.hi <= 256],
    ids=lambda r: f"{r.shape}-{r.rows}",
)
def test_ramp_rows_are_launch_rows_the_tables_hold_no_entry_at(row):
    """Up to 256 rows no DEP8 entry applies (decode buckets from 512 rows,
    large-tile ranges from 257), so what "1" runs there is main's tile with
    the launch options: the ramp rows are LAUNCH rows, not TABLES."""
    assert row.impl == LAUNCH
    decode = dep8_regions.DEP8_DECODE_CONFIGS.get(row.shape, {})
    native = dep8_regions.DEP8_NATIVE_CONFIGS.get(row.shape, ())
    assert all(bucket > 256 for bucket in decode)
    assert all(lo > 256 for lo, _, _ in native)


@pytest.mark.parametrize("shape", sorted(MAIN_SPANS))
def test_served_rows_are_inside(shape):
    for rows in SERVED_ROWS:
        assert dep8_regions.resolve(*shape, rows) != MAIN, (shape, rows)


@pytest.mark.parametrize(
    "row",
    [row for row in TABLE.rows if row.impl == TABLES],
    ids=lambda r: f"{r.shape}-{r.rows}",
)
def test_tables_rows_hold_an_entry_at_every_row(row):
    """A TABLES row runs a DEP8 entry at each of its rows: a decode bucket of
    dep8_regions.DEP8_DECODE_CONFIGS or a large-tile range. (A LAUNCH row runs
    main's tile; the entries it covers, context_wkv's 641-768, run under "1"
    only.)"""
    buckets = (16, 32, 64, 128, 256, 512, 768, 1024)
    decode = dep8_regions.DEP8_DECODE_CONFIGS.get(row.shape, {})
    native = dep8_regions.DEP8_NATIVE_CONFIGS.get(row.shape, ())
    for m in range(row.rows.lo, min(row.rows.hi, 1024) + 1):
        bucket = next(b for b in buckets if m <= b)
        entry = bucket in decode or any(lo <= m <= hi for lo, hi, _ in native)
        assert entry, (row.shape, m)


@pytest.mark.parametrize(
    "environ,forced",
    [({}, None), ({dep8_regions.SWITCH: ""}, None), ({dep8_regions.SWITCH: "1"}, True)]
    + [({dep8_regions.SWITCH: "0"}, False)],
)
def test_forcing_switch_values(monkeypatch, environ, forced):
    """Unset: the regions; "1": TABLES at every shape and row, LAUNCH rows
    included; "0": main everywhere."""
    assert TABLE.forced(environ) is forced
    monkeypatch.setattr(dep8_regions, "FORCED", TABLE.forced(environ))
    for shape in list(MAIN_SPANS) + [(1152, 5120)]:
        for rows in (1, 256, 300, 426, 600, 900, 32768, 40000):
            impl = dep8_regions.resolve(*shape, rows)
            if forced is None:
                assert impl == TABLE.lookup(dep8_regions.key(*shape, rows))
            else:
                assert impl == (TABLES if forced else MAIN)


@pytest.mark.parametrize("value", ["2", "on", "auto", " 1"])
def test_forcing_switch_refuses_other_values(value):
    with pytest.raises(ValueError, match=dep8_regions.SWITCH):
        read_force_switch(dep8_regions.SWITCH, {dep8_regions.SWITCH: value})


def test_resolve_reads_the_switch_once(monkeypatch):
    monkeypatch.setattr(dep8_regions, "FORCED", True)
    assert dep8_regions.resolve(1152, 5120, 600) == TABLES
    assert dep8_regions.uses_tables(5120, 8192, 300)
    monkeypatch.setattr(dep8_regions, "FORCED", False)
    assert dep8_regions.resolve(5120, 8192, 600) == MAIN
    assert not dep8_regions.uses_launch_options(5120, 8192, 600)
    monkeypatch.setattr(dep8_regions, "FORCED", None)
    assert dep8_regions.uses_tables(5120, 8192, 600)
    assert dep8_regions.uses_launch_options(5120, 8192, 1100)
    assert not dep8_regions.uses_tables(5120, 8192, 1100)


def test_cli_lists_the_rows_and_probes(capsys):
    name = "tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.dep8_regions"
    assert _main([f"{name}:DEP8_MXFP8_REGIONS"]) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == len(TABLE.rows)
    assert all(row["evidence"] for row in rows)
    assert _main([f"{name}:DEP8_MXFP8_REGIONS", "--probes"]) == 0
    probes = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(probes) == len(list(TABLE.boundary_probes()))
    assert {p["impl"] for p in probes} == {MAIN, TABLES, LAUNCH}
