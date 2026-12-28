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
    """The tables as they run with TOKENSPEED_DSV41_MXFP8_DEP8,
    TOKENSPEED_DSV41_MXFP8_DECODE_EXT and TOKENSPEED_DSV41_MXFP8_NT_STORE unset,
    whatever this process's environment holds (the switch tests set their
    value)."""
    monkeypatch.setattr(dep8_regions, "FORCED", None)
    monkeypatch.setattr(dep8_regions, "DECODE_EXT_FORCED", None)
    monkeypatch.setattr(dep8_regions, "NT_STORE_FORCED", None)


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


# D2x and P2n (dsv41-mi355-dep8-catch-up-vllm r3-gemm): the decode kernel's
# buckets extended (on main's preshuffled weight above 512 rows; wo_b at
# 257-512) and the large tile's non-temporal output stores, each its own table
# and switch, with no rows until a single-GPU screen times them faster. P2n's
# rows (r3-scr7's band screen): each projection's runs of consecutive timed
# rows (16,384-32,768) it timed lower.
EXT_TABLE = dep8_regions.DEP8_MXFP8_DECODE_EXT_REGIONS
NT_TABLE = dep8_regions.DEP8_MXFP8_NT_STORE_REGIONS
NT_ROWS = {
    (1792, 5120): (Span(18432, 18432), Span(30720, 32400)),
    (32768, 1280): (Span(16384, 32768),),
    (5120, 8192): (Span(16384, 20480), Span(32767, 32768)),
    (4608, 5120): (
        Span(16384, 16384),
        Span(24576, 28672),
        Span(32400, 32400),
        Span(32768, 32768),
    ),
    (5120, 2304): (Span(18432, 18432), Span(24576, 24576), Span(32768, 32768)),
}
# the band screen's timed rows and the edges of the rows above
NT_PROBES = (1, 300, 600, 1025, 8192, 16383, 16384, 18432, 20480, 20481, 22528)
NT_PROBES += (24575, 24576, 26624, 28672, 28673, 30719, 30720, 32400, 32401)
NT_PROBES += (32766, 32767, 32768)
PRESHUFFLED_SHAPES = {(1792, 5120), (4096, 1280)}
# (N, K) -> the rows the extension's entries cover.
EXT_ROWS = {(1792, 5120): Span(513, 768), (4096, 1280): Span(513, 768)} | {
    (5120, 8192): Span(257, 512)
}


def test_new_tables_are_empty_with_their_own_switches():
    assert EXT_TABLE.rows == ()
    assert sorted((row.shape, row.rows.lo, row.rows.hi) for row in NT_TABLE.rows) == (
        sorted((shape, s.lo, s.hi) for shape, spans in NT_ROWS.items() for s in spans)
    )
    assert EXT_TABLE.switch == dep8_regions.DECODE_EXT_SWITCH
    assert dep8_regions.DECODE_EXT_SWITCH == "TOKENSPEED_DSV41_MXFP8_DECODE_EXT"
    assert NT_TABLE.switch == dep8_regions.NT_STORE_SWITCH
    assert dep8_regions.NT_STORE_SWITCH == "TOKENSPEED_DSV41_MXFP8_NT_STORE"
    assert EXT_TABLE.forced_impl == dep8_regions.DECODE_EXT
    assert NT_TABLE.forced_impl == dep8_regions.NT_STORE
    assert len({TABLE.switch, EXT_TABLE.switch, NT_TABLE.switch}) == 3
    assert len({TABLE.name, EXT_TABLE.name, NT_TABLE.name}) == 3


def _k_tiles(k, config):
    return -(-k // config[2]) // config[6]


def test_decode_ext_entries_are_compilable_configs_at_their_rows():
    """Preshuffled entries only for the shapes main already keeps a
    preshuffled copy of at DEP8 (wq_a_wkv, idx_wq_b: no new memory), above 512
    and at most 768 rows, each with a row-major bucket; wo_b's row-major 512
    bucket. Each config is one the decode kernel compiles (whole K tiles a
    split, enough tiles for the stages; on the preshuffled weight the split's
    scales and A's stages inside 160 KiB of LDS)."""
    pre = dep8_regions.DEP8_PRESHUFFLED_DECODE_CONFIGS
    ext = dep8_regions.DEP8_EXT_DECODE_CONFIGS
    assert set(pre) == PRESHUFFLED_SHAPES and set(ext) == set(EXT_ROWS)
    assert {s: set(b) for s, b in ext.items()} == {
        (1792, 5120): {768},
        (4096, 1280): {768},
        (5120, 8192): {512},
    }
    for shape, buckets in pre.items():
        assert set(buckets) == set(ext[shape]) == {768}
    for table in (pre, ext):
        for (n, k), buckets in table.items():
            for config in buckets.values():
                bm, bn, bk, wm, wn, stages, split, xcds = config
                assert len(config) == 8 and bk % 128 == 0 and xcds == 8
                assert -(-k // bk) % split == 0
                assert _k_tiles(k, config) >= stages - 1
    for (n, k), buckets in pre.items():
        for config in buckets.values():
            bm, bn, bk, wm, wn, stages, split, _ = config
            scale_slots = 1 << (_k_tiles(k, config) - 1).bit_length()
            lds = stages * bm * bk + scale_slots * (bm + bn) * (bk // 32)
            assert lds <= 160 * 1024, ((n, k), config, lds)
    # wo_b's 512 bucket is the DEP8 768 bucket's tile.
    assert ext[(5120, 8192)][512] == dep8_regions.DEP8_DECODE_CONFIGS[(5120, 8192)][768]


@pytest.mark.parametrize(
    "environ,forced",
    [({}, None), ({dep8_regions.DECODE_EXT_SWITCH: "1"}, True)]
    + [({dep8_regions.DECODE_EXT_SWITCH: "0"}, False)],
)
def test_decode_ext_switch_values(monkeypatch, environ, forced):
    """Unset: the regions (no rows: the served path everywhere); "1":
    DECODE_EXT wherever an entry covers the rows (wq_a_wkv's and idx_wq_b's
    513-768, wo_b's 257-512), the served path elsewhere; "0": the served
    path. The DEP8 tables do not move."""
    assert EXT_TABLE.forced(environ) is forced
    monkeypatch.setattr(dep8_regions, "DECODE_EXT_FORCED", forced)
    rows_probed = (1, 256, 257, 426, 512, 513, 558, 636, 768, 769, 1024, 32768)
    for shape in list(MAIN_SPANS) + [(1152, 5120)]:
        for rows in rows_probed:
            impl = dep8_regions.resolve_decode_ext(*shape, rows)
            on = forced is True and shape in EXT_ROWS and rows in EXT_ROWS[shape]
            assert impl == (dep8_regions.DECODE_EXT if on else MAIN), (shape, rows)
            assert dep8_regions.uses_decode_ext(*shape, rows) is on
            assert dep8_regions.resolve(*shape, rows) == TABLE.lookup(
                dep8_regions.key(*shape, rows)
            )


@pytest.mark.parametrize(
    "environ,forced",
    [({}, None), ({dep8_regions.NT_STORE_SWITCH: "1"}, True)]
    + [({dep8_regions.NT_STORE_SWITCH: "0"}, False)],
)
def test_nt_store_switch_values(monkeypatch, environ, forced):
    """Unset: the rows (five projections at their lower 16,384-32,768-row
    spans), cached stores everywhere else; "1": non-temporal stores at every
    shape and row; "0": cached stores. The DEP8 tables do not move."""
    assert NT_TABLE.forced(environ) is forced
    monkeypatch.setattr(dep8_regions, "NT_STORE_FORCED", forced)
    for shape in list(MAIN_SPANS) + [(1152, 5120)]:
        for rows in NT_PROBES:
            in_rows = forced is None and any(
                rows in span for span in NT_ROWS.get(shape, ())
            )
            on = forced is True or in_rows
            assert dep8_regions.uses_nt_store(*shape, rows) is on, (shape, rows)
            assert dep8_regions.resolve(*shape, rows) == TABLE.lookup(
                dep8_regions.key(*shape, rows)
            )


@pytest.mark.parametrize("switch", ["DECODE_EXT_SWITCH", "NT_STORE_SWITCH"])
@pytest.mark.parametrize("value", ["2", "on", " 1"])
def test_new_switches_refuse_other_values(switch, value):
    name = getattr(dep8_regions, switch)
    with pytest.raises(ValueError, match=name):
        read_force_switch(name, {name: value})


def test_new_tables_cli_lists_no_rows(capsys):
    name = "tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.dep8_regions"
    assert _main([f"{name}:DEP8_MXFP8_DECODE_EXT_REGIONS"]) == 0
    assert capsys.readouterr().out.strip() == ""
    assert _main([f"{name}:DEP8_MXFP8_NT_STORE_REGIONS"]) == 0
    listed = capsys.readouterr().out.strip().splitlines()
    assert len(listed) == sum(len(spans) for spans in NT_ROWS.values())
