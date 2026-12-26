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

"""The gfx950 DeepSeek V4.1 indexer's region tables (``indexer_route``): every
row's edges inside and one past each edge outside (``boundary_probes``), each
row's evidence, the forcing switches' three values, the keys a server's index
calls get (``server_scope``) and the routes the kernel call site takes from
them. Pure Python and CPU tensors: no device is opened."""

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(
    est_time=10,
    suite="runtime-1gpu",
    disabled_on_runners=["h100-*"],
    disabled_on_runners_reason="the gfx950 indexer's tables need the AMD kernel package",
)

ir = pytest.importorskip(
    "tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer_route",
    reason="AMD kernel package is optional",
)
from tokenspeed_kernel.regions import MAIN, RegionKey, read_force_switch  # noqa: E402

# A DEP8 server's part of the keys (v41_index_route_defaults + the backend's
# heads) and its layer kinds' ratios (the served V4.1 Flash checkpoint:
# ratio-2 dense layers, the ratio-1 candidate source and its consumers).
DEP8 = RegionKey(
    platform="gfx950",
    model="deepseek_v41",
    layout="kvp1",
    heads=64,
    context=1048576,
)
RATIOS = ((ir.DENSE, 2), (ir.SOURCE, 1), (ir.CONSUMER, 1))
# r2-kref's prefill indexer shapes: 8,192-row chunks after these cached tokens
# (P1's four, P3's one).
SERVED_PREFIXES = (24832, 67328, 133376, 238080, 597760)
# The prefill table's port region by layer kind: (rows, cached tokens before
# the window) spans, inclusive (r2-kref and r3-gputests E1; r2-scr's N4b
# screen the rows after 65,536-800,000 cached tokens).
PREFILL_PORT = {
    ir.DENSE: (
        ((1024, 8192), (0, 238080)),
        ((8192, 8192), (0, 800000)),
        ((1024, 8191), (238081, 800000)),
        ((128, 1023), (262144, 800000)),
        ((512, 1023), (65536, 262143)),
    ),
    ir.SOURCE: (
        ((4096, 8192), (0, 238080)),
        ((1024, 4095), (8192, 238080)),
        ((8192, 8192), (0, 800000)),
        ((1024, 8191), (238081, 800000)),
        ((128, 1023), (65536, 800000)),
    ),
}
# r3-gputests E1's windows (rows, cached tokens before them) where the port was
# faster beyond its repetitions' spread, by layer kind; at 1,024 and 2,048
# source rows after 0 cached it was unresolved (main's).
E1_FASTER = {
    ir.DENSE: tuple(
        (rows, prefix)
        for rows in (1024, 2048, 4096)
        for prefix in (0, 8192, 24832, 67328, 238080)
    )
    + ((8192, 0), (8192, 8192), (8192, 800000)),
    ir.SOURCE: tuple(
        (rows, prefix)
        for rows in (1024, 2048)
        for prefix in (8192, 24832, 67328, 238080)
    )
    + tuple((4096, prefix) for prefix in (0, 8192, 24832, 67328, 238080))
    + ((8192, 0), (8192, 8192), (8192, 800000)),
}
E1_UNRESOLVED = {ir.DENSE: (), ir.SOURCE: ((1024, 0), (2048, 0))}
# r2-scr's N4b windows (rows, cached tokens before them) where the port was
# faster beyond its repetitions' spread and its rows hold them, by layer kind.
N4B_FASTER = {
    ir.DENSE: tuple(
        (rows, prefix)
        for rows in (1024, 2048, 4096, 6144)
        for prefix in (262144, 400000, 597760, 800000)
    )
    + tuple(
        (rows, prefix)
        for rows in (128, 256, 512)
        for prefix in (262144, 524288, 800000)
    )
    + ((512, 65536),),
    ir.SOURCE: tuple(
        (rows, prefix)
        for rows in (1024, 2048, 4096, 6144)
        for prefix in (262144, 400000, 597760, 800000)
    )
    + tuple(
        (rows, prefix)
        for rows in (128, 256, 512)
        for prefix in (65536, 262144, 524288, 800000)
    ),
}


def _in_prefill_port(kind, rows, context):
    return any(
        lo <= rows <= hi and clo <= context <= chi
        for (lo, hi), (clo, chi) in PREFILL_PORT.get(kind, ())
    )


def _keys(kind, rows, prefix):
    """A window's table width in compressed keys, as the backend trims it:
    its history over the kind's ratio, rounded up to a 64-key page."""
    ratio = dict(RATIOS)[kind]
    return -(-((prefix + rows) // ratio) // 64) * 64


def _route(table, kind, topk=512):
    from tokenspeed_kernel.ops.attention.dsv41._gluon import indexer as gi

    rows = table.shape[0]
    cand = torch.zeros((rows, 2048), dtype=torch.int32) if kind == ir.CONSUMER else None
    return gi._two_level_route(
        table,
        torch.empty((2, 64, 68), dtype=torch.uint8),
        cand,
        topk,
        None,
        gi.launch_gfx950_logits,
        2048 if kind == ir.SOURCE else 0,
    )


def _window(kind, rows, prefix):
    pages = _keys(kind, rows, prefix) // 64
    return torch.zeros((1, pages), dtype=torch.int32).expand(rows, -1)


@pytest.fixture
def unforced(monkeypatch):
    """The switches unset, whatever the process environment holds."""
    monkeypatch.setattr(ir, "PREFILL_FORCED", None)
    monkeypatch.setattr(ir, "DECODE_FORCED", None)
    return monkeypatch


# ----------------------------------------------------------- prefill windows


def test_prefill_table_rows_and_evidence():
    table = ir.PREFILL_INDEX_REGIONS
    assert table.switch == "TOKENSPEED_DSV41_PREFILL_INDEX" == ir.PREFILL_INDEX_ENV
    assert table.forced_impl == ir.PORT
    records = table.records()
    assert [(r["layout"], r["impl"], r["rows"], r["context"]) for r in records] == [
        ("kvp1/dense", ir.PORT, "1024-8192", "0-238080"),
        ("kvp1/dense", ir.PORT, "8192-8192", "0-800000"),
        ("kvp1/source", ir.PORT, "4096-8192", "0-238080"),
        ("kvp1/source", ir.PORT, "1024-4095", "8192-238080"),
        ("kvp1/source", ir.PORT, "8192-8192", "0-800000"),
        ("kvp1/dense", ir.PORT, "1024-8191", "238081-800000"),
        ("kvp1/dense", ir.PORT, "128-1023", "262144-800000"),
        ("kvp1/dense", ir.PORT, "512-1023", "65536-262143"),
        ("kvp1/source", ir.PORT, "1024-8191", "238081-800000"),
        ("kvp1/source", ir.PORT, "128-1023", "65536-800000"),
        ("kvp1/consumer", MAIN, "0-", "0-"),
    ]
    for r in records:
        assert r["platform"] == "gfx950" and r["model"] == "deepseek_v41"
        assert r["heads"] == "64-64"
        # each port row cites the edge timings behind it (E1, or r2-scr's
        # N4b screen), the main row r2-kref
        assert r["evidence"].startswith(
            ("r3-gputests E1", "r2-scr N4b") if r["impl"] == ir.PORT else "r2-kref"
        )


def test_prefill_table_boundary_probes():
    table = ir.PREFILL_INDEX_REGIONS
    probes = list(table.boundary_probes())
    assert all(table.lookup(k) == impl for k, impl in probes)
    verdict = {(k.platform, k.layout, k.heads, k.rows, k.context): v for k, v in probes}
    # every probe's verdict is the port region's
    for (platform, layout, heads, rows, context), v in verdict.items():
        kind = layout.partition("/")[2]
        inside = platform == "gfx950" and heads == 64
        inside = inside and _in_prefill_port(kind, rows, context)
        assert v == (ir.PORT if inside else MAIN), (layout, heads, rows, context)
    # each row's edges inside, one past each outside (where no other row
    # covers it: the 8,192-row rows continue the wider rows' contexts)
    edges = {
        ir.DENSE: (
            [(1024, 0), (8192, 0), (1024, 238080), (8192, 800000)]
            + [(1024, 238081), (8191, 800000), (128, 262144), (1023, 800000)]
            + [(512, 65536), (1023, 262143)],
            [(1023, 0), (8193, 0), (8193, 800000), (8192, 800001)]
            + [(1024, 800001), (127, 262144), (128, 262143), (511, 65536)]
            + [(512, 65535), (128, 800001)],
        ),
        ir.SOURCE: (
            [(4096, 0), (8192, 0), (4096, 238080), (1024, 8192), (4095, 8192)]
            + [(1024, 238080), (8192, 800000), (1024, 238081), (4096, 238081)]
            + [(8191, 800000), (128, 65536), (1023, 800000)],
            [(4095, 0), (8193, 0), (1023, 8192), (1024, 8191)]
            + [(8193, 800000), (8192, 800001), (1024, 800001), (127, 65536)]
            + [(128, 65535), (128, 800001)],
        ),
    }
    for kind, (inside, outside) in edges.items():
        layout = f"kvp1/{kind}"
        for rows, context in inside:
            key = replace(DEP8, layout=layout, rows=rows, context=context)
            assert table.lookup(key) == ir.PORT, key
        for rows, context in outside:
            key = replace(DEP8, layout=layout, rows=rows, context=context)
            assert table.lookup(key) == MAIN, key
        lo = edges[kind][0][0]
        assert verdict[("gfx950", layout, 63) + lo] == MAIN
        assert verdict[("gfx950", layout, 65) + lo] == MAIN
        assert verdict[("not-gfx950", layout, 64) + lo] == MAIN
        # between rows: N4b's 1,024-8,191-row rows continue the 8,192-row
        # row's contexts to 800,000, none past it
        key = replace(DEP8, layout=layout, rows=8191, context=238081)
        assert table.lookup(key) == ir.PORT
        assert table.lookup(replace(key, rows=8192)) == ir.PORT
        assert table.lookup(replace(key, context=800001)) == MAIN
    # source windows of 1,024-4,095 rows after fewer than 8,192 cached tokens
    # (unresolved at 1,024 and 2,048 rows after 0): main's
    key = replace(DEP8, layout="kvp1/source", rows=2048, context=0)
    assert table.lookup(key) == MAIN
    assert table.lookup(replace(key, context=8191)) == MAIN
    assert table.lookup(replace(key, layout="kvp1/dense")) == ir.PORT
    port = [k for k, v in probes if v == ir.PORT]
    assert {k.layout for k in port} == {"kvp1/dense", "kvp1/source"}
    # other models and layouts: main
    key = replace(DEP8, layout="kvp1/dense", rows=8192, context=133376)
    assert table.lookup(key) == ir.PORT
    assert table.lookup(replace(key, model="deepseek_v4")) == MAIN
    assert table.lookup(replace(key, layout="kvp2/dense")) == MAIN


def test_prefill_forcing_switch_three_values(monkeypatch):
    table = ir.PREFILL_INDEX_REGIONS
    inside = replace(DEP8, layout="kvp1/dense", rows=8192, context=133376)
    outside = replace(inside, rows=512, context=16384)
    consumer = replace(inside, layout="kvp1/consumer")
    for env, want in (({}, None), ({ir.PREFILL_INDEX_ENV: ""}, None)):
        assert table.forced(env) is want
    assert table.forced({ir.PREFILL_INDEX_ENV: "1"}) is True
    assert table.forced({ir.PREFILL_INDEX_ENV: "0"}) is False
    for bad in ("auto", "off", "on", "2"):
        with pytest.raises(ValueError):
            table.forced({ir.PREFILL_INDEX_ENV: bad})
    # unset: the table; 1: the port everywhere; 0: main everywhere
    assert [table.resolve(k, None) for k in (inside, outside, consumer)] == [
        ir.PORT,
        MAIN,
        MAIN,
    ]
    assert [table.resolve(k, True) for k in (inside, outside, consumer)] == [
        ir.PORT
    ] * 3
    assert [table.resolve(k, False) for k in (inside, outside, consumer)] == [MAIN] * 3
    # the module read the process's switch once, at import
    assert ir.PREFILL_FORCED is read_force_switch(ir.PREFILL_INDEX_ENV)


def test_prefill_keys_need_a_server_scope(unforced):
    assert ir.current_scope() is None
    assert ir.prefill_key(ir.DENSE, 8192, _keys(ir.DENSE, 8192, 133376)) is None
    assert not ir.prefill_port(ir.DENSE, 8192, _keys(ir.DENSE, 8192, 133376))
    with ir.server_scope(DEP8, RATIOS):
        key = ir.prefill_key(ir.DENSE, 8192, _keys(ir.DENSE, 8192, 133376))
        assert key == replace(DEP8, layout="kvp1/dense", rows=8192, context=133376)
        # the server's decode table width is the decode keys' context only
        key = ir.prefill_key(ir.SOURCE, 8192, _keys(ir.SOURCE, 8192, 24832))
        assert key == replace(DEP8, layout="kvp1/source", rows=8192, context=24832)
        with ir.server_scope(DEP8, ((ir.SOURCE, 1),)):
            # a kind without a ratio has no key
            assert ir.prefill_key(ir.DENSE, 8192, 66688) is None
        assert ir.prefill_key(ir.DENSE, 8192, 66688) is not None
    assert ir.current_scope() is None
    unforced.setattr(ir, "PREFILL_FORCED", True)
    assert ir.prefill_port(ir.DENSE, 64, 1024)
    unforced.setattr(ir, "PREFILL_FORCED", False)
    assert not ir.prefill_port(ir.DENSE, 8192, _keys(ir.DENSE, 8192, 133376))


@pytest.mark.parametrize("prefix", SERVED_PREFIXES)
@pytest.mark.parametrize("kind", [ir.DENSE, ir.SOURCE])
def test_served_prefill_windows_take_the_port_with_nothing_set(unforced, kind, prefix):
    """At r2-kref's served windows a DEP8 server's dense and source windows run
    the port with the switch unset (what pidx-a2 served with
    TOKENSPEED_DSV41_PREFILL_ROUTE=auto): two-level where the corners take
    it, else prefill32 on the one-level path."""
    from tokenspeed_kernel.ops.attention.dsv41._gluon import indexer as gi

    window = _window(kind, 8192, prefix)
    keys = window.shape[1] * 64
    two_level = ir.prefill_two_level(kind, 8192, keys)
    assert not _route(window, kind)
    assert not gi._prefill_window_port(window, None, 2048 if kind == ir.SOURCE else 0)
    with ir.server_scope(DEP8, RATIOS):
        assert ir.prefill_port(kind, 8192, keys)
        assert _route(window, kind) == two_level
        assert gi._prefill_window_port(window, None, 2048 if kind == ir.SOURCE else 0)
        if not two_level:
            assert ir.prefill_scorer32(8192, keys)
        unforced.setattr(ir, "PREFILL_FORCED", False)
        assert not _route(window, kind)
        assert not ir.prefill_port(kind, 8192, keys)


@pytest.mark.parametrize(
    "kind,rows,prefix",
    [
        (kind, rows, prefix)
        for kind in (ir.DENSE, ir.SOURCE)
        for rows, prefix in E1_FASTER[kind]
    ],
)
def test_e1_prefill_windows_take_the_port_with_nothing_set(
    unforced, kind, rows, prefix
):
    """r3-gputests E1's windows where the port was faster run it with the
    switch unset (the corners then choose its path), main's with =0."""
    window = _window(kind, rows, prefix)
    keys = window.shape[1] * 64
    assert not _route(window, kind)
    with ir.server_scope(DEP8, RATIOS):
        key = ir.prefill_key(kind, rows, keys)
        assert (key.rows, key.context) == (rows, prefix)
        assert ir.prefill_port(kind, rows, keys)
        assert _route(window, kind) == ir.prefill_two_level(kind, rows, keys)
        unforced.setattr(ir, "PREFILL_FORCED", False)
        assert not ir.prefill_port(kind, rows, keys)
        assert not _route(window, kind)


@pytest.mark.parametrize(
    "kind,rows,prefix",
    [
        (kind, rows, prefix)
        for kind in (ir.DENSE, ir.SOURCE)
        for rows, prefix in N4B_FASTER[kind]
    ],
)
def test_n4b_prefill_windows_take_the_port_with_nothing_set(
    unforced, kind, rows, prefix
):
    """r2-scr's N4b windows where the port was faster run it with the switch
    unset (the corners then choose its path), main's with =0."""
    window = _window(kind, rows, prefix)
    keys = window.shape[1] * 64
    with ir.server_scope(DEP8, RATIOS):
        key = ir.prefill_key(kind, rows, keys)
        assert (key.rows, key.context) == (rows, prefix)
        assert ir.prefill_port(kind, rows, keys)
        assert _route(window, kind) == ir.prefill_two_level(kind, rows, keys)
        unforced.setattr(ir, "PREFILL_FORCED", False)
        assert not ir.prefill_port(kind, rows, keys)
        assert not _route(window, kind)


@pytest.mark.parametrize(
    "kind,rows,prefix",
    [
        (kind, rows, prefix)
        for kind in (ir.DENSE, ir.SOURCE)
        for rows, prefix in [
            (512, 0),
            (1023, 16384),
            (4096, 800128),
            (8192, 800128),
            (8064, 800128),
        ]
        + list(E1_UNRESOLVED[kind])
        + ([(2048, 4096), (4032, 0)] if kind == ir.SOURCE else [])
    ],
)
def test_prefill_windows_outside_the_region_keep_main(unforced, kind, rows, prefix):
    """Windows the table does not cover take main's path with nothing set,
    and the port's corners under TOKENSPEED_DSV41_PREFILL_INDEX=1."""
    window = _window(kind, rows, prefix)
    keys = window.shape[1] * 64
    with ir.server_scope(DEP8, RATIOS):
        assert not ir.prefill_port(kind, rows, keys)
        assert not _route(window, kind)
        unforced.setattr(ir, "PREFILL_FORCED", True)
        assert ir.prefill_port(kind, rows, keys)
        assert _route(window, kind) == ir.prefill_two_level(kind, rows, keys)


def test_prefill_consumers_keep_main_even_forced(unforced):
    with ir.server_scope(DEP8, RATIOS):
        for forced in (None, True, False):
            unforced.setattr(ir, "PREFILL_FORCED", forced)
            for prefix in SERVED_PREFIXES:
                assert not _route(_window(ir.CONSUMER, 8192, prefix), ir.CONSUMER)


# ----------------------------------------------------------- decode calls

# The served decode tables at --max-model-len 1,048,558 with DSpark's 18-token
# pad and the overlap schedule's horizon (v41_table_widths(1,048,576, 12)):
# 8,193 ratio-2 and 16,385 ratio-1 pages.
SERVED_PAGES = {ir.DENSE: 8193, ir.SOURCE: 16385, ir.CONSUMER: 16385}
# r2-kref's decode indexer shapes: graphs of 46 / 74 / 86 requests at p10 /
# p50 / p90 (276 / 444 / 516 live rows) replay 426 / 492 / 570 rows.
SERVED_ROWS = (276, 426, 444, 492, 516, 570)
# r3-gputests E2's calls where every kind was faster: graphs of 100 / 110 /
# 127 requests.
E2_FASTER_ROWS = (600, 660, 762)


def _decode_route(kind, rows, pages):
    return _route(torch.zeros((rows, pages), dtype=torch.int32), kind)


def test_decode_table_rows_and_evidence():
    table = ir.DECODE_INDEX_REGIONS
    assert table.switch == "TOKENSPEED_DSV41_DECODE_INDEX" == ir.DECODE_INDEX_ENV
    assert table.forced_impl == ir.PORT
    (record,) = table.records()
    assert (record["platform"], record["model"], record["layout"]) == (
        "gfx950",
        "deepseek_v41",
        "kvp1",
    )
    assert (record["heads"], record["rows"], record["context"]) == (
        "64-64",
        "276-762",
        "1048576-1048576",
    )
    assert record["impl"] == ir.PORT and record["evidence"].startswith("r2-kref")
    assert "r3-gputests E2" in record["evidence"]


def test_decode_table_boundary_probes():
    table = ir.DECODE_INDEX_REGIONS
    probes = list(table.boundary_probes())
    assert all(table.lookup(k) == impl for k, impl in probes)
    verdict = {(k.platform, k.heads, k.rows, k.context): v for k, v in probes}
    for rows in (276, 762):
        assert verdict[("gfx950", 64, rows, 1048576)] == ir.PORT
    for key in (
        ("gfx950", 64, 275, 1048576),
        ("gfx950", 64, 763, 1048576),
        ("gfx950", 64, 276, 1048575),
        ("gfx950", 64, 276, 1048577),
        ("gfx950", 63, 276, 1048576),
        ("gfx950", 65, 276, 1048576),
        ("not-gfx950", 64, 276, 1048576),
    ):
        assert verdict[key] == MAIN, key
    assert [k for k, v in probes if v == ir.PORT] == [
        replace(DEP8, rows=276),
        replace(DEP8, rows=762),
    ]


def test_decode_forcing_switch_three_values():
    table = ir.DECODE_INDEX_REGIONS
    inside = replace(DEP8, rows=492)
    outside = replace(DEP8, rows=768)
    other = replace(DEP8, rows=492, context=65600)
    assert table.forced({}) is None and table.forced({ir.DECODE_INDEX_ENV: ""}) is None
    assert table.forced({ir.DECODE_INDEX_ENV: "1"}) is True
    assert table.forced({ir.DECODE_INDEX_ENV: "0"}) is False
    for bad in ("auto", "off", "on", "2"):
        with pytest.raises(ValueError):
            table.forced({ir.DECODE_INDEX_ENV: bad})
    keys = (inside, outside, other)
    assert [table.resolve(k, None) for k in keys] == [ir.PORT, MAIN, MAIN]
    assert [table.resolve(k, True) for k in keys] == [ir.PORT] * 3
    assert [table.resolve(k, False) for k in keys] == [MAIN] * 3
    assert ir.DECODE_FORCED is read_force_switch(ir.DECODE_INDEX_ENV)


def test_decode_keys(unforced):
    assert ir.decode_key(ir.CONSUMER, 492, 16385 * 64) is None
    with ir.server_scope(DEP8, RATIOS):
        # the served tables (with the horizon's extra page) key the server's
        # decode width; a narrower table (a window packed into per-row
        # tables) its own
        for kind, pages in SERVED_PAGES.items():
            key = ir.decode_key(kind, 492, pages * 64)
            assert key == replace(DEP8, rows=492)
        key = ir.decode_key(ir.DENSE, 492, 1024 * 64)
        assert key == replace(DEP8, rows=492, context=131072)
    with ir.server_scope(replace(DEP8, context=1048640), RATIOS):
        # a --max-model-len one token past the timed tables
        assert ir.decode_key(ir.SOURCE, 492, 16385 * 64).context == 1048640
        assert not ir.decode_port(ir.SOURCE, 492, 16385 * 64)


@pytest.mark.parametrize("rows", SERVED_ROWS + E2_FASTER_ROWS)
def test_served_decode_calls_take_the_port_with_nothing_set(unforced, rows):
    """At r2-kref's served decode rows and r3-gputests E2's faster ones a DEP8
    server's calls run the port with the switch unset (what the screens
    served with TOKENSPEED_DSV41_INDEX_ROUTE=auto): the consumers and the
    source take the two-level path, the dense calls from 444 rows (below,
    main's path through the kind floor)."""
    from tokenspeed_kernel.ops.attention.dsv41._gluon import indexer as gi

    for kind, pages in SERVED_PAGES.items():
        assert not _decode_route(kind, rows, pages)
    with ir.server_scope(DEP8, RATIOS):
        for kind, pages in SERVED_PAGES.items():
            keys = pages * 64
            assert ir.decode_port(kind, rows, keys)
            want = ir.decode_two_level(
                kind, rows, keys, gi.tiled_index_logit_rows(keys)
            )
            assert _decode_route(kind, rows, pages) == want, kind
            assert want == (kind != ir.DENSE or rows >= ir.DENSE_MIN_ROWS)
        unforced.setattr(ir, "DECODE_FORCED", False)
        for kind, pages in SERVED_PAGES.items():
            assert not _decode_route(kind, rows, pages)


@pytest.mark.parametrize("rows", [6, 96, 144, 192, 270, 275, 763, 768, 960])
def test_decode_calls_outside_the_region_keep_main(unforced, rows):
    """Graphs below 46 or above 127 requests (275 / 763 rows: one past the
    table's edges; 144 and 192 rows, where r3-gputests E2 timed the port's
    source call 1.56x and 2.11x slower) take main's path with nothing set;
    the port's kind floors under TOKENSPEED_DSV41_DECODE_INDEX=1."""
    from tokenspeed_kernel.ops.attention.dsv41._gluon import indexer as gi

    with ir.server_scope(DEP8, RATIOS):
        for kind, pages in SERVED_PAGES.items():
            keys = pages * 64
            assert not ir.decode_port(kind, rows, keys)
            assert not _decode_route(kind, rows, pages)
        unforced.setattr(ir, "DECODE_FORCED", True)
        for kind, pages in SERVED_PAGES.items():
            keys = pages * 64
            assert _decode_route(kind, rows, pages) == ir.decode_two_level(
                kind, rows, keys, gi.tiled_index_logit_rows(keys)
            )


if __name__ == "__main__":
    # The off-region check's listing, ``python3 test_dsv41_index_regions.py
    # MODULE:TABLE [--probes]``: tokenspeed_kernel.regions' command line, run
    # from here so the table's module and the listing share one regions
    # module (``python3 regions.py`` would compare against its own copy).
    from tokenspeed_kernel.regions import _main

    raise SystemExit(_main(sys.argv[1:]))
