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
DEP8 = RegionKey(platform="gfx950", model="deepseek_v41", layout="kvp1", heads=64)
RATIOS = ((ir.DENSE, 2), (ir.SOURCE, 1), (ir.CONSUMER, 1))
# r2-kref's prefill indexer shapes: 8,192-row chunks after these cached tokens
# (P1's four, P3's one).
SERVED_PREFIXES = (24832, 67328, 133376, 238080, 597760)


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
    monkeypatch.delenv(ir.PREFILL_TWO_LEVEL_ENV, raising=False)
    monkeypatch.delenv("TOKENSPEED_DSV41_PREFILL_SCORER", raising=False)
    return monkeypatch


# ----------------------------------------------------------- prefill windows


def test_prefill_table_rows_and_evidence():
    table = ir.PREFILL_INDEX_REGIONS
    assert table.switch == "TOKENSPEED_DSV41_PREFILL_INDEX" == ir.PREFILL_INDEX_ENV
    assert table.forced_impl == ir.PORT
    records = table.records()
    assert [(r["layout"], r["impl"], r["rows"], r["context"]) for r in records] == [
        ("kvp1/dense", ir.PORT, "8192-8192", "24832-597760"),
        ("kvp1/source", ir.PORT, "8192-8192", "24832-597760"),
        ("kvp1/consumer", MAIN, "0-", "0-"),
    ]
    for r in records:
        assert r["platform"] == "gfx950" and r["model"] == "deepseek_v41"
        assert r["heads"] == "64-64"
        assert r["evidence"].startswith("r2-kref")


def test_prefill_table_boundary_probes():
    table = ir.PREFILL_INDEX_REGIONS
    probes = list(table.boundary_probes())
    assert all(table.lookup(k) == impl for k, impl in probes)
    verdict = {(k.platform, k.layout, k.heads, k.rows, k.context): v for k, v in probes}
    for kind in (ir.DENSE, ir.SOURCE):
        layout = f"kvp1/{kind}"
        # both edges inside
        for context in (24832, 597760):
            assert verdict[("gfx950", layout, 64, 8192, context)] == ir.PORT
        # one past each edge outside
        assert verdict[("gfx950", layout, 64, 8191, 24832)] == MAIN
        assert verdict[("gfx950", layout, 64, 8193, 24832)] == MAIN
        assert verdict[("gfx950", layout, 64, 8192, 24831)] == MAIN
        assert verdict[("gfx950", layout, 64, 8192, 597761)] == MAIN
        assert verdict[("gfx950", layout, 63, 8192, 24832)] == MAIN
        assert verdict[("gfx950", layout, 65, 8192, 24832)] == MAIN
        assert verdict[("not-gfx950", layout, 64, 8192, 24832)] == MAIN
    # every probe off the two port rows is main's
    port = [k for k, v in probes if v == ir.PORT]
    assert {k.layout for k in port} == {"kvp1/dense", "kvp1/source"}
    assert all(k.rows == 8192 and 24832 <= k.context <= 597760 for k in port)
    # other models and layouts: main
    key = replace(DEP8, layout="kvp1/dense", rows=8192, context=133376)
    assert table.lookup(key) == ir.PORT
    assert table.lookup(replace(key, model="deepseek_v4")) == MAIN
    assert table.lookup(replace(key, layout="kvp2/dense")) == MAIN


def test_prefill_forcing_switch_three_values(monkeypatch):
    table = ir.PREFILL_INDEX_REGIONS
    inside = replace(DEP8, layout="kvp1/dense", rows=8192, context=133376)
    outside = replace(inside, rows=4096)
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
    "rows,prefix",
    [(8191, 133376), (4096, 133376), (1024, 0), (8192, 24704), (8192, 597888)],
)
@pytest.mark.parametrize("kind", [ir.DENSE, ir.SOURCE])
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


if __name__ == "__main__":
    # The off-region check's listing, ``python3 test_dsv41_index_regions.py
    # MODULE:TABLE [--probes]``: tokenspeed_kernel.regions' command line, run
    # from here so the table's module and the listing share one regions
    # module (``python3 regions.py`` would compare against its own copy).
    from tokenspeed_kernel.regions import _main

    raise SystemExit(_main(sys.argv[1:]))
