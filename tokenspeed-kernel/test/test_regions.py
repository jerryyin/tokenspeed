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

"""Region tables: lookup, the forcing switch, overlap checks and the
off-region probes. Pure Python (no device): the tables the dispatch sites
read are tested the same way."""

import json

import pytest
from tokenspeed_kernel.platform import ArchVersion
from tokenspeed_kernel.regions import (
    ANY,
    MAIN,
    RegionKey,
    RegionRow,
    RegionTable,
    Span,
    _main,
    platform_tag,
    read_force_switch,
)

SWITCH = "TOKENSPEED_TEST_REGION"
# A kernel table in the shape of the DEP8 MXFP8 tables: one (N, K) with two
# measured row buckets and one implementation.
WQ_B = (32768, 1280)
GEMM = RegionTable(
    name="test-gemm",
    switch=SWITCH,
    rows=(
        RegionRow(
            "dep8_tile",
            "gfx950",
            "deepseek_v41",
            "attn_dp",
            heads=Span(64, 64),
            rows=Span(385, 512),
            shape=WQ_B,
            evidence="r2-kref MXFP8 dense GEMM 426 / 492 rows",
        ),
        RegionRow(
            "dep8_tile",
            "gfx950",
            "deepseek_v41",
            "attn_dp",
            heads=Span(64, 64),
            rows=Span(513, 768),
            shape=WQ_B,
            evidence="r2-kref MXFP8 dense GEMM 570 rows",
        ),
    ),
)


def key(**kw):
    base = dict(
        platform="gfx950",
        model="deepseek_v41",
        layout="attn_dp",
        heads=64,
        rows=492,
        context=0,
        shape=WQ_B,
    )
    base.update(kw)
    return RegionKey(**base)


def test_span_bounds():
    assert 5 in Span(5, 5) and 4 not in Span(5, 5) and 6 not in Span(5, 5)
    assert 10**9 in ANY and 0 in ANY
    assert Span(1, 3).intersects(Span(3, 9)) and not Span(1, 3).intersects(Span(4, 9))
    assert Span(4).intersects(Span(1, 4)) and str(Span(2)) == "2-"
    with pytest.raises(ValueError):
        Span(5, 4)
    with pytest.raises(ValueError):
        Span(-1, 4)


@pytest.mark.parametrize(
    "change, expected",
    [
        ({}, "dep8_tile"),
        ({"rows": 385}, "dep8_tile"),
        ({"rows": 768}, "dep8_tile"),
        ({"rows": 384}, MAIN),
        ({"rows": 769}, MAIN),
        ({"platform": "gfx1250"}, MAIN),
        ({"model": "glm5"}, MAIN),
        ({"layout": "attn_tp4"}, MAIN),
        ({"heads": 16}, MAIN),
        ({"shape": (8192, 1280)}, MAIN),
    ],
)
def test_lookup_each_axis(change, expected):
    assert GEMM.lookup(key(**change)) == expected


def test_forcing_switch_values():
    assert read_force_switch(SWITCH, {}) is None
    assert read_force_switch(SWITCH, {SWITCH: ""}) is None
    assert read_force_switch(SWITCH, {SWITCH: "1"}) is True
    assert read_force_switch(SWITCH, {SWITCH: "0"}) is False
    for bad in ("auto", "2", "on", " 1"):
        with pytest.raises(ValueError, match=SWITCH):
            read_force_switch(SWITCH, {SWITCH: bad})


@pytest.mark.parametrize(
    "value, inside, outside",
    [(None, "dep8_tile", MAIN), ("1", "dep8_tile", "dep8_tile"), ("0", MAIN, MAIN)],
)
def test_select_under_the_switch(value, inside, outside):
    environ = {} if value is None else {SWITCH: value}
    assert GEMM.select(key(rows=492), environ) == inside
    assert GEMM.select(key(rows=1024), environ) == outside
    assert GEMM.resolve(key(rows=1024), GEMM.forced(environ)) == outside


def test_select_reads_the_process_environment(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    assert GEMM.select(key(rows=200)) == MAIN
    monkeypatch.setenv(SWITCH, "1")
    assert GEMM.select(key(rows=200)) == "dep8_tile"


def test_overlapping_rows_need_one_implementation():
    a = RegionRow("x", "gfx950", "deepseek_v41", rows=Span(1, 512))
    b = RegionRow("y", "gfx950", "*", rows=Span(512, 768))
    with pytest.raises(ValueError, match="overlap"):
        RegionTable("t", SWITCH, (a, b), forced_impl="x")
    # The same implementation may overlap; disjoint rows may differ.
    RegionTable("t", SWITCH, (a, replace_impl(b, "x")))
    RegionTable("t", SWITCH, (a, RegionRow("y", "gfx950", "*", rows=Span(513))), "x")
    # Another platform or shape never overlaps.
    RegionTable("t", SWITCH, (a, RegionRow("y", "sm100", "*")), forced_impl="x")


def replace_impl(row, impl):
    return RegionRow(impl, row.platform, row.model, row.layout, row.heads, row.rows)


def test_forced_impl_rules():
    two = (
        RegionRow("x", "gfx950", "deepseek_v41", rows=Span(1, 8)),
        RegionRow("y", "gfx950", "deepseek_v41", rows=Span(9, 16)),
    )
    with pytest.raises(ValueError, match="forced_impl"):
        RegionTable("t", SWITCH, two)
    table = RegionTable("t", SWITCH, two, forced_impl="y")
    assert table.implementations == ("x", "y")
    assert table.resolve(key(rows=4, shape=()), True) == "x"
    assert table.resolve(key(rows=99, shape=()), True) == "y"
    with pytest.raises(ValueError):
        RegionTable("t", SWITCH, two, forced_impl=MAIN)
    with pytest.raises(ValueError):
        RegionTable("t", "", two, forced_impl="x")
    assert GEMM.forced_impl == "dep8_tile"


def test_a_main_row_carves_a_measured_loss_out_of_a_broad_row():
    # A prefill-window table: the scorer layers take the port from 8,192
    # rows, the candidate consumers keep main's path (an explicit main row).
    table = RegionTable(
        "t",
        SWITCH,
        (
            RegionRow("port", "gfx950", "deepseek_v41", "dense", rows=Span(8192, 8192)),
            RegionRow(MAIN, "gfx950", "deepseek_v41", "consumer"),
        ),
    )
    assert table.lookup(key(layout="dense", rows=8192, shape=())) == "port"
    assert table.lookup(key(layout="consumer", rows=8192, shape=())) == MAIN
    assert table.resolve(key(layout="consumer", rows=8192, shape=()), True) == "port"


def test_boundary_probes_agree_with_lookup_and_reach_outside():
    probes = list(GEMM.boundary_probes())
    assert all(GEMM.lookup(k) == impl for k, impl in probes)
    rows = {(k.platform, k.heads, k.rows): impl for k, impl in probes}
    assert rows[("gfx950", 64, 384)] == MAIN
    assert rows[("gfx950", 64, 385)] == "dep8_tile"
    assert rows[("gfx950", 64, 768)] == "dep8_tile"
    assert rows[("gfx950", 64, 769)] == MAIN
    assert rows[("gfx950", 63, 385)] == MAIN and rows[("gfx950", 65, 385)] == MAIN
    assert rows[("not-gfx950", 64, 385)] == MAIN
    assert len(probes) == len({k for k, _ in probes})


def test_outside_spans_are_the_complement_within():
    assert GEMM.outside_spans(key(), "rows", Span(1, 32768)) == [
        Span(1, 384),
        Span(769, 32768),
    ]
    assert GEMM.outside_spans(key(shape=(1, 1)), "rows", Span(1, 1024)) == [
        Span(1, 1024)
    ]
    assert GEMM.outside_spans(key(), "rows", Span(400, 700)) == []
    with pytest.raises(ValueError):
        GEMM.outside_spans(key(), "heads", Span(1, 8))
    with pytest.raises(ValueError):
        GEMM.outside_spans(key(), "rows", Span(1))


def test_records_and_cli_list_the_rows(capsys, monkeypatch):
    records = GEMM.records()
    assert records[0]["rows"] == "385-512" and records[1]["shape"] == WQ_B
    import sys

    monkeypatch.setitem(sys.modules, "region_table_fixture", sys.modules[__name__])
    assert _main(["region_table_fixture:GEMM"]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [line["rows"] for line in lines] == ["385-512", "513-768"]
    assert _main(["region_table_fixture:GEMM", "--probes"]) == 0
    probes = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert {p["impl"] for p in probes} == {MAIN, "dep8_tile"}
    with pytest.raises(SystemExit):
        _main(["region_table_fixture:SWITCH"])


_TABLE_MODULE = """
from tokenspeed_kernel.regions import RegionRow, RegionTable, Span

TABLE = RegionTable(
    name="cli-subprocess",
    switch="TOKENSPEED_TEST_REGION",
    rows=(
        RegionRow(
            "port",
            "gfx950",
            "deepseek_v41",
            "kvp1",
            heads=Span(64, 64),
            rows=Span(276, 570),
            evidence="a table defined outside tokenspeed_kernel.regions",
        ),
    ),
)
"""


def test_cli_lists_a_table_of_another_module_in_a_subprocess(tmp_path):
    """``python -m tokenspeed_kernel.regions MODULE:TABLE --probes`` in its own
    process: there the module runs as ``__main__``, so a table built in
    another module holds the class ``tokenspeed_kernel.regions`` defines, not
    ``__main__``'s copy, and the listing must still accept it."""
    import os
    import subprocess
    import sys

    import tokenspeed_kernel

    (tmp_path / "cli_region_table.py").write_text(_TABLE_MODULE)
    package_root = os.path.dirname(os.path.dirname(tokenspeed_kernel.__file__))
    env = dict(os.environ)
    env.pop("TOKENSPEED_TEST_REGION", None)
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(tmp_path), package_root, env.get("PYTHONPATH", "")) if p
    )
    command = [sys.executable, "-m", "tokenspeed_kernel.regions"]
    table = "cli_region_table:TABLE"
    probes = subprocess.run(
        [*command, table, "--probes"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert probes.returncode == 0, probes.stderr
    lines = [json.loads(line) for line in probes.stdout.splitlines()]
    assert len(lines) > 2
    assert {line["impl"] for line in lines} == {MAIN, "port"}
    inside = [line for line in lines if line["impl"] == "port"]
    assert {line["rows"] for line in inside} == {276, 570}
    assert {line["rows"] for line in lines if line["impl"] == MAIN} >= {275, 571}
    rows = subprocess.run(
        [*command, table],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert rows.returncode == 0, rows.stderr
    records = [json.loads(line) for line in rows.stdout.splitlines()]
    assert [r["rows"] for r in records] == ["276-570"]
    refused = subprocess.run(
        [*command, "cli_region_table:Span"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert refused.returncode == 2 and "is not a RegionTable" in refused.stderr


def test_platform_tag(mi350_platform, h100_platform, mi450_platform):
    assert platform_tag(mi350_platform) == "gfx950"
    assert platform_tag(h100_platform) == "sm90"
    assert mi450_platform.arch_version >= ArchVersion(9, 5)
    assert platform_tag(mi450_platform).startswith("gfx")
