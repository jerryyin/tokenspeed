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

"""FP8 attention's region table (FP8_ATTENTION_REGIONS) and its forcing
switch TOKENSPEED_DSV41_KV_E4M3, as the server reads them: the table's rows
and boundary probes, and the DeepSeek V4.1 attention config they choose. CPU
only (the platform is the conftest's or the test's stand-in)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from tokenspeed_kernel.ops.attention.dsv41.regions import (
    FP8_ATTENTION,
    FP8_ATTENTION_REGIONS,
    FP8_ATTENTION_SWITCH,
    MIXED_QUERY_ROPE,
    MIXED_QUERY_ROPE_REGIONS,
    MIXED_QUERY_ROPE_SWITCH,
    fp8_attention_key,
    mixed_query_rope_key,
)
from tokenspeed_kernel.platform import ArchVersion
from tokenspeed_kernel.regions import MAIN, RegionKey

from tokenspeed.runtime.layers.attention.configs import deepseek_v41 as config
from tokenspeed.runtime.layers.attention.configs.deepseek_v41 import DeepseekV41Config
from tokenspeed.runtime.layers.attention.registry import _create_attn_config

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# The DeepSeek V4.1 fixture checkpoint (64 heads) and its CPU server.
from test.runtime.test_deepseek_v41_config import (  # noqa: E402,F401
    config_dir,
    raw_config,
    runtime_config,
)

from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")

GFX950 = SimpleNamespace(is_cdna4=True, vendor="amd", arch_version=ArchVersion(9, 5))
H100 = SimpleNamespace(is_cdna4=False, vendor="nvidia", arch_version=ArchVersion(9, 0))


def _args(kvp_size=1):
    return SimpleNamespace(
        mapping=SimpleNamespace(attn=SimpleNamespace(kvp_size=kvp_size))
    )


def test_the_table_is_one_broad_row_with_its_evidence():
    assert FP8_ATTENTION_REGIONS.switch == FP8_ATTENTION_SWITCH
    assert FP8_ATTENTION_SWITCH == "TOKENSPEED_DSV41_KV_E4M3"
    assert FP8_ATTENTION_REGIONS.forced_impl == FP8_ATTENTION
    assert FP8_ATTENTION_REGIONS.records() == [
        {
            "impl": FP8_ATTENTION,
            "platform": "gfx950",
            "model": "deepseek_v41",
            "layout": "kvp1",
            "heads": "64-",
            "rows": "0-",
            "context": "0-",
            "shape": None,
            "evidence": FP8_ATTENTION_REGIONS.rows[0].evidence,
        }
    ]
    for row in FP8_ATTENTION_REGIONS.rows:
        # The shapes it was measured at: DEP8 C=1024 (r2-kref, att-b).
        assert "DEP8 C=1024" in row.evidence and "r2-kref" in row.evidence
        assert "att-b" in row.evidence


def test_boundary_probes_reach_inside_and_one_past_each_edge():
    probes = {key: impl for key, impl in FP8_ATTENTION_REGIONS.boundary_probes()}
    inside = fp8_attention_key("gfx950", 1, 64)
    assert probes[inside] == FP8_ATTENTION
    # One head below the row's lower edge, and another platform: main's.
    assert probes[fp8_attention_key("gfx950", 1, 63)] == MAIN
    assert probes[fp8_attention_key("not-gfx950", 1, 64)] == MAIN
    assert all(FP8_ATTENTION_REGIONS.lookup(k) == v for k, v in probes.items())
    # The row's other bounds (heads open above, any rows and context) and
    # the axes the probes do not move.
    for key, impl in (
        (fp8_attention_key("gfx950", 1, 128), FP8_ATTENTION),
        (fp8_attention_key("gfx950", 1, 1 << 20), FP8_ATTENTION),
        (
            RegionKey("gfx950", "deepseek_v41", "kvp1", 64, 1 << 20, 1 << 20),
            FP8_ATTENTION,
        ),
        (fp8_attention_key("gfx950", 2, 64), MAIN),
        (fp8_attention_key("gfx950", 1, 32), MAIN),
        (fp8_attention_key("sm90", 1, 64), MAIN),
        (fp8_attention_key("gfx1250", 1, 64), MAIN),
        (RegionKey("gfx950", "deepseek_v4", "kvp1", 64), MAIN),
    ):
        assert FP8_ATTENTION_REGIONS.lookup(key) == impl, key


def test_the_probe_listing_walks_the_table(capsys):
    """The listing the off-region check reads
    (``tokenspeed_kernel.regions._main MODULE:TABLE --probes``): the row's
    inside key, one head below it and another platform, as JSON lines."""
    import json

    from tokenspeed_kernel.regions import _main

    table = "tokenspeed_kernel.ops.attention.dsv41.regions:FP8_ATTENTION_REGIONS"
    assert _main([table, "--probes"]) == 0
    probes = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    common = {"model": "deepseek_v41", "layout": "kvp1", "rows": 0, "context": 0}
    assert probes == [
        {
            "platform": "gfx950",
            **common,
            "heads": 64,
            "shape": [],
            "impl": FP8_ATTENTION,
        },
        {"platform": "gfx950", **common, "heads": 63, "shape": [], "impl": MAIN},
        {"platform": "not-gfx950", **common, "heads": 64, "shape": [], "impl": MAIN},
    ]


@pytest.mark.parametrize(
    "value, inside, outside",
    [
        (None, FP8_ATTENTION, MAIN),
        ("", FP8_ATTENTION, MAIN),
        ("1", FP8_ATTENTION, FP8_ATTENTION),
        ("0", MAIN, MAIN),
    ],
)
def test_forcing_switch_values(value, inside, outside):
    environ = {} if value is None else {FP8_ATTENTION_SWITCH: value}
    assert (
        FP8_ATTENTION_REGIONS.select(fp8_attention_key("gfx950", 1, 64), environ)
        == inside
    )
    assert (
        FP8_ATTENTION_REGIONS.select(fp8_attention_key("gfx950", 1, 32), environ)
        == outside
    )


@pytest.mark.parametrize("value", ["auto", "2", "on", "true"])
def test_forcing_switch_refuses_other_values(value, monkeypatch):
    monkeypatch.setenv(FP8_ATTENTION_SWITCH, value)
    monkeypatch.setattr(config, "current_platform", lambda: GFX950)
    with pytest.raises(ValueError, match=FP8_ATTENTION_SWITCH):
        config.v41_e4m3_cache_format(_args(), 64)


@pytest.mark.parametrize(
    "platform, kvp_size, heads, value, expected",
    [
        # DEP8 (attention TP 1, 64 heads a rank, KV parallelism 1): FP8.
        (GFX950, 1, 64, None, "v41_e4m3"),
        (GFX950, 1, 64, "1", "v41_e4m3"),
        (GFX950, 1, 64, "0", None),
        # Attention TP 2 of 64 heads (32 a rank), KV parallelism 2, Hopper:
        # main's rows unless forced.
        (GFX950, 1, 32, None, None),
        (GFX950, 1, 32, "0", None),
        (GFX950, 1, 32, "1", "v41_e4m3"),
        (GFX950, 2, 64, None, None),
        (GFX950, 2, 64, "0", None),
        (GFX950, 2, 64, "1", ValueError("KV parallelism")),
        (H100, 1, 64, None, None),
        (H100, 1, 64, "0", None),
        (H100, 1, 64, "1", ValueError("needs gfx950")),
        # Wider heads (a larger checkpoint at attention TP 1) stay in the row.
        (GFX950, 1, 128, None, "v41_e4m3"),
    ],
)
def test_cache_format_by_region(
    monkeypatch, platform, kvp_size, heads, value, expected
):
    monkeypatch.setattr(config, "current_platform", lambda: platform)
    if value is None:
        monkeypatch.delenv(FP8_ATTENTION_SWITCH, raising=False)
    else:
        monkeypatch.setenv(FP8_ATTENTION_SWITCH, value)
    if isinstance(expected, Exception):
        with pytest.raises(ValueError, match=str(expected)):
            config.v41_e4m3_cache_format(_args(kvp_size), heads)
    else:
        assert config.v41_e4m3_cache_format(_args(kvp_size), heads) == expected


@pytest.mark.parametrize("value", [None, "1", "0"])
def test_dep8_server_config_serves_fp8_attention_by_default(
    runtime_config, monkeypatch, value
):
    """The fixture checkpoint (64 heads) on one gfx950 rank (the conftest's
    MI355X: attention TP 1, KV parallelism 1, DEP8's per-rank shape) with
    nothing set builds the E4M3 rows and the FP8 prefill workspace, what the
    att-b screen served with TOKENSPEED_DSV41_KV_E4M3=1 and
    TOKENSPEED_DSV41_PREFILL_FP8=1; "0" builds main's V4.1 rows and BF16
    prefill."""
    if value is None:
        monkeypatch.delenv(FP8_ATTENTION_SWITCH, raising=False)
    else:
        monkeypatch.setenv(FP8_ATTENTION_SWITCH, value)
    args, model = runtime_config
    if not config.current_platform().is_cdna4:
        pytest.skip("the served region is gfx950's")
    assert model.num_attention_heads == 64
    assert args.mapping.attn.head_tp_size == 1 and args.mapping.attn.kvp_size == 1
    spec = _create_attn_config(args, model, is_draft=False).component(DeepseekV41Config)
    fp8 = value != "0"
    assert spec.cache_format == ("v41_e4m3" if fp8 else "v41")
    assert spec.prefill_kv_fp8() is fp8
    rows = spec.row_layout()
    assert (rows.swa_row_bytes, rows.global_row_bytes) == (
        (512, 512) if fp8 else (528, 288)
    )


def test_prefill_fp8_follows_the_cache_rows(monkeypatch):
    """The FP8 prefill workspace exists exactly with the E4M3 rows (the one
    verdict) and where a kernel takes the rank's heads."""
    from tokenspeed_kernel.ops.attention import dsv41

    asked = []

    def supports(heads):
        asked.append(heads)
        return heads in (64, 128)

    monkeypatch.setattr(dsv41, "supports_e4m3_prefill_workspace", supports)
    spec = SimpleNamespace(num_attention_heads=64, attn_tp_size=1)
    for cache_format, heads, expected in (
        ("v41_e4m3", 64, True),
        ("v41_e4m3", 32, False),
        ("v41", 64, False),
        ("v4", 64, False),
    ):
        spec.cache_format = cache_format
        spec.num_attention_heads = heads
        assert DeepseekV41Config.prefill_kv_fp8(spec) is expected
    assert asked == [64, 32]


def test_the_server_reads_no_other_attention_switch():
    """TOKENSPEED_DSV41_PREFILL_FP8 folded into the forcing switch: the
    server's environment registry no longer has it."""
    from tokenspeed.runtime.utils.env import envs

    assert not hasattr(envs, "TOKENSPEED_DSV41_PREFILL_FP8")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


# N4a's table (MIXED_QUERY_ROPE_REGIONS): a mixed round's query RoPE inside its
# attention, by default only at the mixed rows r2-scr's screen timed it faster
# (8,192-32,768 rows at 64 heads, KV parallelism 1).
_N4A_ROWS = (8192, 32768)


def _n4a_unset(key) -> str:
    lo, hi = _N4A_ROWS
    inside = (
        key.platform == "gfx950"
        and key.layout == "kvp1"
        and key.heads == 64
        and lo <= key.rows <= hi
    )
    return MIXED_QUERY_ROPE if inside else MAIN


def test_the_mixed_query_rope_table_holds_the_screened_rows_and_its_switch_forces_the_fused_path():
    assert MIXED_QUERY_ROPE_REGIONS.switch == MIXED_QUERY_ROPE_SWITCH
    assert MIXED_QUERY_ROPE_SWITCH == "TOKENSPEED_DSV41_MIXED_QUERY_ROPE"
    records = MIXED_QUERY_ROPE_REGIONS.records()
    assert [(r["layout"], r["heads"], r["rows"]) for r in records] == [
        ("kvp1", "64-64", "8192-32768")
    ]
    assert all(r["evidence"].startswith("r2-scr") for r in records)
    assert MIXED_QUERY_ROPE_REGIONS.forced_impl == MIXED_QUERY_ROPE
    for key, impl in MIXED_QUERY_ROPE_REGIONS.boundary_probes():
        assert impl == _n4a_unset(key), key
    # Main's separate launches below the screened rows: the off-region
    # check's span.
    key = mixed_query_rope_key("gfx950", 1, 64, 1)
    assert key == RegionKey("gfx950", "deepseek_v41", "kvp1", 64, 1, 0)
    assert [str(s) for s in MIXED_QUERY_ROPE_REGIONS.outside_spans(key)] == ["1-8191"]


@pytest.mark.parametrize(
    "value, expected",
    [(None, _n4a_unset), ("", _n4a_unset), ("1", MIXED_QUERY_ROPE), ("0", MAIN)],
)
def test_mixed_query_rope_switch_values(value, expected):
    environ = {} if value is None else {MIXED_QUERY_ROPE_SWITCH: value}
    for key in (
        mixed_query_rope_key("gfx950", 1, 64, 32768),
        mixed_query_rope_key("gfx950", 1, 64, 8192),
        mixed_query_rope_key("gfx950", 1, 64, 8191),
        mixed_query_rope_key("gfx950", 1, 64, 1),
        mixed_query_rope_key("gfx950", 2, 32, 4096),
        mixed_query_rope_key("sm90", 1, 64, 4096),
        mixed_query_rope_key("sm90", 1, 64, 32768),
    ):
        want = expected(key) if callable(expected) else expected
        assert MIXED_QUERY_ROPE_REGIONS.select(key, environ) == want


@pytest.mark.parametrize("value", ["auto", "2", "on"])
def test_mixed_query_rope_switch_refuses_other_values(value):
    with pytest.raises(ValueError, match=MIXED_QUERY_ROPE_SWITCH):
        MIXED_QUERY_ROPE_REGIONS.forced({MIXED_QUERY_ROPE_SWITCH: value})
