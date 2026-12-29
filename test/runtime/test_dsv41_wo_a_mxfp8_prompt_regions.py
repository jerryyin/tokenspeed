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

"""The MXFP8 wo_a at prompt rows: its region table (WO_A_MXFP8_PROMPT_REGIONS)
and forcing switch TOKENSPEED_DSV41_WO_A_MXFP8_PROMPT, as a DeepSeek V4.1
attention layer reads them: which prefill and mixed calls take the attention's
group-32 MXFP8 epilogue and which grouped MXFP8 GEMM (the quantizing decode
kernel's prompt tile or the large tile), when a layer keeps wo_a's E4M3
copies, and the projection each choice runs. CPU only."""

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.ops.attention.dsv41 import regions
from tokenspeed_kernel.ops.attention.dsv41.regions import (
    WO_A_MXFP8_GROUPS,
    WO_A_MXFP8_PROMPT,
    WO_A_MXFP8_PROMPT_LARGE,
    WO_A_MXFP8_PROMPT_REGIONS,
    WO_A_MXFP8_PROMPT_SWITCH,
    WO_A_MXFP8_SWITCH,
    wo_a_mxfp8_prompt_key,
    wo_a_mxfp8_prompt_large_may_run,
    wo_a_mxfp8_prompt_may_run,
)
from tokenspeed_kernel.regions import MAIN, RegionRow, Span

from tokenspeed.runtime.models import deepseek_v41 as model

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")

# A busiest rank's prompt-carrying calls (H1/H4: up to the 32,768-token chunk
# plus its decode rows) and smaller mixed calls, decode-sized ones included.
PROMPT_ROWS = (1, 129, 558, 1024, 1025, 8192, 22408, 28094, 32400, 32768)

_ROW = RegionRow(
    WO_A_MXFP8_PROMPT,
    platform="gfx950",
    model="deepseek_v41",
    layout="kvp1",
    heads=Span(64, 64),
    rows=Span(8192, 32768),
    evidence="test row",
)
_LARGE = RegionRow(
    WO_A_MXFP8_PROMPT_LARGE,
    platform="gfx950",
    model="deepseek_v41",
    layout="kvp1",
    heads=Span(64, 64),
    rows=Span(16384, 32768),
    evidence="test row",
)


def _with_rows(monkeypatch, *rows):
    table = replace(WO_A_MXFP8_PROMPT_REGIONS, rows=tuple(rows))
    monkeypatch.setattr(regions, "WO_A_MXFP8_PROMPT_REGIONS", table)
    monkeypatch.setattr(model, "WO_A_MXFP8_PROMPT_REGIONS", table)
    return table


# The table's one row (r3-d1r's screen): the large tile where it timed lower.
_SCREENED = (8192, 32768)


def _in_screened(rows):
    return _SCREENED[0] <= rows <= _SCREENED[1]


def test_the_table_holds_the_screened_large_row_and_its_own_switch():
    """The large tile at 8,192-32,768 call rows of 64 heads at KV parallelism
    1 on gfx950 (the rows r3-d1r's screen timed lower, inside N4a's), main at
    every other row; its switch is not the decode rows' (so the served decode
    region stays as it is while this one is forced for tests and A/B)."""
    (row,) = WO_A_MXFP8_PROMPT_REGIONS.rows
    assert row.impl == WO_A_MXFP8_PROMPT_LARGE and row.platform == "gfx950"
    assert row.layout == "kvp1" and row.heads == Span(64, 64)
    assert row.rows == Span(*_SCREENED) and row.evidence
    assert WO_A_MXFP8_PROMPT_REGIONS.switch == WO_A_MXFP8_PROMPT_SWITCH
    assert WO_A_MXFP8_PROMPT_SWITCH == "TOKENSPEED_DSV41_WO_A_MXFP8_PROMPT"
    assert WO_A_MXFP8_PROMPT_SWITCH != WO_A_MXFP8_SWITCH
    assert WO_A_MXFP8_PROMPT_REGIONS.forced_impl == WO_A_MXFP8_PROMPT
    for rows in PROMPT_ROWS + (8191, 32769):
        key = wo_a_mxfp8_prompt_key("gfx950", 1, 64, rows)
        want = WO_A_MXFP8_PROMPT_LARGE if _in_screened(rows) else MAIN
        assert WO_A_MXFP8_PROMPT_REGIONS.lookup(key) == want, rows
    for key in (
        wo_a_mxfp8_prompt_key("gfx950", 1, 16, 20000),
        wo_a_mxfp8_prompt_key("gfx950", 2, 64, 20000),
        wo_a_mxfp8_prompt_key("sm90", 1, 64, 20000),
    ):
        assert WO_A_MXFP8_PROMPT_REGIONS.lookup(key) == MAIN
    assert wo_a_mxfp8_prompt_key("gfx950", 1, 64, 32768).rows == 32768


@pytest.mark.parametrize("value", [None, "", "1", "0"])
def test_forcing_switch_values(value):
    """Unset: the row's large tile inside, main outside; "1": the quantizing
    GEMM outside the row, the row's own choice inside; "0": main."""
    environ = {} if value is None else {WO_A_MXFP8_PROMPT_SWITCH: value}
    for rows in PROMPT_ROWS:
        key = wo_a_mxfp8_prompt_key("gfx950", 1, 64, rows)
        if value == "0":
            expected = MAIN
        elif _in_screened(rows):
            expected = WO_A_MXFP8_PROMPT_LARGE
        else:
            expected = WO_A_MXFP8_PROMPT if value == "1" else MAIN
        assert WO_A_MXFP8_PROMPT_REGIONS.select(key, environ) == expected, rows


@pytest.mark.parametrize("value", ["auto", "2", "on"])
def test_forcing_switch_refuses_other_values(value):
    with pytest.raises(ValueError, match=WO_A_MXFP8_PROMPT_SWITCH):
        WO_A_MXFP8_PROMPT_REGIONS.forced({WO_A_MXFP8_PROMPT_SWITCH: value})


def test_rows_name_each_gemm_inside_and_main_outside(monkeypatch):
    """A row names the GEMM a screen timed faster at its rows; rows of the
    two GEMMs may not overlap; outside every row, main."""
    table = _with_rows(monkeypatch, replace(_ROW, rows=Span(8192, 16383)), _LARGE)
    for rows, impl in (
        (8191, MAIN),
        (8192, WO_A_MXFP8_PROMPT),
        (16383, WO_A_MXFP8_PROMPT),
        (16384, WO_A_MXFP8_PROMPT_LARGE),
        (32768, WO_A_MXFP8_PROMPT_LARGE),
        (32769, MAIN),
    ):
        assert table.lookup(wo_a_mxfp8_prompt_key("gfx950", 1, 64, rows)) == impl
    for key in (
        wo_a_mxfp8_prompt_key("gfx950", 1, 16, 20000),
        wo_a_mxfp8_prompt_key("gfx950", 2, 64, 20000),
        wo_a_mxfp8_prompt_key("sm90", 1, 64, 20000),
    ):
        assert table.lookup(key) == MAIN
    # The switch's 1 forces the quantizing GEMM outside the rows, and keeps
    # each row's own choice inside them.
    key = wo_a_mxfp8_prompt_key("gfx950", 1, 64, 20000)
    assert table.resolve(key, True) == WO_A_MXFP8_PROMPT_LARGE
    assert table.resolve(replace(key, rows=4096), True) == WO_A_MXFP8_PROMPT
    with pytest.raises(ValueError, match="overlap"):
        replace(WO_A_MXFP8_PROMPT_REGIONS, rows=(_ROW, _LARGE))


@pytest.mark.parametrize(
    "rows_in_table, key, forced, may, large",
    [
        ((), ("gfx950", 1, 64), None, False, False),
        ((), ("gfx950", 1, 64), True, True, False),
        ((), ("gfx950", 1, 64), False, False, False),
        ((_ROW,), ("gfx950", 1, 64), None, True, False),
        ((_LARGE,), ("gfx950", 1, 64), None, True, True),
        ((_LARGE,), ("gfx950", 1, 64), True, True, True),
        ((_LARGE,), ("gfx950", 1, 64), False, False, False),
        ((_LARGE,), ("gfx950", 1, 16), None, False, False),
        ((_LARGE,), ("gfx950", 2, 64), None, False, False),
        ((_LARGE,), ("sm90", 1, 64), None, False, False),
    ],
)
def test_may_run_keeps_the_copies_only_where_a_row_can_run(
    monkeypatch, rows_in_table, key, forced, may, large
):
    """The preshuffled E4M3 copy (the decode rows' too) where some prompt row
    may run; the canonical copy (32 MiB a layer) only where a row names the
    large tile."""
    _with_rows(monkeypatch, *rows_in_table)
    assert regions.wo_a_mxfp8_prompt_may_run(*key, forced) is may
    assert regions.wo_a_mxfp8_prompt_large_may_run(*key, forced) is large


GFX950 = SimpleNamespace(
    is_cdna4=True, is_cdna5=False, is_nvidia=False, is_amd=True, vendor="amd"
)


def _layer(groups, heads, forced, decode_forced=None):
    return SimpleNamespace(
        n_local_groups=groups,
        n_local_heads=heads,
        o_lora_rank=1024,
        head_dim=512,
        mapping=SimpleNamespace(attn=SimpleNamespace(kvp_size=1)),
        _wo_a_mxfp8_forced=decode_forced,
        _wo_a_mxfp8_prompt_forced=forced,
        wo_a=SimpleNamespace(weight=SimpleNamespace(shape=(8192, 4096))),
        wo_a_prompt_weight=None,
    )


@pytest.fixture
def gfx950(monkeypatch):
    monkeypatch.setattr(model, "current_platform", lambda: GFX950)
    monkeypatch.setattr(model, "platform_tag", lambda platform: "gfx950")
    # The decode rows' table keeps its served rows; isolate it to none here.
    table = replace(model.WO_A_MXFP8_REGIONS, rows=())
    monkeypatch.setattr(model, "WO_A_MXFP8_REGIONS", table)
    monkeypatch.setattr(regions, "WO_A_MXFP8_REGIONS", table)


@pytest.mark.parametrize(
    "groups, heads, forced, rows_in_table, may, large, expected",
    [
        # TP4's two groups: no prompt-row kernel, main whatever the table;
        # the decode rows keep main's own MXFP8 choice (may run: True).
        (2, 16, True, (_ROW,), True, False, {r: MAIN for r in PROMPT_ROWS}),
        # Attention TP 1 (eight groups, 64 heads): the table.
        (8, 64, None, (), False, False, {r: MAIN for r in PROMPT_ROWS}),
        (8, 64, True, (), True, False, {r: WO_A_MXFP8_PROMPT for r in PROMPT_ROWS}),
        (8, 64, False, (_ROW,), False, False, {r: MAIN for r in PROMPT_ROWS}),
        (
            8,
            64,
            None,
            (_ROW,),
            True,
            False,
            {r: WO_A_MXFP8_PROMPT if r >= 8192 else MAIN for r in PROMPT_ROWS},
        ),
        (
            8,
            64,
            None,
            (_LARGE,),
            True,
            True,
            {r: WO_A_MXFP8_PROMPT_LARGE if r >= 16384 else MAIN for r in PROMPT_ROWS},
        ),
    ],
)
def test_the_layer_reads_the_table_at_eight_groups(
    monkeypatch, gfx950, groups, heads, forced, rows_in_table, may, large, expected
):
    _with_rows(monkeypatch, *rows_in_table)
    layer = _layer(groups, heads, forced)
    attention = model.DeepseekV41Attention
    assert attention._wo_a_mxfp8_may_run(layer) is (may or groups != 8)
    assert attention._wo_a_mxfp8_prompt_large_may_run(layer) is large
    assert {r: attention._wo_a_mxfp8_prompt_impl(layer, r) for r in PROMPT_ROWS} == (
        expected
    )


def test_a_call_takes_a_gemm_only_where_it_serves_and_holds_its_weight(
    monkeypatch, gfx950
):
    """_wo_a_mxfp8_prompt_served: the table's choice where its GEMM serves
    the rows; the large tile also needs its canonical copy (None: main)."""
    _with_rows(monkeypatch, replace(_ROW, rows=Span(1, 16383)), _LARGE)
    served = {"prompt": True, "large": True}
    monkeypatch.setattr(
        model,
        "has_grouped_mxfp8_prompt_projection",
        lambda rows, g, n, k: served["prompt"] and (g, n, k) == (8, 1024, 4096),
    )
    monkeypatch.setattr(
        model,
        "has_grouped_mxfp8_projection_bf16",
        lambda rows, g, n, k: served["large"] and (g, n, k) == (8, 1024, 4096),
    )
    layer = _layer(8, 64, None)
    layer._wo_a_mxfp8_prompt_impl = lambda rows: (
        model.DeepseekV41Attention._wo_a_mxfp8_prompt_impl(layer, rows)
    )
    attention = model.DeepseekV41Attention
    assert attention._wo_a_mxfp8_prompt_served(layer, 8192) == WO_A_MXFP8_PROMPT
    assert attention._wo_a_mxfp8_prompt_served(layer, 20000) is None
    layer.wo_a_prompt_weight = object()
    assert attention._wo_a_mxfp8_prompt_served(layer, 20000) == WO_A_MXFP8_PROMPT_LARGE
    assert attention._wo_a_mxfp8_prompt_served(layer, 40000) is None
    served.update(prompt=False, large=False)
    assert attention._wo_a_mxfp8_prompt_served(layer, 8192) is None
    assert attention._wo_a_mxfp8_prompt_served(layer, 20000) is None


@pytest.mark.parametrize("prompt", [None, WO_A_MXFP8_PROMPT, WO_A_MXFP8_PROMPT_LARGE])
def test_the_projection_each_choice_runs(monkeypatch, prompt):
    """_project_output_mxfp8: decode rows (None) and the quantizing prompt
    GEMM read the preshuffled copy, whose epilogue writes wo_b's input; the
    large tile reads the canonical copy (BF16 out) and wo_b's group-32
    quantize follows, as the served BF16 path's. wo_b takes the codes."""
    calls = []
    rows = 5
    codes = torch.zeros((rows, 64, 512), dtype=torch.float8_e4m3fn)
    scales = torch.zeros((rows, 1024), dtype=torch.uint8)
    out_codes = torch.zeros((rows, 8192), dtype=torch.float8_e4m3fn)
    out_scales = torch.zeros((rows, 256), dtype=torch.uint8)

    def quantizing(name):
        def run(x, x_scales, weight, weight_scales, **kwargs):
            assert kwargs == (
                {"global_decode_graph_rows": None} if name == "decode" else {}
            )
            calls.append((name, x.shape, x_scales.shape, weight, weight_scales))
            return out_codes, out_scales

        return run

    def bf16(x, x_scales, weight, weight_scales):
        calls.append(("bf16", x.shape, x_scales.shape, weight, weight_scales))
        return torch.zeros((rows, 8192), dtype=torch.bfloat16)

    def quantize(x, **kwargs):
        calls.append(("quantize", x.shape, kwargs))
        return out_codes, out_scales

    monkeypatch.setattr(
        model, "grouped_mxfp8_projection_quantize_fp8", quantizing("decode")
    )
    monkeypatch.setattr(
        model, "grouped_mxfp8_prompt_projection_quantize_fp8", quantizing("prompt")
    )
    monkeypatch.setattr(model, "grouped_mxfp8_projection_bf16", bf16)
    monkeypatch.setattr(model, "quantize_fp8", quantize)
    wo_b_calls = []
    layer = SimpleNamespace(
        n_local_heads=64,
        n_local_groups=8,
        head_dim=512,
        wo_a=SimpleNamespace(weight=torch.zeros(1)),
        wo_a_decode_weight="preshuffled",
        wo_a_decode_scales="scales",
        wo_a_prompt_weight="canonical",
        mapping=SimpleNamespace(attn=SimpleNamespace(head_tp_size=1)),
        _output_target=lambda rows, like: None,
        wo_b=lambda x, scale, out: (wo_b_calls.append((x, scale)) or (x, None)),
    )
    model.DeepseekV41Attention._project_output_mxfp8(
        layer, codes, scales, True, prompt=prompt
    )
    names = [c[0] for c in calls]
    if prompt == WO_A_MXFP8_PROMPT_LARGE:
        assert names == ["bf16", "quantize"]
        assert calls[0][3] == "canonical" and calls[0][4] == "scales"
        assert calls[1][2] == {
            "granularity": "token_group",
            "group_size": 32,
            "scale_encoding": "ue8m0",
            "enable_pdl": False,
            "override": None,
            "solution": None,
        }
    else:
        assert names == ["prompt" if prompt == WO_A_MXFP8_PROMPT else "decode"]
        assert calls[0][3] == "preshuffled" and calls[0][4] == "scales"
    assert calls[0][1] == (rows, 8, 4096) and calls[0][2] == (rows, 1024)
    assert wo_b_calls == [(out_codes, out_scales)]


def test_the_layer_reads_the_switch_once_at_build():
    """The switch is read where the layer is built (``_wo_a_mxfp8_prompt_
    forced``), so a captured graph and its replays agree."""
    import inspect

    source = inspect.getsource(model.DeepseekV41Attention.__init__)
    assert (
        "self._wo_a_mxfp8_prompt_forced = WO_A_MXFP8_PROMPT_REGIONS.forced()" in source
    )
    for method in (
        model.DeepseekV41Attention._wo_a_mxfp8_prompt_impl,
        model.DeepseekV41Attention._wo_a_mxfp8_prompt_may_run,
    ):
        assert "WO_A_MXFP8_PROMPT_REGIONS.forced()" not in inspect.getsource(method)


def test_the_model_asks_for_prompt_rows_only_where_the_query_rope_is_deferred():
    """The model's route: a prefill or mixed call asks the backend for the
    MXFP8 output only where its attention rotates the query and the output
    (defer_query_rope, the inverse RoPE table) and the table's GEMM serves
    the rows; the decode rows' route is unchanged."""
    import inspect

    source = inspect.getsource(model.DeepseekV41Attention._attention)
    start = source.index("mxfp8_prompt = (")
    block = source[start : source.index("fp8_out = None", start)]
    for condition in (
        "self._wo_a_mxfp8_prompt_served(q.shape[0])",
        "not mxfp8_out",
        "self.wo_a_decode_weight is not None",
        "mode.is_extend_or_mixed()",
        "not fused_output",
        "out_rope_cache is not None",
        "defer_query_rope",
        "query_gather is None",
        "backend.supports_mxfp8_output",
    ):
        assert condition in block, condition
    assert "prompt=mxfp8_prompt" in source
